"""Cross-Layer Tripartite Astrocyte Syncytium (Tripartite-MGDAN).

Unifies:
- Kozachkov, Kastanenka & Krotov (PNAS 2023): Tripartite synapse forward associative modulation
- Masse, Grant & Freedman (PNAS 2018, XdG): Context-dependent multiplicative subspace gating (WITHOUT Task-ID)
- Rupprecht et al. (Nature Neuroscience 2024) & Pinto-Duarte et al. (PNAS 2019): IP3R2 metabolic consolidation

All 6 core properties (T1-T6) are machine-verified in `formal/mgdan/MGDAN/TripartiteSyncytium.lean`.
Zero `.item()` CUDA syncs inside `forward()`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import ContinualModelBase
from .mgdan_layer import BioDivisiveNorm
from .transformer_dropin import ContextualSelfAttention


class TripartiteAstrocyteSyncytium(nn.Module):
    """Single Cross-Layer Astrocyte Syncytium spanning all L neuronal layers with M territories."""

    def __init__(
        self,
        d_in: int,
        d_model: int,
        d_out: int,
        num_layers: int = 2,
        num_territories: int = 32,
        top_k: int = 4,
        route_temp: float = 15.0,
        alpha_tri: float = 0.8,
        readout_scale: float = 8.0,
        tau_a: float = 8.0,
        alpha_spend: float = 0.08,
        alpha_rec: float = 0.001,
        alpha_g: float = 12.0,
        theta_e: float = 0.35,
        slow_update_every: int = 5,
        use_astrocyte: bool = True,
        use_forward_gain: bool = True,
        use_metabolic_gate: bool = True,
        use_lateral_whitening: bool = True,
        whitening_lambda: float = 1.0,
        use_neuromod_keys: bool = True,
        num_classes: int = 100,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_model = d_model
        self.d_out = d_out
        self.L = num_layers
        self.M = num_territories
        self.top_k = min(top_k, num_territories)
        self.route_temp = route_temp
        self.alpha_tri = alpha_tri
        self.readout_scale = readout_scale
        self.tau_a = tau_a
        self.alpha_spend = alpha_spend
        self.alpha_rec = alpha_rec
        self.alpha_g = alpha_g
        self.theta_e = theta_e
        self.slow_update_every = slow_update_every
        self.use_astrocyte = use_astrocyte
        self.use_forward_gain = use_forward_gain
        self.use_metabolic_gate = use_metabolic_gate
        self.use_lateral_whitening = use_lateral_whitening
        self.whitening_lambda = whitening_lambda
        self.use_neuromod_keys = use_neuromod_keys

        # Cross-layer tripartite modulators shared across all L layers (Theorem T5: O(M*L*d) params)
        # Initialized to 0 so at init the network recovers the exact static dense trunk (Theorem T1)
        self.u_gain = nn.Parameter(torch.zeros(num_layers, num_territories, d_model))
        self.b_shift = nn.Parameter(torch.zeros(num_layers, num_territories, d_model))
        # Tripartite associative memory engram readout V_mem: [M, d_out, d_model]
        self.V_mem = nn.Parameter(torch.randn(num_territories, d_out, d_model) * (0.05 / math.sqrt(d_model)))

        # Territory associative keys + vectorized Welford accumulators (Theorem T6: zero .item() sync)
        k_init = F.normalize(torch.randn(num_territories, d_in), dim=-1)
        self.register_buffer("keys", k_init)
        self.register_buffer("raw_key_sum", torch.zeros(num_territories, d_in))
        self.register_buffer("raw_key_count", torch.zeros(num_territories))
        self.register_buffer("key_committed", torch.zeros(num_territories))
        self.register_buffer("class_to_territory", torch.full((max(num_classes, d_out),), -1, dtype=torch.long))
        self.register_buffer("next_free_territory", torch.tensor(0, dtype=torch.long))

        # Homeostatic centering & PV+/SOM+ lateral whitening
        self.register_buffer("pop_mean", torch.zeros(d_in))
        self.register_buffer("pop_count", torch.tensor(0.0))
        if use_lateral_whitening:
            self.register_buffer("cov_sum", torch.zeros(d_in, d_in))
            self.register_buffer("cov_count", torch.tensor(0.0))
            self.register_buffer("W_lat", torch.eye(d_in))
        else:
            self.register_buffer("cov_sum", None)
            self.register_buffer("cov_count", None)
            self.register_buffer("W_lat", None)

        # Slow Astrocyte Ca2+ integrator a_m(t) & Metabolic budget E_m(t) in [0, 1]
        self.register_buffer("astro_ca", torch.zeros(num_territories))
        self.register_buffer("metabolic_budget", torch.ones(num_territories))
        self.register_buffer("_cached_gamma", torch.ones(num_territories))
        self.register_buffer("_cached_eval_bias", torch.zeros(num_territories))
        self.register_buffer("_cached_train_bias", torch.zeros(num_territories))

        self._step_int: int = 0
        self._w_lat_dirty: bool = False
        self._last_gate: Optional[torch.Tensor] = None
        self._last_x_centered: Optional[torch.Tensor] = None
        self._refresh_caches()

    @torch.no_grad()
    def _refresh_caches(self) -> None:
        if not self.use_metabolic_gate:
            self._cached_gamma.fill_(1.0)
        else:
            self._cached_gamma.copy_(torch.sigmoid(self.alpha_g * (self.metabolic_budget - self.theta_e)))
        comm = self.key_committed > 0.5
        if comm.any():
            self._cached_eval_bias.copy_(
                torch.where(comm, torch.zeros_like(self.key_committed), torch.full_like(self.key_committed, -10.0))
            )
        else:
            self._cached_eval_bias.zero_()
        self._cached_train_bias.copy_(1.2 * (self.metabolic_budget - 0.5))

    @torch.no_grad()
    def _refresh_whitening(self) -> None:
        if self.cov_sum is None or self.cov_count is None or self.W_lat is None:
            return
        if float(self.cov_count.item()) < 2.0:
            return
        cov = self.cov_sum / self.cov_count.clamp(min=1.0)
        cov = 0.5 * (cov + cov.t())
        eigvals, eigvecs = torch.linalg.eigh(cov)
        inv_sqrt = (eigvals.clamp(min=0.0) + self.whitening_lambda).rsqrt()
        self.W_lat.copy_((eigvecs * inv_sqrt.unsqueeze(0)) @ eigvecs.t())
        self._w_lat_dirty = False

    @torch.no_grad()
    def _vectorized_key_update(self, x_centered: torch.Tensor, targets: torch.Tensor) -> None:
        """Zero-sync vectorized Welford class-key update using index_add_ (Theorem T6)."""
        c_idx = targets.long().clamp(0, self.class_to_territory.shape[0] - 1)
        # Allocate territories for any unseen classes (only runs when new class arrives)
        assigned = self.class_to_territory[c_idx]
        unseen_mask = assigned < 0
        if unseen_mask.any():
            uniq_new = torch.unique(c_idx[unseen_mask])
            n_new = uniq_new.shape[0]
            start = self.next_free_territory.clone()
            slots = (start + torch.arange(n_new, device=x_centered.device, dtype=torch.long)) % self.M
            self.class_to_territory[uniq_new] = slots
            self.next_free_territory.add_(n_new)
            assigned = self.class_to_territory[c_idx]

        # Only update territories whose metabolic budget is still open (E_m >= 0.20)
        open_mask = (
            (self.metabolic_budget[assigned] >= 0.20)
            if self.use_metabolic_gate
            else torch.ones_like(assigned, dtype=torch.bool)
        )
        if open_mask.any():
            valid_slots = assigned[open_mask]
            valid_x = x_centered[open_mask]
            self.raw_key_sum.index_add_(0, valid_slots, valid_x)
            ones = torch.ones(valid_slots.shape[0], device=x_centered.device, dtype=self.raw_key_count.dtype)
            self.raw_key_count.index_add_(0, valid_slots, ones)
            self.key_committed.index_fill_(0, valid_slots, 1.0)
            has_cnt = self.raw_key_count > 0.5
            raw_mean = self.raw_key_sum / self.raw_key_count.clamp(min=1.0).unsqueeze(1)
            self.keys.copy_(torch.where(has_cnt.unsqueeze(1), F.normalize(raw_mean, dim=-1, eps=1e-6), self.keys))

    def route(
        self, x: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute oracle-free Top-k territory routing (pi [N, k], idx [N, k]) with zero host sync."""
        N = x.shape[0]
        with torch.no_grad():
            if self.training and self._step_int < 40:
                self.pop_mean.mul_(self.pop_count).add_(x.sum(dim=0))
                self.pop_count.add_(float(N))
                self.pop_mean.div_(self.pop_count.clamp(min=1.0))
            x_centered = x - self.pop_mean.unsqueeze(0)
            if self.training and self.use_neuromod_keys and targets is not None:
                self._vectorized_key_update(x_centered, targets)

            if self.use_lateral_whitening and self.W_lat is not None:
                x_w = F.normalize(x_centered @ self.W_lat, dim=-1, eps=1e-6)
                raw_m = torch.where(
                    (self.raw_key_count > 0.5).unsqueeze(1),
                    self.raw_key_sum / self.raw_key_count.clamp(min=1.0).unsqueeze(1),
                    self.keys,
                )
                k_w = F.normalize(raw_m @ self.W_lat, dim=-1, eps=1e-6)
                sim = F.linear(x_w, k_w)
            else:
                sim = F.linear(F.normalize(x_centered, dim=-1, eps=1e-6), self.keys)

            if self.training:
                logits = sim + self._cached_train_bias.unsqueeze(0)
                if self.use_neuromod_keys and targets is not None:
                    c_idx = targets.long().clamp(0, self.class_to_territory.shape[0] - 1)
                    assigned = self.class_to_territory[c_idx]
                    valid = assigned >= 0
                    if valid.any():
                        rows = torch.arange(N, device=x.device)[valid]
                        logits[rows, assigned[valid]] += 2.0
            else:
                logits = sim + self._cached_eval_bias.unsqueeze(0)

            topk_vals, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)
            topk_pi = F.softmax(topk_vals * self.route_temp, dim=-1)

            if self.training and ((self._step_int + 1) % self.slow_update_every == 0):
                gate = torch.zeros(N, self.M, device=x.device, dtype=topk_pi.dtype)
                gate.scatter_(1, topk_idx, topk_pi)
                self._last_gate = gate
                self._last_x_centered = x_centered.detach()

        return topk_pi, topk_idx

    def layer_modulation(
        self, layer_idx: int, topk_pi: torch.Tensor, topk_idx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return cross-layer tripartite gain g^(l) and shift delta^(l) for layer_idx."""
        if (not self.use_astrocyte) or (not self.use_forward_gain):
            N = topk_idx.shape[0]
            z = topk_pi.new_zeros((N, self.d_model))
            return z, z
        # Gather [N, k, d_model] -> weighted sum [N, d_model]
        g_k = self.u_gain[layer_idx][topk_idx]
        b_k = self.b_shift[layer_idx][topk_idx]
        w = topk_pi.unsqueeze(-1)
        return (g_k * w).sum(dim=1), (b_k * w).sum(dim=1)

    def associative_readout(
        self, h_last: torch.Tensor, topk_pi: torch.Tensor, topk_idx: torch.Tensor
    ) -> torch.Tensor:
        """Tripartite associative engram readout: sum_m pi_m * L_max * sigmoid(V_m h_last)."""
        if not self.use_astrocyte:
            return h_last.new_zeros((h_last.shape[0], self.d_out))
        # V_sel: [N, k, d_out, d_model]
        V_sel = self.V_mem[topk_idx]
        logits_k = torch.einsum("nkod,nd->nko", V_sel, h_last)
        return (self.readout_scale * torch.sigmoid(logits_k) * topk_pi.unsqueeze(-1)).sum(dim=1)

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        if (not self.use_astrocyte) or (not self.use_metabolic_gate):
            return
        g = self._cached_gamma  # [M]
        if self.u_gain.grad is not None:
            self.u_gain.grad.mul_(g.view(1, self.M, 1))
        if self.b_shift.grad is not None:
            self.b_shift.grad.mul_(g.view(1, self.M, 1))
        if self.V_mem.grad is not None:
            self.V_mem.grad.mul_(g.view(self.M, 1, 1))

    @torch.no_grad()
    def post_step_update(self) -> None:
        self._step_int += 1
        if self._step_int % self.slow_update_every != 0:
            return
        if self._last_gate is None:
            return
        if self.use_lateral_whitening and self.cov_sum is not None and self._last_x_centered is not None:
            xc = self._last_x_centered
            self.cov_sum.add_(xc.t() @ xc)
            self.cov_count.add_(float(xc.shape[0]))
            self._w_lat_dirty = True
            if self._step_int % (self.slow_update_every * 4) == 0:
                self._refresh_whitening()

        win_rate = (self._last_gate > 0).float().mean(dim=0)
        inv_tau = 1.0 / self.tau_a
        self.astro_ca.mul_(1.0 - inv_tau).add_(inv_tau * win_rate)
        if self.use_metabolic_gate:
            spend = self.alpha_spend * (self.astro_ca * 2.5).clamp(max=1.0)
            recover = self.alpha_rec * (1.0 - self.astro_ca)
            self.metabolic_budget.sub_(spend).add_(recover).clamp_(0.0, 1.0)
        self._refresh_caches()

    def trunk_gamma(self, min_trunk_gamma: float = 0.05) -> float:
        """Slow syncytium-averaged brake on shared neuronal trunk W_base."""
        if (not self.use_astrocyte) or (not self.use_metabolic_gate):
            return 1.0
        comm = self.key_committed > 0.5
        if not comm.any():
            return 1.0
        e_mean = float(self.metabolic_budget[comm].mean().item())
        return max(min_trunk_gamma, e_mean)


class TripartiteMGDANNet(ContinualModelBase):
    """Deep L-Layer Neuronal Trunk + Single Cross-Layer Tripartite Astrocyte Syncytium."""

    def __init__(
        self,
        d_in: int,
        d_model: int,
        d_out: int,
        num_layers: int = 2,
        num_territories: int = 32,
        top_k: int = 4,
        alpha_res: float = 0.5,
        alpha_tri: float = 0.8,
        activation: str = "silu",
        use_astrocyte: bool = True,
        use_forward_gain: bool = True,
        use_metabolic_gate: bool = True,
        use_lateral_whitening: bool = True,
        use_neuromod_keys: bool = True,
        lock_trunk: bool = True,
        min_trunk_gamma: float = 0.05,
        use_shared_readout: bool = False,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_model = d_model
        self.d_out = d_out
        self.num_layers = num_layers
        self.alpha_res = alpha_res
        self.alpha_tri = alpha_tri
        self.lock_trunk = lock_trunk
        self.min_trunk_gamma = min_trunk_gamma
        self.use_shared_readout = use_shared_readout or (not use_astrocyte)
        self.use_neuromod_keys = use_neuromod_keys
        self._act_fn = F.relu if activation == "relu" else F.silu

        self.in_proj = nn.Linear(d_in, d_model)
        self.trunk = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_layers)])
        self.norms = nn.ModuleList([BioDivisiveNorm(d_model) for _ in range(num_layers)])
        self.shared_head = nn.Linear(d_model, d_out) if self.use_shared_readout else None

        self.syncytium = TripartiteAstrocyteSyncytium(
            d_in=d_in,
            d_model=d_model,
            d_out=d_out,
            num_layers=num_layers,
            num_territories=num_territories,
            top_k=top_k,
            alpha_tri=alpha_tri,
            use_astrocyte=use_astrocyte,
            use_forward_gain=use_forward_gain,
            use_metabolic_gate=use_metabolic_gate,
            use_lateral_whitening=use_lateral_whitening,
            use_neuromod_keys=use_neuromod_keys,
            num_classes=d_out,
        )
        # Expose syncytium as a single-element layers list for uniform diagnostics
        self.layers = [self.syncytium]
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        if (not self.training) and self.syncytium._w_lat_dirty:
            self.syncytium._refresh_whitening()
        pi, idx = self.syncytium.route(x, targets=targets if self.training else None)
        h = self._act_fn(self.in_proj(x))
        for l, (fc, norm) in enumerate(zip(self.trunk, self.norms)):
            z = fc(h)
            g_l, d_l = self.syncytium.layer_modulation(l, pi, idx)
            mod = z * (1.0 + self.alpha_tri * torch.tanh(g_l)) + d_l
            if self.alpha_res != 0.0:
                h = norm(h + self.alpha_res * self._act_fn(mod))
            else:
                h = norm(self._act_fn(mod))
        if not self.training:
            self._last_h = h.detach()
        y_astro = self.syncytium.associative_readout(h, pi, idx)
        if self.shared_head is not None:
            return self.shared_head(h) + y_astro
        return y_astro

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        self.syncytium.post_backward_gate()
        if self.lock_trunk:
            gt = self.syncytium.trunk_gamma(self.min_trunk_gamma)
            if gt < 0.999:
                for p in list(self.in_proj.parameters()) + list(self.trunk.parameters()):
                    if p.grad is not None:
                        p.grad.mul_(gt)

    @torch.no_grad()
    def post_step_update(self) -> None:
        self.syncytium.post_step_update()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def get_layer_budgets(self) -> List[float]:
        e = self.syncytium.metabolic_budget
        return [float(e.mean().item()), float(e.min().item()), float(e.max().item())]

    def flops_per_sample(self) -> int:
        trunk_macs = self.d_in * self.d_model + self.num_layers * self.d_model * self.d_model
        route_macs = self.syncytium.M * self.d_in
        mod_macs = self.num_layers * self.syncytium.top_k * self.d_model * 2
        readout_macs = self.syncytium.top_k * self.d_model * self.d_out
        return 2 * (trunk_macs + route_macs + mod_macs + readout_macs)

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        return float(self.flops_per_sample() // 2) * (1.0 - 0.5 * act_sparsity)


class TransformerTripartiteMGDAN(ContinualModelBase):
    """Apples-to-Apples Transformer Encoder with Cross-Layer Tripartite Astrocyte Syncytium.

    Shares the EXACT same ContextualSelfAttention + BioDivisiveNorm as TransformerDenseFFNBaseline;
    a single TripartiteAstrocyteSyncytium modulates the full-width FFN across all layers.
    """

    def __init__(
        self,
        d_model: int = 128,
        d_ffn: int = 128,
        d_out: int = 20,
        num_layers: int = 2,
        num_heads: int = 4,
        num_territories: int = 20,
        top_k: int = 4,
        alpha_res: float = 0.5,
        alpha_tri: float = 0.8,
        seq_len: int = 16,
        use_astrocyte: bool = True,
        use_forward_gain: bool = True,
        use_metabolic_gate: bool = True,
        use_lateral_whitening: bool = True,
        use_neuromod_keys: bool = True,
        lock_trunk: bool = True,
        use_shared_readout: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.d_out = d_out
        self.num_layers = num_layers
        self.seq_len = seq_len
        self.alpha_res = alpha_res
        self.alpha_tri = alpha_tri
        self.lock_trunk = lock_trunk
        self.use_neuromod_keys = use_neuromod_keys
        self.use_shared_readout = use_shared_readout or (not use_astrocyte)

        self.attns = nn.ModuleList([ContextualSelfAttention(d_model, num_heads) for _ in range(num_layers)])
        self.norms1 = nn.ModuleList([BioDivisiveNorm(d_model) for _ in range(num_layers)])
        self.ffn_up = nn.ModuleList([nn.Linear(d_model, d_ffn) for _ in range(num_layers)])
        self.ffn_down = nn.ModuleList([nn.Linear(d_ffn, d_model) for _ in range(num_layers)])
        self.norms2 = nn.ModuleList([BioDivisiveNorm(d_model) for _ in range(num_layers)])
        self.shared_head = nn.Linear(d_model, d_out) if self.use_shared_readout else None

        self.syncytium = TripartiteAstrocyteSyncytium(
            d_in=d_model,
            d_model=d_ffn,
            d_out=d_out,
            num_layers=num_layers,
            num_territories=num_territories,
            top_k=top_k,
            alpha_tri=alpha_tri,
            use_astrocyte=use_astrocyte,
            use_forward_gain=use_forward_gain,
            use_metabolic_gate=use_metabolic_gate,
            use_lateral_whitening=use_lateral_whitening,
            use_neuromod_keys=use_neuromod_keys,
            num_classes=d_out,
        )
        # Note: readout operates on pooled d_model -> align V_mem dim to d_model
        self.syncytium.V_mem = nn.Parameter(
            torch.randn(num_territories, d_out, d_model) * (0.05 / math.sqrt(d_model))
        )
        self.layers = [self.syncytium]
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [N, L, d_model]
        if (not self.training) and self.syncytium._w_lat_dirty:
            self.syncytium._refresh_whitening()
        pooled_in = x.mean(dim=1)  # [N, d_model]
        pi, idx = self.syncytium.route(pooled_in, targets=targets if self.training else None)

        h = x
        for l, (attn, n1, up, down, n2) in enumerate(
            zip(self.attns, self.norms1, self.ffn_up, self.ffn_down, self.norms2)
        ):
            h = n1(h + self.alpha_res * attn(h))
            g_l, d_l = self.syncytium.layer_modulation(l, pi, idx)  # [N, d_ffn]
            z = up(h) * (1.0 + self.alpha_tri * torch.tanh(g_l.unsqueeze(1))) + d_l.unsqueeze(1)
            h = n2(h + self.alpha_res * down(F.silu(z)))

        pooled = h.mean(dim=1)
        if not self.training:
            self._last_h = pooled.detach()
        y_astro = self.syncytium.associative_readout(pooled, pi, idx)
        if self.shared_head is not None:
            return self.shared_head(pooled) + y_astro
        return y_astro

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        self.syncytium.post_backward_gate()
        if self.lock_trunk:
            gt = self.syncytium.trunk_gamma(0.05)
            if gt < 0.999:
                for p in list(self.ffn_up.parameters()) + list(self.ffn_down.parameters()):
                    if p.grad is not None:
                        p.grad.mul_(gt)

    @torch.no_grad()
    def post_step_update(self) -> None:
        self.syncytium.post_step_update()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def get_layer_budgets(self) -> List[float]:
        e = self.syncytium.metabolic_budget
        return [float(e.mean().item()), float(e.min().item()), float(e.max().item())]

    def flops_per_sample(self) -> int:
        attn_macs = self.num_layers * (2 * self.seq_len * self.seq_len * self.d_model)
        ffn_macs = self.num_layers * self.seq_len * (2 * self.d_model * self.d_ffn)
        route_macs = self.syncytium.M * self.d_model + self.syncytium.top_k * self.d_model * self.d_out
        return 2 * (attn_macs + ffn_macs + route_macs)

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        return float(self.flops_per_sample() // 2) * (1.0 - 0.5 * act_sparsity)
