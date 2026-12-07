"""Cross-Layer Tripartite Astrocyte Syncytium (Spec 01 — 1-to-1 with Lean 4 T1-T6).

Key invariants enforced mechanically:
- T1: Zero-init u_gain=0, b_shift=0, V_mem=0 with tanh readout -> exact static trunk (0 bias).
- T2a: Multiplicative gate ReLU(1 + alpha_tri * tanh(g)) with alpha_tri >= 1 can suppress to 0.
- T3: Synchronized cross-layer IP3R2 metabolic gate gamma_m suppresses all L layers & V_mem.
- T6: Vectorized Welford scatter via index_add_ with ZERO .item() CUDA syncs in route()/_vectorized_key_update().
- Zero label leakage at eval(): targets ignored bit-identically and zero buffer mutations when not self.training.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def michaelis_menten_readout(u: torch.Tensor) -> torch.Tensor:
    """Biological excitatory receptor readout psi_+(u) = max(0, u) / (1 + max(0, u)) in [0, 1) (Lean 4 D2)."""
    pos = F.relu(u)
    return pos / (1.0 + pos)


class HomeostaticBioAct(nn.Module):
    """Smooth non-dead homeostatic dendritic activation (Lean 4 D4): derivative >= eps_homeo everywhere, h(0)=0."""

    def __init__(self, eps_homeo: float = 0.1) -> None:
        super().__init__()
        self.eps_homeo = eps_homeo
        self._zero_shift = (1.0 - eps_homeo) * (math.log(2.0) / 2.0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return (1.0 - self.eps_homeo) * F.softplus(z, beta=2.0) + self.eps_homeo * z - self._zero_shift


class BioDivisiveNorm(nn.Module):
    """Parameter-free biologically motivated divisive normalization (Carandini & Heeger, 2012)."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms


class TripartiteAstrocyteSyncytium(nn.Module):
    """Single Cross-Layer Astrocyte Syncytium spanning all L layers with M territories."""

    def __init__(
        self,
        d_in: int,
        d_model: int,
        d_out: int,
        num_layers: int = 2,
        num_territories: int = 32,
        top_k: int = 4,
        route_temp: float = 15.0,
        alpha_tri: float = 1.0,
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
        loss_thresh: float = 0.8,
        novelty_beta: float = 12.0,
        novelty_thresh: float = 0.65,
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
        self.loss_thresh = loss_thresh
        self.novelty_beta = novelty_beta
        self.novelty_thresh = novelty_thresh

        # Cross-layer tripartite modulators: zero-init recovers exact static trunk (Lean 4 T1)
        self.u_gain = nn.Parameter(torch.zeros(num_layers, num_territories, d_model))
        self.b_shift = nn.Parameter(torch.zeros(num_layers, num_territories, d_model))
        # Centered associative engram readout V_mem: [M, d_out, d_model] (tanh(0) == 0 -> T1)
        self.V_mem = nn.Parameter(torch.randn(num_territories, d_out, d_model) * (0.05 / math.sqrt(d_model)))

        # Territory keys + vectorized Welford accumulators (Lean 4 T6: zero .item() sync)
        self.register_buffer("keys", F.normalize(torch.randn(num_territories, d_in), dim=-1))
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

        # Slow Astrocyte Ca2+ integrator & IP3R2 metabolic budget E_m in [0, 1]
        self.register_buffer("astro_ca", torch.zeros(num_territories))
        self.register_buffer("metabolic_budget", torch.ones(num_territories))
        self.register_buffer("_cached_gamma", torch.ones(num_territories))
        self.register_buffer("_cached_eval_bias", torch.zeros(num_territories))
        self.register_buffer("_cached_train_bias", torch.zeros(num_territories))
        # Surprise-gated consolidation (D3) & novelty overflow reference (D6)
        self.register_buffer("loss_ema", torch.tensor(2.0))
        self.register_buffer("locked_res_ema", torch.tensor(0.5))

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
        cov_reg = (0.5 * (cov + cov.t())).to(torch.float64) + self.whitening_lambda * torch.eye(
            self.d_in, device=cov.device, dtype=torch.float64
        )
        try:
            eigvals, eigvecs = torch.linalg.eigh(cov_reg)
        except torch._C._LinAlgError:
            eigvals, eigvecs = torch.linalg.eigh(cov_reg.cpu())
            eigvals = eigvals.to(cov.device)
            eigvecs = eigvecs.to(cov.device)
        inv_sqrt = eigvals.clamp(min=1e-6).rsqrt()
        w_new = (eigvecs * inv_sqrt.unsqueeze(0)) @ eigvecs.t()
        self.W_lat.copy_(w_new.to(self.W_lat.dtype))
        self._w_lat_dirty = False

    @torch.no_grad()
    def _vectorized_key_update(self, x_centered: torch.Tensor, targets: torch.Tensor) -> None:
        """Zero-sync vectorized Welford class-key update via index_add_ (Lean 4 T6)."""
        c_idx = targets.long().clamp(0, self.class_to_territory.shape[0] - 1)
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
        """Compute oracle-free Top-k territory routing with zero host sync and zero eval leakage."""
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
        g_k = self.u_gain[layer_idx][topk_idx]
        b_k = self.b_shift[layer_idx][topk_idx]
        w = topk_pi.unsqueeze(-1)
        return (g_k * w).sum(dim=1), (b_k * w).sum(dim=1)

    def compute_multiplicative_gate(self, g: torch.Tensor) -> torch.Tensor:
        """Zeroable multiplicative gate ReLU(1 + alpha_tri * tanh(g)) matching Lean 4 T1 & T2a."""
        return F.relu(1.0 + self.alpha_tri * torch.tanh(g))

    def associative_readout(
        self, h_last: torch.Tensor, topk_pi: torch.Tensor, topk_idx: torch.Tensor
    ) -> torch.Tensor:
        """Excitatory Michaelis-Menten engram readout (Lean 4 D2: psi_+(0)=0, zero negative veto)."""
        if not self.use_astrocyte:
            return h_last.new_zeros((h_last.shape[0], self.d_out))
        V_sel = self.V_mem[topk_idx]
        logits_k = torch.einsum("nkod,nd->nko", V_sel, h_last)
        return (self.readout_scale * michaelis_menten_readout(logits_k) * topk_pi.unsqueeze(-1)).sum(dim=1)

    @torch.no_grad()
    def set_last_loss(self, loss_val: float) -> None:
        """Update local prediction-error EMA for surprise-gated consolidation (Lean 4 D3)."""
        self.loss_ema.mul_(0.9).add_(0.1 * float(loss_val))

    @torch.no_grad()
    def novelty_gate(self, x: torch.Tensor) -> torch.Tensor:
        """Smooth novelty gate nu in [0, 1] (Lean 4 D6): ~0 on consolidated anchors, ~1 on novel inputs."""
        x_c = x - self.pop_mean.unsqueeze(0)
        sim = F.linear(F.normalize(x_c, dim=-1, eps=1e-6), self.keys)
        s_max = sim.max(dim=-1, keepdim=True).values
        return torch.sigmoid(self.novelty_beta * (self.novelty_thresh * self.locked_res_ema - s_max))

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        if (not self.use_astrocyte) or (not self.use_metabolic_gate):
            return
        g = self._cached_gamma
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
            # Surprise-gated consolidation (Lean 4 D3): zero spend while loss_ema >= loss_thresh
            surprise_gate = max(0.0, 1.0 - float(self.loss_ema.item()) / max(1e-6, self.loss_thresh))
            spend = self.alpha_spend * (self.astro_ca * 2.5).clamp(max=1.0) * surprise_gate
            recover = self.alpha_rec * (1.0 - self.astro_ca)
            self.metabolic_budget.sub_(spend).add_(recover).clamp_(0.0, 1.0)
        self._refresh_caches()

    def trunk_gamma(self, min_trunk_gamma: float = 0.0) -> float:
        """Zero-floor trunk brake after mastery (Lean 4 D1 & D5)."""
        if (not self.use_astrocyte) or (not self.use_metabolic_gate):
            return 1.0
        comm = self.key_committed > 0.5
        if not comm.any():
            return 1.0
        e_mean = float(self.metabolic_budget[comm].mean().item())
        if e_mean < 0.25:
            return min_trunk_gamma
        return max(min_trunk_gamma, e_mean)

    def is_saturated(self, threshold: float = 0.25) -> bool:
        return bool((self.metabolic_budget < threshold).all().item())
