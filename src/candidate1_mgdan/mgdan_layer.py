"""Canonical MGDAN Layer: Dual-Substrate Associative-Key Dendritic-Astrocyte Network.

Phase A1 Architectural Leap (resolving all 3 structural bottlenecks of v2.0):
1. Branch-Local Excitatory Readout (Signed Intrabranch Discriminability + Zero Cross-Task Veto):
   - W_soma in R^{B x C x d_b} is unconstrained in sign for full 10-way intrabranch discriminability,
     while per-branch output ReLU(y_b) >= 0 strictly prevents any branch from vetoing unseen classes.
2. Novelty-Gated Plastic Residual Pathway (Breaks T <= B/k Capacity Ceiling without Anchor Recycling):
   - Reserves a small plastic residual width (d_plastic, parameter-matched inside total H=1024).
   - Remains silent (nu=0) while the consolidated branch bank still has open slots.
   - Once saturated, self-calibrates on locked key resonance (locked_res_ema): familiar anchor inputs
     resonate strongly (nu -> 0, protected memory), while novel post-saturation inputs fall off-manifold
     (nu -> 1, full plasticity on the residual pathway).
3. Zero-Sync GPU Forward Path:
   - Moves recruiting frontier & refractory bias updates strictly into the slow-stride tick,
     eliminating per-step CUDA stream synchronizations (.item() / torch.nonzero()) from forward().
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import ContinualModelBase
from .config import MGDANConfig


class MGDANLayer(ContinualModelBase):
    """Canonical GPU-native MGDAN layer with Dual-Substrate Keys, Branch-Local Excitatory Readout & Plastic Residual."""

    def __init__(self, cfg: MGDANConfig, snp_shrink: float = 0.0, snp_noise: float = 0.0) -> None:
        super().__init__()
        self.cfg = cfg
        self.snp_shrink = snp_shrink
        self.snp_noise = snp_noise

        B = cfg.num_branches
        d_b = cfg.d_branch
        d_in = cfg.d_in
        d_out = cfg.d_out
        self.B = B
        self.d_b = d_b
        self.d_in = d_in
        self.d_out = d_out
        self.d_plastic = cfg.d_plastic if cfg.use_plastic_residual else 0
        self.top_k = min(cfg.top_k_branches, B)

        # === Substrate 1: Discriminative Dendritic & Per-Branch Somatic Weights ===
        self.W_slow = nn.Parameter(torch.empty(B * d_b, d_in))
        self.bias_b = nn.Parameter(torch.zeros(B, d_b))
        bound = 1.0 / math.sqrt(d_in)
        nn.init.uniform_(self.W_slow, -bound, bound)

        # Per-branch somatic readout W_soma in R^{B x C x d_b}, bias-free.
        # Zero-mean symmetric init scaled by 1/sqrt(d_b) (since sum(gate) == 1) cancels
        # unseen-class gradient sum in expectation while Softplus(y_b) preserves 0% cross-task veto.
        self.W_soma = nn.Parameter(torch.empty(B, d_out, d_b))
        nn.init.uniform_(self.W_soma, -1.0 / math.sqrt(d_b), 1.0 / math.sqrt(d_b))

        # === Novelty-Gated Plastic Residual Pathway (parameter-matched inside H) ===
        if self.d_plastic > 0:
            self.plastic_fc1 = nn.Linear(d_in, self.d_plastic)
            self.plastic_fc2 = nn.Linear(self.d_plastic, d_out, bias=False)
        else:
            self.plastic_fc1 = None
            self.plastic_fc2 = None

        # === Substrate 2: Associative / Generative Branch Keys (non-gradient, zero AdamW VRAM) ===
        keys = F.normalize(torch.randn(B, d_in), dim=-1)
        self.register_buffer("keys", keys)                           # K in R^{B x d_in}
        self.register_buffer("key_committed", torch.zeros(B))        # c_b in [0, 1]

        # === Global Astrocyte Syncytium & Metabolic States (O(B)) ===
        self.register_buffer("metabolic_budget", torch.ones(B))      # E_b(t) in [0, 1]
        self.register_buffer("branch_utility", torch.ones(B) * 0.5)  # u_b(t)
        self.register_buffer("branch_active", torch.zeros(B))        # win rate rho_b(t)
        self.register_buffer("branch_age", torch.zeros(B, dtype=torch.long))
        self.register_buffer("total_rejuvenations", torch.tensor(0, dtype=torch.long))

        # Self-calibrating resonance baseline for novelty gating (O(1))
        self.register_buffer("locked_res_ema", torch.tensor(0.5))
        self._has_res_ema: bool = False
        self._bank_saturated: bool = False
        self._syncytium_load: float = 0.0

        # Precomputed zero-sync routing biases (refreshed strictly at slow-stride ticks!)
        self.register_buffer("_cached_gamma", torch.ones(B))
        self.register_buffer("_cached_train_bias", torch.zeros(B))
        self.register_buffer("_cached_eval_bias", torch.zeros(B))
        self._refresh_routing_caches()

        # Plain Python step counter & slow-tick cache (zero per-step CUDA sync!)
        self._step_int: int = 0
        self._last_x_norm: Optional[torch.Tensor] = None
        self._last_gate: Optional[torch.Tensor] = None
        self._last_sim: Optional[torch.Tensor] = None
        self._last_h_b_abs: Optional[torch.Tensor] = None
        self._last_h_flat: Optional[torch.Tensor] = None

    @torch.no_grad()
    def _refresh_metabolic_gate(self) -> torch.Tensor:
        if not self.cfg.use_metabolic_gate:
            self._cached_gamma.fill_(1.0)
            return self._cached_gamma
        E = self.metabolic_budget
        score = 0.6 * (E - 0.5) + 0.4 * (E - E.mean()) + self.cfg.delta_spare
        self._cached_gamma.copy_(torch.sigmoid(self.cfg.alpha_g * score))
        return self._cached_gamma

    @torch.no_grad()
    def _refresh_routing_caches(self) -> None:
        """Precompute train & eval router biases once per slow tick so forward() has ZERO CUDA sync."""
        committed_mask = self.key_committed > 0.05
        if committed_mask.any():
            self._cached_eval_bias.copy_(
                torch.where(
                    committed_mask,
                    torch.zeros_like(self.key_committed),
                    torch.full_like(self.key_committed, -10.0),
                )
            )
        else:
            self._cached_eval_bias.zero_()

        if not self.cfg.use_metabolic_gate:
            self._cached_train_bias.zero_()
            self._bank_saturated = False
            return

        E = self.metabolic_budget
        active_open_committed = committed_mask & (E >= 0.30)
        uncommitted = ~committed_mask
        n_open_t = active_open_committed.sum()
        need_t = (self.top_k - n_open_t).clamp(min=0)
        uncomm_rank = uncommitted.long().cumsum(dim=0)
        allowed = committed_mask | (uncommitted & (uncomm_rank <= need_t))

        # Single scalar check at slow-stride tick for post-saturation plastic residual & retrograde stem scaling
        self._bank_saturated = bool((~uncommitted.any() & (n_open_t < self.top_k)).item())
        self._syncytium_load = float((1.0 - E.mean()).item())

        refrac = self.cfg.meta_diversion * (E - 0.5)
        disallowed = torch.where(allowed, torch.zeros_like(E), torch.full_like(E, -10.0))
        self._cached_train_bias.copy_(refrac + disallowed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]

        # 1. Substrate 2: Detached Scale-Invariant Associative Key Resonance (ZERO backprop into stem!)
        # Strictly enforces Dual-Substrate Separation: routing reads x without collapsing upstream features.
        with torch.no_grad():
            x_det = x.detach()
            x_centered = x_det - x_det.mean(dim=-1, keepdim=True)
            x_norm = F.normalize(x_centered, dim=-1, eps=1e-6)  # [N, d_in]
            sim = F.linear(x_norm, self.keys)  # [N, B] in [-1, 1]
            if self.training:
                router_logits = sim + self._cached_train_bias.unsqueeze(0)
            else:
                router_logits = sim + self._cached_eval_bias.unsqueeze(0)

            # Sparse Top-k dendritic branch selection
            topk_vals, topk_idx = torch.topk(router_logits, k=self.top_k, dim=-1)
            topk_weights = F.softmax(topk_vals * self.cfg.route_temp, dim=-1)
            gate = torch.zeros_like(router_logits)
            gate.scatter_(1, topk_idx, topk_weights)  # [N, B]

        # 2. Substrate 1: Single cuBLAS GEMM + Branch-Local Excitatory Readout
        z_b = F.linear(x, self.W_slow).view(N, self.B, self.d_b) + self.bias_b.unsqueeze(0)
        h_b = F.silu(z_b)  # [N, B, d_b]

        # Batched GEMM per branch: [B, N, d_b] @ [B, d_b, C] -> [N, B, C]
        y_b = torch.bmm(h_b.transpose(0, 1), self.W_soma.transpose(1, 2)).transpose(0, 1)
        if self.cfg.use_branch_excitatory:
            # Smooth excitatory readout (beta=3.0): signed intrabranch discriminability,
            # strictly positive output (zero cross-task veto), and zero dead-ReLU!
            y_mgdan = (F.softplus(y_b, beta=3.0) * gate.unsqueeze(-1)).sum(dim=1)
        else:
            y_mgdan = (y_b * gate.unsqueeze(-1)).sum(dim=1)

        # 3. Novelty-Gated Plastic Residual Pathway (active ONLY after branch bank saturates)
        if self.plastic_fc1 is not None and self.plastic_fc2 is not None and self._bank_saturated:
            with torch.no_grad():
                s_max = sim.max(dim=-1, keepdim=True).values  # [N, 1]
                nu = torch.sigmoid(
                    self.cfg.novelty_beta * (self.cfg.novelty_thresh * self.locked_res_ema - s_max)
                )
            h_p = F.silu(self.plastic_fc1(x))
            y_p = self.plastic_fc2(h_p)
            y = (1.0 - nu) * y_mgdan + nu * y_p
        else:
            h_p = None
            y = y_mgdan

        # Cache stats ONLY on slow-update ticks (cuts per-step overhead!)
        if self.training and ((self._step_int + 1) % self.cfg.slow_update_every == 0):
            with torch.no_grad():
                h_b_gated = h_b * gate.unsqueeze(-1)
                self._last_x_norm = x_norm.detach()
                self._last_gate = gate.detach()
                self._last_sim = sim.detach()
                self._last_h_b_abs = h_b_gated.abs().mean(dim=(0, 2)).detach()

        if not self.training:
            h_b_gated = h_b * gate.unsqueeze(-1)
            if h_p is not None:
                self._last_h_flat = torch.cat([h_b_gated.reshape(N, self.B * self.d_b), h_p], dim=-1).detach()
            else:
                self._last_h_flat = h_b_gated.reshape(N, self.B * self.d_b).detach()
        return y

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        """Zero-allocation dual-end metabolic lock on BOTH W_slow^(b) AND W_soma^(b)."""
        if not self.cfg.use_metabolic_gate:
            return
        gamma = self._cached_gamma  # [B]
        if self.W_slow.grad is not None:
            self.W_slow.grad.view(self.B, self.d_b, self.d_in).mul_(gamma.view(self.B, 1, 1))
        if self.bias_b.grad is not None:
            self.bias_b.grad.mul_(gamma.unsqueeze(1))
        if self.W_soma.grad is not None:
            self.W_soma.grad.mul_(gamma.view(self.B, 1, 1))

    @torch.no_grad()
    def post_step_update(self) -> None:
        """Slow-stride update: associative key EMA, metabolic syncytium budget, novelty baseline & rejuvenation."""
        if self.snp_shrink > 0.0 or self.snp_noise > 0.0:
            for p in self.parameters():
                if p.ndim >= 2:
                    p.mul_(1.0 - self.snp_shrink)
                    if self.snp_noise > 0.0:
                        p.add_(torch.randn_like(p) * self.snp_noise)

        self._step_int += 1
        if self._step_int % self.cfg.slow_update_every != 0:
            return
        if self._last_x_norm is None or self._last_gate is None or self._last_h_b_abs is None:
            return

        gamma = self._refresh_metabolic_gate()  # [B]

        # 1. Substrate 2 Update: Metabolically-Gated Online Associative Key EMA
        gate_sum = self._last_gate.sum(dim=0)  # [B]
        active_mask = gate_sum > 1e-4
        if active_mask.any():
            centroids = (self._last_gate.t() @ self._last_x_norm) / gate_sum.clamp(min=1e-6).unsqueeze(1)
            centroids = F.normalize(centroids, dim=-1, eps=1e-6)

            first_commit = active_mask & (self.key_committed < 0.05)
            if first_commit.any():
                self.keys[first_commit] = centroids[first_commit]
                self.key_committed[first_commit] = 1.0

            ema_mask = active_mask & (~first_commit)
            if ema_mask.any():
                lr_k = (self.cfg.key_ema_lr * gamma[ema_mask]).unsqueeze(1)
                updated = (1.0 - lr_k) * self.keys[ema_mask] + lr_k * centroids[ema_mask]
                self.keys[ema_mask] = F.normalize(updated, dim=-1, eps=1e-6)

        # Update self-calibrating locked resonance baseline BEFORE bank saturates
        if (not self._bank_saturated) and (self._last_sim is not None) and (self.key_committed > 0.05).any():
            matched_res = (self._last_sim * self._last_gate).sum(dim=-1).mean()
            if not self._has_res_ema:
                self.locked_res_ema.copy_(matched_res)
                self._has_res_ema = True
            else:
                self.locked_res_ema.mul_(0.9).add_(0.1 * matched_res)

        # 2. Branch utility, win-rate & Global Astrocyte Syncytium metabolic budget
        win_rate = (self._last_gate > 0).float().mean(dim=0)
        w_norm_b = self.W_soma.norm(dim=(1, 2)) / math.sqrt(self.d_b)
        inst_u = self._last_h_b_abs * w_norm_b

        inv_tau_u = 1.0 / self.cfg.tau_u
        self.branch_utility.mul_(1.0 - inv_tau_u).add_(inv_tau_u * inst_u)
        self.branch_active.mul_(1.0 - inv_tau_u).add_(inv_tau_u * win_rate)
        self.branch_age.add_(1)

        u_mean = self.branch_utility.mean().clamp(min=1e-6)
        u_hat = (self.branch_utility / (2.0 * u_mean)).clamp(0.0, 1.0)

        if self.cfg.use_metabolic_gate:
            spend = self.cfg.alpha_spend * (win_rate * 2.5).clamp(max=1.0) * (0.5 + 0.5 * u_hat)
            recover = self.cfg.alpha_rec * (1.0 - self.branch_active) * (1.0 - u_hat)
            self.metabolic_budget.sub_(spend).add_(recover).clamp_(0.0, 1.0)
            self._refresh_metabolic_gate()

        # 3. Targeted Branch Rejuvenation (only unused/dormant branches under high syncytium saturation)
        if self.cfg.use_rejuvenation:
            syncytium_load = 1.0 - self.metabolic_budget.mean()
            rel_u = self.branch_utility / u_mean
            eligible = (
                (rel_u < self.cfg.theta_rejuv)
                & (self.metabolic_budget > 0.5)
                & (syncytium_load > 0.25)
                & (self.branch_age >= self.cfg.rejuv_cooldown)
            )
            if eligible.any():
                scores = torch.where(eligible, rel_u, torch.full_like(rel_u, 1e9))
                b_idx = int(torch.argmin(scores).item())
                self._rejuvenate_branch(b_idx)

        # Refresh zero-sync routing caches for the next 5 forward steps
        self._refresh_routing_caches()

    @torch.no_grad()
    def _rejuvenate_branch(self, b_idx: int) -> None:
        start = b_idx * self.d_b
        end = (b_idx + 1) * self.d_b
        bound = 1.0 / math.sqrt(self.d_in)
        self.W_slow[start:end].uniform_(-bound, bound)
        self.bias_b[b_idx].zero_()
        self.W_soma[b_idx].zero_()
        self.keys[b_idx] = F.normalize(torch.randn(self.d_in, device=self.keys.device), dim=-1)
        self.key_committed[b_idx] = 0.0
        self.metabolic_budget[b_idx] = 1.0
        self.branch_utility[b_idx] = self.branch_utility.mean()
        self.branch_age[b_idx] = 0
        self.total_rejuvenations.add_(1)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h_flat

    def get_syncytium_load(self) -> float:
        return self._syncytium_load

    def memory_audit(self) -> Dict[str, int]:
        main_weights = sum(p.numel() for p in self.parameters())
        aux_buffers = sum(b.numel() for b in self.buffers())
        return {
            "main_weights": main_weights,
            "aux_buffers": aux_buffers,
            "total_trainable": main_weights,
            "total_footprint_elements": main_weights + aux_buffers,
        }

    def flops_per_sample(self) -> int:
        key_flops = 2 * self.B * self.d_in
        slow_flops = 2 * self.B * self.d_b * self.d_in
        soma_flops = 2 * (self.B * self.d_b) * self.d_out
        plastic_flops = 2 * (self.d_in * self.d_plastic + self.d_plastic * self.d_out) if self.d_plastic > 0 else 0
        return key_flops + slow_flops + soma_flops + plastic_flops

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        """NeuroBench Effective SynOps: dense key routing + sparse top-k dendritic branch + sparse readout."""
        key_ops = float(self.B * self.d_in)
        active_branch_frac = self.top_k / float(self.B)
        dend_ops = float(self.B * self.d_b * self.d_in) * active_branch_frac
        readout_ops = float(self.B * self.d_b * self.d_out) * (1.0 - act_sparsity)
        plastic_ops = float(self.d_in * self.d_plastic + self.d_plastic * self.d_out) if self._bank_saturated else 0.0
        return key_ops + dend_ops + readout_ops + plastic_ops
