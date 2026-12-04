"""Canonical MGDAN Layer: Dual-Substrate Associative-Key Dendritic-Astrocyte Network.

Core biological-to-mathematical operator:
1. Dual-Substrate Separation:
   - Substrate 1 (Discriminative): Dendritic weights W_slow + bias-free somatic readout W_soma.
   - Substrate 2 (Associative/Generative): Unit-norm branch keys K in R^{B x d_in} updated via
     metabolically-gated local EMA (zero backprop, zero AdamW optimizer states).
2. Scale-Invariant Cosine Routing + Astrocyte Metabolic Refractory Diversion:
   - Excitability-gated sequential recruiting frontier opens uncommitted branches only on demand.
   - During training, depleted/locked branches receive negative metabolic refractory bias,
     diverting novel tasks into fresh spare branches (zero Task-ID, zero boundary oracle).
   - During inference, pure cosine resonance over committed keys routes inputs back to locked branches.
3. Bias-Free Dual-End Metabolic Locking + Zero-Allocation View Gating:
   - Locks BOTH W_slow^(b) and W_soma^(b) in-place via .view().mul_() with zero tensor allocation.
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
    """Canonical GPU-native MGDAN layer with Dual-Substrate Associative Keys & Bias-Free Readout."""

    def __init__(self, cfg: MGDANConfig, snp_shrink: float = 0.0, snp_noise: float = 0.0) -> None:
        super().__init__()
        self.cfg = cfg
        self.snp_shrink = snp_shrink
        self.snp_noise = snp_noise

        B = cfg.num_branches
        d_b = cfg.d_branch
        d_in = cfg.d_in
        self.B = B
        self.d_b = d_b
        self.d_in = d_in
        self.top_k = min(cfg.top_k_branches, B)

        # === Substrate 1: Discriminative Dendritic & Bias-Free Somatic Weights ===
        self.W_slow = nn.Parameter(torch.empty(B * d_b, d_in))
        self.bias_b = nn.Parameter(torch.zeros(B, d_b))
        bound = 1.0 / math.sqrt(d_in)
        nn.init.uniform_(self.W_slow, -bound, bound)

        # Bias-free somatic readout; non-negative when Dale's Law excitatory projection is enabled
        self.soma_proj = nn.Linear(B * d_b, cfg.d_out, bias=False)
        if cfg.use_dales_law:
            nn.init.uniform_(self.soma_proj.weight, 0.0, 1.0 / math.sqrt(B * d_b))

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

        # Cached gamma & plain Python step counter (zero CPU-GPU sync stalls)
        self.register_buffer("_cached_gamma", torch.ones(B))
        self._step_int: int = 0
        self._last_x_norm: Optional[torch.Tensor] = None
        self._last_gate: Optional[torch.Tensor] = None
        self._last_u: Optional[torch.Tensor] = None
        self._last_win: Optional[torch.Tensor] = None
        self._last_h_flat: Optional[torch.Tensor] = None

    def _refresh_metabolic_gate(self) -> torch.Tensor:
        if not self.cfg.use_metabolic_gate:
            self._cached_gamma.fill_(1.0)
            return self._cached_gamma
        E = self.metabolic_budget
        score = 0.6 * (E - 0.5) + 0.4 * (E - E.mean()) + self.cfg.delta_spare
        self._cached_gamma.copy_(torch.sigmoid(self.cfg.alpha_g * score))
        return self._cached_gamma

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]
        x_norm = F.normalize(x, dim=-1, eps=1e-6)  # [N, d_in]

        # 1. Substrate 2: Scale-invariant Associative Key Resonance
        sim = F.linear(x_norm, self.keys)  # [N, B] in [-1, 1]

        committed_mask = self.key_committed > 0.05  # [B]
        if self.training and self.cfg.use_metabolic_gate:
            E = self.metabolic_budget
            active_open_committed = committed_mask & (E >= 0.30)
            allowed = committed_mask.clone()
            n_open = int(active_open_committed.sum().item())
            if n_open < self.top_k:
                uncommitted_idx = torch.nonzero(~committed_mask, as_tuple=False).squeeze(-1)
                if uncommitted_idx.numel() > 0:
                    need = self.top_k - n_open
                    allowed[uncommitted_idx[:need]] = True

            refrac = self.cfg.meta_diversion * (E - 0.5)  # [B]
            disallowed_penalty = torch.where(
                allowed,
                torch.zeros_like(E),
                torch.full_like(E, -10.0),
            )
            router_logits = sim + refrac.unsqueeze(0) + disallowed_penalty.unsqueeze(0)
        elif not self.training:
            if committed_mask.any():
                uncommitted_penalty = torch.where(
                    committed_mask,
                    torch.zeros_like(self.key_committed),
                    torch.full_like(self.key_committed, -10.0),
                )
                router_logits = sim + uncommitted_penalty.unsqueeze(0)
            else:
                router_logits = sim
        else:
            router_logits = sim

        # Sparse Top-k dendritic branch selection
        topk_vals, topk_idx = torch.topk(router_logits, k=self.top_k, dim=-1)
        topk_weights = F.softmax(topk_vals * self.cfg.route_temp, dim=-1)
        gate = torch.zeros_like(router_logits)
        gate.scatter_(1, topk_idx, topk_weights)  # [N, B]

        # 2. Substrate 1: Single cuBLAS GEMM for dendritic branches + somatic readout
        z_b = F.linear(x, self.W_slow).view(N, self.B, self.d_b) + self.bias_b.unsqueeze(0)
        h_b = F.relu(z_b) * gate.unsqueeze(-1)
        h_flat = h_b.reshape(N, self.B * self.d_b)
        y = self.soma_proj(h_flat)

        if self.training:
            with torch.no_grad():
                self._last_x_norm = x_norm.detach()
                self._last_gate = gate.detach()
                self._last_win = (gate > 0).float().mean(dim=0).detach()
                w_soma_b = self.soma_proj.weight.view(self.cfg.d_out, self.B, self.d_b)
                w_norm_b = w_soma_b.norm(dim=(0, 2)) / math.sqrt(self.d_b)
                self._last_u = (h_b.abs().mean(dim=(0, 2)) * w_norm_b).detach()
        self._last_h_flat = h_flat.detach()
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
        if self.soma_proj.weight.grad is not None:
            self.soma_proj.weight.grad.view(self.cfg.d_out, self.B, self.d_b).mul_(gamma.view(1, self.B, 1))

    @torch.no_grad()
    def post_step_update(self) -> None:
        """Slow-stride update: associative key EMA, metabolic syncytium budget & targeted rejuvenation."""
        if self.cfg.use_dales_law:
            self.soma_proj.weight.clamp_(min=0.0)
        if self.snp_shrink > 0.0 or self.snp_noise > 0.0:
            for p in self.parameters():
                if p.ndim >= 2:
                    p.mul_(1.0 - self.snp_shrink)
                    if self.snp_noise > 0.0:
                        p.add_(torch.randn_like(p) * self.snp_noise)

        self._step_int += 1
        if self._step_int % self.cfg.slow_update_every != 0:
            return
        if self._last_x_norm is None or self._last_gate is None or self._last_u is None or self._last_win is None:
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

        # 2. Branch utility, win-rate & Global Astrocyte Syncytium metabolic budget
        inv_tau_u = 1.0 / self.cfg.tau_u
        self.branch_utility.mul_(1.0 - inv_tau_u).add_(inv_tau_u * self._last_u)
        self.branch_active.mul_(1.0 - inv_tau_u).add_(inv_tau_u * self._last_win)
        self.branch_age.add_(1)

        u_mean = self.branch_utility.mean().clamp(min=1e-6)
        u_hat = (self.branch_utility / (2.0 * u_mean)).clamp(0.0, 1.0)

        if self.cfg.use_metabolic_gate:
            spend = self.cfg.alpha_spend * (self._last_win * 2.5).clamp(max=1.0) * (0.5 + 0.5 * u_hat)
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

    @torch.no_grad()
    def _rejuvenate_branch(self, b_idx: int) -> None:
        start = b_idx * self.d_b
        end = (b_idx + 1) * self.d_b
        bound = 1.0 / math.sqrt(self.d_in)
        self.W_slow[start:end].uniform_(-bound, bound)
        self.bias_b[b_idx].zero_()
        self.soma_proj.weight[:, start:end].zero_()
        self.keys[b_idx] = F.normalize(torch.randn(self.d_in, device=self.keys.device), dim=-1)
        self.key_committed[b_idx] = 0.0
        self.metabolic_budget[b_idx] = 1.0
        self.branch_utility[b_idx] = self.branch_utility.mean()
        self.branch_age[b_idx] = 0
        self.total_rejuvenations.add_(1)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h_flat

    def memory_audit(self) -> Dict[str, int]:
        main_weights = self.W_slow.numel() + self.bias_b.numel() + self.soma_proj.weight.numel()
        key_buffers = self.keys.numel() + self.key_committed.numel()
        meta_buffers = (
            self.metabolic_budget.numel()
            + self.branch_utility.numel()
            + self.branch_active.numel()
            + self.branch_age.numel()
            + self._cached_gamma.numel()
        )
        return {
            "main_weights": main_weights,
            "aux_buffers": key_buffers + meta_buffers,
            "total_trainable": main_weights,
            "total_footprint_elements": main_weights + key_buffers + meta_buffers,
        }

    def flops_per_sample(self) -> int:
        key_flops = 2 * self.B * self.d_in
        slow_flops = 2 * self.B * self.d_b * self.d_in
        soma_flops = 2 * (self.B * self.d_b) * self.cfg.d_out
        return key_flops + slow_flops + soma_flops

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        """NeuroBench Effective SynOps: dense key routing + sparse top-k dendritic branch + sparse readout."""
        key_ops = float(self.B * self.d_in)
        active_branch_frac = self.top_k / float(self.B)
        dend_ops = float(self.B * self.d_b * self.d_in) * active_branch_frac
        readout_ops = float(self.B * self.d_b * self.cfg.d_out) * (1.0 - act_sparsity)
        return key_ops + dend_ops + readout_ops
