"""Core MGDANLayer v0.2: GPU-native Active Dendrites (Top-k Competition) + Low-Rank Cache + Astrocyte Metabolic Gate.

Stage 1 & 2 invariants (upgraded after Stage 3 v0.1 Fail-Fast audit):
- Single cuBLAS GEMM for slow dendritic branches (zero gather copy, matching Dense MLP wall-clock).
- Sparse Top-k dendritic branch competition (per-sample, zero Task-ID) for genuine branch specialization
  and high activation sparsity (~81% sparse).
- Dual-end metabolic plasticity locking: gamma_b gates BOTH incoming W_slow^(b) AND outgoing W_soma^(b)
  so later tasks cannot overwrite locked anchor branches' readout.
- Slow-stride astrocyte & metabolic updates (every K_slow steps) to eliminate CUDA kernel-launch overhead.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MGDANConfig


class MGDANLayer(nn.Module):
    """Single Metabolically-Gated Dendritic-Astrocyte Dual-Substrate layer."""

    def __init__(self, cfg: MGDANConfig) -> None:
        super().__init__()
        self.cfg = cfg
        B = cfg.num_branches
        d_b = cfg.d_branch
        d_in = cfg.d_in
        r_c = cfg.cache_rank
        R = cfg.num_astrocytes

        self.B = B
        self.d_b = d_b
        self.d_in = d_in
        self.r_c = r_c
        self.R = R
        self.top_k = min(cfg.top_k_branches, B)

        # === Fast / Slow Dual-Substrate Parameters ===
        # Slow consolidated dendritic substrate stored flat [B * d_b, d_in] for single cuBLAS GEMM
        self.W_slow = nn.Parameter(torch.empty(B * d_b, d_in))
        self.bias_b = nn.Parameter(torch.zeros(B, d_b))
        self._init_slow_weights()

        # Fast labile low-rank synaptic cache: shared low-rank basis per branch
        # V_fast: [B * r_c, d_in] (single GEMM), U_fast: [B, d_b, r_c]
        if cfg.use_fast_cache:
            self.V_fast = nn.Parameter(torch.empty(B * r_c, d_in))
            self.U_fast = nn.Parameter(torch.zeros(B, d_b, r_c))
            nn.init.normal_(self.V_fast, mean=0.0, std=1.0 / math.sqrt(d_in))
        else:
            self.register_parameter("V_fast", None)
            self.register_parameter("U_fast", None)

        # Somatic integration weights: [d_out, B * d_b]
        self.soma_proj = nn.Linear(B * d_b, cfg.d_out)

        # === Low-Rank Astrocyte Sheet (O(B * R + R^2)) ===
        P = torch.zeros(R, B)
        for b in range(B):
            P[(b * R) // B, b] = 1.0
        self.register_buffer("P", P)

        if cfg.use_astrocyte_sheet:
            self.W_a = nn.Parameter(torch.eye(R) * 0.1)
        else:
            self.register_parameter("W_a", None)

        # === Slow-Timescale Auxiliary Buffers (strictly O(B + R)) ===
        self.register_buffer("astro_state", torch.zeros(R))          # a(t) in R^R
        self.register_buffer("metabolic_budget", torch.ones(B))      # E_b(t) in [0, 1]
        self.register_buffer("branch_utility", torch.ones(B) * 0.5)  # u_b(t)
        self.register_buffer("branch_active", torch.zeros(B))        # win rate rho_b(t)
        self.register_buffer("branch_age", torch.zeros(B, dtype=torch.long))
        self.register_buffer("cache_persist", torch.zeros(B))
        self.register_buffer("total_rejuvenations", torch.tensor(0, dtype=torch.long))
        # Plain Python step counter to avoid CPU-GPU sync (.item()) on every step!
        self._step_int: int = 0

        # Cached detached stats from latest forward pass
        self._last_s: Optional[torch.Tensor] = None
        self._last_u: Optional[torch.Tensor] = None
        self._last_win: Optional[torch.Tensor] = None
        self._last_h_flat: Optional[torch.Tensor] = None

    def _init_slow_weights(self) -> None:
        bound = 1.0 / math.sqrt(self.d_in)
        nn.init.uniform_(self.W_slow, -bound, bound)

    def compute_metabolic_gate(self) -> torch.Tensor:
        """Compute homeostatic metabolic plasticity gate gamma_b(t) in (0, 1), shape [B]."""
        if not self.cfg.use_metabolic_gate:
            return torch.ones(self.B, device=self.W_slow.device, dtype=self.W_slow.dtype)

        E = self.metabolic_budget  # [B]
        # Combine absolute protection (low E -> strongly locked) with relative domain homeostasis
        if self.cfg.use_astrocyte_sheet:
            domain_sum = self.P @ E
            domain_cnt = self.P.sum(dim=1).clamp(min=1.0)
            domain_mean = self.P.t() @ (domain_sum / domain_cnt)
        else:
            domain_mean = E.mean().expand_as(E)

        # Strong lock when E_b is depleted relative to domain or near 0; open when E_b is fresh
        score = 0.6 * (E - 0.5) + 0.4 * (E - domain_mean) + self.cfg.delta_spare
        return torch.sigmoid(self.cfg.alpha_g * score)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fast timescale (t ~ ms): single-GEMM dendrites + Top-k competition + low-rank cache."""
        N = x.shape[0]

        # 1. Slow consolidated dendritic projection (1 cuBLAS GEMM)
        z_b = F.linear(x, self.W_slow).view(N, self.B, self.d_b) + self.bias_b.unsqueeze(0)

        # 2. Fast labile low-rank synaptic cache (shielded on locked branches if shield_fast_cache=True)
        if self.cfg.use_fast_cache and self.V_fast is not None and self.U_fast is not None:
            v_proj = F.linear(x, self.V_fast).view(N, self.B, self.r_c)
            fast_delta = torch.einsum("nbr,bdr->nbd", v_proj, self.U_fast)
            if self.cfg.shield_fast_cache and self.cfg.use_metabolic_gate:
                shield = self.compute_metabolic_gate().detach().view(1, self.B, 1)
                fast_delta = fast_delta * shield
            z_b = z_b + fast_delta

        # 3. Sparse Top-k Dendritic Branch Competition (self-inferring, zero Task-ID)
        # Branch resonance = RMS pre-activation + subtle astrocyte readiness bias
        branch_res = z_b.pow(2).mean(dim=-1).sqrt()  # [N, B]
        if self.cfg.use_astrocyte_sheet and self.W_a is not None:
            a_bias = self.P.t() @ (self.W_a @ self.astro_state)  # [B]
            router_logits = branch_res + 0.25 * torch.tanh(a_bias).unsqueeze(0)
        else:
            router_logits = branch_res

        if self.top_k < self.B:
            topk_vals, topk_idx = torch.topk(router_logits, k=self.top_k, dim=-1)
            topk_weights = F.softmax(topk_vals, dim=-1)  # [N, k]
            gate = torch.zeros_like(router_logits)
            gate.scatter_(1, topk_idx, topk_weights)     # [N, B], sparse!
        else:
            gate = F.softmax(router_logits, dim=-1)

        # Active dendritic nonlinearity gated by sparse competition
        h_b = F.relu(z_b) * gate.unsqueeze(-1)  # [N, B, d_b]
        h_flat = h_b.reshape(N, self.B * self.d_b)
        y = self.soma_proj(h_flat)

        # Record lightweight branch stats only on slow-update steps
        if self.training:
            with torch.no_grad():
                self._last_s = h_b.pow(2).mean(dim=(0, 2)).detach()
                self._last_win = (gate > 0).float().mean(dim=0).detach()  # fraction of batch selecting branch b
                w_soma_b = self.soma_proj.weight.view(self.cfg.d_out, self.B, self.d_b)
                w_norm_b = w_soma_b.norm(dim=(0, 2)) / math.sqrt(self.d_b)
                self._last_u = (h_b.abs().mean(dim=(0, 2)) * w_norm_b).detach()
        self._last_h_flat = h_flat.detach()
        return y

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        """Medium timescale: dual-end metabolic lock on BOTH W_slow^(b) AND W_soma^(b)."""
        if not self.cfg.use_metabolic_gate:
            return
        gamma = self.compute_metabolic_gate()  # [B]

        # 1. Gate incoming dendritic weights W_slow^(b)
        if self.W_slow.grad is not None:
            g_in = gamma.repeat_interleave(self.d_b).unsqueeze(1)  # [B * d_b, 1]
            self.W_slow.grad.mul_(g_in)
        if self.bias_b.grad is not None:
            self.bias_b.grad.mul_(gamma.unsqueeze(1))

        # 2. Gate outgoing somatic slice W_soma^(b) -> prevents later tasks from overwriting anchor readout!
        if self.soma_proj.weight.grad is not None:
            g_out = gamma.repeat_interleave(self.d_b).unsqueeze(0)  # [1, B * d_b]
            self.soma_proj.weight.grad.mul_(g_out)

        # 3. Fast labile cache: shielded by gamma_b on locked branches to prevent forgetting leak
        if self.cfg.use_fast_cache and self.U_fast is not None and self.V_fast is not None:
            scale = (gamma * self.cfg.eta_fast_scale) if self.cfg.shield_fast_cache else torch.full_like(gamma, self.cfg.eta_fast_scale)
            if self.U_fast.grad is not None:
                self.U_fast.grad.mul_(scale.view(self.B, 1, 1))
            if self.V_fast.grad is not None:
                self.V_fast.grad.mul_(scale.repeat_interleave(self.r_c).unsqueeze(1))

    @torch.no_grad()
    def post_step_update(self) -> None:
        """Slow-stride update: synaptic cache consolidation, astrocyte sheet, metabolic debt & rejuvenation."""
        self._step_int += 1
        if self._step_int % self.cfg.slow_update_every != 0:
            return
        if self._last_s is None or self._last_u is None or self._last_win is None:
            return

        gamma = self.compute_metabolic_gate()  # [B]

        # 1. Synaptic Caching Consolidation (U V^T -> W_slow) + volatile decay
        if self.cfg.use_fast_cache and self.U_fast is not None and self.V_fast is not None:
            u_norm = self.U_fast.flatten(1).norm(dim=1)
            v_norm = self.V_fast.view(self.B, self.r_c, self.d_in).flatten(1).norm(dim=1)
            cache_strength = torch.tanh(u_norm * v_norm / math.sqrt(self.d_b * self.d_in))
            self.cache_persist.mul_(0.85).add_(0.15 * cache_strength)

            psi = gamma * torch.sigmoid(4.0 * (self.cache_persist - 0.15))  # [B]
            cons_rate = self.cfg.kappa_cons * psi                            # [B]
            V_3d = self.V_fast.view(self.B, self.r_c, self.d_in)
            delta_w = torch.einsum("bdr,brs->bds", self.U_fast, V_3d).reshape(self.B * self.d_b, self.d_in)
            self.W_slow.add_(cons_rate.repeat_interleave(self.d_b).unsqueeze(1) * delta_w)

            keep = (1.0 - cons_rate).clamp(min=0.0) * (1.0 - self.cfg.lambda_cache)
            self.U_fast.mul_(keep.view(self.B, 1, 1))
            self.V_fast.mul_(1.0 - 0.5 * self.cfg.lambda_cache)

        # 2. Astrocyte Ca2+ sheet integration
        inv_tau_a = 1.0 / self.cfg.tau_a
        if self.cfg.use_astrocyte_sheet:
            domain_in = self.P @ self._last_s
            self.astro_state.mul_(1.0 - inv_tau_a).add_(inv_tau_a * torch.tanh(domain_in))
        else:
            scalar_in = self._last_s.mean().expand(self.R)
            self.astro_state.mul_(1.0 - inv_tau_a).add_(inv_tau_a * torch.tanh(scalar_in))

        # 3. Branch utility, win-rate & metabolic budget dynamics
        inv_tau_u = 1.0 / self.cfg.tau_u
        self.branch_utility.mul_(1.0 - inv_tau_u).add_(inv_tau_u * self._last_u)
        self.branch_active.mul_(1.0 - inv_tau_u).add_(inv_tau_u * self._last_win)
        self.branch_age.add_(1)

        u_mean = self.branch_utility.mean().clamp(min=1e-6)
        u_hat = (self.branch_utility / (2.0 * u_mean)).clamp(0.0, 1.0)

        if self.cfg.use_metabolic_gate:
            # Winning high-utility branches spend metabolic budget -> lock against forgetting!
            # Idle low-utility branches stay high-budget -> absorb new tasks!
            spend = self.cfg.alpha_spend * (self._last_win * 2.0).clamp(max=1.0) * (0.5 + 0.5 * u_hat)
            recover = self.cfg.alpha_rec * (1.0 - self.branch_active) * (1.0 - u_hat)
            self.metabolic_budget.sub_(spend).add_(recover).clamp_(0.0, 1.0)

        # 4. Targeted Branch Rejuvenation (zero-perturbation on old tasks)
        if self.cfg.use_rejuvenation:
            domain_load = self.P.t() @ self.astro_state
            rel_u = self.branch_utility / u_mean
            # Only rejuvenate truly dormant/unused branches (high budget, very low utility)
            eligible = (
                (rel_u < self.cfg.theta_rejuv)
                & (self.metabolic_budget > 0.5)
                & (domain_load > self.cfg.theta_load)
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
        if self.cfg.use_fast_cache and self.U_fast is not None and self.V_fast is not None:
            self.U_fast[b_idx].zero_()
            v_start = b_idx * self.r_c
            v_end = (b_idx + 1) * self.r_c
            nn.init.normal_(self.V_fast[v_start:v_end], mean=0.0, std=1.0 / math.sqrt(self.d_in))
        self.soma_proj.weight[:, start:end].zero_()
        self.metabolic_budget[b_idx] = 1.0
        self.branch_utility[b_idx] = self.branch_utility.mean()
        self.branch_age[b_idx] = 0
        self.cache_persist[b_idx] = 0.0
        self.total_rejuvenations.add_(1)

    def memory_audit(self) -> Dict[str, int]:
        main_weights = self.W_slow.numel() + self.bias_b.numel() + self.soma_proj.weight.numel() + self.soma_proj.bias.numel()
        cache_weights = 0
        if self.cfg.use_fast_cache and self.U_fast is not None and self.V_fast is not None:
            cache_weights = self.U_fast.numel() + self.V_fast.numel()
        astro_weights = self.W_a.numel() if (self.cfg.use_astrocyte_sheet and self.W_a is not None) else 0
        aux_buffers = (
            self.P.numel()
            + self.astro_state.numel()
            + self.metabolic_budget.numel()
            + self.branch_utility.numel()
            + self.branch_active.numel()
            + self.branch_age.numel()
            + self.cache_persist.numel()
        )
        return {
            "main_weights": main_weights,
            "cache_weights": cache_weights,
            "astro_weights": astro_weights,
            "aux_buffers": aux_buffers,
            "total_trainable": main_weights + cache_weights + astro_weights,
            "total_footprint_elements": main_weights + cache_weights + astro_weights + aux_buffers,
        }

    def flops_per_sample(self) -> int:
        slow_flops = 2 * self.B * self.d_b * self.d_in
        cache_flops = 2 * self.B * self.r_c * (self.d_in + self.d_b) if self.cfg.use_fast_cache else 0
        soma_flops = 2 * (self.B * self.d_b) * self.cfg.d_out
        astro_flops = 2 * (self.R * self.R + self.R * self.B) if self.cfg.use_astrocyte_sheet else 0
        return slow_flops + cache_flops + soma_flops + astro_flops
