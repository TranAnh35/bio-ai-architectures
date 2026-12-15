"""Task 1 — Multi-Branch dCaAP/NMDA Dendritic Neuron & Local E/I Divisive Normalization.

Exact 1-to-1 implementation of `docs/tdan_master_spec.md` §1.2 & §3:
- Single-matrix non-monotonic dendritic dCaAP/NMDA branch transfer (Gidon et al., Science 2020;
  Chavlis & Poirazi, Nat. Comm. 2025):
      a_ik = sum_{j in B_ik} W_eff[i, k, j] * x_j + b_branch[i, k]
      d_ik = (a_ik / theta_d) * exp((1 - (a_ik / theta_d)^4) / 4) + alpha_tail * tanh(a_ik / theta_d)
  Using ONE anatomical synaptic weight matrix `W` (NOT 2-matrix SwiGLU), a single branch (`K=1`,
  3 parameters total — exact parameter parity with a point neuron) solves XOR cleanly while
  preserving exact silence (`0 -> 0`), signed E/I polarity, and strict Dale's Law on ALL synapses.
- Symmetric zero-padded local PV-interneuron Shunting / Divisive Normalization (Carandini & Heeger,
  Nat. Rev. Neurosci. 2012) with exact local adjoint Jacobian `J_EI^T delta` for local updates.
- Pyramidal Basal–Apical supra-linear BAC-firing coincidence (Larkum, TINS 2013):
      v_soma = v_basal * (1 + lambda_coinc * tanh(u_apical)) + lambda_ap * u_apical

Strictly adheres to the TDAN ML Blacklist (zero ReLU, zero RMSNorm/LayerNorm, zero AdamW,
zero global `.backward()`, zero host-device syncs).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class BasalState:
    """Cached local dendritic & somatic Basal potentials for Apical integration and local plasticity."""

    a: torch.Tensor  # [B, H, K] Linear local branch depolarization
    d: torch.Tensor  # [B, H, K] Nonlinear dCaAP/NMDA branch output phi(a)
    d_prime: torch.Tensor  # [B, H, K] Exact analytical local derivative phi'(a)
    v_basal: torch.Tensor  # [B, H] Integrated Basal somatic potential
    r_basal: torch.Tensor  # [B, H] E/I divisive-normalized Basal response
    ei_denom: torch.Tensor  # [B, H] Local divisive denominator sigma + s
    ei_rms: torch.Tensor  # [B, H] Local pool RMS s = sqrt(local_ms + eps)


class EIDivisiveNorm(nn.Module):
    """Symmetric zero-padded local inhibitory-pool divisive normalization with exact local adjoint."""

    def __init__(self, pool_size: int = 5, sigma: float = 0.25, eps: float = 1e-8) -> None:
        super().__init__()
        if pool_size < 1 or (pool_size > 1 and pool_size % 2 == 0):
            raise ValueError(f"pool_size must be a positive odd integer (symmetric local pool), got {pool_size}")
        if sigma <= 0.0:
            raise ValueError(f"sigma must be > 0, got {sigma}")
        self.pool_size = int(pool_size)
        self.sigma = float(sigma)
        self.eps = float(eps)

    def _local_pool_mean(self, z: torch.Tensor) -> torch.Tensor:
        """Exact symmetric zero-padded 1D local mean over `(2*r + 1)` physical neighbors (no circular wrap)."""
        width = z.shape[-1]
        if width == 1 or self.pool_size == 1:
            return z
        p = self.pool_size
        pad = (p - 1) // 2
        return F.avg_pool1d(z.unsqueeze(1), kernel_size=p, stride=1, padding=pad).squeeze(1)

    def forward_with_stats(self, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(r, denom, rms)` where `r_i = v_i / (sigma + sqrt(local_mean(v^2)_i + eps))`."""
        local_ms = self._local_pool_mean(v * v)
        rms = torch.sqrt(local_ms + self.eps)
        denom = self.sigma + rms
        return v / denom, denom, rms

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        r, _, _ = self.forward_with_stats(v)
        return r

    def local_vjp(
        self,
        v: torch.Tensor,
        denom: torch.Tensor,
        rms: torch.Tensor,
        grad_r: torch.Tensor,
    ) -> torch.Tensor:
        """Exact local adjoint `J_EI^T grad_r` using only the same symmetric local PV pool (zero autograd)."""
        q = (grad_r * v) / (denom * denom * rms)
        return (grad_r / denom) - v * self._local_pool_mean(q)


def _build_sparse_branch_mask(
    d_out: int,
    num_branches: int,
    d_in: int,
    branch_fan_in: int,
    seed: int = 0,
) -> torch.Tensor:
    """Construct a deterministic binary anatomical receptive-field mask `[H, K, d_in]`."""
    fan = min(max(1, int(branch_fan_in)), int(d_in))
    if fan >= d_in:
        return torch.ones(d_out, num_branches, d_in, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    mask = torch.zeros(d_out, num_branches, d_in, dtype=torch.float32)
    for i in range(d_out):
        for k in range(num_branches):
            idx = torch.randperm(d_in, generator=gen)[:fan]
            mask[i, k, idx] = 1.0
    return mask


class DendriticLayer(nn.Module):
    """Pyramidal multi-branch dCaAP/NMDA Basal + BAC-firing Apical layer with exact local E/I norm."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_branches: int = 4,
        branch_fan_in: Optional[int] = None,
        theta_d: float = 1.0,
        alpha_tail: float = 0.05,
        lambda_ap: float = 0.4,
        lambda_coinc: float = 0.5,
        pool_size: int = 5,
        sigma_ei: float = 0.25,
        use_branch_bias: bool = False,
        use_soma_bias: bool = True,
        use_dale_ei: bool = False,
        excitatory_frac: float = 0.8,
        mask_seed: int = 0,
    ) -> None:
        super().__init__()
        if d_in < 1 or d_out < 1 or num_branches < 1:
            raise ValueError(f"d_in, d_out, num_branches must be >= 1, got {d_in}, {d_out}, {num_branches}")
        if theta_d <= 0.0:
            raise ValueError(f"theta_d must be > 0, got {theta_d}")
        if alpha_tail < 0.0:
            raise ValueError(f"alpha_tail must be >= 0, got {alpha_tail}")

        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.num_branches = int(num_branches)
        self.branch_fan_in = self.d_in if branch_fan_in is None else min(int(branch_fan_in), self.d_in)
        self.theta_d = float(theta_d)
        self.alpha_tail = float(alpha_tail)
        self.lambda_ap = float(lambda_ap)
        self.lambda_coinc = float(lambda_coinc)
        self.use_branch_bias = bool(use_branch_bias)
        self.use_soma_bias = bool(use_soma_bias)
        self.use_dale_ei = bool(use_dale_ei)

        mask = _build_sparse_branch_mask(
            d_out=self.d_out,
            num_branches=self.num_branches,
            d_in=self.d_in,
            branch_fan_in=self.branch_fan_in,
            seed=mask_seed,
        )
        self.register_buffer("branch_mask", mask)

        # True Dale's Law E/I column signs (default 80% E +1 / 20% I -1; supports pure E=1.0 as in Gidon 2020)
        if excitatory_frac >= 1.0:
            n_exc = self.d_in
        elif excitatory_frac <= 0.0:
            n_exc = 0
        elif self.d_in > 1:
            n_exc = max(1, min(self.d_in - 1, int(round(self.d_in * float(excitatory_frac)))))
        else:
            n_exc = 1
        col_signs = torch.ones(self.d_in, dtype=torch.float32)
        if n_exc < self.d_in:
            col_signs[n_exc:] = -1.0
        self.register_buffer("dale_signs", col_signs)

        # Single anatomical synaptic weight matrix W [H, K, d_in]
        init_std = self.theta_d / math.sqrt(float(self.branch_fan_in))
        if self.use_dale_ei:
            # Physiological non-degenerate Dale synaptic weights U(0.8, 1.4) * init_std (avoids pile-up at 0)
            w_mag = (0.8 + 0.6 * torch.rand(self.d_out, self.num_branches, self.d_in)) * init_std
            col_scale = torch.ones(self.d_in, dtype=torch.float32)
            if 0 < n_exc < self.d_in:
                col_scale[n_exc:] = float(n_exc) / float(self.d_in - n_exc)
            w_init = w_mag * col_signs.view(1, 1, self.d_in) * col_scale.view(1, 1, self.d_in)
        else:
            w_init = torch.randn(self.d_out, self.num_branches, self.d_in) * init_std
        self.W = nn.Parameter(w_init * mask)

        if self.use_branch_bias:
            self.b_branch = nn.Parameter(torch.zeros(self.d_out, self.num_branches))
        else:
            self.register_parameter("b_branch", None)

        if self.use_soma_bias:
            self.b_soma = nn.Parameter(torch.zeros(self.d_out))
        else:
            self.register_parameter("b_soma", None)

        self.ei_norm = EIDivisiveNorm(pool_size=pool_size, sigma=sigma_ei)

    def effective_weights(self, tripartite_mod: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return anatomically masked synaptic weight tensor `W_eff` obeying Dale's Law if enabled."""
        w_eff = self.W * self.branch_mask
        if tripartite_mod is not None:
            w_eff = w_eff + tripartite_mod * self.branch_mask
        if self.use_dale_ei:
            signs = self.dale_signs.view(1, 1, self.d_in)
            w_eff = torch.clamp(w_eff * signs, min=0.0) * signs
        return w_eff

    def branch_nonlinearity(self, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Gidon 2020 sharp dCaAP resonant branch transfer `phi(a)` and exact local derivative `phi'(a)`."""
        u = a / self.theta_d
        u2 = u * u
        u4 = u2 * u2
        # Clamp exponent argument for numerical safety at extreme inputs while exact around working range
        env = torch.exp(torch.clamp(0.25 * (1.0 - u4), min=-60.0))
        th = torch.tanh(u)
        d = u * env + self.alpha_tail * th
        d_prime = ((1.0 - u4) * env + self.alpha_tail * (1.0 - th * th)) / self.theta_d
        return d, d_prime

    def forward_basal(
        self,
        x: torch.Tensor,
        tripartite_mod: Optional[torch.Tensor] = None,
    ) -> BasalState:
        """Compute local dCaAP/NMDA branch integration and E/I divisive-normalized Basal response."""
        w_eff = self.effective_weights(tripartite_mod=tripartite_mod)
        a = torch.einsum("bi,hki->bhk", x, w_eff)
        if self.b_branch is not None:
            a = a + self.b_branch.unsqueeze(0)

        d, d_prime = self.branch_nonlinearity(a)
        v_basal = d.sum(dim=-1) / math.sqrt(float(self.num_branches))
        if self.b_soma is not None:
            v_basal = v_basal + self.b_soma.unsqueeze(0)

        r_basal, denom, rms = self.ei_norm.forward_with_stats(v_basal)
        return BasalState(
            a=a,
            d=d,
            d_prime=d_prime,
            v_basal=v_basal,
            r_basal=r_basal,
            ei_denom=denom,
            ei_rms=rms,
        )

    def forward_soma(
        self,
        basal_state: BasalState,
        u_apical: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Supra-linear BAC-firing Apical coincidence without mutating `basal_state` (Larkum 2013)."""
        if u_apical is None:
            return basal_state.v_basal, basal_state.r_basal
        coinc_gain = 1.0 + self.lambda_coinc * torch.tanh(u_apical)
        v_soma = basal_state.v_basal * coinc_gain + self.lambda_ap * u_apical
        r_soma = self.ei_norm(v_soma)
        return v_soma, r_soma

    def forward(
        self,
        x: torch.Tensor,
        u_apical: Optional[torch.Tensor] = None,
        tripartite_mod: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Standard forward returning E/I normalized somatic response."""
        state = self.forward_basal(x, tripartite_mod=tripartite_mod)
        _, r_soma = self.forward_soma(state, u_apical=u_apical)
        return r_soma

    @torch.no_grad()
    def compute_local_delta_w(
        self,
        x: torch.Tensor,
        basal_state: BasalState,
        delta_r: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Exact local dendritic update direction `(dW, db_branch, db_soma)` inside `torch.no_grad()`.

        Applies the exact local PV-pool adjoint `J_EI^T delta_r` and branch derivative `phi'(a_ik)`,
        where `delta_r` (`[B, H]`) is the local error signal pointing toward higher response (`y - r`).
        """
        bsz = float(x.shape[0])
        inv_sqrt_k = 1.0 / math.sqrt(float(self.num_branches))

        # Exact local Jacobian-transpose-vector product through EIDivisiveNorm
        delta_v = self.ei_norm.local_vjp(
            v=basal_state.v_basal,
            denom=basal_state.ei_denom,
            rms=basal_state.ei_rms,
            grad_r=delta_r,
        )  # [B, H]

        # Local branch error propagated through dCaAP derivative phi'(a_ik)
        delta_a = delta_v.unsqueeze(-1) * (basal_state.d_prime * inv_sqrt_k)  # [B, H, K]
        dw = (torch.einsum("bhk,bi->hki", delta_a, x) / bsz) * self.branch_mask
        db_branch = delta_a.mean(dim=0) if self.b_branch is not None else None
        db_soma = delta_v.mean(dim=0) if self.b_soma is not None else None
        return dw, db_branch, db_soma

    @torch.no_grad()
    def local_branch_update(
        self,
        x: torch.Tensor,
        basal_state: BasalState,
        delta_r: torch.Tensor,
        lr: float,
    ) -> None:
        """Apply exact local dendritic update inside `torch.no_grad()` (zero autograd, zero AdamW)."""
        dw, db_branch, db_soma = self.compute_local_delta_w(x, basal_state, delta_r)
        self.W.add_(lr * dw)
        if self.use_dale_ei:
            signs = self.dale_signs.view(1, 1, self.d_in)
            self.W.copy_(torch.clamp(self.W * signs, min=0.0) * signs * self.branch_mask)
        if self.b_branch is not None and db_branch is not None:
            self.b_branch.add_(lr * db_branch)
        if self.b_soma is not None and db_soma is not None:
            self.b_soma.add_(lr * db_soma)


class DendriticNMDAUnit(DendriticLayer):
    """Single-neuron dCaAP/NMDA unit (`d_out = 1`); with `num_branches=1` uses only 3 params on 2D XOR."""

    def __init__(
        self,
        d_in: int,
        num_branches: int = 1,
        branch_fan_in: Optional[int] = None,
        theta_d: float = 1.0,
        alpha_tail: float = 0.05,
        lambda_ap: float = 0.4,
        lambda_coinc: float = 0.5,
        sigma_ei: float = 0.25,
        use_branch_bias: bool = False,
        use_soma_bias: bool = True,
        use_dale_ei: bool = False,
        excitatory_frac: float = 0.8,
        mask_seed: int = 0,
    ) -> None:
        super().__init__(
            d_in=d_in,
            d_out=1,
            num_branches=num_branches,
            branch_fan_in=branch_fan_in,
            theta_d=theta_d,
            alpha_tail=alpha_tail,
            lambda_ap=lambda_ap,
            lambda_coinc=lambda_coinc,
            pool_size=1,
            sigma_ei=sigma_ei,
            use_branch_bias=use_branch_bias,
            use_soma_bias=use_soma_bias,
            use_dale_ei=use_dale_ei,
            excitatory_frac=excitatory_frac,
            mask_seed=mask_seed,
        )
