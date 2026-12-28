"""Task 1 & Pre-Task-3 Hardened — Multi-Branch dCaAP/NMDA Dendrite, Compact Sparse Storage & D-Serine Synergy.

Exact 1-to-1 implementation of `docs/tdan_master_spec.md` §1.2 (Pillar 1 & Pillar 1x2 Synergy) & §3:
- Compact indexed anatomical sparse storage `[H, K, F]` (`F = branch_fan_in`, zero wasted masked multiplications
  and compact `O(H * K * F)` VRAM instead of dense `[H, K, d_in]` masks).
- Single-matrix non-monotonic dendritic dCaAP/NMDA branch transfer (Gidon et al., Science 2020;
  Chavlis & Poirazi, Nat. Comm. 2025) coupled with astrocyte D-serine dynamic resonance-threshold modulation
  (Henneberger et al., Nature 2010) and factorized batched tripartite conductance modulation:
      a_ik(t) = sum_{f=1}^F W_struct[i,k,f] * x[idx(i,k,f)]
                + psi_ik(t) * sum_{f=1}^F W_mod[i,k,f] * x[idx(i,k,f)] + b_branch[i,k]
      theta_eff_ik(t) = max(0.2 * theta_d, theta_d * (1 + beta_theta * psi_ik(t)))
      d_ik(t) = (a_ik / theta_eff_ik) * exp((1 - (a_ik / theta_eff_ik)^4) / 4)
                + alpha_tail * tanh(a_ik / theta_eff_ik)
  A single 3-parameter branch (`K=1`, `F=2`) solves XOR at rest (`psi=0`) AND dynamically switches Boolean
  logic function (`XOR -> OR/AND`) in 1 step during `eval()` when an excitable astrocyte Ca2+ wave shifts
  `theta_eff` (irreducible Pillar 1 x Pillar 2 synergy absent from Gidon 2020, Kozachkov 2023/2025, FiLM, MoE).
- Symmetric zero-padded local PV-interneuron Shunting / Divisive Normalization (Carandini & Heeger 2012)
  with exact local adjoint Jacobian `J_EI^T delta`.
- Sign-preserving supra-linear Pyramidal Basal-Apical BAC-firing coincidence (Larkum, TINS 2013):
      v_soma = v_basal + (lambda_ap + lambda_coinc * |v_basal|) * tanh(u_apical)
  Guarantees `dv_soma / du_apical > 0` for ALL neurons (including strongly inhibited `v_basal < 0`), preventing
  error-sign reversal during multi-layer Apical-Basal local learning (Task 3).
- Dale's Law (`use_dale_ei=True`) is enforced strictly on all anatomical synapses in `W` for non-negative
  presynaptic firing-rate inputs (`x >= 0`, e.g. sensory / Layer 1); hidden layers receiving signed E/I
  divisive outputs use signed effective couplings (`use_dale_ei=False`) to avoid physical polarity contradiction.

Strictly adheres to the TDAN ML Blacklist (zero ReLU/GELU/SiLU, zero RMSNorm/LayerNorm, zero AdamW/SGD,
zero global `.backward()` / `autograd.grad`, zero host-device syncs).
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

    a: torch.Tensor  # [B, H, K] Linear local branch depolarization (struct + psi * mod)
    a_mod: Optional[torch.Tensor]  # [B, H, K] Unscaled fast-conductance branch projection (if W_mod active)
    psi: Optional[torch.Tensor]  # [B, H, K] Astrocyte Ca2+ modulation signal aligned to branches
    theta_eff: torch.Tensor  # [B, H, K] or [1, 1, 1] Effective D-serine modulated dCaAP threshold
    d: torch.Tensor  # [B, H, K] Nonlinear dCaAP/NMDA branch output phi(a; theta_eff)
    d_prime: torch.Tensor  # [B, H, K] Exact analytical local derivative d(phi)/da
    v_basal: torch.Tensor  # [B, H] Integrated Basal somatic potential
    r_basal: torch.Tensor  # [B, H] E/I divisive-normalized Basal response
    ei_denom: torch.Tensor  # [B, H] Local divisive denominator sigma + s
    ei_rms: torch.Tensor  # [B, H] Local pool RMS s = sqrt(local_ms + eps)
    x_branch: Optional[torch.Tensor] = None  # [B, H, K, F] Cached gathered presynaptic inputs (avoids 3x gather)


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


class QuadraticDivisiveSoftWTA(nn.Module):
    """Algebraic PV lateral-inhibition Soft-WTA readout (Carandini & Heeger 2012; Douglas & Martin 2004).

    Computes strictly positive bounded probabilities in the open simplex (sum p_c < 1) with ZERO `exp`,
    ZERO `softmax`, ZERO `cross_entropy`, and ZERO `ReLU`:
        q_c = 0.5 * (v_c + sqrt(v_c^2 + eps_q)) > 0
        p_c = q_c^2 / (sigma_wta^2 + sum_k q_k^2)
    Its exact local divisive-entropy update for L_div = -sum_i y_i ln(p_i) (sum_i y_i = 1) is purely local:
        delta_j^v = (2 / sqrt(v_j^2 + eps_q)) * (y_j - p_j)
    eliminating both negative-v vanishing gradients and confident-wrong saddle traps.
    """

    def __init__(self, sigma_wta: float = 0.25, eps_q: float = 0.25) -> None:
        super().__init__()
        if sigma_wta <= 0.0:
            raise ValueError(f"sigma_wta must be > 0, got {sigma_wta}")
        if eps_q <= 0.0:
            raise ValueError(f"eps_q must be > 0, got {eps_q}")
        self.sigma_wta = float(sigma_wta)
        self.eps_q = float(eps_q)

    def forward_with_stats(
        self, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(p, q, denom, sqrt_v)` using cancellation-free algebra for negative `v`."""
        sqrt_v = torch.sqrt(v * v + self.eps_q)
        # Rationalized branch for v < 0 avoids catastrophic cancellation (v + sqrt(v^2 + eps) -> 0 in fp32)
        q = torch.where(v >= 0.0, 0.5 * (v + sqrt_v), (0.5 * self.eps_q) / (sqrt_v - v))
        q2 = q * q
        denom = (self.sigma_wta * self.sigma_wta) + q2.sum(dim=-1, keepdim=True)
        p = q2 / denom
        return p, q, denom, sqrt_v

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        p, _, _, _ = self.forward_with_stats(v)
        return p

    def local_entropy_error(
        self,
        v: torch.Tensor,
        p: torch.Tensor,
        target: torch.Tensor,
        sqrt_v: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact algebraic local divisive-entropy descent signal `-d(-sum y_i ln p_i)/dv_j`."""
        sv = torch.sqrt(v * v + self.eps_q) if sqrt_v is None else sqrt_v
        return (2.0 / sv) * (target - p)


def _build_sparse_branch_indices(
    d_out: int,
    num_branches: int,
    d_in: int,
    branch_fan_in: int,
    seed: int = 0,
) -> torch.Tensor:
    """Construct compact deterministic `int32` anatomical presynaptic index table `[H, K, F]` (50% less RAM vs int64)."""
    fan = min(max(1, int(branch_fan_in)), int(d_in))
    if fan >= d_in:
        base = torch.arange(d_in, dtype=torch.int32)
        return base.view(1, 1, d_in).expand(d_out, num_branches, d_in).clone()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    idx = torch.empty(d_out, num_branches, fan, dtype=torch.int32)
    for i in range(d_out):
        for k in range(num_branches):
            perm = torch.randperm(d_in, generator=gen)[:fan]
            idx[i, k] = torch.sort(perm).values.to(dtype=torch.int32)
    return idx


class DendriticLayer(nn.Module):
    """Compact sparse multi-branch dCaAP/NMDA Basal + sign-preserving BAC Apical layer with D-serine synergy."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_branches: int = 4,
        branch_fan_in: Optional[int] = None,
        theta_d: float = 1.0,
        beta_theta: float = 0.0,
        alpha_tail: float = 0.05,
        lambda_ap: float = 0.4,
        lambda_coinc: float = 0.5,
        pool_size: int = 5,
        sigma_ei: float = 0.25,
        use_branch_bias: bool = False,
        use_soma_bias: bool = True,
        use_dale_ei: bool = False,
        excitatory_frac: float = 0.8,
        use_tripartite_mod: bool = False,
        mask_seed: int = 0,
        num_monotone_branches: int = 0,
        beta_nmda: float = 0.50,
        readout_mode: str = "ei_divisive",
        sigma_wta: float = 0.25,
        eps_wta: float = 0.25,
    ) -> None:
        super().__init__()
        if d_in < 1 or d_out < 1 or num_branches < 1:
            raise ValueError(f"d_in, d_out, num_branches must be >= 1, got {d_in}, {d_out}, {num_branches}")
        if theta_d <= 0.0:
            raise ValueError(f"theta_d must be > 0, got {theta_d}")
        if alpha_tail < 0.0:
            raise ValueError(f"alpha_tail must be >= 0, got {alpha_tail}")
        if lambda_ap <= 0.0 or lambda_coinc < 0.0:
            raise ValueError(
                f"Sign-preserving BAC-firing requires lambda_ap > 0 and lambda_coinc >= 0, got {lambda_ap}, {lambda_coinc}"
            )
        if not (0 <= int(num_monotone_branches) <= int(num_branches)):
            raise ValueError(
                f"num_monotone_branches must be in [0, num_branches={num_branches}], got {num_monotone_branches}"
            )
        if int(num_monotone_branches) > 0 and not (0.25 < float(beta_nmda) <= 0.85):
            raise ValueError(
                f"Cooperative Basal NMDA requires beta_nmda in (0.25, 0.85] for supralinearity, got {beta_nmda}"
            )
        if readout_mode not in ("ei_divisive", "divisive_wta"):
            raise ValueError(f"readout_mode must be 'ei_divisive' or 'divisive_wta', got '{readout_mode}'")
        if readout_mode == "divisive_wta" and int(d_out) < 2:
            raise ValueError(f"readout_mode='divisive_wta' requires d_out >= 2, got {d_out}")

        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.num_branches = int(num_branches)
        self.num_monotone_branches = int(num_monotone_branches)
        self.beta_nmda = float(beta_nmda)
        self.readout_mode = readout_mode
        self.branch_fan_in = self.d_in if branch_fan_in is None else min(int(branch_fan_in), self.d_in)
        self.theta_d = float(theta_d)
        self.beta_theta = float(beta_theta)
        self.alpha_tail = float(alpha_tail)
        self.lambda_ap = float(lambda_ap)
        self.lambda_coinc = float(lambda_coinc)
        self.use_branch_bias = bool(use_branch_bias)
        self.use_soma_bias = bool(use_soma_bias)
        self.use_dale_ei = bool(use_dale_ei)
        self.use_tripartite_mod = bool(use_tripartite_mod)

        # Compact anatomical index table [H, K, F] (replaces dense [H, K, d_in] mask)
        branch_idx = _build_sparse_branch_indices(
            d_out=self.d_out,
            num_branches=self.num_branches,
            d_in=self.d_in,
            branch_fan_in=self.branch_fan_in,
            seed=mask_seed,
        )
        self.register_buffer("branch_idx", branch_idx)

        # True Dale's Law E/I column signs (default 80% E +1 / 20% I -1; supports pure E=1.0 as in Gidon 2020)
        if excitatory_frac >= 1.0:
            n_exc = self.d_in
        elif excitatory_frac <= 0.0:
            n_exc = 0
        elif self.d_in > 1:
            n_exc = max(1, min(self.d_in - 1, int(round(self.d_in * float(excitatory_frac)))))
        else:
            n_exc = 1
        col_signs = torch.ones(self.d_in, dtype=torch.int8)
        if n_exc < self.d_in:
            col_signs[n_exc:] = -1
        self.register_buffer("dale_signs", col_signs)
        self.register_buffer("branch_dale_signs", col_signs[branch_idx])

        # Compact single anatomical structural weight matrix W [H, K, F]
        init_std = self.theta_d / math.sqrt(float(self.branch_fan_in))
        if self.use_dale_ei:
            w_mag = (0.8 + 0.6 * torch.rand(self.d_out, self.num_branches, self.branch_fan_in)) * init_std
            col_scale = torch.ones(self.d_in, dtype=torch.float32)
            if 0 < n_exc < self.d_in:
                col_scale[n_exc:] = float(n_exc) / float(self.d_in - n_exc)
            w_init = w_mag * col_signs[branch_idx].to(dtype=torch.float32) * col_scale[branch_idx]
        else:
            w_init = torch.randn(self.d_out, self.num_branches, self.branch_fan_in) * init_std
        self.W = nn.Parameter(w_init)

        # Optional fast tripartite conductance modulation weight W_mod [H, K, F] (factorized over batch B)
        if self.use_tripartite_mod:
            self.W_mod = nn.Parameter(torch.zeros(self.d_out, self.num_branches, self.branch_fan_in))
        else:
            self.register_parameter("W_mod", None)

        if self.use_branch_bias:
            self.b_branch = nn.Parameter(torch.zeros(self.d_out, self.num_branches))
        else:
            self.register_parameter("b_branch", None)

        if self.use_soma_bias:
            self.b_soma = nn.Parameter(torch.zeros(self.d_out))
        else:
            self.register_parameter("b_soma", None)

        self.ei_norm = EIDivisiveNorm(pool_size=pool_size, sigma=sigma_ei)
        self.wta_norm: Optional[QuadraticDivisiveSoftWTA] = (
            QuadraticDivisiveSoftWTA(sigma_wta=sigma_wta, eps_q=eps_wta) if readout_mode == "divisive_wta" else None
        )

    def _gather_branch_inputs(self, x: torch.Tensor) -> torch.Tensor:
        """Gather compact presynaptic inputs `[B, H, K, F]` along anatomical indices `branch_idx`."""
        if self.branch_fan_in == self.d_in:
            return x.view(x.shape[0], 1, 1, self.d_in).expand(-1, self.d_out, self.num_branches, -1)
        return x[:, self.branch_idx]

    def effective_weights(self, tripartite_mod: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return compact anatomical synaptic weights `[H, K, F]` obeying Dale's Law if enabled."""
        w_eff = self.W
        if tripartite_mod is not None:
            if tripartite_mod.shape == self.W.shape:
                w_eff = w_eff + tripartite_mod
            else:
                raise ValueError(
                    f"Additive tripartite_mod must match compact weight shape {tuple(self.W.shape)}, "
                    f"got {tuple(tripartite_mod.shape)}"
                )
        if self.use_dale_ei:
            signs = self.branch_dale_signs.to(device=w_eff.device, dtype=w_eff.dtype)
            w_eff = torch.clamp(w_eff * signs, min=0.0) * signs
        return w_eff

    def dense_effective_weights(self, tripartite_mod: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Materialize dense `[H, K, d_in]` view for diagnostics/audits only (never used in hot path)."""
        w_eff = self.effective_weights(tripartite_mod=tripartite_mod)
        if self.branch_fan_in == self.d_in:
            return w_eff
        dense = w_eff.new_zeros(self.d_out, self.num_branches, self.d_in)
        dense.scatter_(dim=-1, index=self.branch_idx.long(), src=w_eff)
        return dense

    def _align_astro_psi(self, astro_psi: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Align batched astrocyte modulation signal `psi(c_a)` to `[B, H, K]` cleanly."""
        if astro_psi.ndim == 0:
            return astro_psi.view(1, 1, 1).expand(batch_size, self.d_out, self.num_branches)
        if astro_psi.ndim == 1 and astro_psi.shape[0] == batch_size:
            return astro_psi.view(batch_size, 1, 1).expand(batch_size, self.d_out, self.num_branches)
        if astro_psi.ndim == 2 and astro_psi.shape[0] == batch_size:
            n_a = astro_psi.shape[1]
            # Deterministic anatomical tiling of `A` astrocyte territories over `H * K` dendritic branches
            total_branches = self.d_out * self.num_branches
            tile_idx = torch.arange(total_branches, device=astro_psi.device) % n_a
            return astro_psi[:, tile_idx].view(batch_size, self.d_out, self.num_branches)
        if astro_psi.ndim == 3 and astro_psi.shape == (batch_size, self.d_out, self.num_branches):
            return astro_psi
        raise ValueError(
            f"Incompatible astro_psi shape {tuple(astro_psi.shape)} for (B={batch_size}, H={self.d_out}, K={self.num_branches})"
        )

    def _basal_nmda_from_scaled(
        self,
        u: torch.Tensor,
        u2: torch.Tensor,
        th: torch.Tensor,
        th_d: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Polsky 2004 cooperative monotone Basal NMDA transfer `tanh(u)*(1 - beta/(1+u^2))` (supralinear for beta>0.25)."""
        s = 1.0 / (1.0 + u2)
        factor = 1.0 - self.beta_nmda * s
        d_mono = th * factor
        d_mono_prime = ((1.0 - th * th) * factor + (2.0 * self.beta_nmda) * u * th * (s * s)) / th_d
        return d_mono, d_mono_prime

    def branch_nonlinearity(
        self,
        a: torch.Tensor,
        theta_eff: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Hybrid Basal NMDA (monotone cooperative) + Gidon 2020 resonant dCaAP branch transfer and exact derivative."""
        th_d = self.theta_d if theta_eff is None else theta_eff
        u = a / th_d
        u2 = u * u
        th = torch.tanh(u)
        if self.num_monotone_branches == self.num_branches:
            return self._basal_nmda_from_scaled(u, u2, th, th_d)

        if self.num_monotone_branches == 0:
            u4 = u2 * u2
            env = torch.exp(torch.clamp(0.25 * (1.0 - u4), min=-60.0))
            d_res = u * env + self.alpha_tail * th
            d_res_prime = ((1.0 - u4) * env + self.alpha_tail * (1.0 - th * th)) / th_d
            return d_res, d_res_prime

        # Hybrid slice path: compute resonant dCaAP on [:k_res] and Basal NMDA on [k_res:] with shared (u, u2, th)
        k_res = self.num_branches - self.num_monotone_branches
        th_res = th_d[:, :, :k_res] if isinstance(th_d, torch.Tensor) and th_d.shape[-1] == self.num_branches else th_d
        th_mono = th_d[:, :, k_res:] if isinstance(th_d, torch.Tensor) and th_d.shape[-1] == self.num_branches else th_d

        u_r = u[:, :, :k_res]
        u2_r = u2[:, :, :k_res]
        u4_r = u2_r * u2_r
        th_r = th[:, :, :k_res]
        env_r = torch.exp(torch.clamp(0.25 * (1.0 - u4_r), min=-60.0))
        d_res = u_r * env_r + self.alpha_tail * th_r
        d_res_prime = ((1.0 - u4_r) * env_r + self.alpha_tail * (1.0 - th_r * th_r)) / th_res

        d_mono, d_mono_prime = self._basal_nmda_from_scaled(
            u[:, :, k_res:], u2[:, :, k_res:], th[:, :, k_res:], th_mono
        )
        return torch.cat([d_res, d_mono], dim=-1), torch.cat([d_res_prime, d_mono_prime], dim=-1)

    def forward_basal(
        self,
        x: torch.Tensor,
        tripartite_mod: Optional[torch.Tensor] = None,
        astro_psi: Optional[torch.Tensor] = None,
    ) -> BasalState:
        """Compute compact sparse dCaAP/NMDA branch integration with batched tripartite & D-serine modulation."""
        bsz = x.shape[0]
        x_branch = self._gather_branch_inputs(x)  # [B, H, K, F]
        w_eff = self.effective_weights(tripartite_mod=tripartite_mod)  # [H, K, F]
        a = (x_branch * w_eff.unsqueeze(0)).sum(dim=-1)  # [B, H, K]

        psi_aligned: Optional[torch.Tensor] = None
        a_mod: Optional[torch.Tensor] = None
        if astro_psi is not None:
            psi_aligned = self._align_astro_psi(astro_psi.to(device=x.device, dtype=x.dtype), batch_size=bsz)
            if self.W_mod is not None:
                w_mod_eff = self.W_mod
                if self.use_dale_ei:
                    # Since psi >= 0, enforcing Dale sign on W_mod guarantees W_struct + psi*W_mod preserves Dale's Law
                    signs = self.branch_dale_signs.to(device=w_mod_eff.device, dtype=w_mod_eff.dtype)
                    w_mod_eff = torch.clamp(w_mod_eff * signs, min=0.0) * signs
                a_mod = (x_branch * w_mod_eff.unsqueeze(0)).sum(dim=-1)
                a = a + psi_aligned * a_mod

        if self.b_branch is not None:
            a = a + self.b_branch.unsqueeze(0)

        if psi_aligned is not None and self.beta_theta != 0.0:
            theta_eff = torch.clamp(self.theta_d * (1.0 + self.beta_theta * psi_aligned), min=0.2 * self.theta_d)
        else:
            theta_eff = a.new_full((1, 1, 1), self.theta_d)

        d, d_prime = self.branch_nonlinearity(a, theta_eff=theta_eff)
        v_basal = d.sum(dim=-1) / math.sqrt(float(self.num_branches))
        if self.b_soma is not None:
            v_basal = v_basal + self.b_soma.unsqueeze(0)

        if self.readout_mode == "divisive_wta" and self.wta_norm is not None:
            r_basal, _, denom, rms = self.wta_norm.forward_with_stats(v_basal)
        else:
            r_basal, denom, rms = self.ei_norm.forward_with_stats(v_basal)
        return BasalState(
            a=a,
            a_mod=a_mod,
            psi=psi_aligned,
            theta_eff=theta_eff,
            d=d,
            d_prime=d_prime,
            v_basal=v_basal,
            r_basal=r_basal,
            ei_denom=denom,
            ei_rms=rms,
            x_branch=x_branch,
        )

    def forward_soma(
        self,
        basal_state: BasalState,
        u_apical: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sign-preserving supra-linear BAC-firing Apical coincidence without mutating `basal_state` (Larkum 2013).

        `v_soma = v_basal + (lambda_ap + lambda_coinc * |v_basal|) * tanh(u_apical)` guarantees
        `dv_soma / du_apical > 0` for ALL `v_basal` (including strongly inhibited neurons `v_basal < 0`).
        """
        if u_apical is None:
            return basal_state.v_basal, basal_state.r_basal
        coinc_gain = self.lambda_ap + self.lambda_coinc * basal_state.v_basal.abs()
        v_soma = basal_state.v_basal + coinc_gain * torch.tanh(u_apical)
        if self.readout_mode == "divisive_wta" and self.wta_norm is not None:
            r_soma = self.wta_norm(v_soma)
        else:
            r_soma = self.ei_norm(v_soma)
        return v_soma, r_soma

    def forward(
        self,
        x: torch.Tensor,
        u_apical: Optional[torch.Tensor] = None,
        tripartite_mod: Optional[torch.Tensor] = None,
        astro_psi: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Standard forward returning E/I normalized somatic response."""
        state = self.forward_basal(x, tripartite_mod=tripartite_mod, astro_psi=astro_psi)
        _, r_soma = self.forward_soma(state, u_apical=u_apical)
        return r_soma

    def _local_soma_delta_v(self, basal_state: BasalState, delta_r: torch.Tensor) -> torch.Tensor:
        """Map readout error `delta_r` to somatic pre-norm error `delta_v` for either `ei_divisive` or `divisive_wta`."""
        if self.readout_mode == "divisive_wta" and self.wta_norm is not None:
            return (2.0 / basal_state.ei_rms) * delta_r
        return self.ei_norm.local_vjp(
            v=basal_state.v_basal,
            denom=basal_state.ei_denom,
            rms=basal_state.ei_rms,
            grad_r=delta_r,
        )

    @torch.no_grad()
    def compute_local_delta_w(
        self,
        x: torch.Tensor,
        basal_state: BasalState,
        delta_r: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Exact compact local dendritic update `(dW [H,K,F], db_branch, db_soma)` inside `torch.no_grad()`."""
        bsz = float(x.shape[0])
        inv_sqrt_k = 1.0 / math.sqrt(float(self.num_branches))

        delta_v = self._local_soma_delta_v(basal_state, delta_r)  # [B, H]

        delta_a = delta_v.unsqueeze(-1) * (basal_state.d_prime * inv_sqrt_k)  # [B, H, K]
        x_branch = self._gather_branch_inputs(x)  # [B, H, K, F]
        dw = (delta_a.unsqueeze(-1) * x_branch).mean(dim=0)  # [H, K, F]
        db_branch = delta_a.mean(dim=0) if self.b_branch is not None else None
        db_soma = delta_v.mean(dim=0) if self.b_soma is not None else None
        # Ensure identical float scaling when bsz == 1 or larger
        _ = bsz
        return dw, db_branch, db_soma

    @torch.no_grad()
    def compute_local_delta_w_mod(
        self,
        x: torch.Tensor,
        basal_state: BasalState,
        delta_r: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Exact local fast-conductance update `dW_mod [H, K, F]` gated by `psi(c_a)` inside `torch.no_grad()`."""
        if self.W_mod is None or basal_state.psi is None:
            return None
        inv_sqrt_k = 1.0 / math.sqrt(float(self.num_branches))
        delta_v = self._local_soma_delta_v(basal_state, delta_r)
        delta_a_mod = delta_v.unsqueeze(-1) * (basal_state.d_prime * inv_sqrt_k) * basal_state.psi
        x_branch = self._gather_branch_inputs(x)
        return (delta_a_mod.unsqueeze(-1) * x_branch).mean(dim=0)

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
            signs = self.branch_dale_signs.to(device=self.W.device, dtype=self.W.dtype)
            self.W.copy_(torch.clamp(self.W * signs, min=0.0) * signs)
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
        beta_theta: float = 0.0,
        alpha_tail: float = 0.05,
        lambda_ap: float = 0.4,
        lambda_coinc: float = 0.5,
        sigma_ei: float = 0.25,
        use_branch_bias: bool = False,
        use_soma_bias: bool = True,
        use_dale_ei: bool = False,
        excitatory_frac: float = 0.8,
        use_tripartite_mod: bool = False,
        mask_seed: int = 0,
    ) -> None:
        super().__init__(
            d_in=d_in,
            d_out=1,
            num_branches=num_branches,
            branch_fan_in=branch_fan_in,
            theta_d=theta_d,
            beta_theta=beta_theta,
            alpha_tail=alpha_tail,
            lambda_ap=lambda_ap,
            lambda_coinc=lambda_coinc,
            pool_size=1,
            sigma_ei=sigma_ei,
            use_branch_bias=use_branch_bias,
            use_soma_bias=use_soma_bias,
            use_dale_ei=use_dale_ei,
            excitatory_frac=excitatory_frac,
            use_tripartite_mod=use_tripartite_mod,
            mask_seed=mask_seed,
        )
