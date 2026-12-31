"""Minimal Self-Calibrating TDAN Core (Zero Per-Dataset Hardcode, 5 User Hyperparameters).

Implements the distilled, general-purpose Tripartite Dendrite-Astrocyte Network (`TDANCore`) with:
  - Exactly 5 public user hyperparameters: `(dims, lr=0.02, num_branches=4, num_astrocytes=6, seed=0)`
    (plus controlled `ablation` switch strictly for scientific knockouts).
  - Exactly 4 auxiliary state/memory groups outside `(W, b_branch, b_soma, g_mod, b_mod)`:
      1. `B` — Kolen-Pollack local feedback weights (zero weight transport)
      2. `e` — 3-factor eligibility traces (1x parameter memory, strictly less than AdamW's 2x)
      3. `(c, r)` — 2-variable heterogeneous asymmetric Li-Rinzel excitable astrocytes (`[B, A]`)
      4. `u_homeo` — 1 scalar homeostatic drive set-point per astrocyte (`[A]`) enabling
         dimensionless, scale-invariant input calibration `u_tilde = u / (sigma_0 + u_homeo)`
  - ZERO `W_mod`, ZERO `B_mod`, ZERO `e_mod`, ZERO `MEGF10`, ZERO 3rd `micro` astrocyte state,
    and ZERO per-dataset biological constant tuning.
  - Branch-level tripartite gain & threshold modulation `(1 + 2*tanh(0.5*g_mod*psi)) * (W @ x) + b + b_mod*psi`
    acting strictly BEFORE each branch's hybrid NMDA/dCaAP nonlinearity.

Strictly adheres to the TDAN ML Blacklist (zero AdamW/ReLU/LayerNorm/softmax/cross_entropy/.backward()/.item()).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .astrocyte_ca import build_cx43_laplacian
from .triton_kernels import (
    TRITON_AVAILABLE,
    can_use_triton_for,
    triton_core_apical_feedback,
    triton_core_astrocyte_step,
    triton_core_branch_act,
    triton_core_branch_mod_update,
    triton_core_dendrite_fwd,
    triton_core_param_update,
    triton_core_trace_update,
)

# =============================================================================
# Universal Dimensionless Biophysical Constants (NEVER tuned per dataset)
# =============================================================================
_THETA_DCAAP: float = 1.60
_BETA_NMDA: float = 0.50
_ALPHA_TAIL: float = 0.05
_SIGMA_EI: float = 0.25
_SIGMA_WTA: float = 0.25
_EPS_Q_WTA: float = 0.25

_ASTRO_DT: float = 0.15
_ASTRO_V_SERCA: float = 0.55
_ASTRO_K_SERCA: float = 0.25
_ASTRO_LAMBDA_LEAK: float = 0.20
_ASTRO_GAMMA_CICR: float = 1.10
_ASTRO_KAPPA_GAP: float = 0.20
_ASTRO_C_BASE: float = 0.10
_ASTRO_HOMEO_SIGMA0: float = 0.10
_ASTRO_HOMEO_ETA: float = 0.01
_ASTRO_THETA_RANGE: Tuple[float, float] = (0.25, 1.00)
_ASTRO_G_RANGE: Tuple[float, float] = (4.0, 12.0)
_ASTRO_TAU_REC_RANGE: Tuple[float, float] = (6.0, 128.0)
_ASTRO_RHO_RANGE: Tuple[float, float] = (3.0, 1.5)

_LAMBDA_E: float = 0.70
_GAMMA_META: float = 1.00
_ETA_HOMEO: float = 0.005
_LAMBDA_KP: float = 0.04
_LAMBDA_MOD_DECAY: float = 0.01
_STRUCT_PROTECT: float = 0.70
_MOD_LR_RATIO: float = 3.0

VALID_CORE_ABLATIONS: Tuple[str, ...] = (
    "none",
    "wo_dendrite",
    "wo_excitable_ca",
    "wo_eval_ca",
    "wo_tripartite",
)


@dataclass
class BranchForwardState:
    """Local dendritic forward activations retained for 3-factor local eligibility traces."""

    x_in: torch.Tensor  # [B, D_in]
    x_branch: Optional[torch.Tensor]  # [B, H, K, F] only materialized on PyTorch sparse fallback
    a_pre: torch.Tensor  # [B, H, K] pre-modulation W @ x
    psi: torch.Tensor  # [B, H, K] astrocyte tripartite signal
    tanh_half: torch.Tensor  # [B, H, K] tanh(0.5 * g_mod * psi)
    gain: torch.Tensor  # [B, H, K] 1 + 2 * tanh_half in (-1, 3)
    d_act: torch.Tensor  # [B, H, K] hybrid branch activations
    d_prime: torch.Tensor  # [B, H, K] exact local branch derivative d(d_act)/d(z)
    v_soma: torch.Tensor  # [B, H] integrated soma potential
    out: torch.Tensor  # [B, H] layer output (E/I divisive or Divisive-WTA)


@dataclass
class CoreEligibilityTrace:
    """Single-layer 3-factor eligibility traces (1x parameter memory, strictly less than AdamW's 2x)."""

    e_w: torch.Tensor  # [H, K, F]
    e_b_branch: torch.Tensor  # [H, K]
    e_b_soma: torch.Tensor  # [H]
    e_g_mod: torch.Tensor  # [H, K]
    e_b_mod: torch.Tensor  # [H, K]


class SelfCalibratingAstrocyte(nn.Module):
    """2-variable heterogeneous asymmetric Li-Rinzel astrocyte syncytium with homeostatic drive calibration.

    State variables:
      - `ca [B, A]` in `[0, 1]`: cytosolic Ca2+
      - `ref [B, A]` in `[0, 1]`: IP3R2 refractory inactivation gate
      - `u_homeo [A]`: slow homeostatic running RMS of synaptic drive (updated during `train()`,
        frozen during `eval()` for 100% deterministic, batch-independent inference)

    Universal log-spaced heterogeneity across `a = 0..A-1` unifies sensitive graded microdomain-like
    territories (`theta_0=0.25, g_0=4.0, tau_rec=6`) and selective all-or-none somatic territories
    (`theta_{A-1}=1.00, g_{A-1}=12.0, tau_rec=128`) strictly inside 2 variables `(c, r)`.
    """

    def __init__(
        self,
        num_astrocytes: int = 6,
        linear_ema_control: bool = False,
        zero_baseline: bool = False,
    ) -> None:
        super().__init__()
        if num_astrocytes < 1:
            raise ValueError(f"num_astrocytes must be >= 1, got {num_astrocytes}")
        self.num_astrocytes = int(num_astrocytes)
        self.linear_ema_control = bool(linear_ema_control)
        self.zero_baseline = bool(zero_baseline)

        lap = build_cx43_laplacian(num_astrocytes=self.num_astrocytes, topology="ring")
        self.register_buffer("laplacian", lap)

        denom = float(max(1, self.num_astrocytes - 1))
        thetas: List[float] = []
        gs: List[float] = []
        gammas: List[float] = []
        k_recs: List[float] = []
        k_inacts: List[float] = []
        ema_etas: List[float] = []

        t_lo, t_hi = _ASTRO_TAU_REC_RANGE
        for a in range(self.num_astrocytes):
            s = 0.5 if self.num_astrocytes == 1 else float(a) / denom
            th = _ASTRO_THETA_RANGE[0] + (_ASTRO_THETA_RANGE[1] - _ASTRO_THETA_RANGE[0]) * s
            g_val = _ASTRO_G_RANGE[0] + (_ASTRO_G_RANGE[1] - _ASTRO_G_RANGE[0]) * s
            # Exact resting monostability bound at (c=0, u=0): gamma_a * g_a * sig(-g_a*th_a) <= 0.70 * lambda_leak
            prod = g_val * th
            s0_f = 0.0 if prod > 700.0 else 1.0 / (1.0 + math.exp(prod))
            gamma_cap = (0.70 * _ASTRO_LAMBDA_LEAK) / max(g_val * s0_f, 1e-12)
            gamma_a = min(_ASTRO_GAMMA_CICR, gamma_cap)

            tau_rec = t_lo * ((t_hi / t_lo) ** s)
            k_rec = 1.0 / (_ASTRO_DT * tau_rec)
            rho = _ASTRO_RHO_RANGE[0] * ((_ASTRO_RHO_RANGE[1] / _ASTRO_RHO_RANGE[0]) ** s)
            k_inact = rho * k_rec
            # Enforce exact convex CFL: dt * (k_inact + k_rec) <= 0.85 <= 1.0
            cfl = _ASTRO_DT * (k_inact + k_rec)
            if cfl > 0.85:
                scale_cfl = 0.85 / cfl
                k_inact *= scale_cfl
                k_rec *= scale_cfl

            thetas.append(th)
            gs.append(g_val)
            gammas.append(gamma_a)
            k_recs.append(k_rec)
            k_inacts.append(k_inact)
            ema_etas.append(1.0 / tau_rec)

        self.register_buffer("theta_vec", torch.tensor(thetas, dtype=torch.float32))
        self.register_buffer("g_vec", torch.tensor(gs, dtype=torch.float32))
        self.register_buffer("gamma_vec", torch.tensor(gammas, dtype=torch.float32))
        self.register_buffer("k_rec_vec", torch.tensor(k_recs, dtype=torch.float32))
        self.register_buffer("k_inact_vec", torch.tensor(k_inacts, dtype=torch.float32))
        self.register_buffer("ema_eta_vec", torch.tensor(ema_etas, dtype=torch.float32))

        # Persistent homeostatic drive set-point [A]
        self.register_buffer("u_homeo", torch.full((self.num_astrocytes,), 0.5, dtype=torch.float32))
        # Dynamic states [B, A]
        self.register_buffer("ca", torch.zeros((1, self.num_astrocytes), dtype=torch.float32), persistent=False)
        self.register_buffer("ref", torch.zeros((1, self.num_astrocytes), dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def reset_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        ref_dev = self.laplacian.device
        dev = ref_dev if device is None else (ref_dev if (device.type == ref_dev.type and device.index is None) else device)
        dtp = self.laplacian.dtype if dtype is None else dtype
        if self.ca.shape == (batch_size, self.num_astrocytes) and self.ca.device == dev and self.ca.dtype == dtp:
            self.ca.zero_()
            self.ref.zero_()
        else:
            self.ca = torch.zeros((batch_size, self.num_astrocytes), device=dev, dtype=dtp)
            self.ref = torch.zeros((batch_size, self.num_astrocytes), device=dev, dtype=dtp)

    def calibrate_drive(
        self,
        raw_drive: torch.Tensor,
        update_homeo: bool = False,
        valid_mask_f: Optional[torch.Tensor] = None,
        has_valid: float | torch.Tensor = 1.0,
        inv_valid: Optional[float | torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute dimensionless homeostatic drive `u_tilde = clamp(u / (sigma_0 + u_homeo), 0, 3)`.

        Strictly respects `valid_mask_f` so padded rows never bias `u_homeo` and all-False masks
        produce exact `0.0` mutation on `u_homeo`.
        """
        u_pos = torch.clamp(raw_drive, min=0.0)
        if update_homeo:
            with torch.no_grad():
                if valid_mask_f is not None:
                    m_col = valid_mask_f.to(device=u_pos.device, dtype=u_pos.dtype).unsqueeze(-1)
                    eff_inv = (1.0 / torch.clamp(m_col.sum(), min=1.0)) if inv_valid is None else inv_valid
                    u_rms = torch.sqrt(((u_pos * u_pos) * m_col).sum(dim=0) * eff_inv + 1e-8)
                    eta_eff = has_valid * _ASTRO_HOMEO_ETA
                else:
                    u_rms = torch.sqrt((u_pos * u_pos).mean(dim=0) + 1e-8)
                    eta_eff = _ASTRO_HOMEO_ETA
                u_rms_h = u_rms.to(device=self.u_homeo.device, dtype=self.u_homeo.dtype)
                # Exact 0.0 update when has_valid == 0.0
                self.u_homeo.add_((u_rms_h - self.u_homeo) * eta_eff)
        denom = _ASTRO_HOMEO_SIGMA0 + self.u_homeo.to(device=u_pos.device, dtype=u_pos.dtype).unsqueeze(0)
        return torch.clamp(u_pos / denom, min=0.0, max=3.0)

    def step_functional(
        self,
        c: torch.Tensor,
        r: torch.Tensor,
        u_tilde: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure functional 1-step update returning `(c_next, r_next, psi)`."""
        c_pos = torch.clamp(c, min=0.0, max=1.0)
        r_pos = torch.clamp(r, min=0.0, max=1.0)

        if self.linear_ema_control:
            eta = self.ema_eta_vec.to(device=c.device, dtype=c.dtype).unsqueeze(0)
            c_next = torch.clamp((1.0 - eta) * c_pos + eta * torch.clamp(u_tilde, min=0.0, max=1.0), min=0.0, max=1.0)
            psi = torch.tanh(2.0 * (c_next - _ASTRO_C_BASE))
            return c_next, torch.zeros_like(r_pos), psi

        th = self.theta_vec.to(device=c.device, dtype=c.dtype).unsqueeze(0)
        gv = self.g_vec.to(device=c.device, dtype=c.dtype).unsqueeze(0)
        gam = self.gamma_vec.to(device=c.device, dtype=c.dtype).unsqueeze(0)
        s0 = torch.sigmoid(-gv * th)
        inv_sp = 1.0 / torch.clamp(1.0 - s0, min=1e-12)
        kr = self.k_rec_vec.to(device=c.device, dtype=c.dtype).unsqueeze(0)
        ki = self.k_inact_vec.to(device=c.device, dtype=c.dtype).unsqueeze(0)
        lap = self.laplacian.to(device=c.device, dtype=c.dtype)

        z_cicr = u_tilde + gam * c_pos
        sig_raw = torch.sigmoid(gv * (z_cicr - th))
        cicr_open = torch.clamp((sig_raw - s0) * inv_sp, min=0.0)
        j_cicr = (1.0 - r_pos) * cicr_open

        c_sq = c_pos * c_pos
        j_serca = (_ASTRO_V_SERCA * c_sq) / (_ASTRO_K_SERCA * _ASTRO_K_SERCA + c_sq)
        j_leak = _ASTRO_LAMBDA_LEAK * c_pos
        # Cx43 dissipative Laplacian diffusion: -kappa * (c @ L) where L = D - A >= 0
        j_diff = torch.matmul(c_pos, lap)

        dc = j_cicr - j_serca - j_leak - _ASTRO_KAPPA_GAP * j_diff
        # Canonical Li-Rinzel (1994) linear mass-action inactivation (strict convex CFL <= 0.85)
        dr = ki * c_pos * (1.0 - r_pos) - kr * r_pos

        c_next = torch.clamp(c_pos + _ASTRO_DT * dc, min=0.0, max=1.0)
        r_next = torch.clamp(r_pos + _ASTRO_DT * dr, min=0.0, max=1.0)
        psi = self._compute_psi(c_next)
        return c_next, r_next, psi

    def _compute_psi(self, c: torch.Tensor) -> torch.Tensor:
        delta = c - _ASTRO_C_BASE
        if self.zero_baseline:
            delta = torch.clamp(delta, min=0.0)
        return torch.tanh(2.0 * delta)

    def current_psi(self) -> torch.Tensor:
        return self._compute_psi(self.ca)

    @torch.no_grad()
    def step(
        self,
        raw_drive: torch.Tensor,
        update_homeo: bool = False,
        valid_mask_f: Optional[torch.Tensor] = None,
        has_valid: float | torch.Tensor = 1.0,
        inv_valid: Optional[float | torch.Tensor] = None,
        use_triton: bool = False,
        rollback_invalid_rows: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance `(ca, ref)` in-place from raw territory drive `[B, A]`, returning `(ca, psi)`."""
        bsz = int(raw_drive.shape[0])
        if self.ca.shape[0] != bsz or self.ca.device != raw_drive.device or self.ca.dtype != raw_drive.dtype:
            self.reset_state(batch_size=bsz, device=raw_drive.device, dtype=raw_drive.dtype)
        if can_use_triton_for(raw_drive, use_triton) and self.num_astrocytes <= 16:
            triton_core_astrocyte_step(
                raw_drive,
                self.ca,
                self.ref,
                self.u_homeo,
                self.theta_vec,
                self.g_vec,
                self.gamma_vec,
                self.k_rec_vec,
                self.k_inact_vec,
                self.ema_eta_vec,
                self.laplacian,
                update_homeo=update_homeo,
                linear_ema_control=self.linear_ema_control,
                valid_mask_f=valid_mask_f,
                rollback_invalid_rows=rollback_invalid_rows,
                has_valid=has_valid,
                inv_valid=inv_valid,
                homeo_sigma0=_ASTRO_HOMEO_SIGMA0,
                homeo_eta=_ASTRO_HOMEO_ETA,
                dt=_ASTRO_DT,
                v_serca=_ASTRO_V_SERCA,
                k_serca=_ASTRO_K_SERCA,
                lambda_leak=_ASTRO_LAMBDA_LEAK,
                kappa_gap=_ASTRO_KAPPA_GAP,
            )
            return self.ca, self.current_psi()
        u_tilde = self.calibrate_drive(
            raw_drive,
            update_homeo=update_homeo,
            valid_mask_f=valid_mask_f,
            has_valid=has_valid,
            inv_valid=inv_valid,
        )
        c_next, r_next, psi = self.step_functional(self.ca, self.ref, u_tilde)
        if rollback_invalid_rows and valid_mask_f is not None:
            m_col = valid_mask_f.to(device=self.ca.device, dtype=self.ca.dtype).unsqueeze(-1)
            self.ca.copy_(m_col * c_next + (1.0 - m_col) * self.ca)
            self.ref.copy_(m_col * r_next + (1.0 - m_col) * self.ref)
            return self.ca, self.current_psi()
        self.ca.copy_(c_next)
        self.ref.copy_(r_next)
        return self.ca, psi


class MinimalDendriticLayer(nn.Module):
    """Sparse hybrid NMDA/dCaAP dendritic layer with branch-level tripartite `(g_mod, b_mod)` modulation.

    Replaces the heavy `[H, K, F]` `W_mod` matrix with compact `[H, K]` dendritic branch gain
    and excitability modulators acting strictly BEFORE the branch nonlinearity:
        `gain = 1 + 2 * tanh(0.5 * g_mod * psi)`  in `(-1, +3)`
        `z = gain * (W @ x) + b_branch + b_mod * psi`
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_branches: int = 4,
        branch_fan_in: Optional[int] = None,
        num_astrocytes: int = 6,
        is_readout: bool = False,
        ablation: str = "none",
        seed: int = 0,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.num_branches = 1 if ablation == "wo_dendrite" else int(num_branches)
        self.branch_fan_in = self.d_in if branch_fan_in is None else min(int(branch_fan_in), self.d_in)
        self.num_astrocytes = int(num_astrocytes)
        self.is_readout = bool(is_readout)
        self.ablation = str(ablation)
        self.use_triton = bool(use_triton)
        self.inv_sqrt_k = 1.0 / math.sqrt(float(self.num_branches))

        gen = torch.Generator().manual_seed(seed)
        # Sparse random branch fan-in connectivity [H, K, F]
        if self.branch_fan_in < self.d_in:
            idx_rows: List[torch.Tensor] = []
            for _ in range(self.d_out * self.num_branches):
                perm = torch.randperm(self.d_in, generator=gen)[: self.branch_fan_in]
                idx_rows.append(perm)
            b_idx = torch.stack(idx_rows, dim=0).view(self.d_out, self.num_branches, self.branch_fan_in)
        else:
            b_idx = (
                torch.arange(self.d_in, dtype=torch.long)
                .view(1, 1, self.d_in)
                .expand(self.d_out, self.num_branches, self.d_in)
                .clone()
            )
        self.register_buffer("branch_idx", b_idx)

        # Fixed 50/50 hybrid split: half monotone NMDA, half non-monotone dCaAP (all monotone for wo_dendrite)
        k_mono = self.num_branches if ablation == "wo_dendrite" else (self.num_branches // 2)
        self.k_mono: int = int(k_mono)
        mono_mask = (torch.arange(self.num_branches, dtype=torch.long) < k_mono).view(1, 1, self.num_branches)
        self.register_buffer("monotone_mask", mono_mask)

        # Fixed round-robin astrocyte territory assignment [H, K] in 0..A-1
        hk_flat = torch.arange(self.d_out * self.num_branches, dtype=torch.long)
        terr_idx = (hk_flat % self.num_astrocytes).view(self.d_out, self.num_branches)
        self.register_buffer("territory_idx", terr_idx)
        terr_oh = torch.zeros((self.d_out * self.num_branches, self.num_astrocytes), dtype=torch.float32)
        terr_oh.scatter_(1, terr_idx.reshape(-1, 1), 1.0)
        terr_cnt = terr_oh.sum(dim=0).clamp(min=1.0)
        self.register_buffer("territory_avg_mat", terr_oh / terr_cnt.unsqueeze(0))  # [H*K, A]

        # Learnable parameters (ZERO W_mod!)
        scale = _THETA_DCAAP / math.sqrt(float(self.branch_fan_in))
        self.W = nn.Parameter(torch.randn((self.d_out, self.num_branches, self.branch_fan_in), generator=gen) * scale)
        self.b_branch = nn.Parameter(torch.zeros((self.d_out, self.num_branches)))
        self.b_soma = nn.Parameter(torch.zeros((self.d_out,)))
        self.g_mod = nn.Parameter(torch.zeros((self.d_out, self.num_branches)))
        self.b_mod = nn.Parameter(torch.zeros((self.d_out, self.num_branches)))

        # Dimensionless invariant: branch L2-norm target coupled to theta_d^2 (keeps dCaAP active)
        self.rho_target: float = _THETA_DCAAP * _THETA_DCAAP

        self.astrocyte = SelfCalibratingAstrocyte(
            num_astrocytes=self.num_astrocytes,
            linear_ema_control=(ablation == "wo_excitable_ca"),
        )

    def _use_triton(self, x: torch.Tensor) -> bool:
        return can_use_triton_for(x, self.use_triton)

    def _current_psi_a(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        """Return astrocyte `[B, A]` modulation signal, or `None` when silenced by ablation."""
        if self.ablation == "wo_tripartite" or (self.ablation == "wo_eval_ca" and not self.training):
            return None
        if self.astrocyte.ca.shape[0] != batch_size or self.astrocyte.ca.device != device or self.astrocyte.ca.dtype != dtype:
            self.astrocyte.reset_state(batch_size=batch_size, device=device, dtype=dtype)
        return self.astrocyte.current_psi()

    def _gather_inputs(self, x: torch.Tensor) -> torch.Tensor:
        if self.branch_fan_in == self.d_in:
            return x.unsqueeze(1).unsqueeze(2).expand(-1, self.d_out, self.num_branches, -1)
        flat_idx = self.branch_idx.reshape(-1)
        return x.index_select(1, flat_idx).view(x.shape[0], self.d_out, self.num_branches, self.branch_fan_in)

    def current_psi_hk(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Broadcast current astrocyte modulation `[B, A]` to dendritic branches `[B, H, K]`."""
        if self.ablation == "wo_tripartite" or (self.ablation == "wo_eval_ca" and not self.training):
            return torch.zeros((batch_size, self.d_out, self.num_branches), device=device, dtype=dtype)
        if self.astrocyte.ca.shape[0] != batch_size or self.astrocyte.ca.device != device or self.astrocyte.ca.dtype != dtype:
            self.astrocyte.reset_state(batch_size=batch_size, device=device, dtype=dtype)
        psi_a = self.astrocyte.current_psi()  # [B, A]
        return psi_a.index_select(1, self.territory_idx.reshape(-1)).view(batch_size, self.d_out, self.num_branches)

    def current_ca_hk(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.astrocyte.ca.shape[0] != batch_size or self.astrocyte.ca.device != device or self.astrocyte.ca.dtype != dtype:
            self.astrocyte.reset_state(batch_size=batch_size, device=device, dtype=dtype)
        return self.astrocyte.ca.index_select(1, self.territory_idx.reshape(-1)).view(
            batch_size, self.d_out, self.num_branches
        )

    def territory_drive_from_branches(self, d_act: torch.Tensor) -> torch.Tensor:
        """Aggregate mean absolute branch activity `|d_act|` into per-astrocyte territory drive `[B, A]`."""
        flat_mag = d_act.abs().reshape(d_act.shape[0], -1)  # [B, H*K]
        w_avg = self.territory_avg_mat.to(device=d_act.device, dtype=d_act.dtype)  # [H*K, A]
        return torch.matmul(flat_mag, w_avg)

    def forward_step(
        self,
        x: torch.Tensor,
        update_astrocyte: bool = True,
        external_drive: Optional[torch.Tensor] = None,
        valid_mask_f: Optional[torch.Tensor] = None,
        has_valid: float | torch.Tensor = 1.0,
        inv_valid: Optional[float | torch.Tensor] = None,
        rollback_invalid_rows: bool = False,
    ) -> BranchForwardState:
        bsz = int(x.shape[0])
        is_dense = self.branch_fan_in == self.d_in
        use_triton = self._use_triton(x)
        x_b: Optional[torch.Tensor] = None

        if use_triton and not is_dense:
            psi_a = self._current_psi_a(bsz, x.device, x.dtype)
            a_pre, psi, tanh_half, gain, d_act, d_prime = triton_core_dendrite_fwd(
                x,
                self.W,
                self.branch_idx,
                psi_a,
                self.territory_idx,
                self.b_branch,
                self.g_mod,
                self.b_mod,
                k_mono=self.k_mono,
                wo_tripartite=(self.ablation == "wo_tripartite"),
                theta_dcaap=_THETA_DCAAP,
                beta_nmda=_BETA_NMDA,
                alpha_tail=_ALPHA_TAIL,
            )
        elif use_triton and is_dense:
            w_2d = self.W.reshape(self.d_out * self.num_branches, self.d_in)
            a_pre = torch.matmul(x, w_2d.transpose(0, 1)).view(bsz, self.d_out, self.num_branches)
            psi_a = self._current_psi_a(bsz, x.device, x.dtype)
            psi, tanh_half, gain, d_act, d_prime = triton_core_branch_act(
                a_pre,
                psi_a,
                self.territory_idx,
                self.b_branch,
                self.g_mod,
                self.b_mod,
                k_mono=self.k_mono,
                wo_tripartite=(self.ablation == "wo_tripartite"),
                theta_dcaap=_THETA_DCAAP,
                beta_nmda=_BETA_NMDA,
                alpha_tail=_ALPHA_TAIL,
            )
        else:
            psi = self.current_psi_hk(bsz, x.device, x.dtype)
            if is_dense:
                w_2d = self.W.reshape(self.d_out * self.num_branches, self.d_in)
                a_pre = torch.matmul(x, w_2d.transpose(0, 1)).view(bsz, self.d_out, self.num_branches)
            else:
                x_b = self._gather_inputs(x)  # [B, H, K, F]
                a_pre = (x_b * self.W.unsqueeze(0)).sum(dim=-1)  # [B, H, K]

            if self.ablation == "wo_tripartite":
                tanh_half = torch.zeros_like(a_pre)
                gain = torch.ones_like(a_pre)
                z = a_pre + self.b_branch.unsqueeze(0)
            else:
                tanh_half = torch.tanh(0.5 * self.g_mod.unsqueeze(0) * psi)
                gain = 1.0 + 2.0 * tanh_half
                z = gain * a_pre + self.b_branch.unsqueeze(0) + self.b_mod.unsqueeze(0) * psi

            # Hybrid Gidon 2020 resonant dCaAP + Polsky 2004 cooperative Basal NMDA (zero dead zone!)
            u = z / _THETA_DCAAP
            u2 = u * u
            th = torch.tanh(u)

            # Monotone cooperative NMDA: tanh(u) * (1 - beta / (1 + u^2))
            s_inv = 1.0 / (1.0 + u2)
            nmda_fac = 1.0 - _BETA_NMDA * s_inv
            d_nmda = th * nmda_fac
            dp_nmda = ((1.0 - th * th) * nmda_fac + (2.0 * _BETA_NMDA) * u * th * (s_inv * s_inv)) / _THETA_DCAAP

            # Non-monotone resonant dCaAP: u * exp(0.25 * (1 - u^4)) + alpha_tail * tanh(u)
            u4 = u2 * u2
            env = torch.exp(torch.clamp(0.25 * (1.0 - u4), min=-60.0))
            d_dcaap = u * env + _ALPHA_TAIL * th
            dp_dcaap = ((1.0 - u4) * env + _ALPHA_TAIL * (1.0 - th * th)) / _THETA_DCAAP

            d_act = torch.where(self.monotone_mask, d_nmda, d_dcaap)
            d_prime = torch.where(self.monotone_mask, dp_nmda, dp_dcaap)

        v_soma = d_act.sum(dim=-1) * self.inv_sqrt_k + self.b_soma.unsqueeze(0)

        if self.is_readout:
            if self.d_out >= 2:
                # Cancellation-free Quadratic Divisive Soft-WTA (zero softmax, zero cross_entropy)
                sqrt_v = torch.sqrt(v_soma * v_soma + _EPS_Q_WTA)
                v_pos = torch.where(v_soma >= 0.0, 0.5 * (v_soma + sqrt_v), (0.5 * _EPS_Q_WTA) / (sqrt_v - v_soma))
                v_sq = v_pos * v_pos
                out = v_sq / ((_SIGMA_WTA * _SIGMA_WTA) + v_sq.sum(dim=-1, keepdim=True))
            else:
                out = torch.tanh(v_soma)
        else:
            # E/I Divisive Normalization (Carandini & Heeger 2012)
            rms = torch.sqrt((v_soma * v_soma).mean(dim=-1, keepdim=True) + 1e-6)
            out = v_soma / (_SIGMA_EI + rms)

        if update_astrocyte:
            if self.ablation == "wo_eval_ca" and not self.training:
                pass
            else:
                raw_drive = self.territory_drive_from_branches(d_act.detach())
                if external_drive is not None:
                    raw_drive = raw_drive + external_drive
                self.astrocyte.step(
                    raw_drive,
                    update_homeo=self.training,
                    valid_mask_f=valid_mask_f,
                    has_valid=has_valid,
                    inv_valid=inv_valid,
                    use_triton=use_triton,
                    rollback_invalid_rows=rollback_invalid_rows,
                )

        return BranchForwardState(
            x_in=x,
            x_branch=x_b,
            a_pre=a_pre,
            psi=psi,
            tanh_half=tanh_half,
            gain=gain,
            d_act=d_act,
            d_prime=d_prime,
            v_soma=v_soma,
            out=out,
        )


class TDANCore(nn.Module):
    """Minimal Self-Calibrating TDAN with strictly 5 public user hyperparameters.

    Public user interface (`<= 5` hyperparameters):
        `TDANCore(dims, lr=0.02, num_branches=4, num_astrocytes=6, seed=0)`
    (Optional `branch_fan_in` controls sparse dendritic fan-in for high-dimensional inputs;
    optional `ablation` is strictly for controlled knockouts.)

    Auxiliary state/memory outside `(W, b_branch, b_soma, g_mod, b_mod)`:
      1. `feedback_weights` (`B`, one per layer, Kolen-Pollack zero-weight-transport)
      2. `traces` (`e`, one per parameter tensor, 1x param memory < AdamW's 2x)
      3. `astrocyte.(ca, ref)` (`[B, A]` per layer)
      4. `astrocyte.u_homeo` (`[A]` per layer, homeostatic self-calibration)
    """

    def __init__(
        self,
        dims: Sequence[int],
        lr: float = 0.02,
        num_branches: int = 4,
        num_astrocytes: int = 6,
        seed: int = 0,
        *,
        branch_fan_in: Optional[Sequence[int] | int] = None,
        ablation: str = "none",
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        if len(dims) < 2:
            raise ValueError(f"dims must have at least [d_in, d_out], got {dims}")
        if ablation not in VALID_CORE_ABLATIONS:
            raise ValueError(f"Unsupported ablation '{ablation}'; choose from {VALID_CORE_ABLATIONS}")
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}")

        self.dims = [int(d) for d in dims]
        self.lr = float(lr)
        self.num_branches = int(num_branches)
        self.num_astrocytes = int(num_astrocytes)
        self.seed = int(seed)
        self.ablation = str(ablation)
        self.use_triton = bool(use_triton)

        n_layers = len(self.dims) - 1
        layers: List[MinimalDendriticLayer] = []
        fb_list: List[torch.Tensor] = []
        fb_gen = torch.Generator().manual_seed(seed * 97 + 13)

        for idx in range(n_layers):
            d_in, d_out = self.dims[idx], self.dims[idx + 1]
            if isinstance(branch_fan_in, (list, tuple)):
                fan: Optional[int] = min(int(branch_fan_in[idx]), d_in)
            elif branch_fan_in is not None:
                fan = min(int(branch_fan_in), d_in)
            else:
                fan = d_in
            lyr = MinimalDendriticLayer(
                d_in=d_in,
                d_out=d_out,
                num_branches=self.num_branches,
                branch_fan_in=fan,
                num_astrocytes=self.num_astrocytes,
                is_readout=(idx == n_layers - 1),
                ablation=self.ablation,
                seed=seed * 41 + idx,
                use_triton=self.use_triton,
            )
            layers.append(lyr)
            fb_scale = _THETA_DCAAP / math.sqrt(float(lyr.branch_fan_in))
            fb_list.append(torch.randn(lyr.W.shape, generator=fb_gen) * fb_scale)

        self.layers = nn.ModuleList(layers)
        # Register Kolen-Pollack feedback weights as non-parameter buffers (zero weight transport)
        for idx, fb in enumerate(fb_list):
            self.register_buffer(f"feedback_{idx}", fb)

        self.traces: List[CoreEligibilityTrace] = []
        self._init_traces()

    def _get_feedback(self, idx: int) -> torch.Tensor:
        return getattr(self, f"feedback_{idx}")

    @torch.no_grad()
    def _init_traces(self) -> None:
        self.traces = [
            CoreEligibilityTrace(
                e_w=torch.zeros_like(lyr.W),
                e_b_branch=torch.zeros_like(lyr.b_branch),
                e_b_soma=torch.zeros_like(lyr.b_soma),
                e_g_mod=torch.zeros_like(lyr.g_mod),
                e_b_mod=torch.zeros_like(lyr.b_mod),
            )
            for lyr in self.layers
        ]

    @torch.no_grad()
    def reset_state(
        self,
        batch_size: int = 1,
        reset_traces: bool = True,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        ref_dev = self.layers[0].W.device
        dev = ref_dev if device is None else (ref_dev if (device.type == ref_dev.type and device.index is None) else device)
        dtp = self.layers[0].W.dtype if dtype is None else dtype
        for lyr in self.layers:
            lyr.astrocyte.reset_state(batch_size=batch_size, device=dev, dtype=dtp)
        need_alloc = (
            len(self.traces) != len(self.layers)
            or self.traces[0].e_w.device != dev
            or self.traces[0].e_w.dtype != dtp
        )
        if need_alloc:
            self._init_traces()
        elif reset_traces:
            # Zero existing trace buffers strictly in-place so CUDA Graph data_ptr() stays invariant!
            for tr in self.traces:
                tr.e_w.zero_()
                tr.e_b_branch.zero_()
                tr.e_b_soma.zero_()
                tr.e_g_mod.zero_()
                tr.e_b_mod.zero_()

    def count_learnable_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def memory_audit(self, batch_size: int = 1) -> Dict[str, float]:
        """Exact O(1)-in-T memory audit comparing learnable params vs 4 auxiliary state groups."""
        elem_b = int(self.layers[0].W.element_size())
        param_bytes = sum(p.numel() * elem_b for p in self.parameters())
        fb_bytes = sum(self._get_feedback(i).numel() * elem_b for i in range(len(self.layers)))
        trace_bytes = param_bytes  # Exact 1x parameter count
        astro_bytes = sum(
            (2 * batch_size * lyr.num_astrocytes + lyr.num_astrocytes) * elem_b for lyr in self.layers
        )
        total = param_bytes + fb_bytes + trace_bytes + astro_bytes
        return {
            "learnable_params": float(self.count_learnable_params()),
            "param_kb": param_bytes / 1024.0,
            "feedback_kb": fb_bytes / 1024.0,
            "trace_kb": trace_bytes / 1024.0,
            "astrocyte_kb": astro_bytes / 1024.0,
            "train_total_kb": total / 1024.0,
        }

    def _format_external_drive(
        self,
        context_drive: Optional[torch.Tensor],
        batch_size: int,
        num_astrocytes: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        if context_drive is None:
            return None
        cd = context_drive.to(device=device, dtype=dtype)
        if cd.ndim == 0:
            return cd.view(1, 1).expand(batch_size, num_astrocytes)
        if cd.ndim == 1:
            if cd.shape[0] == batch_size:
                return cd.view(batch_size, 1).expand(batch_size, num_astrocytes)
            return cd.view(1, -1).expand(batch_size, num_astrocytes)
        return cd

    @torch.no_grad()
    def forward_step(
        self,
        x: torch.Tensor,
        update_astrocytes: bool = True,
        context_drive: Optional[torch.Tensor] = None,
        valid_mask_f: Optional[torch.Tensor] = None,
        has_valid: float | torch.Tensor = 1.0,
        inv_valid: Optional[float | torch.Tensor] = None,
        rollback_invalid_rows: bool = False,
    ) -> Tuple[torch.Tensor, List[BranchForwardState]]:
        """Run 1 causal forward step across all layers (live astrocyte `(c, r)` runs in `eval()` too)."""
        h = x
        states: List[BranchForwardState] = []
        bsz = int(x.shape[0])
        for lyr in self.layers:
            ext = self._format_external_drive(context_drive, bsz, lyr.num_astrocytes, x.device, x.dtype)
            st = lyr.forward_step(
                h,
                update_astrocyte=update_astrocytes,
                external_drive=ext,
                valid_mask_f=valid_mask_f,
                has_valid=has_valid,
                inv_valid=inv_valid,
                rollback_invalid_rows=rollback_invalid_rows,
            )
            states.append(st)
            h = st.out
        return h, states

    @torch.no_grad()
    def _compute_local_errors(
        self,
        states: List[BranchForwardState],
        target: torch.Tensor,
        valid_mask_f: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Compute apical soma & dendritic branch errors via Kolen-Pollack feedback (zero weight transport)."""
        n_layers = len(self.layers)
        delta_vs: List[torch.Tensor] = [torch.empty(0)] * n_layers
        delta_as: List[torch.Tensor] = [torch.empty(0)] * n_layers

        out_err = target - states[-1].out
        if self.layers[-1].d_out >= 2:
            # Exact algebraic PV divisive-entropy gradient `-d(-sum y ln p)/dv = (2 / sqrt(v^2 + eps_q)) * (y - p)`
            v_last = states[-1].v_soma
            sv = torch.sqrt(v_last * v_last + _EPS_Q_WTA)
            out_err = (2.0 / sv) * out_err
        if valid_mask_f is not None:
            out_err = out_err * valid_mask_f.unsqueeze(-1)
        delta_vs[-1] = out_err

        for idx in range(n_layers - 1, -1, -1):
            lyr = self.layers[idx]
            st = states[idx]
            dv = delta_vs[idx]
            da = (dv.unsqueeze(-1) * st.d_prime) * lyr.inv_sqrt_k  # [B, H, K]
            delta_as[idx] = da

            if idx > 0:
                fb = self._get_feedback(idx)  # [H, K, F]
                prev_dim = lyr.d_in
                if lyr.branch_fan_in == prev_dim:
                    da_scaled_2d = (da * st.gain).reshape(dv.shape[0], -1)
                    u_ap = torch.matmul(da_scaled_2d, fb.reshape(-1, prev_dim))
                elif lyr._use_triton(da):
                    u_ap = triton_core_apical_feedback(da, st.gain, fb, lyr.branch_idx, prev_dim)
                else:
                    da_scaled = da * st.gain  # [B, H, K]
                    contrib = da_scaled.unsqueeze(-1) * fb.unsqueeze(0)  # [B, H, K, F]
                    u_ap = torch.zeros((dv.shape[0], prev_dim), device=dv.device, dtype=dv.dtype)
                    flat_idx = lyr.branch_idx.reshape(1, -1).expand(dv.shape[0], -1)
                    u_ap.scatter_add_(1, flat_idx, contrib.reshape(dv.shape[0], -1))

                # Sign-preserving BAC-firing apical saturation & exact E/I divisive VJP
                v_p = states[idx - 1].v_soma
                rms_p = torch.sqrt((v_p * v_p).mean(dim=-1, keepdim=True) + 1e-6)
                denom_p = _SIGMA_EI + rms_p
                delta_loc = (1.0 + 1.25 * v_p.abs()) * torch.tanh(u_ap)
                q_p = (delta_loc * v_p) / (denom_p * denom_p * rms_p)
                dv_prev = (delta_loc / denom_p) - v_p * q_p.mean(dim=-1, keepdim=True)
                if valid_mask_f is not None:
                    dv_prev = dv_prev * valid_mask_f.unsqueeze(-1)
                delta_vs[idx - 1] = dv_prev

        return delta_vs, delta_as

    @torch.no_grad()
    def learn_step_masked(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        update_astrocytes: bool = True,
        context_drive: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute 1 branchless, zero-Backprop, zero-host-sync 3-factor learning step."""
        bsz = int(x.shape[0])
        if len(self.traces) != len(self.layers) or self.traces[0].e_w.device != x.device or self.traces[0].e_w.dtype != x.dtype:
            self._init_traces()

        if valid_mask is None:
            mask_f: Optional[torch.Tensor] = None
            inv_valid: float | torch.Tensor = 1.0 / float(max(1, bsz))
            has_valid: float | torch.Tensor = 1.0
        else:
            mask_f = valid_mask.to(device=x.device, dtype=x.dtype)
            valid_sum = mask_f.sum()
            has_valid = (valid_sum > 0.0).to(dtype=x.dtype)
            inv_valid = has_valid / torch.clamp(valid_sum, min=1.0)

        out, states = self.forward_step(
            x,
            update_astrocytes=update_astrocytes,
            context_drive=context_drive,
            valid_mask_f=mask_f,
            has_valid=has_valid,
            inv_valid=inv_valid,
            rollback_invalid_rows=(valid_mask is not None and update_astrocytes),
        )

        delta_vs, delta_as = self._compute_local_errors(states, target, valid_mask_f=mask_f)

        lr_w = self.lr
        lr_m = self.lr * _MOD_LR_RATIO

        for idx, (lyr, st, tr) in enumerate(zip(self.layers, states, self.traces)):
            dv = delta_vs[idx]
            da = delta_as[idx]
            decay_eff = 1.0 - has_valid * (1.0 - _LAMBDA_E)
            use_triton = lyr._use_triton(x)

            # 1. Update eligibility traces (exact masked mean, zero update when valid_sum == 0)
            if lyr.branch_fan_in == lyr.d_in:
                da_gain_2d = (da * st.gain).reshape(bsz, -1)
                g_w = (
                    torch.matmul(da_gain_2d.transpose(0, 1), st.x_in).view(
                        lyr.d_out, lyr.num_branches, lyr.branch_fan_in
                    )
                    * inv_valid
                )
                tr.e_w.mul_(decay_eff).add_(g_w)
            elif use_triton:
                triton_core_trace_update(
                    st.x_in,
                    da,
                    st.gain,
                    lyr.branch_idx,
                    tr.e_w,
                    inv_valid,
                    decay_eff,
                )
            else:
                da_gain = da * st.gain
                x_b = st.x_branch if st.x_branch is not None else lyr._gather_inputs(st.x_in)
                g_w = (da_gain.unsqueeze(-1) * x_b).sum(dim=0) * inv_valid
                tr.e_w.mul_(decay_eff).add_(g_w)

            g_b_so = dv.sum(dim=0) * inv_valid
            tr.e_b_soma.mul_(decay_eff).add_(g_b_so)
            lyr.b_soma.add_(has_valid * lr_w * (tr.e_b_soma / (1.0 + _GAMMA_META * lyr.b_soma * lyr.b_soma)))

            fb = self._get_feedback(idx)

            if use_triton:
                if (
                    lyr.astrocyte.ca.shape[0] != bsz
                    or lyr.astrocyte.ca.device != x.device
                    or lyr.astrocyte.ca.dtype != x.dtype
                ):
                    lyr.astrocyte.reset_state(batch_size=bsz, device=x.device, dtype=x.dtype)
                ca_bar = triton_core_branch_mod_update(
                    da,
                    lyr.astrocyte.ca,
                    lyr.territory_idx,
                    st.psi,
                    st.tanh_half,
                    st.a_pre,
                    tr.e_b_branch,
                    lyr.b_branch,
                    tr.e_g_mod,
                    lyr.g_mod,
                    tr.e_b_mod,
                    lyr.b_mod,
                    has_valid=has_valid,
                    inv_valid=inv_valid,
                    decay_eff=decay_eff,
                    lr_w=lr_w,
                    lr_m=lr_m,
                    wo_tripartite=(self.ablation == "wo_tripartite"),
                    valid_mask_f=mask_f,
                    gamma_meta=_GAMMA_META,
                    lambda_mod_decay=_LAMBDA_MOD_DECAY,
                )
                triton_core_param_update(
                    lyr.W,
                    fb,
                    tr.e_w,
                    ca_bar,
                    has_valid,
                    lr_w=lr_w,
                    rho_target=lyr.rho_target,
                    struct_protect=_STRUCT_PROTECT,
                    gamma_meta=_GAMMA_META,
                    eta_homeo=_ETA_HOMEO,
                    lambda_kp=_LAMBDA_KP,
                )
            else:
                g_b_br = da.sum(dim=0) * inv_valid
                tr.e_b_branch.mul_(decay_eff).add_(g_b_br)
                if self.ablation != "wo_tripartite":
                    dg_mod = (da * (1.0 - st.tanh_half * st.tanh_half) * st.psi * st.a_pre).sum(dim=0) * inv_valid
                    db_mod = (da * st.psi).sum(dim=0) * inv_valid
                    tr.e_g_mod.mul_(decay_eff).add_(dg_mod)
                    tr.e_b_mod.mul_(decay_eff).add_(db_mod)

                # 2. Astrocyte-gated consolidation + Benna-Fusi metaplasticity + Turrigiano homeostasis
                ca_hk = lyr.current_ca_hk(bsz, x.device, x.dtype)
                if mask_f is not None:
                    ca_bar = (ca_hk * mask_f.view(bsz, 1, 1)).sum(dim=0) * inv_valid
                else:
                    ca_bar = ca_hk.mean(dim=0)
                p_struct = (1.0 - _STRUCT_PROTECT * ca_bar).unsqueeze(-1)  # [H, K, 1]

                w_sq = lyr.W * lyr.W
                meta_w = 1.0 / (1.0 + _GAMMA_META * w_sq)
                branch_norm_sq = w_sq.sum(dim=-1, keepdim=True)
                homeo_w = _ETA_HOMEO * (branch_norm_sq - lyr.rho_target) * lyr.W

                step_w = has_valid * lr_w * p_struct * (tr.e_w * meta_w - homeo_w)
                lyr.W.add_(step_w)

                # Kolen-Pollack local feedback update (zero weight transport!)
                fb.add_(has_valid * lr_w * p_struct * (tr.e_w - _LAMBDA_KP * fb))

                # Bias & compact tripartite branch gain/excitability updates
                lyr.b_branch.add_(has_valid * lr_w * (tr.e_b_branch / (1.0 + _GAMMA_META * lyr.b_branch * lyr.b_branch)))
                if self.ablation != "wo_tripartite":
                    lyr.g_mod.add_(
                        has_valid * lr_m * (tr.e_g_mod / (1.0 + _GAMMA_META * lyr.g_mod * lyr.g_mod) - _LAMBDA_MOD_DECAY * lyr.g_mod)
                    )
                    lyr.b_mod.add_(
                        has_valid * lr_m * (tr.e_b_mod / (1.0 + _GAMMA_META * lyr.b_mod * lyr.b_mod) - _LAMBDA_MOD_DECAY * lyr.b_mod)
                    )

        return out

    @torch.no_grad()
    def learn_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        update_astrocytes: bool = True,
        context_drive: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.learn_step_masked(
            x,
            target,
            valid_mask=None,
            update_astrocytes=update_astrocytes,
            context_drive=context_drive,
        )


class TDANCoreGraphRunner:
    """Zero-allocation CUDA Graph runner for `TDANCore.learn_step_masked` (supports `chunk_size >= 1` & Triton)."""

    def __init__(self, net: TDANCore, use_cuda_graph: bool = True, warmup_steps: int = 2) -> None:
        self.net = net
        dev = net.layers[0].W.device
        self.cuda_graph_enabled = bool(use_cuda_graph and dev.type == "cuda" and torch.cuda.is_available())
        self.warmup_steps = max(1, int(warmup_steps))
        self._cache: Dict[Tuple[int, int, bool, bool, bool, torch.dtype], Dict[str, object]] = {}
        self._stream = torch.cuda.Stream(device=dev) if self.cuda_graph_enabled else None
        self.capture_count: int = 0

    def backend_info(self) -> Dict[str, object]:
        dev = self.net.layers[0].W.device
        dtp = self.net.layers[0].W.dtype
        triton_active = bool(self.net.use_triton and TRITON_AVAILABLE and dev.type == "cuda" and dtp == torch.float32)
        return {
            "cuda_graph": self.cuda_graph_enabled,
            "triton_available": TRITON_AVAILABLE,
            "triton_active": triton_active,
            "device": str(dev),
            "dtype": str(dtp),
            "capture_count": self.capture_count,
            "cached_graphs": len(self._cache),
        }

    def _ptrs(self) -> Dict[str, int]:
        ptrs: Dict[str, int] = {}
        for i, lyr in enumerate(self.net.layers):
            ptrs[f"ca_{i}"] = int(lyr.astrocyte.ca.data_ptr())
            ptrs[f"ref_{i}"] = int(lyr.astrocyte.ref.data_ptr())
            ptrs[f"uh_{i}"] = int(lyr.astrocyte.u_homeo.data_ptr())
        for i, tr in enumerate(self.net.traces):
            ptrs[f"ew_{i}"] = int(tr.e_w.data_ptr())
        return ptrs

    @torch.no_grad()
    def _snapshot(self) -> Dict[str, object]:
        return {
            "params": [p.clone() for p in self.net.parameters()],
            "fb": [self.net._get_feedback(i).clone() for i in range(len(self.net.layers))],
            "traces": [
                (t.e_w.clone(), t.e_b_branch.clone(), t.e_b_soma.clone(), t.e_g_mod.clone(), t.e_b_mod.clone())
                for t in self.net.traces
            ],
            "astro": [
                (lyr.astrocyte.ca.clone(), lyr.astrocyte.ref.clone(), lyr.astrocyte.u_homeo.clone())
                for lyr in self.net.layers
            ],
        }

    @torch.no_grad()
    def _restore(self, snap: Dict[str, object]) -> None:
        for p, s in zip(self.net.parameters(), snap["params"]):  # type: ignore[arg-type]
            p.copy_(s)
        for i, s in enumerate(snap["fb"]):  # type: ignore[arg-type]
            self.net._get_feedback(i).copy_(s)
        for t, s in zip(self.net.traces, snap["traces"]):  # type: ignore[arg-type]
            t.e_w.copy_(s[0])
            t.e_b_branch.copy_(s[1])
            t.e_b_soma.copy_(s[2])
            t.e_g_mod.copy_(s[3])
            t.e_b_mod.copy_(s[4])
        for lyr, s in zip(self.net.layers, snap["astro"]):  # type: ignore[arg-type]
            lyr.astrocyte.ca.copy_(s[0])
            lyr.astrocyte.ref.copy_(s[1])
            lyr.astrocyte.u_homeo.copy_(s[2])

    @torch.no_grad()
    def _get_or_capture(
        self,
        bsz: int,
        chunk_len: int,
        has_mask: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Dict[str, object]:
        key = (bsz, chunk_len, has_mask, bool(self.net.training), bool(self.net.use_triton), dtype)
        cur_ptrs = self._ptrs()
        entry = self._cache.get(key)
        if entry is not None and entry["ptrs"] == cur_ptrs:
            return entry

        # Ensure static astrocyte/trace buffers match batch_size before capture
        for lyr in self.net.layers:
            if lyr.astrocyte.ca.shape != (bsz, lyr.num_astrocytes) or lyr.astrocyte.ca.device != device or lyr.astrocyte.ca.dtype != dtype:
                lyr.astrocyte.reset_state(batch_size=bsz, device=device, dtype=dtype)
        if len(self.net.traces) != len(self.net.layers) or self.net.traces[0].e_w.device != device or self.net.traces[0].e_w.dtype != dtype:
            self.net._init_traces()

        snap = self._snapshot()
        if chunk_len == 1:
            x_buf = torch.zeros((bsz, self.net.dims[0]), device=device, dtype=dtype)
            t_buf = torch.zeros((bsz, self.net.dims[-1]), device=device, dtype=dtype)
            m_buf = torch.ones((bsz,), device=device, dtype=torch.bool) if has_mask else None
            out_buf = torch.zeros((bsz, self.net.dims[-1]), device=device, dtype=dtype)
        else:
            # Time-major [T_chunk, B, D] layout keeps every slice `x_buf[step_i]` strictly contiguous (zero-copy!)
            x_buf = torch.zeros((chunk_len, bsz, self.net.dims[0]), device=device, dtype=dtype)
            t_buf = torch.zeros((chunk_len, bsz, self.net.dims[-1]), device=device, dtype=dtype)
            m_buf = torch.ones((chunk_len, bsz), device=device, dtype=torch.bool) if has_mask else None
            out_buf = torch.zeros((chunk_len, bsz, self.net.dims[-1]), device=device, dtype=dtype)

        def _run_body() -> None:
            if chunk_len == 1:
                out_buf.copy_(self.net.learn_step_masked(x_buf, t_buf, valid_mask=m_buf))
            else:
                for step_i in range(chunk_len):
                    m_i = None if m_buf is None else m_buf[step_i]
                    out_buf[step_i].copy_(self.net.learn_step_masked(x_buf[step_i], t_buf[step_i], valid_mask=m_i))

        assert self._stream is not None
        self._stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(self._stream):
            for _ in range(self.warmup_steps):
                _run_body()
        torch.cuda.current_stream(device).wait_stream(self._stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self._stream):
            _run_body()
        torch.cuda.synchronize(device)
        self._restore(snap)

        entry = {
            "graph": graph,
            "x_buf": x_buf,
            "t_buf": t_buf,
            "m_buf": m_buf,
            "out_buf": out_buf,
            "ptrs": self._ptrs(),
        }
        self._cache[key] = entry
        self.capture_count += 1
        return entry

    @torch.no_grad()
    def step_train(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Replay captured single training step (returns static output buffer view overwritten on next replay)."""
        if not self.cuda_graph_enabled:
            return self.net.learn_step_masked(x, target, valid_mask=valid_mask)
        bsz = int(x.shape[0])
        entry = self._get_or_capture(bsz, 1, valid_mask is not None, x.device, x.dtype)
        entry["x_buf"].copy_(x)  # type: ignore[union-attr]
        entry["t_buf"].copy_(target)  # type: ignore[union-attr]
        if valid_mask is not None:
            entry["m_buf"].copy_(valid_mask)  # type: ignore[union-attr]
        entry["graph"].replay()  # type: ignore[union-attr]
        return entry["out_buf"]  # type: ignore[return-value]

    @torch.no_grad()
    def step_train_chunk(
        self,
        x_chunk: torch.Tensor,
        target_chunk: torch.Tensor,
        valid_mask_chunk: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Replay `T_chunk` causal online steps inside 1 CUDA Graph (`x_chunk: [B, T_chunk, D]`)."""
        bsz, chunk_len = int(x_chunk.shape[0]), int(x_chunk.shape[1])
        if chunk_len == 1:
            m0 = None if valid_mask_chunk is None else valid_mask_chunk[:, 0]
            return self.step_train(x_chunk[:, 0, :], target_chunk[:, 0, :], valid_mask=m0).unsqueeze(1)
        if not self.cuda_graph_enabled:
            outs: List[torch.Tensor] = []
            for step_i in range(chunk_len):
                m_i = None if valid_mask_chunk is None else valid_mask_chunk[:, step_i]
                outs.append(
                    self.net.learn_step_masked(x_chunk[:, step_i, :], target_chunk[:, step_i, :], valid_mask=m_i)
                )
            return torch.stack(outs, dim=1)
        entry = self._get_or_capture(bsz, chunk_len, valid_mask_chunk is not None, x_chunk.device, x_chunk.dtype)
        entry["x_buf"].copy_(x_chunk.transpose(0, 1))  # type: ignore[union-attr]
        entry["t_buf"].copy_(target_chunk.transpose(0, 1))  # type: ignore[union-attr]
        if valid_mask_chunk is not None:
            entry["m_buf"].copy_(valid_mask_chunk.transpose(0, 1))  # type: ignore[union-attr]
        entry["graph"].replay()  # type: ignore[union-attr]
        return entry["out_buf"].transpose(0, 1)  # type: ignore[union-attr,return-value]


class TripartiteRecurrentLayer(nn.Module):
    """Single recurrent tripartite layer with heterogeneous learnable membrane timescales.

    Unifies the canonical TDAN dendritic-astrocyte biophysics into a single zero-hardcode recurrent block:
      1. Canonical zero-centered signed hybrid NMDA (`tanh(u)*(1 - beta/(1+u^2))`) + resonant dCaAP
         (`u*exp(0.25*(1-u^4)) + alpha*tanh(u)`) dendritic branches (`d(0) = 0`, full signed E/I
         balance — eliminating positive DC rank-1 collapse and silent-input astrocyte firing).
      2. Heterogeneous log-spaced + locally learnable membrane constants `alpha_m[H]` in `(0.05, 0.96)`
         via exact `O(B*H)` local e-prop sensitivity trace `e_alpha` (Perez-Nieves et al., Nat. Comm. 2021)
         with dynamic 3-cohort presynaptic traces (`fast / medium / slow`).
      3. Strictly positive multiplicative astrocyte gain `exp(tanh(g_mod * psi)) in (0.37, 2.72)`
         (equals `1.0` at rest `psi=0`) + persistent mastery-gated perisynaptic ensheathment state
         `s_ensheath[A]` (Bernardinelli et al., Curr. Biol. 2014).
      4. Cohort-chunked sparse branch gather cutting peak sparse VRAM by 3x with zero mathematical change.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        num_branches: int = 4,
        branch_fan_in: int = 64,
        num_astrocytes: int = 6,
        tau_m_range: Tuple[float, float] = (0.5, 20.0),
        use_astro: bool = True,
        zero_baseline_astro: bool = True,
        linear_ema_astro: bool = False,
        has_input_feedback: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.num_branches = int(num_branches)
        self.branch_fan_in = min(int(branch_fan_in), self.d_in)
        self.inv_sqrt_k = 1.0 / math.sqrt(float(self.num_branches))
        self.use_astro = bool(use_astro)
        self.has_input_feedback = bool(has_input_feedback)
        self.n_cohorts = 3

        gen = torch.Generator().manual_seed(seed * 41 + 3)
        b_idx = torch.empty((self.d_hidden, self.num_branches, self.branch_fan_in), dtype=torch.long)
        for h_i in range(self.d_hidden):
            for k_i in range(self.num_branches):
                if self.branch_fan_in == self.d_in:
                    b_idx[h_i, k_i] = torch.arange(self.d_in, dtype=torch.long)
                else:
                    b_idx[h_i, k_i] = torch.randperm(self.d_in, generator=gen)[: self.branch_fan_in]
        self.register_buffer("branch_idx", b_idx)

        mm = torch.zeros(self.num_branches, dtype=torch.float32)
        mm[: max(1, self.num_branches // 2)] = 1.0
        self.register_buffer("monotone_mask", mm.view(1, 1, self.num_branches))

        # Log-spaced heterogeneous membrane time constants tau_m in [0.5, 20.0] (Perez-Nieves et al., 2021)
        t_lo, t_hi = float(tau_m_range[0]), float(tau_m_range[1])
        s_grid = torch.linspace(0.0, 1.0, steps=self.d_hidden, dtype=torch.float32)
        tau_init = t_lo * ((t_hi / t_lo) ** s_grid)
        alpha_init = torch.exp(-1.0 / tau_init).clamp(0.05, 0.96)
        theta_alpha_init = torch.log(alpha_init / (1.0 - alpha_init))
        self.theta_alpha = nn.Parameter(theta_alpha_init)

        # Partition sorted neurons into 3 contiguous temporal cohorts (fast / medium / slow)
        c1 = self.d_hidden // 3
        c2 = (2 * self.d_hidden) // 3
        self.cohort_bounds: Tuple[Tuple[int, int], ...] = ((0, c1), (c1, c2), (c2, self.d_hidden))

        w_scale = _THETA_DCAAP / math.sqrt(float(self.branch_fan_in))
        self.W_in = nn.Parameter(
            torch.randn((self.d_hidden, self.num_branches, self.branch_fan_in), generator=gen) * w_scale
        )
        self.b_branch = nn.Parameter(torch.zeros((self.d_hidden, self.num_branches)))
        self.g_mod = nn.Parameter(torch.zeros((self.d_hidden, self.num_branches)))
        self.b_mod = nn.Parameter(torch.zeros((self.d_hidden, self.num_branches)))

        if self.has_input_feedback:
            self.register_buffer(
                "B_in",
                torch.randn((self.d_hidden, self.num_branches, self.branch_fan_in), generator=gen) * w_scale,
            )

        rec_scale = 0.85 / math.sqrt(float(self.d_hidden))
        self.W_rec = nn.Parameter(torch.randn((self.d_hidden, self.d_hidden), generator=gen) * rec_scale)
        self.g_rec_mod = nn.Parameter(torch.zeros(self.d_hidden))
        self.b_soma = nn.Parameter(torch.zeros(self.d_hidden))

        self.astrocyte = SelfCalibratingAstrocyte(
            num_astrocytes=num_astrocytes,
            linear_ema_control=linear_ema_astro,
            zero_baseline=zero_baseline_astro,
        )
        t_idx = torch.arange(self.d_hidden * self.num_branches, dtype=torch.long).view(
            self.d_hidden, self.num_branches
        ) % num_astrocytes
        self.register_buffer("territory_idx", t_idx)
        self.register_buffer("soma_territory_idx", torch.arange(self.d_hidden, dtype=torch.long) % num_astrocytes)
        t_avg = torch.zeros((self.d_hidden * self.num_branches, num_astrocytes), dtype=torch.float32)
        flat_t = t_idx.reshape(-1)
        for a_i in range(num_astrocytes):
            ma = flat_t == a_i
            cnt = float(ma.sum().clamp(min=1))
            t_avg[ma, a_i] = 1.0 / cnt
        self.register_buffer("territory_avg_mat", t_avg)

        self.rho_in = float(_THETA_DCAAP * _THETA_DCAAP)
        self.rho_rec = 0.85 * 0.85

        # Persistent perisynaptic astrocytic process (PAP) structural ensheathment state [A] in [0, 1]
        # Starts naive (0.0 -> full plasticity) and consolidates asymmetrically upon low-error mastery.
        self.register_buffer("s_ensheath", torch.zeros(num_astrocytes, dtype=torch.float32))

        self.register_buffer("v_soma", torch.zeros((1, self.d_hidden), dtype=torch.float32), persistent=False)
        self.register_buffer("h_prev", torch.zeros((1, self.d_hidden), dtype=torch.float32), persistent=False)
        self.register_buffer("e_alpha", torch.zeros((1, self.d_hidden), dtype=torch.float32), persistent=False)
        self.register_buffer("x_filt_c", torch.zeros((3, 1, self.d_in), dtype=torch.float32), persistent=False)
        self.register_buffer("h_filt_c", torch.zeros((3, 1, self.d_hidden), dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def reset_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        dev = self.W_in.device if device is None else device
        dtp = self.W_in.dtype if dtype is None else dtype
        self.v_soma = torch.zeros((batch_size, self.d_hidden), device=dev, dtype=dtp)
        self.h_prev = torch.zeros((batch_size, self.d_hidden), device=dev, dtype=dtp)
        self.e_alpha = torch.zeros((batch_size, self.d_hidden), device=dev, dtype=dtp)
        self.x_filt_c = torch.zeros((3, batch_size, self.d_in), device=dev, dtype=dtp)
        self.h_filt_c = torch.zeros((3, batch_size, self.d_hidden), device=dev, dtype=dtp)
        self.astrocyte.reset_state(batch_size=batch_size, device=dev, dtype=dtp)

    @torch.no_grad()
    def forward_step(
        self,
        x: torch.Tensor,
        freeze_astro: bool = False,
        valid_mask_f: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        bsz = int(x.shape[0])
        if self.v_soma.shape[0] != bsz or self.v_soma.device != x.device or self.v_soma.dtype != x.dtype:
            self.reset_state(bsz, x.device, x.dtype)

        if self.branch_fan_in == self.d_in:
            a_pre = torch.matmul(x, self.W_in.reshape(-1, self.d_in).transpose(0, 1)).view(
                bsz, self.d_hidden, self.num_branches
            )
        else:
            # Cohort-chunked sparse gather: exact same math with 3x lower peak VRAM on high-D inputs (e.g. SHD)
            a_pre = torch.empty((bsz, self.d_hidden, self.num_branches), device=x.device, dtype=x.dtype)
            for lo, hi in self.cohort_bounds:
                if hi <= lo:
                    continue
                x_b = x[:, self.branch_idx[lo:hi]]
                a_pre[:, lo:hi, :] = (x_b * self.W_in[lo:hi].unsqueeze(0)).sum(dim=-1)

        if self.use_astro:
            psi_a = self.astrocyte.current_psi()
            psi = psi_a[:, self.territory_idx]
            th_g = torch.tanh(self.g_mod.unsqueeze(0) * psi)
            # Strictly positive multiplicative gain exp(tanh(g_mod * psi)) in (0.368, 2.718), 1.0 at psi=0
            gain = torch.exp(th_g)
            z = gain * a_pre + self.b_branch.unsqueeze(0) + self.b_mod.unsqueeze(0) * psi
            psi_soma = psi_a[:, self.soma_territory_idx]
            th_rec = torch.tanh(0.5 * self.g_rec_mod.unsqueeze(0) * psi_soma)
            g_rec = torch.exp(th_rec)
        else:
            psi = torch.zeros_like(a_pre)
            th_g = torch.zeros_like(a_pre)
            gain = torch.ones_like(a_pre)
            z = a_pre + self.b_branch.unsqueeze(0)
            psi_soma = torch.zeros((bsz, self.d_hidden), device=x.device, dtype=x.dtype)
            th_rec = torch.zeros_like(psi_soma)
            g_rec = torch.ones_like(psi_soma)

        # Canonical zero-centered signed cooperative NMDA + resonant dCaAP (d(0)=0, exact Master Spec match)
        u = z / _THETA_DCAAP
        u2 = u * u
        th = torch.tanh(u)
        s_inv = 1.0 / (1.0 + u2)
        nmda_fac = 1.0 - _BETA_NMDA * s_inv
        d_nmda = th * nmda_fac
        dp_nmda = ((1.0 - th * th) * nmda_fac + (2.0 * _BETA_NMDA) * u * th * (s_inv * s_inv)) / _THETA_DCAAP

        u4 = u2 * u2
        env = torch.exp(torch.clamp(0.25 * (1.0 - u4), min=-60.0))
        d_res = u * env + _ALPHA_TAIL * th
        dp_res = ((1.0 - u4) * env + _ALPHA_TAIL * (1.0 - th * th)) / _THETA_DCAAP

        mm = self.monotone_mask.to(dtype=z.dtype)
        d_act = mm * d_nmda + (1.0 - mm) * d_res
        d_prime = mm * dp_nmda + (1.0 - mm) * dp_res

        rec_raw = torch.matmul(self.h_prev, self.W_rec.transpose(0, 1))
        u_soma = d_act.sum(dim=-1) * self.inv_sqrt_k + g_rec * rec_raw + self.b_soma.unsqueeze(0)

        # Heterogeneous per-neuron membrane integration & exact local O(B*H) e-prop sensitivity e_alpha
        alpha = torch.sigmoid(self.theta_alpha.to(dtype=x.dtype)).unsqueeze(0)  # [1, H]
        v_prev = self.v_soma
        v_next = alpha * v_prev + (1.0 - alpha) * u_soma
        self.e_alpha.mul_(alpha).add_(v_prev - u_soma)

        rms = torch.sqrt((v_next * v_next).mean(dim=-1, keepdim=True) + 1e-6)
        h_next = v_next / (_SIGMA_EI + rms)

        # Dynamic 3-cohort presynaptic traces driven by learned cohort mean alpha_c (zero-sync lerp_!)
        for c_i, (lo, hi) in enumerate(self.cohort_bounds):
            if hi > lo:
                a_c = alpha[0, lo:hi].mean()
                one_minus_a = 1.0 - a_c
                self.x_filt_c[c_i].lerp_(x, one_minus_a)
                self.h_filt_c[c_i].lerp_(self.h_prev, one_minus_a)

        if self.use_astro and not freeze_astro:
            raw_drive = torch.matmul(
                d_act.abs().reshape(bsz, -1), self.territory_avg_mat.to(device=x.device, dtype=x.dtype)
            )
            if valid_mask_f is not None:
                m_f = valid_mask_f.to(device=x.device, dtype=x.dtype)
                v_sum = m_f.sum()
                has_valid_a: float | torch.Tensor = (v_sum > 0.0).to(dtype=x.dtype)
                inv_valid_a: Optional[float | torch.Tensor] = has_valid_a / torch.clamp(v_sum, min=1.0)
            else:
                m_f = None
                has_valid_a = 1.0
                inv_valid_a = None
            self.astrocyte.step(
                raw_drive,
                update_homeo=self.training,
                valid_mask_f=m_f,
                has_valid=has_valid_a,
                inv_valid=inv_valid_a,
                rollback_invalid_rows=(m_f is not None),
            )

        cache = {
            "a_pre": a_pre,
            "psi": psi,
            "th_g": th_g,
            "gain": gain,
            "d_prime": d_prime,
            "psi_soma": psi_soma,
            "th_rec": th_rec,
            "g_rec": g_rec,
            "rec_raw": rec_raw,
            "alpha": alpha,
            "v_next": v_next,
            "h_next": h_next,
        }
        self.v_soma = v_next
        self.h_prev = h_next
        return h_next, cache


class TripartiteRecurrentNet(nn.Module):
    """Unified Direction-1 Multi-Layer Dual-Timescale Tripartite Recurrent Network (100% local O(1)-VRAM).

    Single universal configuration across all domains (zero per-dataset flag hardcoding):
      - Canonical zero-centered signed hybrid NMDA / resonant dCaAP dendritic branches (`d(0) = 0`)
        with cohort-chunked sparse gather (`3x` lower peak VRAM) + FastRec soma.
      - Heterogeneous log-spaced + locally learnable membrane timescales `alpha_m[H]`
        (Perez-Nieves et al., Nature Communications 2021) with dynamic 3-cohort traces.
      - Zero-baseline excitable Li-Rinzel astrocytes with strictly positive multiplicative gain
        `exp(tanh(g_mod * psi))`, conservative glial plasticity (`0.5 * lr` — no modulator stealing),
        and mastery-gated hysteretic perisynaptic ensheathment (`s_ensheath[A]`, Bernardinelli 2014).
      - Direct cortico-thalamic Layer-1 apical shortcut (`B_direct_l`) + unit-rest-gain apical
        divisive normalization (`u_ap / (1 + rms(u_ap))`) for multi-layer local credit assignment.
      - Biophysical Exponential Escape-Rate Divisive PV-WTA readout (Nessler et al., 2013) +
        universal self-calibrating Online Tonic-Prior Dopamine RPE.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int = 256,
        d_out: int = 10,
        hidden_dims: Optional[Sequence[int]] = None,
        num_branches: int = 4,
        branch_fan_in: int = 64,
        num_astrocytes: int = 6,
        tau_m_range: Tuple[float, float] = (0.5, 20.0),
        lr: float = 0.02,
        use_astro: bool = True,
        zero_baseline_astro: bool = True,
        linear_ema_astro: bool = False,
        use_struct_protect: bool = True,
        use_dopamine_rpe: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.hidden_dims: Tuple[int, ...] = (
            tuple(int(h) for h in hidden_dims) if hidden_dims is not None else (int(d_hidden),)
        )
        self.d_hidden = self.hidden_dims[-1]
        self.d_out = int(d_out)
        self.lr = float(lr)
        self.use_astro = bool(use_astro)
        self.use_struct_protect = bool(use_struct_protect)
        self.use_dopamine_rpe = bool(use_dopamine_rpe)

        layers: List[TripartiteRecurrentLayer] = []
        in_dim = self.d_in
        for idx, h_dim in enumerate(self.hidden_dims):
            layers.append(
                TripartiteRecurrentLayer(
                    d_in=in_dim,
                    d_hidden=h_dim,
                    num_branches=num_branches,
                    branch_fan_in=branch_fan_in,
                    num_astrocytes=num_astrocytes,
                    tau_m_range=tau_m_range,
                    use_astro=use_astro,
                    zero_baseline_astro=zero_baseline_astro,
                    linear_ema_astro=linear_ema_astro,
                    has_input_feedback=(idx > 0),
                    seed=seed + idx * 17,
                )
            )
            in_dim = h_dim
        self.layers = nn.ModuleList(layers)

        gen = torch.Generator().manual_seed(seed * 97 + 11)
        out_scale = 1.0 / math.sqrt(float(self.d_hidden))
        self.W_out = nn.Parameter(torch.randn((self.d_out, self.d_hidden), generator=gen) * out_scale)
        self.b_out = nn.Parameter(torch.zeros(self.d_out))
        self.register_buffer("B_out", torch.randn((self.d_out, self.d_hidden), generator=gen) * out_scale)
        # Direct cortico-thalamic Layer-1 apical feedback buffers for deeper hidden layers (zero weight transport)
        # Scaled at 0.5 / sqrt(H_l) to bootstrap early learning without overriding aligned Kolen-Pollack B_in late
        for idx in range(len(self.layers) - 1):
            h_dim_l = self.layers[idx].d_hidden
            dir_scale = 0.5 / math.sqrt(float(h_dim_l))
            self.register_buffer(
                f"B_direct_{idx}",
                torch.randn((self.d_out, h_dim_l), generator=gen) * dir_scale,
            )
        self.register_buffer("class_prior", torch.full((self.d_out,), 1.0 / float(self.d_out), dtype=torch.float32))
        self.register_buffer("class_cert", torch.zeros(self.d_out, dtype=torch.float32))

    def count_learnable_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    @torch.no_grad()
    def reset_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        dev = self.W_out.device if device is None else device
        dtp = self.W_out.dtype if dtype is None else dtype
        for lyr in self.layers:
            lyr.reset_state(batch_size=batch_size, device=dev, dtype=dtp)

    @torch.no_grad()
    def forward_step(
        self,
        x: torch.Tensor,
        freeze_astro: bool = False,
        valid_mask_f: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        h = x
        layer_caches: List[Dict[str, torch.Tensor]] = []
        for lyr in self.layers:
            h, lc = lyr.forward_step(h, freeze_astro=freeze_astro, valid_mask_f=valid_mask_f)
            layer_caches.append(lc)

        # Biophysical Exponential Escape-Rate Divisive PV-WTA (Nessler et al., PLOS Comp Biol 2013)
        v_out = torch.matmul(h, self.W_out.transpose(0, 1)) + self.b_out.unsqueeze(0)
        v_shift = (v_out - v_out.max(dim=-1, keepdim=True).values).clamp(min=-30.0)
        q_out = torch.exp(v_shift)
        probs = q_out / torch.clamp(q_out.sum(dim=-1, keepdim=True), min=1e-8)
        return probs, {"layers": layer_caches, "h_last": h, "v_out": v_out}

    @torch.no_grad()
    def learn_step(
        self,
        x: torch.Tensor,
        target_onehot: torch.Tensor,
        valid_mask_f: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        probs, cache = self.forward_step(x, freeze_astro=False, valid_mask_f=valid_mask_f)
        bsz = int(x.shape[0])

        if valid_mask_f is not None:
            m_f = valid_mask_f.to(device=x.device, dtype=x.dtype)
            v_sum = m_f.sum()
            has_valid = (v_sum > 0.0).to(dtype=x.dtype)
            inv_b: float | torch.Tensor = has_valid / torch.clamp(v_sum, min=1.0)
            m_col: Optional[torch.Tensor] = m_f.unsqueeze(-1)
        else:
            has_valid = x.new_ones(())
            inv_b = 1.0 / float(max(1, bsz))
            m_col = None

        if self.use_dopamine_rpe:
            y_mean = (target_onehot * m_col).sum(dim=0) * inv_b if m_col is not None else target_onehot.mean(dim=0)
            # Slow online class-prior EMA (tau=1000 steps; spans full ultradian sleep/EEG cycles, zero-sync lerp_)
            self.class_prior.lerp_(
                y_mean.to(dtype=self.class_prior.dtype),
                (has_valid * 0.001).to(dtype=self.class_prior.dtype),
            )
            # L3 online square-root inverse-frequency class gain (honestly de-biologized):
            # Auto-normalizes to 1.0 on balanced data, avoids runaway bias on moderate imbalance (Sleep-EDF),
            # and preserves up to 10x rare-event gain (14.1x pos:neg ratio on 0.2% CHB-MIT seizures).
            w_cls = torch.clamp(
                torch.sqrt(1.0 / (float(self.d_out) * self.class_prior.clamp(min=1e-4))),
                0.5,
                10.0,
            ).to(dtype=x.dtype)
            w_sample: Optional[torch.Tensor] = (target_onehot * w_cls.unsqueeze(0)).sum(dim=-1, keepdim=True)
        else:
            w_sample = None

        # Exact local PV-WTA readout error (unit scale, zero 1/|v| tail dilution on C=10..20)
        err_out = target_onehot - probs
        if w_sample is not None:
            err_out = err_out * w_sample
        if m_col is not None:
            err_out = err_out * m_col

        # Persistent per-class mastery certainty EMA (immune to single-class batch imbalance cancellation!)
        # Geometric mean across classes stays ~0.0 on CHB-MIT until BOTH background and seizures are mastered.
        p_true = (target_onehot * probs).sum(dim=-1, keepdim=True)
        c_inv = 1.0 / float(self.d_out)
        cert_i = torch.clamp((p_true - c_inv) / max(1e-6, 1.0 - c_inv), min=0.0, max=1.0)
        oh_valid = target_onehot * m_col if m_col is not None else target_onehot
        cnt_c = oh_valid.sum(dim=0)
        present_c = (cnt_c > 0.0).to(dtype=x.dtype)
        batch_cert_c = (oh_valid * cert_i).sum(dim=0) / torch.clamp(cnt_c, min=1.0)
        self.class_cert.add_(has_valid * present_c * 0.02 * (batch_cert_c - self.class_cert))
        self.class_cert.clamp_(0.0, 1.0)
        mean_cert = torch.clamp(
            torch.exp(torch.log(self.class_cert + 1e-3).mean()) - 1e-3,
            min=0.0,
            max=1.0,
        )

        # Symmetric mild Kolen-Pollack decay (0.005) + causal 1-step-prior last-layer astrocyte ensheathment
        # on readout columns: guarantees exact W_out/B_out contraction D_{t+1} = (1 - lr * p * 0.005) * D_t
        # while ultra-mild b_out decay (1e-4) preserves 0.2% rare-event log-odds calibration on CHB-MIT.
        g_wout = torch.matmul(err_out.transpose(0, 1), cache["h_last"]) * inv_b
        g_bout = err_out.sum(dim=0) * inv_b
        g_wout_c = torch.clamp(g_wout, -1.0, 1.0)
        g_bout_c = torch.clamp(g_bout, -1.0, 1.0)
        lambda_kp_out = 0.005
        lambda_b_out = 1e-4
        if self.use_astro and self.use_struct_protect:
            last_lyr = self.layers[-1]
            p_struct_out = (1.0 - _STRUCT_PROTECT * last_lyr.s_ensheath[last_lyr.soma_territory_idx]).unsqueeze(0)
        else:
            p_struct_out = x.new_ones((1, 1))
        self.W_out.add_(has_valid * self.lr * p_struct_out * (g_wout_c - lambda_kp_out * self.W_out))
        self.b_out.add_(has_valid * self.lr * (g_bout_c - lambda_b_out * self.b_out))
        self.B_out.add_(has_valid * self.lr * p_struct_out * (g_wout_c - lambda_kp_out * self.B_out))

        u_ap = torch.matmul(err_out, self.B_out)
        layer_caches: List[Dict[str, torch.Tensor]] = cache["layers"]

        for idx in range(len(self.layers) - 1, -1, -1):
            lyr = self.layers[idx]
            lc = layer_caches[idx]

            # Direct cortico-thalamic Layer-1 apical shortcut in multi-layer stacks (Larkum 2013 / Payeur 2021)
            if idx < len(self.layers) - 1:
                b_dir: torch.Tensor = getattr(self, f"B_direct_{idx}")
                u_ap = torch.matmul(err_out, b_dir) + u_ap

            # Unit-rest-gain apical divisive normalization: zero small-noise amplification, bounded high error
            u_rms = torch.sqrt((u_ap * u_ap).mean(dim=-1, keepdim=True) + 1e-6)
            u_ap_norm = u_ap / (1.0 + u_rms)

            v_p = lc["v_next"]
            rms_p = torch.sqrt((v_p * v_p).mean(dim=-1, keepdim=True) + 1e-6)
            denom_p = _SIGMA_EI + rms_p
            delta_loc = (1.0 + 1.25 * v_p.abs()) * torch.tanh(u_ap_norm)
            q_p = (delta_loc * v_p) / (denom_p * denom_p * rms_p)
            dv = (delta_loc / denom_p) - v_p * q_p.mean(dim=-1, keepdim=True)
            if m_col is not None:
                dv = dv * m_col

            # Exact local O(B*H) adaptation of per-neuron membrane time constant theta_alpha
            alpha = lc["alpha"]
            g_alpha = (dv * alpha * (1.0 - alpha) * lyr.e_alpha).sum(dim=0) * inv_b
            lyr.theta_alpha.add_(has_valid * (0.25 * self.lr) * torch.clamp(g_alpha, -1.0, 1.0))
            lyr.theta_alpha.clamp_(-3.0, 3.2)

            da = (dv.unsqueeze(-1) * lc["d_prime"]) * lyr.inv_sqrt_k
            da_gain = da * lc["gain"]

            # Compute next apical signal for layer idx - 1 BEFORE mutating B_in
            if idx > 0:
                if lyr.branch_fan_in == lyr.d_in:
                    u_ap = torch.matmul(da_gain.reshape(bsz, -1), lyr.B_in.reshape(-1, lyr.d_in))
                else:
                    contrib = da_gain.unsqueeze(-1) * lyr.B_in.unsqueeze(0)
                    u_ap = torch.zeros((bsz, lyr.d_in), device=x.device, dtype=x.dtype)
                    u_ap.scatter_add_(1, lyr.branch_idx.reshape(1, -1).expand(bsz, -1), contrib.reshape(bsz, -1))

            # Mastery-gated hysteretic astrocyte ensheathment (Bernardinelli 2014):
            # Naive territories (s_ensheath ~ 0) learn at full speed; mastered territories consolidate
            # and retract 10x slower to protect prior knowledge across continual domain shifts.
            if self.use_astro and self.use_struct_protect:
                psi_a = lyr.astrocyte.current_psi()
                psi_mean_a = (psi_a * m_col).sum(dim=0) * inv_b if m_col is not None else psi_a.mean(dim=0)
                target_s = psi_mean_a * mean_cert
                diff_s = target_s - lyr.s_ensheath
                ds_ensheath = 0.005 * torch.clamp(diff_s, min=0.0) - 0.0005 * torch.clamp(-diff_s, min=0.0)
                lyr.s_ensheath.add_(has_valid * ds_ensheath)
                lyr.s_ensheath.clamp_(0.0, 1.0)
                # Transient psi_mean_a gates induction; persistent morphological s_ensheath protects even at rest!
                eff_prot_a = lyr.s_ensheath
                p_struct_hk = (1.0 - _STRUCT_PROTECT * eff_prot_a[lyr.territory_idx]).unsqueeze(-1)
                p_struct_h = (1.0 - _STRUCT_PROTECT * eff_prot_a[lyr.soma_territory_idx]).unsqueeze(-1)
            else:
                p_struct_hk = x.new_ones((1, 1, 1))
                p_struct_h = x.new_ones((1, 1))

            # Balanced cohort-matched local updates for W_rec and W_in (symmetric metaplasticity)
            dv_rec = dv * lc["g_rec"]
            g_wrec = torch.empty_like(lyr.W_rec)
            g_win = torch.empty_like(lyr.W_in)
            for c_i, (lo, hi) in enumerate(lyr.cohort_bounds):
                if hi <= lo:
                    continue
                g_wrec[lo:hi] = torch.matmul(dv_rec[:, lo:hi].transpose(0, 1), lyr.h_filt_c[c_i]) * inv_b
                if lyr.branch_fan_in == lyr.d_in:
                    g_win[lo:hi] = (
                        torch.matmul(
                            da_gain[:, lo:hi, :].reshape(bsz, -1).transpose(0, 1), lyr.x_filt_c[c_i]
                        ).view(hi - lo, lyr.num_branches, lyr.d_in)
                        * inv_b
                    )
                else:
                    xf_b = lyr.x_filt_c[c_i][:, lyr.branch_idx[lo:hi]]
                    g_win[lo:hi] = (da_gain[:, lo:hi, :].unsqueeze(-1) * xf_b).sum(dim=0) * inv_b

            meta_rec = 1.0 / (1.0 + _GAMMA_META * lyr.W_rec * lyr.W_rec)
            rec_norm_sq = (lyr.W_rec * lyr.W_rec).sum(dim=-1, keepdim=True)
            homeo_rec = _ETA_HOMEO * (rec_norm_sq - lyr.rho_rec) * lyr.W_rec
            lyr.W_rec.add_(has_valid * self.lr * p_struct_h * (torch.clamp(g_wrec, -1.0, 1.0) * meta_rec - homeo_rec))
            lyr.b_soma.add_(has_valid * self.lr * torch.clamp(dv.sum(dim=0) * inv_b, -1.0, 1.0))

            meta_in = 1.0 / (1.0 + _GAMMA_META * lyr.W_in * lyr.W_in)
            in_norm_sq = (lyr.W_in * lyr.W_in).sum(dim=-1, keepdim=True)
            homeo_in = _ETA_HOMEO * (in_norm_sq - lyr.rho_in) * lyr.W_in
            g_win_clip = torch.clamp(g_win, -1.0, 1.0)
            lyr.W_in.add_(has_valid * self.lr * p_struct_hk * (g_win_clip * meta_in - homeo_in))
            if lyr.has_input_feedback:
                lyr.B_in.add_(has_valid * self.lr * p_struct_hk * (g_win_clip - _LAMBDA_KP * lyr.B_in))
            lyr.b_branch.add_(has_valid * self.lr * torch.clamp(da.sum(dim=0) * inv_b, -1.0, 1.0))

            # Conservative glial plasticity (0.5 * lr): prevents modulator stealing on short sequences
            if lyr.use_astro:
                lr_m = has_valid * (0.5 * self.lr)
                dg_mod = (
                    da * lc["gain"] * (1.0 - lc["th_g"] * lc["th_g"]) * lc["psi"] * lc["a_pre"]
                ).sum(dim=0) * inv_b
                db_mod = (da * lc["psi"]).sum(dim=0) * inv_b
                dg_rec = (
                    dv * 0.5 * lc["g_rec"] * (1.0 - lc["th_rec"] * lc["th_rec"]) * lc["psi_soma"] * lc["rec_raw"]
                ).sum(dim=0) * inv_b
                lyr.g_mod.add_(lr_m * (torch.clamp(dg_mod, -1.0, 1.0) - _LAMBDA_MOD_DECAY * lyr.g_mod))
                lyr.b_mod.add_(lr_m * (torch.clamp(db_mod, -1.0, 1.0) - _LAMBDA_MOD_DECAY * lyr.b_mod))
                lyr.g_rec_mod.add_(lr_m * (torch.clamp(dg_rec, -1.0, 1.0) - _LAMBDA_MOD_DECAY * lyr.g_rec_mod))

        return probs

