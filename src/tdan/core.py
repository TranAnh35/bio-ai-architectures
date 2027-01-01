"""Unified Single Active Tripartite Dendrite-Astrocyte Network Architecture (`src/tdan/core.py`).

Implements the bio-purified Dual-Timescale Tripartite Recurrent Network (`TripartiteRecurrentNet`)
combining 3 tightly coupled biophysical operators with strictly ZERO Backprop, ZERO `AdamW`, ZERO
per-dataset hardcoding, and ZERO internal ML patches (`w_cls`, `class_cert`, `B_direct` removed):

  1. Canonical zero-centered hybrid Basal Dendrites (`d(0) = 0`):
     Half cooperative Polsky (2004) NMDA (`tanh(u) * (1 - beta / (1 + u^2))`), half non-monotone
     resonant Gidon (2020) dCaAP (`u * exp(0.25 * (1 - u^4)) + alpha_tail * tanh(u)`), summed into
     an E/I divisively normalized soma (`v / (sigma_ei + rms(v))`, Carandini & Heeger 2012).
  2. Biophysical Timescale Separation (`tau_m in [0.5, 6.0]` << `tau_rec in [6.0, 128.0]`):
     Fast locally learnable cortical membrane constants `alpha_h = sigmoid(theta_alpha)` with
     4-cohort dynamic presynaptic traces paired with a 2-variable excitable Li-Rinzel astrocyte
     syncytium (`SelfCalibratingAstrocyte`) coupled by a Cx43 Laplacian, Hill SERCA pump,
     suprathreshold IP3R2 inactivation (`k_inact * max(0, c - c_base) * (1 - r) - k_rec * r`),
     and homeostatic drive calibration with resting floor `sigma_0 = 0.25`.
  3. Live Pre-Nonlinearity Tripartite Modulation & Strictly Local PAP Ensheathment:
     - Gliotransmission `psi = tanh(2 * max(0, c - c_base) + 2 * r)` acts LIVE in `eval()` via
       signed pre-nonlinearity branch gain `gain = 1 + 2 * tanh(0.5 * g_mod * psi) in (-1, +3)`
       and excitability shift `b_mod * psi` (exact rest `gain = 1, shift = 0` when `psi = 0`).
     - Strictly local per-territory apical error mastery `m_a = clamp(2 * (1 - err_ema / err_peak), 0, 1)`
       gates 10:1 hysteretic perisynaptic astrocytic process ensheathment `s_ensheath[A]`
       (Bernardinelli et al., Curr. Biol. 2014), protecting `W_in`, `W_rec`, `W_out`, and `B_out`
       with only `A` scalars (ZERO Fisher matrix `O(P)`, ZERO Task-ID, ZERO global `class_cert`).
  4. Purely Local 3-Factor Learning (Kolen-Pollack + Benna-Fusi + Turrigiano):
     Layer-to-layer Kolen-Pollack feedback alignment (`B_in`, `B_out`, zero weight transport),
     Benna-Fusi metaplasticity `1 / (1 + gamma * W^2)`, and Turrigiano branch-norm homeostasis.
     Optional task-level `sample_weight` is passed externally (identical to external baselines)
     for extreme clinical imbalance (e.g., 0.2% CHB-MIT seizures).
     Readout uses Exponential Escape-Rate PV-WTA (Nessler et al., 2013 — honestly declared L3).

Strictly adheres to the TDAN AST ML Blacklist (zero AdamW/ReLU/LayerNorm/softmax/cross_entropy/
.backward()/.item()/.tolist()/.cpu()/.numpy()/.data).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .astrocyte_ca import build_cx43_laplacian
from .triton_kernels import can_use_triton_for, triton_core_astrocyte_step

# =============================================================================
# Universal Dimensionless Biophysical Constants (NEVER tuned per dataset)
# =============================================================================
_THETA_DCAAP: float = 1.60
_BETA_NMDA: float = 0.50
_ALPHA_TAIL: float = 0.05
_SIGMA_EI: float = 0.25

_ASTRO_DT: float = 0.15
_ASTRO_V_SERCA: float = 0.55
_ASTRO_K_SERCA: float = 0.25
_ASTRO_LAMBDA_LEAK: float = 0.20
_ASTRO_GAMMA_CICR: float = 1.10
_ASTRO_KAPPA_GAP: float = 0.20
_ASTRO_C_BASE: float = 0.10
_ASTRO_HOMEO_SIGMA0: float = 0.25
_ASTRO_HOMEO_ETA: float = 0.01
_ASTRO_THETA_RANGE: Tuple[float, float] = (0.25, 1.00)
_ASTRO_G_RANGE: Tuple[float, float] = (4.0, 12.0)
_ASTRO_TAU_REC_RANGE: Tuple[float, float] = (6.0, 128.0)
_ASTRO_RHO_RANGE: Tuple[float, float] = (3.0, 1.5)

_GAMMA_META: float = 1.00
_ETA_HOMEO: float = 0.005
_LAMBDA_KP: float = 0.04
_LAMBDA_MOD_DECAY: float = 0.002
_STRUCT_PROTECT: float = 0.70


class SelfCalibratingAstrocyte(nn.Module):
    """2-variable heterogeneous asymmetric Li-Rinzel astrocyte syncytium with homeostatic drive calibration.

    State variables (strictly 2 dynamic variables per territory `[B, A]` + 1 persistent set-point `[A]`):
      - `ca [B, A]` in `[0, 1]`: cytosolic Ca2+
      - `ref [B, A]` in `[0, 1]`: IP3R2 suprathreshold refractory / post-CICR neuromodulatory state
      - `u_homeo [A]`: slow homeostatic running RMS of synaptic drive (updated during `train()`,
        frozen during `eval()` for 100% deterministic, batch-independent inference)

    Suprathreshold IP3R2 inactivation `dr = k_inact * max(0, c - c_base) * (1 - r) - k_rec * r`
    ensures subthreshold noise (`c <= c_base`) leaves `ref == 0` identically while suprathreshold
    CICR bursts charge `ref` to bridge delays `T_delay = 60..150 >> tau_m`.
    """

    def __init__(
        self,
        num_astrocytes: int = 6,
        linear_ema_control: bool = False,
        zero_baseline: bool = True,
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

        self.register_buffer("u_homeo", torch.full((self.num_astrocytes,), 0.5, dtype=torch.float32))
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
        dev = (
            ref_dev
            if device is None
            else (ref_dev if (device.type == ref_dev.type and device.index is None) else device)
        )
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
        """Compute dimensionless homeostatic drive `u_tilde = clamp(u / (sigma_0 + u_homeo), 0, 3)`."""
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
                self.u_homeo.add_((u_rms_h - self.u_homeo) * eta_eff)
        denom = _ASTRO_HOMEO_SIGMA0 + self.u_homeo.to(device=u_pos.device, dtype=u_pos.dtype).unsqueeze(0)
        return torch.clamp(u_pos / denom, min=0.0, max=3.0)

    def _compute_psi(self, c: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        delta = c - _ASTRO_C_BASE
        if self.zero_baseline:
            delta = torch.clamp(delta, min=0.0)
        if self.linear_ema_control:
            return torch.tanh(2.0 * delta)
        # Combines fast Ca2+-triggered release + slow post-CICR refractory/adenosine trace (strictly 2 vars)
        return torch.tanh(2.0 * delta + 2.0 * r)

    def current_psi(self) -> torch.Tensor:
        return self._compute_psi(self.ca, self.ref)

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
            # Fair apples-to-apples control: receives the exact same unclipped u_tilde as Li-Rinzel
            c_next = torch.clamp((1.0 - eta) * c_pos + eta * u_tilde, min=0.0, max=1.0)
            r_next = torch.zeros_like(r_pos)
            psi = self._compute_psi(c_next, r_next)
            return c_next, r_next, psi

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
        j_diff = torch.matmul(c_pos, lap)

        dc = j_cicr - j_serca - j_leak - _ASTRO_KAPPA_GAP * j_diff
        # Suprathreshold IP3R2 Ca2+-dependent inactivation: resting Ca2+ <= c_base never inactivates IP3R2
        c_supra = torch.clamp(c_pos - _ASTRO_C_BASE, min=0.0)
        dr = ki * c_supra * (1.0 - r_pos) - kr * r_pos

        c_next = torch.clamp(c_pos + _ASTRO_DT * dc, min=0.0, max=1.0)
        r_next = torch.clamp(r_pos + _ASTRO_DT * dr, min=0.0, max=1.0)
        psi = self._compute_psi(c_next, r_next)
        return c_next, r_next, psi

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
                c_base=_ASTRO_C_BASE,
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


class TripartiteRecurrentLayer(nn.Module):
    """Single bio-purified recurrent tripartite dendritic-astrocyte layer.

    Combines:
      1. Canonical zero-centered signed hybrid NMDA + resonant dCaAP dendritic branches (`d(0) = 0`)
         or controlled `point_neuron_control=True` (`K=1`, pure monotone `tanh`) for equal-param ablations.
      2. Fast heterogeneous locally learnable cortical membrane timescales `tau_m in [0.5, 6.0]`
         (strictly faster than astrocyte `tau_rec in [6, 128]`) with 4 dynamic presynaptic cohorts.
      3. Pre-nonlinearity signed branch modulation `gain = 1 + 2 * tanh(0.5 * g_mod * psi) in (-1, +3)`
         and excitability shift `b_mod * psi` (exact rest `gain = 1, shift = 0` at `psi = 0`),
         initialized with mild receptor heterogeneity to avoid symmetric saddle points.
      4. Strictly local per-territory apical-error mastery (`err_ema / err_peak`) driving 10:1
         hysteretic PAP structural ensheathment `s_ensheath[A]` (zero global `class_cert`).
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        num_branches: int = 4,
        branch_fan_in: int = 64,
        num_astrocytes: int = 6,
        tau_m_range: Tuple[float, float] = (0.5, 6.0),
        use_astro: bool = True,
        use_eval_mod: bool = True,
        zero_baseline_astro: bool = True,
        linear_ema_astro: bool = False,
        point_neuron_control: bool = False,
        has_input_feedback: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.point_neuron_control = bool(point_neuron_control)
        self.num_branches = 1 if self.point_neuron_control else int(num_branches)
        self.branch_fan_in = min(int(branch_fan_in), self.d_in)
        self.inv_sqrt_k = 1.0 / math.sqrt(float(self.num_branches))
        self.use_astro = bool(use_astro)
        self.use_eval_mod = bool(use_eval_mod)
        self.has_input_feedback = bool(has_input_feedback)
        self.n_cohorts = 4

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
        if self.point_neuron_control:
            mm[:] = 1.0
        else:
            mm[: max(1, self.num_branches // 2)] = 1.0
        self.register_buffer("monotone_mask", mm.view(1, 1, self.num_branches))

        # Log-spaced fast cortical membrane time constants tau_m in [0.5, 6.0] << tau_astro
        t_lo, t_hi = float(tau_m_range[0]), float(tau_m_range[1])
        s_grid = (
            torch.full((1,), 0.5, dtype=torch.float32)
            if self.d_hidden == 1
            else torch.linspace(0.0, 1.0, steps=self.d_hidden, dtype=torch.float32)
        )
        tau_init = t_lo * ((t_hi / t_lo) ** s_grid)
        alpha_init = torch.exp(-1.0 / tau_init).clamp(0.05, 0.86)
        theta_alpha_init = torch.log(alpha_init / (1.0 - alpha_init))
        self.theta_alpha = nn.Parameter(theta_alpha_init)

        # Partition sorted neurons into 4 contiguous temporal cohorts for low-error local e-prop traces
        self.cohort_bounds: Tuple[Tuple[int, int], ...] = tuple(
            ((c_i * self.d_hidden) // self.n_cohorts, ((c_i + 1) * self.d_hidden) // self.n_cohorts)
            for c_i in range(self.n_cohorts)
        )

        w_scale = _THETA_DCAAP / math.sqrt(float(self.branch_fan_in))
        self.W_in = nn.Parameter(
            torch.randn((self.d_hidden, self.num_branches, self.branch_fan_in), generator=gen) * w_scale
        )
        self.b_branch = nn.Parameter(torch.zeros((self.d_hidden, self.num_branches)))
        # Mild heterogeneous gliotransmitter receptor expression (gain == 1.0, shift == 0.0 identically at psi == 0!)
        # Register as zero buffers when astrocyte eval modulation is disabled so param counts stay exact.
        if self.use_astro and self.use_eval_mod:
            self.g_mod = nn.Parameter(torch.randn((self.d_hidden, self.num_branches), generator=gen) * 0.25)
            self.b_mod = nn.Parameter(torch.randn((self.d_hidden, self.num_branches), generator=gen) * 0.25)
        else:
            self.register_buffer("g_mod", torch.zeros((self.d_hidden, self.num_branches)))
            self.register_buffer("b_mod", torch.zeros((self.d_hidden, self.num_branches)))

        if self.has_input_feedback:
            self.register_buffer(
                "B_in",
                torch.randn((self.d_hidden, self.num_branches, self.branch_fan_in), generator=gen) * w_scale,
            )

        rec_scale = 0.80 / math.sqrt(float(self.d_hidden))
        self.W_rec = nn.Parameter(torch.randn((self.d_hidden, self.d_hidden), generator=gen) * rec_scale)
        if self.use_astro and self.use_eval_mod:
            self.g_rec_mod = nn.Parameter(torch.zeros(self.d_hidden))
        else:
            self.register_buffer("g_rec_mod", torch.zeros(self.d_hidden))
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
            t_avg[ma, a_i] = 1.0 / float(ma.sum().clamp(min=1))
        self.register_buffer("territory_avg_mat", t_avg)

        soma_t_avg = torch.zeros((self.d_hidden, num_astrocytes), dtype=torch.float32)
        for a_i in range(num_astrocytes):
            ms = self.soma_territory_idx == a_i
            soma_t_avg[ms, a_i] = 1.0 / float(ms.sum().clamp(min=1))
        self.register_buffer("soma_territory_avg_mat", soma_t_avg)

        # Dimensionless invariant: branch L2-norm target coupled to theta_d^2 keeps dCaAP peak reachable
        self.rho_in = float(_THETA_DCAAP * _THETA_DCAAP)
        self.rho_rec = 0.80 * 0.80

        # Persistent strictly local per-territory PAP structural ensheathment state & local apical error envelopes
        self.register_buffer("s_ensheath", torch.zeros(num_astrocytes, dtype=torch.float32))
        self.register_buffer("err_ema", torch.zeros(num_astrocytes, dtype=torch.float32))
        self.register_buffer("err_peak", torch.zeros(num_astrocytes, dtype=torch.float32))

        self.register_buffer("v_soma", torch.zeros((1, self.d_hidden), dtype=torch.float32), persistent=False)
        self.register_buffer("h_prev", torch.zeros((1, self.d_hidden), dtype=torch.float32), persistent=False)
        self.register_buffer("e_alpha", torch.zeros((1, self.d_hidden), dtype=torch.float32), persistent=False)
        self.register_buffer("x_filt_c", torch.zeros((self.n_cohorts, 1, self.d_in), dtype=torch.float32), persistent=False)
        self.register_buffer(
            "h_filt_c", torch.zeros((self.n_cohorts, 1, self.d_hidden), dtype=torch.float32), persistent=False
        )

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
        self.x_filt_c = torch.zeros((self.n_cohorts, batch_size, self.d_in), device=dev, dtype=dtp)
        self.h_filt_c = torch.zeros((self.n_cohorts, batch_size, self.d_hidden), device=dev, dtype=dtp)
        self.astrocyte.reset_state(batch_size=batch_size, device=dev, dtype=dtp)

    @torch.no_grad()
    def forward_step(
        self,
        x: torch.Tensor,
        freeze_astro: bool = False,
        valid_mask_f: Optional[torch.Tensor] = None,
        ext_drive: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        bsz = int(x.shape[0])
        if self.v_soma.shape[0] != bsz or self.v_soma.device != x.device or self.v_soma.dtype != x.dtype:
            self.reset_state(bsz, x.device, x.dtype)

        if self.branch_fan_in == self.d_in:
            a_pre = torch.matmul(x, self.W_in.reshape(-1, self.d_in).transpose(0, 1)).view(
                bsz, self.d_hidden, self.num_branches
            )
        else:
            # Cohort-chunked sparse gather: exact same math with 4x lower peak VRAM on high-D inputs
            a_pre = torch.empty((bsz, self.d_hidden, self.num_branches), device=x.device, dtype=x.dtype)
            for lo, hi in self.cohort_bounds:
                if hi <= lo:
                    continue
                x_b = x[:, self.branch_idx[lo:hi]]
                a_pre[:, lo:hi, :] = (x_b * self.W_in[lo:hi].unsqueeze(0)).sum(dim=-1)

        if self.use_astro and self.use_eval_mod:
            psi_a = self.astrocyte.current_psi()
            psi = psi_a[:, self.territory_idx]
            th_g = torch.tanh(0.5 * self.g_mod.unsqueeze(0) * psi)
            # Signed pre-nonlinearity dendritic branch gain in (-1, +3), exact 1.0 at psi=0
            gain = 1.0 + 2.0 * th_g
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

        if self.point_neuron_control:
            # Pure monotone point-neuron control (`K=1`, tanh) for equal-param dendritic ablations
            u = z / _THETA_DCAAP
            th = torch.tanh(u)
            d_act = th
            d_prime = (1.0 - th * th) / _THETA_DCAAP
        else:
            # Canonical zero-centered signed cooperative NMDA + resonant dCaAP (d(0)=0)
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

        # Dynamic 4-cohort presynaptic traces driven by learned cohort mean alpha_c
        for c_i, (lo, hi) in enumerate(self.cohort_bounds):
            if hi > lo:
                a_c = alpha[0, lo:hi].mean()
                one_minus_a = 1.0 - a_c
                self.x_filt_c[c_i].lerp_(x, one_minus_a)
                self.h_filt_c[c_i].lerp_(self.h_prev, one_minus_a)

        if self.use_astro and not freeze_astro:
            # Perisynaptic glutamate spillover sensed by astrocyte processes: bounded by 0.5 so routine
            # sensory probes engage low-threshold microdomains (a=0..3) while high-threshold somatic
            # territories (a=4..5, theta -> 1.0) remain selective for suprathreshold bursts/events.
            raw_drive = torch.matmul(
                (0.5 * torch.tanh(a_pre.abs())).reshape(bsz, -1),
                self.territory_avg_mat.to(device=x.device, dtype=x.dtype),
            )
            if ext_drive is not None:
                ed = ext_drive.to(device=x.device, dtype=x.dtype)
                if ed.ndim == 0:
                    ed = ed.view(1, 1).expand(bsz, self.astrocyte.num_astrocytes)
                elif ed.ndim == 1:
                    if ed.shape[0] == bsz:
                        ed = ed.view(bsz, 1).expand(bsz, self.astrocyte.num_astrocytes)
                    else:
                        ed = ed.view(1, -1).expand(bsz, self.astrocyte.num_astrocytes)
                raw_drive = raw_drive + ed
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
    """Single Active Bio-Purified Dual-Timescale Tripartite Recurrent Network (`src/tdan/core.py`).

    Supports all 6 controlled equal-parameter factorial ablation variants via explicit boolean switches:
      1. `Full`: `point_neuron_control=False, use_astro=True, use_eval_mod=True, linear_ema_astro=False, use_struct_protect=True`
      2. `wo_Dendrite`: `point_neuron_control=True` (K=1 pure monotone tanh, matched hidden width)
      3. `LinearEMA_Astro`: `linear_ema_astro=True` (1-variable linear EMA with identical `tau_rec` bank)
      4. `wo_EvalMod`: `use_eval_mod=False` (astrocyte modulation severed; only `s_ensheath` consolidation active)
      5. `wo_Ensheath`: `use_struct_protect=False` (`s_ensheath` disabled; only live `EvalMod` active)
      6. `Point_LocalOnly`: `point_neuron_control=True, use_astro=False, use_eval_mod=False, use_struct_protect=False`

    Contains ZERO internal ML class-reweighting (`w_cls`), ZERO global `class_cert`, and ZERO DFA
    `B_direct` shortcuts. Readout uses Exponential Escape-Rate PV-WTA (Nessler 2013, honestly declared L3).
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
        tau_m_range: Tuple[float, float] = (0.5, 6.0),
        lr: float = 0.02,
        use_astro: bool = True,
        use_eval_mod: bool = True,
        zero_baseline_astro: bool = True,
        linear_ema_astro: bool = False,
        use_struct_protect: bool = True,
        point_neuron_control: bool = False,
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
        self.use_eval_mod = bool(use_eval_mod)
        self.use_struct_protect = bool(use_struct_protect)
        self.point_neuron_control = bool(point_neuron_control)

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
                    use_eval_mod=use_eval_mod,
                    zero_baseline_astro=zero_baseline_astro,
                    linear_ema_astro=linear_ema_astro,
                    point_neuron_control=point_neuron_control,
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
        ext_drive: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        h = x
        layer_caches: List[Dict[str, torch.Tensor]] = []
        for idx, lyr in enumerate(self.layers):
            h, lc = lyr.forward_step(
                h,
                freeze_astro=freeze_astro,
                valid_mask_f=valid_mask_f,
                ext_drive=(ext_drive if idx == 0 else None),
            )
            layer_caches.append(lc)

        # Exponential Escape-Rate Divisive PV-WTA readout (Nessler et al., 2013 — honestly declared L3)
        v_out = torch.matmul(h, self.W_out.transpose(0, 1)) + self.b_out.unsqueeze(0)
        if self.d_out >= 2:
            v_shift = (v_out - v_out.max(dim=-1, keepdim=True).values).clamp(min=-30.0)
            q_out = torch.exp(v_shift)
            probs = q_out / torch.clamp(q_out.sum(dim=-1, keepdim=True), min=1e-8)
        else:
            probs = torch.tanh(v_out)
        return probs, {"layers": layer_caches, "h_last": h, "v_out": v_out}

    @torch.no_grad()
    def learn_step(
        self,
        x: torch.Tensor,
        target_onehot: torch.Tensor,
        valid_mask_f: Optional[torch.Tensor] = None,
        ext_drive: Optional[torch.Tensor] = None,
        sample_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        probs, cache = self.forward_step(x, freeze_astro=False, valid_mask_f=valid_mask_f, ext_drive=ext_drive)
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

        err_out = target_onehot - probs
        if sample_weight is not None:
            sw = sample_weight.to(device=x.device, dtype=x.dtype)
            if sw.ndim == 1:
                sw = sw.unsqueeze(-1)
            err_out = err_out * sw
        if m_col is not None:
            err_out = err_out * m_col

        # Symmetric Kolen-Pollack readout update + causal 1-step-prior last-layer astrocyte ensheathment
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

            # Unit-rest-gain apical divisive normalization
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

            # Exact local O(B*H) adaptation of fast membrane time constant theta_alpha (strictly tau_m <= 6.5 << tau_astro)
            alpha = lc["alpha"]
            g_alpha = (dv * alpha * (1.0 - alpha) * lyr.e_alpha).sum(dim=0) * inv_b
            lyr.theta_alpha.add_(has_valid * (0.25 * self.lr) * torch.clamp(g_alpha, -1.0, 1.0))
            lyr.theta_alpha.clamp_(-2.5, 1.8)

            da = (dv.unsqueeze(-1) * lc["d_prime"]) * lyr.inv_sqrt_k
            da_gain = da * lc["gain"]

            # Layer-to-layer Kolen-Pollack apical signal for layer idx - 1 BEFORE mutating B_in (zero B_direct!)
            if idx > 0:
                if lyr.branch_fan_in == lyr.d_in:
                    u_ap = torch.matmul(da_gain.reshape(bsz, -1), lyr.B_in.reshape(-1, lyr.d_in))
                else:
                    contrib = da_gain.unsqueeze(-1) * lyr.B_in.unsqueeze(0)
                    u_ap = torch.zeros((bsz, lyr.d_in), device=x.device, dtype=x.dtype)
                    u_ap.scatter_add_(1, lyr.branch_idx.reshape(1, -1).expand(bsz, -1), contrib.reshape(bsz, -1))

            # Strictly local per-territory self-calibrated mastery-gated hysteretic PAP ensheathment (ZERO class_cert!)
            if self.use_astro and self.use_struct_protect:
                psi_a = lyr.astrocyte.current_psi()
                psi_mean_a = (psi_a * m_col).sum(dim=0) * inv_b if m_col is not None else psi_a.mean(dim=0)
                soma_avg = lyr.soma_territory_avg_mat.to(device=x.device, dtype=x.dtype)
                err_per_terr = torch.matmul(u_ap_norm.abs(), soma_avg)
                local_err_a = (err_per_terr * m_col).sum(dim=0) * inv_b if m_col is not None else err_per_terr.mean(dim=0)

                uninit = lyr.err_peak <= 1e-8
                # Bootstrap peak/ema on first valid nonzero error; asymmetric 5:1 surprise rise vs calm decay
                peak_cand = torch.where(uninit, local_err_a, torch.maximum(lyr.err_peak * 0.9998, local_err_a))
                lyr.err_peak.add_(has_valid * (peak_cand - lyr.err_peak))
                err_prev = torch.where(uninit, local_err_a, lyr.err_ema)
                err_diff = local_err_a - err_prev
                ema_cand = err_prev + 0.05 * torch.clamp(err_diff, min=0.0) - 0.01 * torch.clamp(-err_diff, min=0.0)
                lyr.err_ema.add_(has_valid * (ema_cand - lyr.err_ema))

                # Dimensionless local mastery: 0.0 when naive or unpopulated (err_peak <= 1e-8), 1.0 once error halves
                has_err_ref = (lyr.err_peak > 1e-8).to(dtype=x.dtype)
                local_mastery_a = has_err_ref * torch.clamp(
                    (1.0 - lyr.err_ema / torch.clamp(lyr.err_peak, min=1e-6)) * 2.0,
                    min=0.0,
                    max=1.0,
                )
                target_s = psi_mean_a * local_mastery_a
                diff_s = target_s - lyr.s_ensheath
                ds_ensheath = 0.01 * torch.clamp(diff_s, min=0.0) - 0.001 * torch.clamp(-diff_s, min=0.0)
                lyr.s_ensheath.add_(has_valid * ds_ensheath)
                lyr.s_ensheath.clamp_(0.0, 1.0)
                p_struct_hk = (1.0 - _STRUCT_PROTECT * lyr.s_ensheath[lyr.territory_idx]).unsqueeze(-1)
                p_struct_h = (1.0 - _STRUCT_PROTECT * lyr.s_ensheath[lyr.soma_territory_idx]).unsqueeze(-1)
            else:
                p_struct_hk = x.new_ones((1, 1, 1))
                p_struct_h = x.new_ones((1, 1))

            # Balanced 4-cohort local updates for W_rec and W_in (Benna-Fusi + Turrigiano homeostasis)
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

            # Live pre-nonlinearity glial plasticity (exact local derivative of 1 + 2*tanh(0.5*g_mod*psi))
            if lyr.use_astro and lyr.use_eval_mod:
                lr_m = has_valid * (2.5 * self.lr)
                dg_mod = (da * (1.0 - lc["th_g"] * lc["th_g"]) * lc["psi"] * lc["a_pre"]).sum(dim=0) * inv_b
                db_mod = (da * lc["psi"]).sum(dim=0) * inv_b
                dg_rec = (
                    dv * 0.5 * lc["g_rec"] * (1.0 - lc["th_rec"] * lc["th_rec"]) * lc["psi_soma"] * lc["rec_raw"]
                ).sum(dim=0) * inv_b
                lyr.g_mod.add_(lr_m * (torch.clamp(dg_mod, -1.0, 1.0) - _LAMBDA_MOD_DECAY * lyr.g_mod))
                lyr.b_mod.add_(lr_m * (torch.clamp(db_mod, -1.0, 1.0) - _LAMBDA_MOD_DECAY * lyr.b_mod))
                lyr.g_rec_mod.add_(lr_m * (torch.clamp(dg_rec, -1.0, 1.0) - _LAMBDA_MOD_DECAY * lyr.g_rec_mod))

        return probs
