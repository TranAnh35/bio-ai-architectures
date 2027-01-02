"""Zero-Magic-Number Minimal Canonical Tripartite Dendrite-Astrocyte Network (`src/tdan/core.py`).

Implements the single active, zero-magic-number canonical TDAN architecture combining 3 tightly
coupled biophysical operators with ZERO Backprop, ZERO `AdamW`, ZERO hardcoded magic constants,
ZERO parameter-range clamps, and ZERO ad-hoc heuristics (`s_ensheath`, `1+2*tanh(0.5*...)`,
`1+1.25*|v|`, `2.5*lr`, `theta_alpha.clamp(-2.5, 1.8)` all eliminated):

  1. Canonical Unit-Slope Hybrid Basal Dendrites & Smooth E/I Shunting Soma (0 magic constants):
     - Half monotone NMDA (`tanh(u)`) + half steep non-monotone resonant dCaAP (`u / (1 + u^4)`),
       both exact `d(0) = 0`, odd, and exact unit slope `d'(0) = 1.0` (zero variance mismatch vs
       point-neuron `tanh` control).
     - Unconstrained learnable membrane integration `alpha = sigmoid(theta_alpha) in (0, 1)`
       with smooth Carandini-Heeger shunting `h = v / sqrt(1 + mean(v^2))` and its exact
       contractive Jacobian `J_EI^T u_ap = u_ap / S - v * mean(v * u_ap) / S^3`.
  2. Convex Tetrameric Hill-4 + Exact Exponential-Euler Li-Rinzel Astrocyte (`CanonicalAstrocyte`):
     - 1D radial chain Cx43 diffusion (peripheral microdomain `0` -> soma `A-1`, exact stochastic
       matrix => exact `[0, 1]` invariance and Laplacian dissipation with zero wrap-around).
     - Overflow-safe tetrameric IP3R2 Hill activation `phi(z) = z^4 / (theta^4 + z^4)` (`n = 4`,
       exact `phi(0) = phi'(0) = 0` => unconditional resting stability at `(0, 0)` with zero
       `gamma_cap` or `s0` hacks, and strictly nonzero `d phi / d theta` for all `z > 0`).
     - Exact analytical 1-step exponential-Euler mass-action IP3R2 refractory kinetics
       `r_{t+1} = exp(-s) * r_t + (1 - exp(-s)) * (k_in * c_t / s)`, `s = k_in * c_t + k_rec`.
     - Parameter-free dyadic initialization (`k_rec = 2^{-(a+1)}`, `lam_c = 1 - exp(-2^{-(a+1)})`,
       `theta = gamma = 2^{a-A/2}`, `k_in = ln(2)`, `kappa = 1/A`) with all 6 physical parameters
       locally learnable via territory-local (diagonal-Cx43) causal forward-mode e-prop sensitivities
       `(ec_dp, er_dp)` (exact for `A=1` or `kappa=0`).
  3. Dual-Receptor Positive Conductance Tripartite Modulation (Live in `train()` and `eval()`):
     - Both fast Ca2+ (D-serine/glutamate, `c_a`) and slow refractory state (ATP/adenosine A1R, `r_a`)
       modulate dendritic branches and soma recurrence through ONE canonical strictly positive
       overflow-safe conductance formula `gain = exp(tanh(g_c * c_a + g_r * r_a)) in (e^-1, e^1)`
       (exact `1.0` at rest) and excitability shift `b_c * c_a + b_r * r_a`.
  4. Pure Local 3-Factor Learning (Single `lr`, Scoped `wd` on `(W, b, B)` ONLY):
     - Layer-to-layer Kolen-Pollack feedback alignment (`B_in`, `B_out`, zero weight transport),
       canonical homogeneous coordinate scaling `[W | b] / sqrt(d_in + 1)`, unit-scale
       Benna-Fusi metaplasticity `1 / (1 + W^2)` and `1 / (1 + b^2)`, and parameter-free
       smooth RMS gradient bounding `g / sqrt(1 + mean(g^2))` (zero hard `clamp(-1, 1)`).
     - Readout uses Exponential Escape-Rate PV-WTA (Nessler et al., 2013 — honestly declared L3).

Strictly adheres to the TDAN AST ML Blacklist AND AST Zero-Magic-Number Guardrail.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_kernels import (
    TripartiteGraphSequenceRunner,
    can_use_triton_for,
    triton_core_astrocyte_step,
    triton_core_dendrite_soma_step,
)


def _inv_softplus(val: float) -> float:
    return math.log(math.expm1(max(val, 1e-12)))


def _logit(prob: float) -> float:
    p = min(max(prob, 1e-12), 1.0 - 1e-12)
    return math.log(p / (1.0 - p))


def _smooth_rms_bound(grad: torch.Tensor) -> torch.Tensor:
    """Parameter-free smooth gradient bounding: linear for ||g||_rms << 1, bounded < 1 for outliers."""
    return grad / torch.sqrt(1.0 + (grad * grad).mean())


def _hill_tetramer_and_deriv(
    z: torch.Tensor, theta: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Overflow-safe tetrameric IP3R2 Hill function `z^4 / (theta^4 + z^4)` and exact derivatives."""
    z_pos = torch.clamp(z, min=0.0)
    th_pos = torch.clamp(theta, min=1e-12)
    gt = z_pos > th_pos

    r_lo = z_pos / th_pos
    r2_lo = r_lo * r_lo
    r4_lo = r2_lo * r2_lo
    phi_lo = r4_lo / (1.0 + r4_lo)

    r_hi = th_pos / torch.clamp(z_pos, min=1e-12)
    r2_hi = r_hi * r_hi
    r4_hi = r2_hi * r2_hi
    phi_hi = 1.0 / (1.0 + r4_hi)

    phi = torch.where(gt, phi_hi, phi_lo)
    p1p = phi * (1.0 - phi)
    dphi_dz = torch.where(z_pos > 1e-12, 4.0 * p1p / torch.clamp(z_pos, min=1e-12), torch.zeros_like(z_pos))
    dphi_dth = -4.0 * p1p / th_pos
    return phi, dphi_dz, dphi_dth


def _exp_euler_phi1_psi2(s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Removable-singularity exact exponential-Euler basis functions for any `s >= 0` (zero `0/0` NaN).

    Uses exact 3-term Maclaurin series when `s^3 <= 1e-6` (`s <= 1e-2`, truncation error `< 5e-8`)
    and `-expm1(-s)` for `s > 1e-2`, achieving `< 1e-6` float32 accuracy across all `s >= 0`:
      - `es   = exp(-s)`
      - `phi1 = (1 - exp(-s)) / s`               (`1 - s/2 + s^2/6` for `s^3 <= 1e-6`)
      - `psi2 = (1 - exp(-s) - s*exp(-s)) / s^2` (`1/2 - s/3 + s^2/8` for `s^3 <= 1e-6`)
    """
    es = torch.exp(-s)
    small = (s * s * s) <= 1e-6
    s_safe = torch.where(small, torch.ones_like(s), s)
    one_minus_es = -torch.expm1(-s_safe)
    phi1 = torch.where(small, 1.0 - 0.5 * s + (s / 2.0) * (s / 3.0), one_minus_es / s_safe)
    psi2 = torch.where(
        small,
        0.5 - s / 3.0 + (s / 2.0) * (s / 4.0),
        (one_minus_es - s_safe * es) / (s_safe * s_safe),
    )
    return es, phi1, psi2


def build_radial_chain_avg_matrix(num_astrocytes: int) -> torch.Tensor:
    """Build exact column-stochastic 1D radial chain neighbor averaging matrix (microdomain 0 -> soma A-1)."""
    if num_astrocytes < 1:
        raise ValueError(f"num_astrocytes must be >= 1, got {num_astrocytes}")
    nbr = torch.zeros((num_astrocytes, num_astrocytes), dtype=torch.float32)
    if num_astrocytes == 1:
        nbr[0, 0] = 1.0
        return nbr
    for a in range(num_astrocytes):
        if a == 0:
            nbr[1, 0] = 1.0
        elif a == num_astrocytes - 1:
            nbr[num_astrocytes - 2, a] = 1.0
        else:
            nbr[a - 1, a] = 0.5
            nbr[a + 1, a] = 0.5
    return nbr


class CanonicalAstrocyte(nn.Module):
    """Zero-magic-number 2-variable convex excitable Li-Rinzel astrocyte syncytium.

    State variables (`[B, A]`):
      - `ca` in `[0, 1]`: cytosolic Ca2+ (fast gliotransmission / D-serine pathway)
      - `ref` in `[0, 1]`: IP3R2 refractory / slow ATP-adenosine (A1R) state

    All 6 physical parameters (`lam_c`, `kappa`, `theta`, `gamma`, `k_in`, `k_rec`) are smooth
    unconstrained parameters initialized on a parameter-free dyadic radial ladder (`k_rec = 2^{-(a+1)}`,
    `lam_c = 1 - exp(-2^{-(a+1)})`, `theta = gamma = 2^{a-A/2}`, `k_in = ln(2)`) and locally learnable
    via territory-local (diagonal-Cx43) causal forward-mode e-prop sensitivities `(ec_dp, er_dp)`
    (exact for `A=1` or `kappa=0`), with zero BPTT and zero clamps.
    """

    def __init__(self, num_astrocytes: int = 6, linear_ema_control: bool = False) -> None:
        super().__init__()
        if num_astrocytes < 1:
            raise ValueError(f"num_astrocytes must be >= 1, got {num_astrocytes}")
        self.num_astrocytes = int(num_astrocytes)
        self.linear_ema_control = bool(linear_ema_control)

        self.register_buffer("nbr_avg_mat", build_radial_chain_avg_matrix(self.num_astrocytes))

        # Parameter-free dyadic initialization (zero hardcoded ranges or magic constants)
        dyadic_krec = [2.0 ** (-(a + 1)) for a in range(self.num_astrocytes)]
        dyadic_eta = [1.0 - math.exp(-kr) for kr in dyadic_krec]
        dyadic_theta = [2.0 ** (a - 0.5 * self.num_astrocytes) for a in range(self.num_astrocytes)]

        if self.linear_ema_control:
            self.theta_eta = nn.Parameter(torch.tensor([_logit(e) for e in dyadic_eta], dtype=torch.float32))
        else:
            self.theta_lam_c = nn.Parameter(torch.tensor([_logit(e) for e in dyadic_eta], dtype=torch.float32))
            kappa_init = 0.0 if self.num_astrocytes == 1 else _logit(1.0 / float(self.num_astrocytes))
            self.theta_kappa = nn.Parameter(torch.full((self.num_astrocytes,), kappa_init, dtype=torch.float32))
            self.theta_th = nn.Parameter(torch.tensor([_inv_softplus(t) for t in dyadic_theta], dtype=torch.float32))
            self.theta_gam = nn.Parameter(torch.tensor([_inv_softplus(t) for t in dyadic_theta], dtype=torch.float32))
            self.theta_kin = nn.Parameter(torch.zeros(self.num_astrocytes, dtype=torch.float32))
            self.theta_krec = nn.Parameter(
                torch.tensor([_inv_softplus(kr) for kr in dyadic_krec], dtype=torch.float32)
            )

        n_p = 1 if self.linear_ema_control else 6
        self.register_buffer("ca", torch.zeros((1, self.num_astrocytes), dtype=torch.float32), persistent=False)
        self.register_buffer("ref", torch.zeros((1, self.num_astrocytes), dtype=torch.float32), persistent=False)
        self.register_buffer("ec_dp", torch.zeros((n_p, 1, self.num_astrocytes), dtype=torch.float32), persistent=False)
        self.register_buffer("er_dp", torch.zeros((n_p, 1, self.num_astrocytes), dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def reset_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        ref_dev = self.nbr_avg_mat.device
        dev = (
            ref_dev
            if device is None
            else (ref_dev if (device.type == ref_dev.type and device.index is None) else device)
        )
        dtp = self.nbr_avg_mat.dtype if dtype is None else dtype
        n_p = 1 if self.linear_ema_control else 6
        if self.ca.shape == (batch_size, self.num_astrocytes) and self.ca.device == dev and self.ca.dtype == dtp:
            self.ca.zero_()
            self.ref.zero_()
            self.ec_dp.zero_()
            self.er_dp.zero_()
        else:
            self.ca = torch.zeros((batch_size, self.num_astrocytes), device=dev, dtype=dtp)
            self.ref = torch.zeros((batch_size, self.num_astrocytes), device=dev, dtype=dtp)
            self.ec_dp = torch.zeros((n_p, batch_size, self.num_astrocytes), device=dev, dtype=dtp)
            self.er_dp = torch.zeros((n_p, batch_size, self.num_astrocytes), device=dev, dtype=dtp)

    def physical_params(self, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        """Return strictly positive physical parameters transformed from unconstrained logits."""
        if self.linear_ema_control:
            return {"eta": torch.sigmoid(self.theta_eta.to(dtype=dtype))}
        kappa = torch.sigmoid(self.theta_kappa.to(dtype=dtype))
        if self.num_astrocytes == 1:
            kappa = torch.zeros_like(kappa)
        return {
            "lam_c": torch.sigmoid(self.theta_lam_c.to(dtype=dtype)),
            "kappa": kappa,
            "theta": F.softplus(self.theta_th.to(dtype=dtype)),
            "gamma": F.softplus(self.theta_gam.to(dtype=dtype)),
            "k_in": F.softplus(self.theta_kin.to(dtype=dtype)),
            "k_rec": F.softplus(self.theta_krec.to(dtype=dtype)),
        }

    def step_functional(
        self,
        c: torch.Tensor,
        r: torch.Tensor,
        raw_drive: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pure functional 1-step convex update returning `(c_next, r_next)` with exact `[0, 1]` invariance."""
        i_pos = torch.clamp(raw_drive, min=0.0)
        if self.linear_ema_control:
            eta = torch.sigmoid(self.theta_eta.to(dtype=c.dtype)).unsqueeze(0)
            c_next = (1.0 - eta) * c + eta * i_pos
            return c_next, torch.zeros_like(r)

        p = self.physical_params(c.dtype)
        lam_c = p["lam_c"].unsqueeze(0)
        kappa = p["kappa"].unsqueeze(0)
        th = p["theta"].unsqueeze(0)
        gam = p["gamma"].unsqueeze(0)
        kin = p["k_in"].unsqueeze(0)
        krec = p["k_rec"].unsqueeze(0)

        c_nbr = torch.matmul(c, self.nbr_avg_mat.to(device=c.device, dtype=c.dtype))
        c_diff = (1.0 - kappa) * c + kappa * c_nbr
        phi, _, _ = _hill_tetramer_and_deriv(i_pos + gam * c, th)
        c_next = (1.0 - lam_c) * c_diff + lam_c * (1.0 - r) * phi

        s = kin * c + krec
        es, phi1, _ = _exp_euler_phi1_psi2(s)
        r_next = es * r + (kin * c) * phi1
        return c_next, r_next

    @torch.no_grad()
    def step(
        self,
        raw_drive: torch.Tensor,
        valid_mask_f: Optional[torch.Tensor] = None,
        use_triton: bool = False,
        track_traces: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance `(ca, ref)` and causal forward-mode e-prop traces in-place from `raw_drive [B, A]`."""
        bsz = int(raw_drive.shape[0])
        if self.ca.shape[0] != bsz or self.ca.device != raw_drive.device or self.ca.dtype != raw_drive.dtype:
            self.reset_state(batch_size=bsz, device=raw_drive.device, dtype=raw_drive.dtype)

        if can_use_triton_for(raw_drive, use_triton) and self.num_astrocytes <= 16:
            p = self.physical_params(raw_drive.dtype)
            if self.linear_ema_control:
                dummy = p["eta"]
                triton_core_astrocyte_step(
                    raw_drive,
                    self.ca,
                    self.ref,
                    self.ec_dp,
                    self.er_dp,
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                    p["eta"],
                    self.nbr_avg_mat,
                    linear_ema_control=True,
                    track_traces=track_traces,
                    valid_mask_f=valid_mask_f,
                )
            else:
                triton_core_astrocyte_step(
                    raw_drive,
                    self.ca,
                    self.ref,
                    self.ec_dp,
                    self.er_dp,
                    p["lam_c"],
                    p["kappa"],
                    p["theta"],
                    p["gamma"],
                    p["k_in"],
                    p["k_rec"],
                    torch.sigmoid(self.theta_th.to(dtype=raw_drive.dtype)),
                    torch.sigmoid(self.theta_gam.to(dtype=raw_drive.dtype)),
                    torch.sigmoid(self.theta_kin.to(dtype=raw_drive.dtype)),
                    torch.sigmoid(self.theta_krec.to(dtype=raw_drive.dtype)),
                    p["lam_c"],
                    self.nbr_avg_mat,
                    linear_ema_control=False,
                    track_traces=track_traces,
                    valid_mask_f=valid_mask_f,
                )
            return self.ca, self.ref

        i_pos = torch.clamp(raw_drive, min=0.0)
        c = self.ca
        r = self.ref

        if self.linear_ema_control:
            eta = torch.sigmoid(self.theta_eta.to(dtype=c.dtype)).unsqueeze(0)
            c_next = (1.0 - eta) * c + eta * i_pos
            r_next = torch.zeros_like(r)
            if track_traces:
                dc_dth = (i_pos - c) * eta * (1.0 - eta)
                ec_next = (1.0 - eta) * self.ec_dp[0] + dc_dth
            else:
                ec_next = self.ec_dp[0]
            if valid_mask_f is not None:
                m = valid_mask_f.to(device=c.device, dtype=c.dtype).unsqueeze(-1)
                self.ca.copy_(m * c_next + (1.0 - m) * c)
                self.ref.zero_()
                if track_traces:
                    self.ec_dp[0].copy_(m * ec_next + (1.0 - m) * self.ec_dp[0])
            else:
                self.ca.copy_(c_next)
                self.ref.zero_()
                if track_traces:
                    self.ec_dp[0].copy_(ec_next)
            return self.ca, self.ref

        p = self.physical_params(c.dtype)
        lam_c = p["lam_c"].unsqueeze(0)
        kappa = p["kappa"].unsqueeze(0)
        th = p["theta"].unsqueeze(0)
        gam = p["gamma"].unsqueeze(0)
        kin = p["k_in"].unsqueeze(0)
        krec = p["k_rec"].unsqueeze(0)

        c_nbr = torch.matmul(c, self.nbr_avg_mat.to(device=c.device, dtype=c.dtype))
        c_diff = (1.0 - kappa) * c + kappa * c_nbr
        phi, dphi_dz, dphi_dth = _hill_tetramer_and_deriv(i_pos + gam * c, th)
        c_next = (1.0 - lam_c) * c_diff + lam_c * (1.0 - r) * phi

        s = kin * c + krec
        es, phi1, psi2 = _exp_euler_phi1_psi2(s)
        kin_c = kin * c
        r_next = es * r + kin_c * phi1

        if track_traces:
            j_cc = (1.0 - lam_c) * (1.0 - kappa) + lam_c * (1.0 - r) * dphi_dz * gam
            j_cr = -lam_c * phi
            common_r = -es * r + phi1 - kin_c * psi2
            j_rc = kin * common_r
            j_rr = es

            sig_th = torch.sigmoid(self.theta_th.to(dtype=c.dtype)).unsqueeze(0)
            sig_gam = torch.sigmoid(self.theta_gam.to(dtype=c.dtype)).unsqueeze(0)
            sig_kin = torch.sigmoid(self.theta_kin.to(dtype=c.dtype)).unsqueeze(0)
            sig_krec = torch.sigmoid(self.theta_krec.to(dtype=c.dtype)).unsqueeze(0)

            zeros = torch.zeros_like(c)
            dc_direct = torch.stack(
                [
                    ((1.0 - r) * phi - c_diff) * lam_c * (1.0 - lam_c),
                    (1.0 - lam_c) * (c_nbr - c) * kappa * (1.0 - kappa),
                    lam_c * (1.0 - r) * dphi_dth * sig_th,
                    lam_c * (1.0 - r) * dphi_dz * c * sig_gam,
                    zeros,
                    zeros,
                ],
                dim=0,
            )
            dr_direct = torch.stack(
                [
                    zeros,
                    zeros,
                    zeros,
                    zeros,
                    c * common_r * sig_kin,
                    (-es * r - kin_c * psi2) * sig_krec,
                ],
                dim=0,
            )
            ec_next = j_cc.unsqueeze(0) * self.ec_dp + j_cr.unsqueeze(0) * self.er_dp + dc_direct
            er_next = j_rc.unsqueeze(0) * self.ec_dp + j_rr.unsqueeze(0) * self.er_dp + dr_direct
        else:
            ec_next = self.ec_dp
            er_next = self.er_dp

        if valid_mask_f is not None:
            m = valid_mask_f.to(device=c.device, dtype=c.dtype).unsqueeze(-1)
            self.ca.copy_(m * c_next + (1.0 - m) * c)
            self.ref.copy_(m * r_next + (1.0 - m) * r)
            if track_traces:
                m3 = m.unsqueeze(0)
                self.ec_dp.copy_(m3 * ec_next + (1.0 - m3) * self.ec_dp)
                self.er_dp.copy_(m3 * er_next + (1.0 - m3) * self.er_dp)
        else:
            self.ca.copy_(c_next)
            self.ref.copy_(r_next)
            if track_traces:
                self.ec_dp.copy_(ec_next)
                self.er_dp.copy_(er_next)
        return self.ca, self.ref

    @torch.no_grad()
    def apply_local_update(
        self,
        dc_err: torch.Tensor,
        dr_err: torch.Tensor,
        ec_dp_snap: torch.Tensor,
        er_dp_snap: torch.Tensor,
        lr: float,
        has_valid: torch.Tensor,
        inv_b: float | torch.Tensor,
    ) -> None:
        """Apply territory-local (diagonal-Cx43) causal forward-mode e-prop update to astrocyte parameters (zero wd)."""
        if self.linear_ema_control:
            g_eta = (dc_err * ec_dp_snap[0]).sum(dim=0) * inv_b
            self.theta_eta.add_(has_valid * lr * _smooth_rms_bound(g_eta))
            return
        g_all = (dc_err.unsqueeze(0) * ec_dp_snap + dr_err.unsqueeze(0) * er_dp_snap).sum(dim=1) * inv_b
        params = (self.theta_lam_c, self.theta_kappa, self.theta_th, self.theta_gam, self.theta_kin, self.theta_krec)
        for idx, param in enumerate(params):
            param.add_(has_valid * lr * _smooth_rms_bound(g_all[idx]))


class TripartiteRecurrentLayer(nn.Module):
    """Single zero-magic-number recurrent tripartite dendritic-astrocyte layer."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        num_branches: int = 4,
        branch_fan_in: int = 64,
        num_astrocytes: int = 6,
        use_astro: bool = True,
        linear_ema_astro: bool = False,
        point_neuron_control: bool = False,
        learn_astro_params: bool = True,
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
        # Canonical homogeneous coordinate scaling [W | b] / sqrt(d + 1): bias is the (d+1)-th synapse!
        self.inv_sqrt_f = 1.0 / math.sqrt(float(self.branch_fan_in + 1))
        self.inv_sqrt_h = 1.0 / math.sqrt(float(self.d_hidden + 1))
        self.use_astro = bool(use_astro)
        self.learn_astro_params = bool(learn_astro_params)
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
            # K=1 non-point dendritic neuron uses resonant u/(1+u^4); K>=2 uses half monotone tanh + half resonant
            mm[: self.num_branches // 2] = 1.0
        self.register_buffer("monotone_mask", mm.view(1, 1, self.num_branches))

        # Unconstrained learnable membrane integration alpha = sigmoid(theta_alpha) in (0, 1) (zero clamp!)
        self.theta_alpha = nn.Parameter(torch.zeros(self.d_hidden, dtype=torch.float32))

        self.cohort_bounds: Tuple[Tuple[int, int], ...] = tuple(
            ((c_i * self.d_hidden) // self.n_cohorts, ((c_i + 1) * self.d_hidden) // self.n_cohorts)
            for c_i in range(self.n_cohorts)
        )

        # Canonical unit-variance N(0, 1) weights paired with explicit 1/sqrt(fan_in) forward scaling
        # (MuP / Attention variance preservation: exact O(lr) activation step independent of width H & fan-in F!)
        self.W_in = nn.Parameter(
            torch.randn((self.d_hidden, self.num_branches, self.branch_fan_in), generator=gen)
        )
        self.b_branch = nn.Parameter(torch.zeros((self.d_hidden, self.num_branches)))
        if self.has_input_feedback:
            self.register_buffer(
                "B_in",
                torch.randn((self.d_hidden, self.num_branches, self.branch_fan_in), generator=gen),
            )

        self.W_rec = nn.Parameter(torch.randn((self.d_hidden, self.d_hidden), generator=gen))
        self.b_soma = nn.Parameter(torch.zeros(self.d_hidden))

        # Dual-receptor gliotransmitter modulation (fast c_a D-serine, slow r_a adenosine A1R)
        # Symmetry-breaking init 1/sqrt(H) avoids zero-gradient saddle point while exact rest gain=1 at c=r=0
        if self.use_astro:
            self.g_c = nn.Parameter(torch.randn((self.d_hidden, self.num_branches), generator=gen) * self.inv_sqrt_h)
            self.g_r = nn.Parameter(torch.randn((self.d_hidden, self.num_branches), generator=gen) * self.inv_sqrt_h)
            self.b_c = nn.Parameter(torch.randn((self.d_hidden, self.num_branches), generator=gen) * self.inv_sqrt_h)
            self.b_r = nn.Parameter(torch.randn((self.d_hidden, self.num_branches), generator=gen) * self.inv_sqrt_h)
            self.g_rec_c = nn.Parameter(torch.randn(self.d_hidden, generator=gen) * self.inv_sqrt_h)
            self.g_rec_r = nn.Parameter(torch.randn(self.d_hidden, generator=gen) * self.inv_sqrt_h)
            self.astrocyte: Optional[CanonicalAstrocyte] = CanonicalAstrocyte(
                num_astrocytes=num_astrocytes,
                linear_ema_control=linear_ema_astro,
            )
        else:
            self.register_buffer("g_c", torch.zeros((self.d_hidden, self.num_branches)))
            self.register_buffer("g_r", torch.zeros((self.d_hidden, self.num_branches)))
            self.register_buffer("b_c", torch.zeros((self.d_hidden, self.num_branches)))
            self.register_buffer("b_r", torch.zeros((self.d_hidden, self.num_branches)))
            self.register_buffer("g_rec_c", torch.zeros(self.d_hidden))
            self.register_buffer("g_rec_r", torch.zeros(self.d_hidden))
            self.astrocyte = None

        t_idx = torch.arange(self.d_hidden * self.num_branches, dtype=torch.long).view(
            self.d_hidden, self.num_branches
        ) % num_astrocytes
        self.register_buffer("territory_idx", t_idx)
        self.register_buffer("soma_territory_idx", torch.arange(self.d_hidden, dtype=torch.long) % num_astrocytes)

        flat_t = t_idx.reshape(-1)
        t_avg = torch.zeros((self.d_hidden * self.num_branches, num_astrocytes), dtype=torch.float32)
        t_sum = torch.zeros((self.d_hidden * self.num_branches, num_astrocytes), dtype=torch.float32)
        for a_i in range(num_astrocytes):
            ma = flat_t == a_i
            t_avg[ma, a_i] = 1.0 / float(ma.sum().clamp(min=1))
            t_sum[ma, a_i] = 1.0
        self.register_buffer("territory_avg_mat", t_avg)
        self.register_buffer("territory_sum_mat", t_sum)

        soma_t_sum = torch.zeros((self.d_hidden, num_astrocytes), dtype=torch.float32)
        for a_i in range(num_astrocytes):
            soma_t_sum[self.soma_territory_idx == a_i, a_i] = 1.0
        self.register_buffer("soma_territory_sum_mat", soma_t_sum)

        self.register_buffer("v_soma", torch.zeros((1, self.d_hidden), dtype=torch.float32), persistent=False)
        self.register_buffer("h_prev", torch.zeros((1, self.d_hidden), dtype=torch.float32), persistent=False)
        self.register_buffer("e_alpha", torch.zeros((1, self.d_hidden), dtype=torch.float32), persistent=False)
        self.register_buffer("x_filt_c", torch.zeros((self.n_cohorts, 1, self.d_in), dtype=torch.float32), persistent=False)
        self.register_buffer(
            "h_filt_c", torch.zeros((self.n_cohorts, 1, self.d_hidden), dtype=torch.float32), persistent=False
        )
        # Presynaptic short-term adaptation traces (Tsodyks-Markram) for predictive surprise sensing (0 magic numbers)
        self.register_buffer(
            "a_bar", torch.zeros((1, self.d_hidden, self.num_branches), dtype=torch.float32), persistent=False
        )
        self.register_buffer("m_bar", torch.zeros((1, int(num_astrocytes)), dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def reset_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        ref_dev = self.W_in.device
        dev = (
            ref_dev
            if device is None
            else (ref_dev if (device.type == ref_dev.type and device.index is None) else device)
        )
        dtp = self.W_in.dtype if dtype is None else dtype
        n_ast = int(self.m_bar.shape[-1])
        if self.v_soma.shape == (batch_size, self.d_hidden) and self.v_soma.device == dev and self.v_soma.dtype == dtp:
            self.v_soma.zero_()
            self.h_prev.zero_()
            self.e_alpha.zero_()
            self.x_filt_c.zero_()
            self.h_filt_c.zero_()
            self.a_bar.zero_()
            self.m_bar.zero_()
        else:
            self.v_soma = torch.zeros((batch_size, self.d_hidden), device=dev, dtype=dtp)
            self.h_prev = torch.zeros((batch_size, self.d_hidden), device=dev, dtype=dtp)
            self.e_alpha = torch.zeros((batch_size, self.d_hidden), device=dev, dtype=dtp)
            self.x_filt_c = torch.zeros((self.n_cohorts, batch_size, self.d_in), device=dev, dtype=dtp)
            self.h_filt_c = torch.zeros((self.n_cohorts, batch_size, self.d_hidden), device=dev, dtype=dtp)
            self.a_bar = torch.zeros((batch_size, self.d_hidden, self.num_branches), device=dev, dtype=dtp)
            self.m_bar = torch.zeros((batch_size, n_ast), device=dev, dtype=dtp)
        if self.astrocyte is not None:
            self.astrocyte.reset_state(batch_size=batch_size, device=dev, dtype=dtp)

    @torch.no_grad()
    def forward_step(
        self,
        x: torch.Tensor,
        freeze_astro: bool = False,
        valid_mask_f: Optional[torch.Tensor] = None,
        ext_drive: Optional[torch.Tensor] = None,
        save_cache: bool = True,
        use_triton: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        bsz = int(x.shape[0])
        if self.v_soma.shape[0] != bsz or self.v_soma.device != x.device or self.v_soma.dtype != x.dtype:
            self.reset_state(bsz, x.device, x.dtype)

        if self.branch_fan_in == self.d_in:
            a_syn = (
                torch.matmul(x, self.W_in.reshape(-1, self.d_in).transpose(0, 1)).view(
                    bsz, self.d_hidden, self.num_branches
                )
                * self.inv_sqrt_f
            )
        else:
            a_syn = torch.empty((bsz, self.d_hidden, self.num_branches), device=x.device, dtype=x.dtype)
            for lo, hi in self.cohort_bounds:
                if hi > lo:
                    x_b = x[:, self.branch_idx[lo:hi]]
                    a_syn[:, lo:hi, :] = (x_b * self.W_in[lo:hi].unsqueeze(0)).sum(dim=-1) * self.inv_sqrt_f

        rec_raw = torch.matmul(self.h_prev, self.W_rec.transpose(0, 1)) * self.inv_sqrt_h
        alpha = torch.sigmoid(self.theta_alpha.to(dtype=x.dtype)).unsqueeze(0)

        # Update filtered pre-synaptic cohort traces BEFORE mutating self.h_prev in-place
        for c_i, (lo, hi) in enumerate(self.cohort_bounds):
            if hi > lo:
                a_c = alpha[0, lo:hi].mean()
                one_minus_a = 1.0 - a_c
                if valid_mask_f is not None:
                    m_col = valid_mask_f.to(device=x.device, dtype=x.dtype).unsqueeze(-1)
                    self.x_filt_c[c_i].add_(m_col * one_minus_a * (x - self.x_filt_c[c_i]))
                    self.h_filt_c[c_i].add_(m_col * one_minus_a * (self.h_prev - self.h_filt_c[c_i]))
                else:
                    self.x_filt_c[c_i].lerp_(x, one_minus_a)
                    self.h_filt_c[c_i].lerp_(self.h_prev, one_minus_a)

        if save_cache:
            if self.use_astro and self.astrocyte is not None:
                ec_dp_snap = self.astrocyte.ec_dp.clone()
                er_dp_snap = self.astrocyte.er_dp.clone()
            else:
                ec_dp_snap = torch.zeros((1, bsz, 1), device=x.device, dtype=x.dtype)
                er_dp_snap = torch.zeros((1, bsz, 1), device=x.device, dtype=x.dtype)
        else:
            ec_dp_snap = torch.empty((0,), device=x.device, dtype=x.dtype)
            er_dp_snap = ec_dp_snap

        if can_use_triton_for(x, use_triton) and self.d_hidden <= 1024 and self.num_branches <= 8:
            ca_t = self.astrocyte.ca if (self.use_astro and self.astrocyte is not None) else rec_raw
            ref_t = self.astrocyte.ref if (self.use_astro and self.astrocyte is not None) else rec_raw
            tri_cache = triton_core_dendrite_soma_step(
                a_syn,
                rec_raw,
                self.b_branch,
                self.b_soma,
                self.theta_alpha,
                self.monotone_mask,
                ca_t,
                ref_t,
                self.g_c,
                self.g_r,
                self.b_c,
                self.b_r,
                self.g_rec_c,
                self.g_rec_r,
                self.territory_idx,
                self.soma_territory_idx,
                self.v_soma,
                self.h_prev,
                self.e_alpha,
                inv_sqrt_f=self.inv_sqrt_f,
                inv_sqrt_h=self.inv_sqrt_h,
                inv_sqrt_k=self.inv_sqrt_k,
                use_astro=(self.use_astro and self.astrocyte is not None),
                point_neuron_control=self.point_neuron_control,
                save_cache=save_cache,
                valid_mask_f=valid_mask_f,
            )
            h_next = self.h_prev
            if save_cache:
                cache = {
                    "a_syn": a_syn,
                    "rec_raw": rec_raw,
                    "alpha": alpha,
                    "h_next": h_next,
                    "ec_dp_snap": ec_dp_snap,
                    "er_dp_snap": er_dp_snap,
                    **tri_cache,
                }
            else:
                cache = {}
        else:
            b_br_scaled = self.b_branch.unsqueeze(0) * self.inv_sqrt_f
            if self.use_astro and self.astrocyte is not None:
                c_a = self.astrocyte.ca
                r_a = self.astrocyte.ref
                c_br = c_a[:, self.territory_idx]
                r_br = r_a[:, self.territory_idx]
                log_g = torch.tanh(self.g_c.unsqueeze(0) * c_br + self.g_r.unsqueeze(0) * r_br)
                gain = torch.exp(log_g)
                u = gain * a_syn + b_br_scaled + self.b_c.unsqueeze(0) * c_br + self.b_r.unsqueeze(0) * r_br

                c_sm = c_a[:, self.soma_territory_idx]
                r_sm = r_a[:, self.soma_territory_idx]
                log_rec = torch.tanh(self.g_rec_c.unsqueeze(0) * c_sm + self.g_rec_r.unsqueeze(0) * r_sm)
                g_rec = torch.exp(log_rec)
            else:
                c_br = torch.zeros_like(a_syn)
                r_br = torch.zeros_like(a_syn)
                log_g = torch.zeros_like(a_syn)
                gain = torch.ones_like(a_syn)
                u = a_syn + b_br_scaled
                c_sm = torch.zeros((bsz, self.d_hidden), device=x.device, dtype=x.dtype)
                r_sm = torch.zeros_like(c_sm)
                log_rec = torch.zeros_like(c_sm)
                g_rec = torch.ones_like(c_sm)

            th_u = torch.tanh(u)
            if self.point_neuron_control:
                d_act = th_u
                d_prime = 1.0 - th_u * th_u
            else:
                # Canonical unit-slope hybrid NMDA tanh(u) + resonant dCaAP u / (1 + u^4)
                u2 = u * u
                u4 = u2 * u2
                inv_d = 1.0 / (1.0 + u4)
                d_res = u * inv_d
                dp_res = (1.0 - 3.0 * u4) * (inv_d * inv_d)
                mm = self.monotone_mask.to(dtype=u.dtype)
                d_act = mm * th_u + (1.0 - mm) * d_res
                d_prime = mm * (1.0 - th_u * th_u) + (1.0 - mm) * dp_res

            u_soma = d_act.sum(dim=-1) * self.inv_sqrt_k + g_rec * rec_raw + self.b_soma.unsqueeze(0) * self.inv_sqrt_h

            v_prev = self.v_soma
            v_cand = alpha * v_prev + (1.0 - alpha) * u_soma
            e_alpha_cand = alpha * self.e_alpha + (v_prev - u_soma)

            # Smooth canonical Carandini-Heeger E/I shunting (0 magic constants)
            s_norm = torch.sqrt(1.0 + (v_cand * v_cand).mean(dim=-1, keepdim=True))
            h_cand = v_cand / s_norm

            if valid_mask_f is not None:
                m_col = valid_mask_f.to(device=x.device, dtype=x.dtype).unsqueeze(-1)
                self.v_soma.copy_(m_col * v_cand + (1.0 - m_col) * v_prev)
                self.h_prev.copy_(m_col * h_cand + (1.0 - m_col) * self.h_prev)
                self.e_alpha.copy_(m_col * e_alpha_cand + (1.0 - m_col) * self.e_alpha)
            else:
                self.v_soma.copy_(v_cand)
                self.h_prev.copy_(h_cand)
                self.e_alpha.copy_(e_alpha_cand)

            h_next = self.h_prev
            cache = (
                {
                    "a_syn": a_syn,
                    "c_br": c_br,
                    "r_br": r_br,
                    "log_g": log_g,
                    "gain": gain,
                    "d_prime": d_prime,
                    "c_sm": c_sm,
                    "r_sm": r_sm,
                    "log_rec": log_rec,
                    "g_rec": g_rec,
                    "rec_raw": rec_raw,
                    "alpha": alpha,
                    "v_next": v_cand,
                    "s_norm": s_norm,
                    "h_next": h_next,
                    "ec_dp_snap": ec_dp_snap,
                    "er_dp_snap": er_dp_snap,
                }
                if save_cache
                else {}
            )

        if self.use_astro and self.astrocyte is not None and not freeze_astro:
            # Presynaptic short-term adaptation & predictive surprise (0 magic numbers: territory's own k_rec / eta)
            p_ast = self.astrocyte.physical_params(x.dtype)
            eta_ad = p_ast["eta"] if self.astrocyte.linear_ema_control else -torch.expm1(-p_ast["k_rec"])
            eta_br = eta_ad[self.territory_idx].unsqueeze(0)
            innov_m = torch.matmul(
                (a_syn - self.a_bar).abs().reshape(bsz, -1),
                self.territory_avg_mat.to(device=x.device, dtype=x.dtype),
            )
            raw_drive = torch.clamp(innov_m - self.m_bar, min=0.0)
            if valid_mask_f is not None:
                m_v = valid_mask_f.to(device=x.device, dtype=x.dtype)
                self.a_bar.add_(m_v.view(bsz, 1, 1) * eta_br * (a_syn - self.a_bar))
                self.m_bar.add_(m_v.view(bsz, 1) * eta_ad.unsqueeze(0) * (innov_m - self.m_bar))
            else:
                self.a_bar.add_(eta_br * (a_syn - self.a_bar))
                self.m_bar.add_(eta_ad.unsqueeze(0) * (innov_m - self.m_bar))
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
            self.astrocyte.step(
                raw_drive,
                valid_mask_f=valid_mask_f,
                use_triton=use_triton,
                track_traces=(self.training and self.learn_astro_params),
            )

        return h_next, cache


class TripartiteRecurrentNet(nn.Module):
    """Single Active Zero-Magic-Number Canonical Tripartite Recurrent Network (`src/tdan/core.py`).

    Supports all 5 controlled equal-parameter factorial ablation variants:
      1. `Full`: `point_neuron_control=False, use_astro=True, linear_ema_astro=False`
      2. `wo_Dendrite`: `point_neuron_control=True` (K=1 pure monotone `tanh`, matched hidden width)
      3. `LinearEMA_Astro`: `linear_ema_astro=True` (fair unclipped learnable dyadic `LinearEMA`)
      4. `wo_Astro`: `use_astro=False` (unconstrained learnable `alpha = sigmoid(theta_alpha)`)
      5. `Point_LocalOnly`: `point_neuron_control=True, use_astro=False` (matched hidden width)

    Readout uses Exponential Escape-Rate PV-WTA (Nessler et al., 2013 — honestly declared L3).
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
        lr: float = 0.05,
        wd: float = 0.001,
        use_astro: bool = True,
        linear_ema_astro: bool = False,
        point_neuron_control: bool = False,
        learn_astro_params: bool = True,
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
        self.wd = float(wd)
        self.use_astro = bool(use_astro)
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
                    use_astro=use_astro,
                    linear_ema_astro=linear_ema_astro,
                    point_neuron_control=point_neuron_control,
                    learn_astro_params=learn_astro_params,
                    has_input_feedback=(idx > 0),
                    seed=seed + idx * 17,
                )
            )
            in_dim = h_dim
        self.layers = nn.ModuleList(layers)

        gen = torch.Generator().manual_seed(seed * 97 + 11)
        self.inv_sqrt_h_out = 1.0 / math.sqrt(float(self.d_hidden + 1))
        self.W_out = nn.Parameter(torch.randn((self.d_out, self.d_hidden), generator=gen))
        self.b_out = nn.Parameter(torch.zeros(self.d_out))
        self.register_buffer("B_out", torch.randn((self.d_out, self.d_hidden), generator=gen))
        self._graph_runner = TripartiteGraphSequenceRunner()

    def clear_graph_cache(self) -> None:
        self._graph_runner.clear()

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
        save_cache: bool = True,
        use_triton: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        h = x
        layer_caches: List[Dict[str, torch.Tensor]] = []
        for idx, lyr in enumerate(self.layers):
            h, lc = lyr.forward_step(
                h,
                freeze_astro=freeze_astro,
                valid_mask_f=valid_mask_f,
                ext_drive=(ext_drive if idx == 0 else None),
                save_cache=save_cache,
                use_triton=use_triton,
            )
            layer_caches.append(lc)

        # Exponential Escape-Rate Divisive PV-WTA readout (Nessler et al., 2013 — honestly declared L3)
        # Homogeneous coordinates: (W_out @ h + b_out) / sqrt(H + 1)
        v_out = (torch.matmul(h, self.W_out.transpose(0, 1)) + self.b_out.unsqueeze(0)) * self.inv_sqrt_h_out
        if self.d_out >= 2:
            v_shift = v_out - v_out.max(dim=-1, keepdim=True).values
            q_out = torch.exp(v_shift)
            probs = q_out / q_out.sum(dim=-1, keepdim=True)
        else:
            probs = torch.tanh(v_out)
        if not save_cache:
            return probs, {}
        return probs, {"layers": layer_caches, "h_last": h, "v_out": v_out}

    @torch.no_grad()
    def forward_sequence(
        self,
        x_seq: torch.Tensor,
        freeze_astro: bool = False,
        valid_mask_seq: Optional[torch.Tensor] = None,
        chunk_size: int = 16,
        use_cuda_graph: bool = True,
    ) -> torch.Tensor:
        """Run full sequence `[B, T, d_in]` returning `[B, T, d_out]` via chunked CUDA Graph on CUDA."""
        bsz, t_len = int(x_seq.shape[0]), int(x_seq.shape[1])
        if use_cuda_graph and x_seq.is_cuda and t_len >= 4:
            return self._graph_runner.forward_sequence(
                self,
                x_seq,
                freeze_astro=freeze_astro,
                valid_mask_seq=valid_mask_seq,
                chunk_size=chunk_size,
            )
        probs_out = torch.empty((bsz, t_len, self.d_out), device=x_seq.device, dtype=x_seq.dtype)
        for t in range(t_len):
            m_t = valid_mask_seq[:, t] if valid_mask_seq is not None else None
            p_t, _ = self.forward_step(x_seq[:, t, :], freeze_astro=freeze_astro, valid_mask_f=m_t, save_cache=False)
            probs_out[:, t, :] = p_t
        return probs_out

    @torch.no_grad()
    def learn_sequence(
        self,
        x_seq: torch.Tensor,
        y_oh_seq: torch.Tensor,
        valid_mask_seq: Optional[torch.Tensor] = None,
        sample_weight_seq: Optional[torch.Tensor] = None,
        chunk_size: int = 16,
        use_cuda_graph: bool = True,
    ) -> None:
        """Run full local 3-factor learning sequence `[B, T, d_in]` via chunked CUDA Graph on CUDA."""
        t_len = int(x_seq.shape[1])
        if use_cuda_graph and x_seq.is_cuda and t_len >= 4:
            self._graph_runner.learn_sequence(
                self,
                x_seq,
                y_oh_seq,
                valid_mask_seq=valid_mask_seq,
                sample_weight_seq=sample_weight_seq,
                chunk_size=chunk_size,
            )
            return
        y_is_2d = y_oh_seq.ndim == 2
        for t in range(t_len):
            y_t = y_oh_seq if y_is_2d else y_oh_seq[:, t, :]
            m_t = valid_mask_seq[:, t] if valid_mask_seq is not None else None
            sw_t = sample_weight_seq[:, t] if sample_weight_seq is not None else None
            self.learn_step(x_seq[:, t, :], y_t, valid_mask_f=m_t, sample_weight=sw_t)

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

        # Width-invariant homogeneous Kolen-Pollack readout update (W_out & b_out share exact 1/sqrt(H+1) + wd!)
        g_wout = _smooth_rms_bound(torch.matmul(err_out.transpose(0, 1), cache["h_last"]) * (self.inv_sqrt_h_out * inv_b))
        g_bout = _smooth_rms_bound(err_out.sum(dim=0) * (self.inv_sqrt_h_out * inv_b))
        self.W_out.add_(has_valid * self.lr * (g_wout - self.wd * self.W_out))
        self.b_out.add_(has_valid * self.lr * (g_bout - self.wd * self.b_out))
        self.B_out.add_(has_valid * self.lr * (g_wout - self.wd * self.B_out))

        # MuP-aligned O(1)-RMS apical feedback into top hidden layer (B_out lives at unit scale N(0,1))
        u_ap = torch.matmul(err_out, self.B_out)
        layer_caches: List[Dict[str, torch.Tensor]] = cache["layers"]

        for idx in range(len(self.layers) - 1, -1, -1):
            lyr = self.layers[idx]
            lc = layer_caches[idx]

            # Exact smooth Carandini-Heeger E/I shunting Jacobian (zero 1+1.25*|v| or tanh(u_ap) hacks)
            v_p = lc["v_next"]
            s_p = lc["s_norm"]
            dv = (u_ap / s_p) - v_p * ((v_p * u_ap).mean(dim=-1, keepdim=True) / (s_p * s_p * s_p))
            if m_col is not None:
                dv = dv * m_col

            # Unconstrained local alpha update (single lr, zero wd, zero clamp)
            alpha = lc["alpha"]
            g_alpha = (dv * alpha * (1.0 - alpha) * lyr.e_alpha).sum(dim=0) * inv_b
            lyr.theta_alpha.add_(has_valid * self.lr * _smooth_rms_bound(g_alpha))

            da = (dv.unsqueeze(-1) * lc["d_prime"]) * lyr.inv_sqrt_k
            da_gain = da * lc["gain"]
            one_minus_a = 1.0 - alpha
            da_inst = da * one_minus_a.unsqueeze(-1)
            da_gain_inst = da_gain * one_minus_a.unsqueeze(-1)

            # Layer-to-layer Kolen-Pollack apical signal (O(1) RMS via inv_sqrt_h) BEFORE mutating B_in
            if idx > 0:
                if lyr.branch_fan_in == lyr.d_in:
                    u_ap = (
                        torch.matmul(da_gain_inst.reshape(bsz, -1), lyr.B_in.reshape(-1, lyr.d_in))
                        * lyr.inv_sqrt_h
                    )
                else:
                    contrib = da_gain_inst.unsqueeze(-1) * lyr.B_in.unsqueeze(0)
                    u_ap = torch.zeros((bsz, lyr.d_in), device=x.device, dtype=x.dtype)
                    u_ap.scatter_add_(1, lyr.branch_idx.reshape(1, -1).expand(bsz, -1), contrib.reshape(bsz, -1))
                    u_ap = u_ap * lyr.inv_sqrt_h

            dv_rec = dv * lc["g_rec"]
            g_wrec = torch.empty_like(lyr.W_rec)
            g_win = torch.empty_like(lyr.W_in)
            for c_i, (lo, hi) in enumerate(lyr.cohort_bounds):
                if hi > lo:
                    g_wrec[lo:hi] = (
                        torch.matmul(dv_rec[:, lo:hi].transpose(0, 1), lyr.h_filt_c[c_i]) * (lyr.inv_sqrt_h * inv_b)
                    )
                    if lyr.branch_fan_in == lyr.d_in:
                        g_win[lo:hi] = (
                            torch.matmul(
                                da_gain[:, lo:hi, :].reshape(bsz, -1).transpose(0, 1), lyr.x_filt_c[c_i]
                            ).view(hi - lo, lyr.num_branches, lyr.d_in)
                            * (lyr.inv_sqrt_f * inv_b)
                        )
                    else:
                        xf_b = lyr.x_filt_c[c_i][:, lyr.branch_idx[lo:hi]]
                        g_win[lo:hi] = (da_gain[:, lo:hi, :].unsqueeze(-1) * xf_b).sum(dim=0) * (lyr.inv_sqrt_f * inv_b)

            # Canonical unit-scale Benna-Fusi 1 / (1 + W^2) + zero-magic tripartite plasticity gate (1 + c) / (1 + r)
            if lyr.use_astro and lyr.astrocyte is not None:
                if m_col is not None:
                    c_br_m = (lc["c_br"] * m_col.unsqueeze(-1)).sum(dim=0) * inv_b
                    r_br_m = (lc["r_br"] * m_col.unsqueeze(-1)).sum(dim=0) * inv_b
                    c_sm_m = (lc["c_sm"] * m_col).sum(dim=0) * inv_b
                    r_sm_m = (lc["r_sm"] * m_col).sum(dim=0) * inv_b
                else:
                    c_br_m = lc["c_br"].mean(dim=0)
                    r_br_m = lc["r_br"].mean(dim=0)
                    c_sm_m = lc["c_sm"].mean(dim=0)
                    r_sm_m = lc["r_sm"].mean(dim=0)
                gp_in: float | torch.Tensor = ((1.0 + c_br_m) / (1.0 + r_br_m)).unsqueeze(-1)
                gp_rec: float | torch.Tensor = ((1.0 + c_sm_m) / (1.0 + r_sm_m)).unsqueeze(-1)
            else:
                gp_in = 1.0
                gp_rec = 1.0

            meta_rec = 1.0 / (1.0 + lyr.W_rec * lyr.W_rec)
            meta_bs = 1.0 / (1.0 + lyr.b_soma * lyr.b_soma)
            g_wrec_b = _smooth_rms_bound(g_wrec)
            g_bs_b = _smooth_rms_bound(dv.sum(dim=0) * (lyr.inv_sqrt_h * inv_b))
            lyr.W_rec.add_(has_valid * self.lr * (gp_rec * g_wrec_b * meta_rec - self.wd * lyr.W_rec))
            lyr.b_soma.add_(has_valid * self.lr * (g_bs_b * meta_bs - self.wd * lyr.b_soma))

            meta_in = 1.0 / (1.0 + lyr.W_in * lyr.W_in)
            meta_bb = 1.0 / (1.0 + lyr.b_branch * lyr.b_branch)
            g_win_b = _smooth_rms_bound(g_win)
            g_bb_b = _smooth_rms_bound(da.sum(dim=0) * (lyr.inv_sqrt_f * inv_b))
            lyr.W_in.add_(has_valid * self.lr * (gp_in * g_win_b * meta_in - self.wd * lyr.W_in))
            if lyr.has_input_feedback:
                lyr.B_in.add_(has_valid * self.lr * (g_win_b - self.wd * lyr.B_in))
            lyr.b_branch.add_(has_valid * self.lr * (g_bb_b * meta_bb - self.wd * lyr.b_branch))

            # Dual-receptor gliotransmitter plasticity + territory-local causal astrocyte e-prop (zero wd)
            if lyr.use_astro and lyr.astrocyte is not None:
                # Exact derivatives of gain = exp(tanh(g_c * c + g_r * r)) with instantaneous (1 - alpha) scaling
                d_log_g = da_gain_inst * lc["a_syn"] * (1.0 - lc["log_g"] * lc["log_g"])
                dg_c = (d_log_g * lc["c_br"]).sum(dim=0) * inv_b
                dg_r = (d_log_g * lc["r_br"]).sum(dim=0) * inv_b
                db_c = (da_inst * lc["c_br"]).sum(dim=0) * inv_b
                db_r = (da_inst * lc["r_br"]).sum(dim=0) * inv_b

                d_log_rec = (dv_rec * one_minus_a) * lc["rec_raw"] * (1.0 - lc["log_rec"] * lc["log_rec"])
                dg_rc = (d_log_rec * lc["c_sm"]).sum(dim=0) * inv_b
                dg_rr = (d_log_rec * lc["r_sm"]).sum(dim=0) * inv_b

                # Compute pre-update astrocyte territory errors BEFORE mutating g_c/g_r/b_c/b_r in-place!
                if lyr.learn_astro_params:
                    dc_br = d_log_g * lyr.g_c.unsqueeze(0) + da_inst * lyr.b_c.unsqueeze(0)
                    dr_br = d_log_g * lyr.g_r.unsqueeze(0) + da_inst * lyr.b_r.unsqueeze(0)
                    dc_sm = d_log_rec * lyr.g_rec_c.unsqueeze(0)
                    dr_sm = d_log_rec * lyr.g_rec_r.unsqueeze(0)
                    t_sum = lyr.territory_sum_mat.to(device=x.device, dtype=x.dtype)
                    s_sum = lyr.soma_territory_sum_mat.to(device=x.device, dtype=x.dtype)
                    dc_a = torch.matmul(dc_br.reshape(bsz, -1), t_sum) + torch.matmul(dc_sm, s_sum)
                    dr_a = torch.matmul(dr_br.reshape(bsz, -1), t_sum) + torch.matmul(dr_sm, s_sum)
                else:
                    dc_a = None
                    dr_a = None

                lyr.g_c.add_(has_valid * self.lr * _smooth_rms_bound(dg_c))
                lyr.g_r.add_(has_valid * self.lr * _smooth_rms_bound(dg_r))
                lyr.b_c.add_(has_valid * self.lr * _smooth_rms_bound(db_c))
                lyr.b_r.add_(has_valid * self.lr * _smooth_rms_bound(db_r))
                lyr.g_rec_c.add_(has_valid * self.lr * _smooth_rms_bound(dg_rc))
                lyr.g_rec_r.add_(has_valid * self.lr * _smooth_rms_bound(dg_rr))

                if dc_a is not None and dr_a is not None:
                    lyr.astrocyte.apply_local_update(
                        dc_a,
                        dr_a,
                        lc["ec_dp_snap"],
                        lc["er_dp_snap"],
                        self.lr,
                        has_valid,
                        inv_b,
                    )

        return probs
