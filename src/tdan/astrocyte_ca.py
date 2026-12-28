"""Task 2 & Task 13 — Excitable 2-Variable Astrocyte Ca2+ Dynamics & Connexin-43 Gap-Junction Diffusion.

Exact 1-to-1 implementation of `docs/tdan_master_spec.md` §1.2 (Pillar 2), §3, and §8 (Task 13):
- Reduced 2-variable monostable excitable Li-Rinzel (1994) / Rupprecht et al. (Nature Neurosci. 2024)
  astrocyte calcium dynamics `(c_a, r_a)` with:
    1. Saturating Hill SERCA uptake + basal PMCA clearance:
           S(c_a) = v_serca * c_a^2 / (K_s^2 + c_a^2) + lambda_leak * c_a
    2. Zero-anchored Calcium-Induced Calcium Release (CICR) gated by IP3R2 refractory
       inactivation `(1 - r_a)`:
           drive_a = I_a + gamma_cicr_a * c_a + kappa_ne * surp
           phi_cicr_a(drive_a) = clamp((sigmoid(g_cicr_a * (drive_a - theta_cicr_a)) - sig0_a) / (1 - sig0_a), 0)
           where sig0_a = sigmoid(-g_cicr_a * theta_cicr_a), ensuring exact resting fixed point (c, r) = (0, 0).
    3. Sparse symmetric positive semi-definite Connexin-43 graph Laplacian diffusion `-kappa_gap * (L c)_a`.
    4. Two refractory kinetics modes:
       - `refractory_mode == "symmetric"` (default, exact `tdan-v1.0`/`tdan-phase2` parity):
             r_a(t+1) = clip_[0,1]( r_a + (dt / tau_ref) * (c_a - r_a) )
       - `refractory_mode == "asymmetric"` (exact Li-Rinzel 1994 mass-action IP3R2 inactivation gate):
             r_a(t+1) = r_a + dt * (k_inact_a * c_a * (1 - r_a) - k_rec_a * r_a)
         with guaranteed internal convex invariance `r_a(t+1) in [0, 1]` without clipping whenever
         `max_a dt * (k_inact_a + k_rec_a) <= 1.0`, `min_a k_rec_a > 0`, `min_a k_inact_a >= 0`.
    5. Optional low-dimensional anatomical heterogeneity profile (`HeterogeneousAstrocyteProfile`)
       parameterized by 2-3 fixed anatomical scalars mapped across depth `s_a = a / max(1, A - 1)`,
       stored as non-learnable buffers (zero free per-node filter-bank fitting).
- Guarantees checked at construction:
    * Discrete maximum principle (positivity): dt * (lambda_leak + v_serca / (2*K_s) + kappa_gap * d_max) < 1.0
    * Explicit-Euler spectral non-oscillatory CFL:
          dt * (lambda_leak + (3*sqrt(3)/8)*(v_serca/K_s) + kappa_gap * lambda_max(L)) < 1.0
    * Per-node local exponential resting stability at (0, 0):
          max_a (gamma_cicr_a * g_cicr_a * sig0_a) < lambda_leak
    * Asymmetric refractory convex CFL:
          max_a dt * (k_inact_a + k_rec_a) <= 1.0, min_a k_rec_a > 0, min_a k_inact_a >= 0
- Runs identically during `train()` AND `eval()` with zero label access; online state buffers
  `(ca, ref)` are registered with `persistent=False` and updated in-place when shapes match.
- Strictly adheres to the TDAN ML Blacklist (zero ReLU/RMSNorm/AdamW, zero `.backward()`,
  zero `.item()/.tolist()/.cpu()/.numpy()/.data`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

import torch
import torch.nn as nn

VALID_REFRACTORY_MODES = ("symmetric", "asymmetric")


@dataclass(frozen=True)
class AstrocyteState:
    """Snapshot of the excitable astrocyte state `(c, r)` (+ optional microdomain `m`) and modulation gain."""

    c: torch.Tensor  # [B, A] Free intracellular somatic Ca2+ concentration in [0, 1]
    r: torch.Tensor  # [B, A] IP3R2 refractory inactivation variable in [0, 1]
    mod_gain: torch.Tensor  # [B, A] Tripartite conductance modulation signal psi(c, m)
    m: Optional[torch.Tensor] = None  # [B, A] Optional perisynaptic microdomain leaky state in [0, 1]


@dataclass(frozen=True)
class HeterogeneousAstrocyteProfile:
    """Fixed low-dimensional anatomical heterogeneity profile across `A` astrocyte territories.

    Each tuple holds length-`A` non-learnable physical constants mapped deterministically across
    anatomical depth `s_a = a / max(1, A - 1)` from peripheral microdomains (`s = 0`) to deep
    integrative somata (`s = 1`).
    """

    theta_cicr: tuple[float, ...]
    g_cicr: tuple[float, ...]
    gamma_cicr: tuple[float, ...]
    k_inact: tuple[float, ...]
    k_rec: tuple[float, ...]
    c_base: tuple[float, ...]


def build_heterogeneous_astrocyte_profile(
    num_astrocytes: int,
    theta_range: tuple[float, float] = (0.34, 0.62),
    g_range: tuple[float, float] = (10.0, 14.0),
    k_rec_range: tuple[float, float] = (0.04, 0.004),
    rho_range: tuple[float, float] = (4.0, 0.6),
    gamma_cicr_base: float = 1.25,
    lambda_leak: float = 0.20,
    c_base_range: tuple[float, float] = (0.08, 0.18),
    resting_safety_margin: float = 0.75,
) -> HeterogeneousAstrocyteProfile:
    """Deterministically build an anatomically stratified astrocyte profile from compact scalar ranges.

    Maps anatomical depth `s_a = a / max(1, A - 1)` in `[0, 1]`:
      - `theta_cicr_a`: linearly interpolated across `theta_range` (low-threshold microdomains -> high somata)
      - `g_cicr_a`: linearly interpolated across `g_range`
      - `k_rec_a`: log-spaced across `k_rec_range` (fast recovery -> slow integrative recovery)
      - `rho_a = k_inact_a / k_rec_a`: log-spaced across `rho_range` (enabling `rho_a > 1` burst
        desensitization at microdomains and `rho_a <= 1` sustained open-channel plateaus at somata)
      - `gamma_cicr_a`: capped per node at `resting_safety_margin * lambda_leak / (g_a * sig0_a)` so
        every node strictly preserves exact monostable resting stability at `(0, 0)`.
    """
    if num_astrocytes < 1:
        raise ValueError(f"num_astrocytes must be >= 1, got {num_astrocytes}")
    if theta_range[0] <= 0.0 or theta_range[1] <= 0.0:
        raise ValueError(f"theta_range entries must be > 0, got {theta_range}")
    if g_range[0] <= 0.0 or g_range[1] <= 0.0:
        raise ValueError(f"g_range entries must be > 0, got {g_range}")
    if k_rec_range[0] <= 0.0 or k_rec_range[1] <= 0.0:
        raise ValueError(f"k_rec_range entries must be > 0, got {k_rec_range}")
    if rho_range[0] < 0.0 or rho_range[1] < 0.0:
        raise ValueError(f"rho_range entries must be >= 0, got {rho_range}")
    if gamma_cicr_base < 0.0 or lambda_leak <= 0.0:
        raise ValueError("gamma_cicr_base must be >= 0 and lambda_leak > 0")
    if not (0.0 < resting_safety_margin < 0.99):
        raise ValueError(f"resting_safety_margin must be in (0, 0.99), got {resting_safety_margin}")

    thetas: list[float] = []
    gs: list[float] = []
    gammas: list[float] = []
    k_inacts: list[float] = []
    k_recs: list[float] = []
    c_bases: list[float] = []

    denom = float(max(1, num_astrocytes - 1))
    for a in range(num_astrocytes):
        s = 0.5 if num_astrocytes == 1 else float(a) / denom
        th = float(theta_range[0] + (theta_range[1] - theta_range[0]) * s)
        g_val = float(g_range[0] + (g_range[1] - g_range[0]) * s)
        kr = float(k_rec_range[0] * ((k_rec_range[1] / k_rec_range[0]) ** s))
        if rho_range[0] == 0.0 and rho_range[1] == 0.0:
            rho = 0.0
        elif rho_range[0] > 0.0 and rho_range[1] > 0.0:
            rho = float(rho_range[0] * ((rho_range[1] / rho_range[0]) ** s))
        else:
            rho = float(rho_range[0] + (rho_range[1] - rho_range[0]) * s)
        ki = float(rho * kr)
        cb = float(c_base_range[0] + (c_base_range[1] - c_base_range[0]) * s)

        sig0_a = _safe_neg_sigmoid(g_val, th)
        max_safe_gamma = (resting_safety_margin * lambda_leak) / max(g_val * sig0_a, 1e-12)
        gam = float(min(gamma_cicr_base, max_safe_gamma))

        thetas.append(th)
        gs.append(g_val)
        gammas.append(gam)
        k_inacts.append(ki)
        k_recs.append(kr)
        c_bases.append(cb)

    return HeterogeneousAstrocyteProfile(
        theta_cicr=tuple(thetas),
        g_cicr=tuple(gs),
        gamma_cicr=tuple(gammas),
        k_inact=tuple(k_inacts),
        k_rec=tuple(k_recs),
        c_base=tuple(c_bases),
    )


def _safe_neg_sigmoid(g_val: float, th_val: float) -> float:
    prod = g_val * th_val
    return 0.0 if prod > 700.0 else 1.0 / (1.0 + math.exp(prod))


def _expand_node_param(val: float | Sequence[float], num_astrocytes: int, name: str) -> tuple[float, ...]:
    if isinstance(val, (int, float)):
        return tuple(float(val) for _ in range(num_astrocytes))
    seq = tuple(float(v) for v in val)
    if len(seq) != num_astrocytes:
        raise ValueError(f"{name} must be scalar or length {num_astrocytes}, got length {len(seq)}")
    return seq


def build_cx43_laplacian(
    num_astrocytes: int,
    topology: str = "line",
    grid_rows: Optional[int] = None,
    grid_cols: Optional[int] = None,
) -> torch.Tensor:
    """Build symmetric positive semi-definite sparse Connexin-43 graph Laplacian `L = D - A`."""
    if num_astrocytes < 1:
        raise ValueError(f"num_astrocytes must be >= 1, got {num_astrocytes}")
    adj = torch.zeros(num_astrocytes, num_astrocytes, dtype=torch.float32)
    if num_astrocytes == 1:
        return adj

    if topology == "line":
        for i in range(num_astrocytes - 1):
            adj[i, i + 1] = 1.0
            adj[i + 1, i] = 1.0
    elif topology == "ring":
        for i in range(num_astrocytes):
            j = (i + 1) % num_astrocytes
            adj[i, j] = 1.0
            adj[j, i] = 1.0
    elif topology == "grid":
        if grid_rows is None or grid_cols is None:
            raise ValueError("grid_rows and grid_cols must be provided for topology='grid'")
        if grid_rows * grid_cols != num_astrocytes:
            raise ValueError(
                f"grid_rows * grid_cols ({grid_rows * grid_cols}) != num_astrocytes ({num_astrocytes})"
            )
        for r in range(grid_rows):
            for c_idx in range(grid_cols):
                u = r * grid_cols + c_idx
                if r + 1 < grid_rows:
                    v = (r + 1) * grid_cols + c_idx
                    adj[u, v] = 1.0
                    adj[v, u] = 1.0
                if c_idx + 1 < grid_cols:
                    v = r * grid_cols + (c_idx + 1)
                    adj[u, v] = 1.0
                    adj[v, u] = 1.0
    else:
        raise ValueError(f"Unsupported Cx43 topology '{topology}'; choose 'line', 'ring', or 'grid'")

    deg = torch.diag(adj.sum(dim=-1))
    return deg - adj


class ExcitableAstrocyteSyncytium(nn.Module):
    """Monostable excitable 2-variable Ca2+ astrocyte syncytium with Hill SERCA, CICR, refractory `r` & Cx43."""

    def __init__(
        self,
        num_astrocytes: int,
        topology: str = "line",
        grid_rows: Optional[int] = None,
        grid_cols: Optional[int] = None,
        dt: float = 0.12,
        v_serca: float = 0.58,
        k_serca: float = 0.24,
        lambda_leak: float = 0.20,
        g_cicr: float | Sequence[float] = 14.0,
        theta_cicr: float | Sequence[float] = 0.56,
        gamma_cicr: float | Sequence[float] = 1.25,
        kappa_ne: float = 0.5,
        kappa_gap: float = 0.65,
        tau_ref: float = 7.0,
        alpha_mod: float = 2.0,
        c_base: float | Sequence[float] = 0.15,
        refractory_mode: str = "symmetric",
        k_inact: Optional[float | Sequence[float]] = None,
        k_rec: Optional[float | Sequence[float]] = None,
        heterogeneous_profile: Optional[HeterogeneousAstrocyteProfile] = None,
        alpha_micro: float = 0.0,
        eta_micro: float | Sequence[float] = 0.15,
        m_base: float | Sequence[float] = 0.08,
        w_micro_obs: float = 0.0,
    ) -> None:
        super().__init__()
        if num_astrocytes < 1:
            raise ValueError(f"num_astrocytes must be >= 1, got {num_astrocytes}")
        if refractory_mode not in VALID_REFRACTORY_MODES:
            raise ValueError(
                f"Unsupported refractory_mode '{refractory_mode}'; choose from {VALID_REFRACTORY_MODES}"
            )
        if dt <= 0.0 or v_serca <= 0.0 or k_serca <= 0.0 or lambda_leak <= 0.0:
            raise ValueError("Physical constants must satisfy dt, v_serca, k_serca, lambda_leak > 0")
        if kappa_gap < 0.0:
            raise ValueError(f"kappa_gap must be >= 0, got {kappa_gap}")
        if alpha_micro < 0.0:
            raise ValueError(f"alpha_micro must be >= 0, got {alpha_micro}")
        if not (0.0 <= w_micro_obs <= 1.0):
            raise ValueError(f"w_micro_obs must be in [0, 1], got {w_micro_obs}")
        eta_micro_vec = _expand_node_param(eta_micro, num_astrocytes, "eta_micro")
        m_base_vec = _expand_node_param(m_base, num_astrocytes, "m_base")
        if any(not (0.0 < em <= 1.0) for em in eta_micro_vec):
            raise ValueError("All eta_micro entries must be in (0, 1]")
        if any(mb < 0.0 for mb in m_base_vec):
            raise ValueError("All m_base entries must be >= 0")

        if heterogeneous_profile is not None:
            g_vec = _expand_node_param(heterogeneous_profile.g_cicr, num_astrocytes, "profile.g_cicr")
            theta_vec = _expand_node_param(heterogeneous_profile.theta_cicr, num_astrocytes, "profile.theta_cicr")
            gamma_vec = _expand_node_param(heterogeneous_profile.gamma_cicr, num_astrocytes, "profile.gamma_cicr")
            c_base_vec = _expand_node_param(heterogeneous_profile.c_base, num_astrocytes, "profile.c_base")
            ki_src: float | Sequence[float] = heterogeneous_profile.k_inact if k_inact is None else k_inact
            kr_src: float | Sequence[float] = heterogeneous_profile.k_rec if k_rec is None else k_rec
        else:
            g_vec = _expand_node_param(g_cicr, num_astrocytes, "g_cicr")
            theta_vec = _expand_node_param(theta_cicr, num_astrocytes, "theta_cicr")
            gamma_vec = _expand_node_param(gamma_cicr, num_astrocytes, "gamma_cicr")
            c_base_vec = _expand_node_param(c_base, num_astrocytes, "c_base")
            ki_src = (1.0 / tau_ref) if k_inact is None else k_inact
            kr_src = (1.0 / tau_ref) if k_rec is None else k_rec

        if any(g <= 0.0 for g in g_vec) or any(th <= 0.0 for th in theta_vec) or any(gm < 0.0 for gm in gamma_vec):
            raise ValueError("All node constants must satisfy g_cicr > 0, theta_cicr > 0, gamma_cicr >= 0")

        if refractory_mode == "symmetric":
            if tau_ref <= dt:
                raise ValueError(f"Symmetric refractory requires tau_ref > dt, got tau_ref={tau_ref}, dt={dt}")
            k_inact_vec = tuple(1.0 / float(tau_ref) for _ in range(num_astrocytes))
            k_rec_vec = tuple(1.0 / float(tau_ref) for _ in range(num_astrocytes))
            cfl_refractory = float(dt / tau_ref)
        else:
            k_inact_vec = _expand_node_param(ki_src, num_astrocytes, "k_inact")
            k_rec_vec = _expand_node_param(kr_src, num_astrocytes, "k_rec")
            if any(ki < 0.0 for ki in k_inact_vec) or any(kr <= 0.0 for kr in k_rec_vec):
                raise ValueError("Asymmetric Li-Rinzel requires min(k_inact) >= 0 and min(k_rec) > 0")
            cfl_refractory = max(dt * (ki + kr) for ki, kr in zip(k_inact_vec, k_rec_vec))
            if cfl_refractory > 1.0 - 1e-6:
                raise ValueError(
                    "Asymmetric Li-Rinzel convex invariance CFL violated: "
                    f"max_a dt*(k_inact_a + k_rec_a)={cfl_refractory:.6f} > 1.0 - 1e-6"
                )

        lap = build_cx43_laplacian(
            num_astrocytes=num_astrocytes,
            topology=topology,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
        )
        # Exact spectral & positivity CFL bounds (including Hill SERCA stiffness & full Laplacian spectrum)
        max_deg = float(torch.diag(lap).max()) if num_astrocytes > 1 else 0.0
        lambda_max = float(torch.linalg.eigvalsh(lap).max()) if num_astrocytes > 1 else 0.0
        serca_max_secant = v_serca / (2.0 * k_serca)
        serca_max_slope = (3.0 * math.sqrt(3.0) / 8.0) * (v_serca / k_serca)

        cfl_positivity = dt * (lambda_leak + serca_max_secant + kappa_gap * max_deg)
        cfl_spectral = dt * (lambda_leak + serca_max_slope + kappa_gap * lambda_max)
        if cfl_positivity >= 0.99 or cfl_spectral >= 0.99:
            raise ValueError(
                "Explicit Euler CFL/positivity violated: "
                f"cfl_pos={cfl_positivity:.3f}, cfl_spec={cfl_spectral:.3f} (both must be < 0.99)"
            )

        sig0_vec = tuple(_safe_neg_sigmoid(gv, tv) for gv, tv in zip(g_vec, theta_vec))
        inv_sig_span_vec = tuple(1.0 / (1.0 - s0) for s0 in sig0_vec)
        # Exact per-node local exponential stability of resting fixed point (0, 0):
        # Resting Jacobian is block lower-triangular (d(c_dot_a)/dr_b|_0 = 0), so stability holds iff
        # min_a k_rec_a > 0 AND max_a (gamma_cicr_a * g_cicr_a * sig0_a) < lambda_leak.
        resting_slopes = [gm * gv * s0 for gm, gv, s0 in zip(gamma_vec, g_vec, sig0_vec)]
        max_resting_slope = max(resting_slopes)
        if max_resting_slope >= lambda_leak:
            raise ValueError(
                "Unstable resting equilibrium (0, 0): "
                f"max_a(gamma_a*g_a*sig0_a)={max_resting_slope:.4f} >= lambda_leak={lambda_leak:.4f}"
            )

        is_hetero = (
            heterogeneous_profile is not None
            or len(set(g_vec)) > 1
            or len(set(theta_vec)) > 1
            or len(set(gamma_vec)) > 1
            or len(set(c_base_vec)) > 1
            or len(set(k_inact_vec)) > 1
            or len(set(k_rec_vec)) > 1
        )

        self.num_astrocytes = int(num_astrocytes)
        self.topology = str(topology)
        self.dt = float(dt)
        self.v_serca = float(v_serca)
        self.k_serca = float(k_serca)
        self.lambda_leak = float(lambda_leak)
        self.g_cicr = float(sum(g_vec) / len(g_vec))
        self.theta_cicr = float(sum(theta_vec) / len(theta_vec))
        self.gamma_cicr = float(sum(gamma_vec) / len(gamma_vec))
        self.kappa_ne = float(kappa_ne)
        self.kappa_gap = float(kappa_gap)
        self.tau_ref = float(tau_ref)
        self.alpha_mod = float(alpha_mod)
        self.c_base = float(sum(c_base_vec) / len(c_base_vec))
        self.alpha_micro = float(alpha_micro)
        self.eta_micro = float(sum(eta_micro_vec) / len(eta_micro_vec))
        self.m_base = float(sum(m_base_vec) / len(m_base_vec))
        self.w_micro_obs = float(w_micro_obs)
        self.use_dual_compartment = bool(self.alpha_micro > 0.0 or self.w_micro_obs > 0.0)
        self.refractory_mode = str(refractory_mode)
        self.k_inact = float(sum(k_inact_vec) / len(k_inact_vec))
        self.k_rec = float(sum(k_rec_vec) / len(k_rec_vec))
        self.is_heterogeneous = bool(is_hetero)
        self.cfl_positivity = float(cfl_positivity)
        self.cfl_spectral = float(cfl_spectral)
        self.cfl_refractory = float(cfl_refractory)
        self.max_resting_cicr_slope = float(max_resting_slope)
        self.sig0 = float(sum(sig0_vec) / len(sig0_vec))
        self.inv_sig_span = float(sum(inv_sig_span_vec) / len(inv_sig_span_vec))

        self.register_buffer("laplacian", lap)
        self._node_param_tuples: dict[str, tuple[float, ...]] = {}
        if self.is_heterogeneous:
            self._node_param_tuples = {
                "g_cicr_vec": g_vec,
                "theta_cicr_vec": theta_vec,
                "gamma_cicr_vec": gamma_vec,
                "c_base_vec": c_base_vec,
                "sig0_vec": sig0_vec,
                "inv_sig_span_vec": inv_sig_span_vec,
                "k_inact_vec": k_inact_vec,
                "k_rec_vec": k_rec_vec,
            }
            self.register_buffer("g_cicr_vec", torch.tensor(g_vec, dtype=torch.float32).view(1, -1))
            self.register_buffer("theta_cicr_vec", torch.tensor(theta_vec, dtype=torch.float32).view(1, -1))
            self.register_buffer("gamma_cicr_vec", torch.tensor(gamma_vec, dtype=torch.float32).view(1, -1))
            self.register_buffer("c_base_vec", torch.tensor(c_base_vec, dtype=torch.float32).view(1, -1))
            self.register_buffer("sig0_vec", torch.tensor(sig0_vec, dtype=torch.float32).view(1, -1))
            self.register_buffer("inv_sig_span_vec", torch.tensor(inv_sig_span_vec, dtype=torch.float32).view(1, -1))
            self.register_buffer("k_inact_vec", torch.tensor(k_inact_vec, dtype=torch.float32).view(1, -1))
            self.register_buffer("k_rec_vec", torch.tensor(k_rec_vec, dtype=torch.float32).view(1, -1))
        else:
            self.g_cicr_vec: Optional[torch.Tensor] = None
            self.theta_cicr_vec: Optional[torch.Tensor] = None
            self.gamma_cicr_vec: Optional[torch.Tensor] = None
            self.c_base_vec: Optional[torch.Tensor] = None
            self.sig0_vec: Optional[torch.Tensor] = None
            self.inv_sig_span_vec: Optional[torch.Tensor] = None
            self.k_inact_vec: Optional[torch.Tensor] = None
            self.k_rec_vec: Optional[torch.Tensor] = None

        # Optional dual-compartment perisynaptic microdomain static rate/baseline buffers
        self._micro_param_tuples: dict[str, tuple[float, ...]] = {
            "eta_micro_vec": eta_micro_vec,
            "m_base_vec": m_base_vec,
        }
        if self.use_dual_compartment:
            self.register_buffer("eta_micro_vec", torch.tensor(eta_micro_vec, dtype=torch.float32).view(1, -1))
            self.register_buffer("m_base_vec", torch.tensor(m_base_vec, dtype=torch.float32).view(1, -1))
        else:
            self.eta_micro_vec: Optional[torch.Tensor] = None
            self.m_base_vec: Optional[torch.Tensor] = None

        # Dynamic online state buffers: persistent=False so load_state_dict() is batch-size invariant
        self.register_buffer("ca", torch.zeros(1, self.num_astrocytes), persistent=False)
        self.register_buffer("ref", torch.zeros(1, self.num_astrocytes), persistent=False)
        self.register_buffer("micro", torch.zeros(1, self.num_astrocytes), persistent=False)

    def ablate_ip3r2(self) -> None:
        """Genetically ablate IP3R2 CICR release (`phi_cicr == 0`) uniformly across all territories."""
        self.theta_cicr = 1.0e4
        self.gamma_cicr = 0.0
        self.sig0 = 0.0
        self.inv_sig_span = 1.0
        if self.theta_cicr_vec is not None:
            self.theta_cicr_vec.fill_(1.0e4)
            self._node_param_tuples["theta_cicr_vec"] = tuple(1.0e4 for _ in range(self.num_astrocytes))
        if self.gamma_cicr_vec is not None:
            self.gamma_cicr_vec.zero_()
            self._node_param_tuples["gamma_cicr_vec"] = tuple(0.0 for _ in range(self.num_astrocytes))
        if self.sig0_vec is not None:
            self.sig0_vec.zero_()
            self._node_param_tuples["sig0_vec"] = tuple(0.0 for _ in range(self.num_astrocytes))
        if self.inv_sig_span_vec is not None:
            self.inv_sig_span_vec.fill_(1.0)
            self._node_param_tuples["inv_sig_span_vec"] = tuple(1.0 for _ in range(self.num_astrocytes))

    def reset_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> AstrocyteState:
        """Reset intracellular `(c, r)` states to exact resting equilibrium `(0, 0)` (in-place if shape matches)."""
        dev = self.laplacian.device if device is None else device
        dtp = self.laplacian.dtype if dtype is None else dtype
        if self.ca.shape == (batch_size, self.num_astrocytes) and self.ca.device == dev and self.ca.dtype == dtp:
            self.ca.zero_()
            self.ref.zero_()
            self.micro.zero_()
        else:
            self.ca = torch.zeros(batch_size, self.num_astrocytes, device=dev, dtype=dtp)
            self.ref = torch.zeros(batch_size, self.num_astrocytes, device=dev, dtype=dtp)
            self.micro = torch.zeros(batch_size, self.num_astrocytes, device=dev, dtype=dtp)
        c_snap = self.ca.clone()
        r_snap = self.ref.clone()
        m_snap = self.micro.clone() if self.use_dual_compartment else None
        return AstrocyteState(
            c=c_snap, r=r_snap, mod_gain=self.modulation_gain(c_snap, m=m_snap), m=m_snap
        )

    def _sync_hetero_metadata_from_buffers(self) -> None:
        """Refresh float64 shadow tuples and scalar summaries from registered buffers after `load_state_dict()`."""
        if not self.is_heterogeneous:
            return
        mapping = (
            ("g_cicr_vec", "g_cicr"),
            ("theta_cicr_vec", "theta_cicr"),
            ("gamma_cicr_vec", "gamma_cicr"),
            ("c_base_vec", "c_base"),
            ("sig0_vec", "sig0"),
            ("inv_sig_span_vec", "inv_sig_span"),
            ("k_inact_vec", "k_inact"),
            ("k_rec_vec", "k_rec"),
        )
        for buf_name, scalar_name in mapping:
            buf = getattr(self, buf_name, None)
            if buf is not None:
                flat = buf.reshape(-1)
                vals = tuple(float(flat[i]) for i in range(self.num_astrocytes))
                self._node_param_tuples[buf_name] = vals
                setattr(self, scalar_name, float(sum(vals) / len(vals)))

    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._sync_hetero_metadata_from_buffers()

    def _match_vec(self, name: str, buf: torch.Tensor, ref_tensor: torch.Tensor) -> torch.Tensor:
        if buf.device == ref_tensor.device and buf.dtype == ref_tensor.dtype:
            return buf
        if ref_tensor.dtype == torch.float64 and name in self._node_param_tuples:
            return torch.tensor(self._node_param_tuples[name], device=ref_tensor.device, dtype=torch.float64).view(1, -1)
        return buf.to(device=ref_tensor.device, dtype=ref_tensor.dtype)

    def _match_micro_vec(self, name: str, buf: torch.Tensor, ref_tensor: torch.Tensor) -> torch.Tensor:
        if buf.device == ref_tensor.device and buf.dtype == ref_tensor.dtype:
            return buf
        if ref_tensor.dtype == torch.float64 and name in self._micro_param_tuples:
            return torch.tensor(self._micro_param_tuples[name], device=ref_tensor.device, dtype=torch.float64).view(1, -1)
        return buf.to(device=ref_tensor.device, dtype=ref_tensor.dtype)

    def modulation_gain(self, c: torch.Tensor, m: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Tripartite conductance modulation `psi(c, m) = tanh(alpha_mod*max(0, c-c_base) + alpha_micro*max(0, m-m_base))`."""
        c_base = self.c_base if self.c_base_vec is None else self._match_vec("c_base_vec", self.c_base_vec, c)
        arg = self.alpha_mod * torch.clamp(c - c_base, min=0.0)
        if self.alpha_micro > 0.0 and m is not None:
            m_base = (
                self.m_base if self.m_base_vec is None else self._match_micro_vec("m_base_vec", self.m_base_vec, m)
            )
            arg = arg + self.alpha_micro * torch.clamp(m - m_base, min=0.0)
        return torch.tanh(arg)

    def observed_fluorescence(self, c: torch.Tensor, m: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Optical 2-photon compartment blend `(1 - w_micro_obs) * c + w_micro_obs * m` (Bindocci 2017)."""
        if self.w_micro_obs <= 0.0 or m is None:
            return c
        return (1.0 - self.w_micro_obs) * c + self.w_micro_obs * m

    def cicr_gate(self, drive: torch.Tensor) -> torch.Tensor:
        """Zero-anchored CICR release gate: `phi_cicr_a(0) = 0`, saturating monotonically to `1`."""
        if self.theta_cicr_vec is None:
            raw = (torch.sigmoid(self.g_cicr * (drive - self.theta_cicr)) - self.sig0) * self.inv_sig_span
        else:
            g_v = self._match_vec("g_cicr_vec", self.g_cicr_vec, drive)
            th_v = self._match_vec("theta_cicr_vec", self.theta_cicr_vec, drive)
            s0_v = self._match_vec("sig0_vec", self.sig0_vec, drive)
            inv_v = self._match_vec("inv_sig_span_vec", self.inv_sig_span_vec, drive)
            raw = (torch.sigmoid(g_v * (drive - th_v)) - s0_v) * inv_v
        return torch.clamp(raw, min=0.0)

    def _align_surprise(self, surprise: torch.Tensor, target_shape: tuple[int, int]) -> torch.Tensor:
        """Strictly align surprise shape to `[B, A]` without silent `[1, A] + [A, 1] -> [A, A]` corruption."""
        bsz, n_a = target_shape
        if surprise.ndim == 0:
            return surprise.view(1, 1)
        if surprise.ndim == 1:
            if surprise.shape[0] == bsz:
                return surprise.unsqueeze(-1)
            if bsz == 1 and surprise.shape[0] == n_a:
                return surprise.unsqueeze(0)
            raise ValueError(
                f"Ambiguous 1D surprise shape {tuple(surprise.shape)} for micro_input shape {target_shape}"
            )
        if surprise.ndim == 2 and (surprise.shape == target_shape or surprise.shape == (bsz, 1)):
            return surprise
        raise ValueError(f"Incompatible surprise shape {tuple(surprise.shape)} for micro_input shape {target_shape}")

    def refractory_step_raw(self, c: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """Compute unclipped refractory update `r_raw(t+1)` for exact convex-invariance verification."""
        if self.refractory_mode == "symmetric":
            return r + (self.dt / self.tau_ref) * (c - r)
        if self.k_inact_vec is None:
            ki: float | torch.Tensor = self.k_inact
            kr: float | torch.Tensor = self.k_rec
        else:
            ki = self._match_vec("k_inact_vec", self.k_inact_vec, c)
            kr = self._match_vec("k_rec_vec", self.k_rec_vec, c)
        return r + self.dt * (ki * c * (1.0 - r) - kr * r)

    def step_functional(
        self,
        c: torch.Tensor,
        r: torch.Tensor,
        micro_input: torch.Tensor,
        surprise: Optional[torch.Tensor] = None,
        m: Optional[torch.Tensor] = None,
    ) -> AstrocyteState:
        """Pure stateless step `(c, r, [m], I_micro, surp) -> AstrocyteState(c', r', mod_gain, [m'])`."""
        if micro_input.ndim != 2 or micro_input.shape[1] != self.num_astrocytes:
            raise ValueError(f"Expected micro_input [B, {self.num_astrocytes}], got {tuple(micro_input.shape)}")
        c_pos = torch.clamp(c, min=0.0, max=1.0)
        r_pos = torch.clamp(r, min=0.0, max=1.0)

        gamma_c = (
            self.gamma_cicr if self.gamma_cicr_vec is None else self._match_vec("gamma_cicr_vec", self.gamma_cicr_vec, c_pos)
        )
        if surprise is None:
            ext_drive = micro_input
            drive = micro_input + gamma_c * c_pos
        else:
            surp = self._align_surprise(
                surprise.to(device=c_pos.device, dtype=c_pos.dtype), (c_pos.shape[0], c_pos.shape[1])
            )
            ext_drive = micro_input + self.kappa_ne * surp
            drive = ext_drive + gamma_c * c_pos

        # 1. Nonlinear Hill SERCA uptake pump + basal PMCA clearance
        c_sq = c_pos * c_pos
        serca_sink = self.v_serca * (c_sq / (self.k_serca * self.k_serca + c_sq)) + self.lambda_leak * c_pos

        # 2. Suprathreshold Calcium-Induced Calcium Release gated by IP3R2 availability (1 - r)
        cicr_inflow = (1.0 - r_pos) * self.cicr_gate(drive)

        # 3. Sparse Connexin-43 gap-junction diffusion: -kappa_gap * (c @ L^T), L is symmetric.
        # Elementwise reduction avoids allocating an 8.1 MB cuBLAS workspace per CUDA capture stream for tiny A!
        lap = self.laplacian
        if lap.device != c_pos.device or lap.dtype != c_pos.dtype:
            lap = lap.to(device=c_pos.device, dtype=c_pos.dtype)
        diffusion = self.kappa_gap * (c_pos.unsqueeze(-1) * lap.unsqueeze(0)).sum(dim=1)

        c_next = torch.clamp(c_pos + self.dt * (-serca_sink + cicr_inflow - diffusion), min=0.0, max=1.0)
        r_raw = self.refractory_step_raw(c_pos, r_pos)
        r_next = r_raw if self.refractory_mode == "asymmetric" else torch.clamp(r_raw, min=0.0, max=1.0)

        # 4. Optional perisynaptic microdomain subthreshold channel (convex [0, 1] invariant!)
        m_next: Optional[torch.Tensor] = None
        if self.use_dual_compartment:
            m_cur = c_pos.new_zeros(c_pos.shape) if m is None else torch.clamp(m, min=0.0, max=1.0)
            eta_m = (
                self.eta_micro
                if self.eta_micro_vec is None
                else self._match_micro_vec("eta_micro_vec", self.eta_micro_vec, c_pos)
            )
            m_drive = torch.clamp(ext_drive, min=0.0, max=1.0)
            m_next = (1.0 - eta_m) * m_cur + eta_m * m_drive

        return AstrocyteState(
            c=c_next, r=r_next, mod_gain=self.modulation_gain(c_next, m=m_next), m=m_next
        )

    def step(
        self,
        micro_input: torch.Tensor,
        surprise: Optional[torch.Tensor] = None,
    ) -> AstrocyteState:
        """Advance persistent `(ca, ref, [micro])` state by one step — runs identically in `train()` and `eval()`."""
        if micro_input.ndim == 1:
            micro_input = micro_input.unsqueeze(0)
        bsz = micro_input.shape[0]
        if self.ca.shape[0] != bsz or self.ca.device != micro_input.device or self.ca.dtype != micro_input.dtype:
            self.reset_state(batch_size=bsz, device=micro_input.device, dtype=micro_input.dtype)

        m_in = self.micro if self.use_dual_compartment else None
        nxt = self.step_functional(self.ca, self.ref, micro_input=micro_input, surprise=surprise, m=m_in)
        self.ca.copy_(nxt.c.detach())
        self.ref.copy_(nxt.r.detach())
        if nxt.m is not None:
            self.micro.copy_(nxt.m.detach())
        return nxt

    def forward(
        self,
        micro_sequence: torch.Tensor,
        surprise_sequence: Optional[torch.Tensor] = None,
        reset: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Roll the excitable Ca2+ syncytium over `[T, A]` or `[B, T, A]` continuous microdomain traces."""
        squeeze_batch = micro_sequence.ndim == 2
        if squeeze_batch:
            micro_sequence = micro_sequence.unsqueeze(0)
        bsz, t_len, _ = micro_sequence.shape

        if reset:
            self.reset_state(batch_size=bsz, device=micro_sequence.device, dtype=micro_sequence.dtype)

        c_hist = []
        r_hist = []
        m_hist = []
        for t in range(t_len):
            surp_t = None
            if surprise_sequence is not None:
                surp_t = surprise_sequence[t] if squeeze_batch else surprise_sequence[:, t]
            st = self.step(micro_sequence[:, t, :], surprise=surp_t)
            c_hist.append(st.c)
            r_hist.append(st.r)
            m_hist.append(st.mod_gain)

        c_all = torch.stack(c_hist, dim=1)
        r_all = torch.stack(r_hist, dim=1)
        m_all = torch.stack(m_hist, dim=1)
        if squeeze_batch:
            return c_all.squeeze(0), r_all.squeeze(0), m_all.squeeze(0)
        return c_all, r_all, m_all
