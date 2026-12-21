"""Task 2 — Excitable 2-Variable Astrocyte Ca2+ Dynamics & Connexin-43 Gap-Junction Diffusion.

Exact 1-to-1 implementation of `docs/tdan_master_spec.md` §1.2 (Pillar 2) & §3:
- Reduced 2-variable monostable excitable Li-Rinzel (1994) / Rupprecht et al. (Nature Neurosci. 2024)
  astrocyte calcium dynamics `(c_a, r_a)` with:
    1. Saturating Hill SERCA uptake + basal PMCA clearance:
           S(c_a) = v_serca * c_a^2 / (K_s^2 + c_a^2) + lambda_leak * c_a
    2. Zero-anchored Calcium-Induced Calcium Release (CICR) gated by slow IP3R2
       refractory inactivation `(1 - r_a)`:
           drive_a = I_a + gamma_cicr * c_a + kappa_ne * surp
           phi_cicr(drive_a) = clamp((sigmoid(g_cicr * (drive_a - theta_cicr)) - sig0) / (1 - sig0), 0)
           where sig0 = sigmoid(-g_cicr * theta_cicr), ensuring exact resting fixed point (c, r) = (0, 0).
    3. Sparse symmetric positive semi-definite Connexin-43 graph Laplacian diffusion `-kappa_gap * (L c)_a`.
- Update equations:
      c_a(t+1) = clip_[0,1]( c_a + dt * (-S(c_a) + (1 - r_a) * phi_cicr(drive_a) - kappa_gap * (L_Cx43 c)_a) )
      r_a(t+1) = clip_[0,1]( r_a + (dt / tau_ref) * (c_a - r_a) )
- Guarantees checked at construction:
    * Discrete maximum principle (positivity): dt * (lambda_leak + v_serca / (2*K_s) + kappa_gap * d_max) < 1.0
    * Explicit-Euler spectral non-oscillatory CFL:
          dt * (lambda_leak + (3*sqrt(3)/8)*(v_serca/K_s) + kappa_gap * lambda_max(L)) < 1.0
    * Local exponential resting stability at (0, 0): gamma_cicr * g_cicr * sig0 < lambda_leak
- Runs identically during `train()` AND `eval()` with zero label access; online state buffers
  `(ca, ref)` are registered with `persistent=False` so checkpoint loading is batch-size invariant.
- Strictly adheres to the TDAN ML Blacklist (zero ReLU/RMSNorm/AdamW, zero `.backward()`,
  zero `.item()/.tolist()/.cpu()/.numpy()/.data`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class AstrocyteState:
    """Snapshot of the 2-variable excitable astrocyte state `(c, r)` and synaptic modulation gain."""

    c: torch.Tensor  # [B, A] Free intracellular Ca2+ concentration in [0, 1]
    r: torch.Tensor  # [B, A] Slow IP3R2 refractory inactivation variable in [0, 1]
    mod_gain: torch.Tensor  # [B, A] Tripartite conductance modulation signal psi(c)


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
        g_cicr: float = 14.0,
        theta_cicr: float = 0.56,
        gamma_cicr: float = 1.25,
        kappa_ne: float = 0.5,
        kappa_gap: float = 0.65,
        tau_ref: float = 7.0,
        alpha_mod: float = 2.0,
        c_base: float = 0.15,
    ) -> None:
        super().__init__()
        if num_astrocytes < 1:
            raise ValueError(f"num_astrocytes must be >= 1, got {num_astrocytes}")
        if (
            dt <= 0.0
            or v_serca <= 0.0
            or k_serca <= 0.0
            or lambda_leak < 0.0
            or g_cicr <= 0.0
            or theta_cicr <= 0.0
            or gamma_cicr < 0.0
            or tau_ref <= dt
        ):
            raise ValueError(
                "Physical constants must satisfy dt,v_serca,k_serca,g_cicr,theta_cicr > 0, "
                "lambda_leak,gamma_cicr >= 0, tau_ref > dt"
            )
        if kappa_gap < 0.0:
            raise ValueError(f"kappa_gap must be >= 0, got {kappa_gap}")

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

        sig0 = 1.0 / (1.0 + math.exp(g_cicr * theta_cicr))
        # Exact local exponential stability of resting fixed point (0, 0): d(phi_cicr)/dc|_0 * gamma_cicr < lambda_leak
        # Since d/dz[(sigmoid(g*(z-th)) - sig0)/(1 - sig0)]|_{z=0} = g * sig0 * (1 - sig0) / (1 - sig0) = g * sig0
        resting_cicr_slope = gamma_cicr * g_cicr * sig0
        if resting_cicr_slope >= lambda_leak:
            raise ValueError(
                f"Unstable resting equilibrium (0, 0): gamma_cicr*g_cicr*sig0={resting_cicr_slope:.4f} >= lambda_leak={lambda_leak:.4f}"
            )

        self.num_astrocytes = int(num_astrocytes)
        self.topology = str(topology)
        self.dt = float(dt)
        self.v_serca = float(v_serca)
        self.k_serca = float(k_serca)
        self.lambda_leak = float(lambda_leak)
        self.g_cicr = float(g_cicr)
        self.theta_cicr = float(theta_cicr)
        self.gamma_cicr = float(gamma_cicr)
        self.kappa_ne = float(kappa_ne)
        self.kappa_gap = float(kappa_gap)
        self.tau_ref = float(tau_ref)
        self.alpha_mod = float(alpha_mod)
        self.c_base = float(c_base)
        self.cfl_positivity = float(cfl_positivity)
        self.cfl_spectral = float(cfl_spectral)
        self.sig0 = float(sig0)
        self.inv_sig_span = float(1.0 / (1.0 - sig0))

        self.register_buffer("laplacian", lap)
        # Dynamic online state buffers: persistent=False so load_state_dict() is batch-size invariant
        self.register_buffer("ca", torch.zeros(1, self.num_astrocytes), persistent=False)
        self.register_buffer("ref", torch.zeros(1, self.num_astrocytes), persistent=False)

    def reset_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> AstrocyteState:
        """Reset intracellular `(c, r)` states to exact resting equilibrium `(0, 0)`."""
        dev = self.laplacian.device if device is None else device
        dtp = self.laplacian.dtype if dtype is None else dtype
        c0 = torch.zeros(batch_size, self.num_astrocytes, device=dev, dtype=dtp)
        r0 = torch.zeros(batch_size, self.num_astrocytes, device=dev, dtype=dtp)
        self.ca = c0
        self.ref = r0
        return AstrocyteState(c=c0, r=r0, mod_gain=self.modulation_gain(c0))

    def modulation_gain(self, c: torch.Tensor) -> torch.Tensor:
        """Tripartite conductance modulation `psi(c) = tanh(alpha_mod * max(0, c - c_base))`."""
        excess = torch.clamp(c - self.c_base, min=0.0)
        return torch.tanh(self.alpha_mod * excess)

    def cicr_gate(self, drive: torch.Tensor) -> torch.Tensor:
        """Zero-anchored CICR release gate: `phi_cicr(0) = 0`, saturating monotonically to `1`."""
        raw = (torch.sigmoid(self.g_cicr * (drive - self.theta_cicr)) - self.sig0) * self.inv_sig_span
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

    def step_functional(
        self,
        c: torch.Tensor,
        r: torch.Tensor,
        micro_input: torch.Tensor,
        surprise: Optional[torch.Tensor] = None,
    ) -> AstrocyteState:
        """Pure stateless step `(c, r, I_micro, surp) -> AstrocyteState(c', r', mod_gain)`."""
        if micro_input.ndim != 2 or micro_input.shape[1] != self.num_astrocytes:
            raise ValueError(f"Expected micro_input [B, {self.num_astrocytes}], got {tuple(micro_input.shape)}")
        c_pos = torch.clamp(c, min=0.0, max=1.0)
        r_pos = torch.clamp(r, min=0.0, max=1.0)

        if surprise is None:
            drive = micro_input + self.gamma_cicr * c_pos
        else:
            surp = self._align_surprise(surprise.to(device=c_pos.device, dtype=c_pos.dtype), (c_pos.shape[0], c_pos.shape[1]))
            drive = micro_input + self.gamma_cicr * c_pos + self.kappa_ne * surp

        # 1. Nonlinear Hill SERCA uptake pump + basal PMCA clearance
        c_sq = c_pos * c_pos
        serca_sink = self.v_serca * (c_sq / (self.k_serca * self.k_serca + c_sq)) + self.lambda_leak * c_pos

        # 2. Suprathreshold Calcium-Induced Calcium Release gated by IP3R2 availability (1 - r)
        cicr_inflow = (1.0 - r_pos) * self.cicr_gate(drive)

        # 3. Sparse Connexin-43 gap-junction diffusion: -kappa_gap * (c @ L^T), L is symmetric
        lap = self.laplacian
        if lap.device != c_pos.device or lap.dtype != c_pos.dtype:
            lap = lap.to(device=c_pos.device, dtype=c_pos.dtype)
        diffusion = self.kappa_gap * (c_pos @ lap)

        c_next = torch.clamp(c_pos + self.dt * (-serca_sink + cicr_inflow - diffusion), min=0.0, max=1.0)
        r_next = torch.clamp(r_pos + (self.dt / self.tau_ref) * (c_pos - r_pos), min=0.0, max=1.0)
        return AstrocyteState(c=c_next, r=r_next, mod_gain=self.modulation_gain(c_next))

    def step(
        self,
        micro_input: torch.Tensor,
        surprise: Optional[torch.Tensor] = None,
    ) -> AstrocyteState:
        """Advance persistent `(ca, ref)` state by one step — runs identically in `train()` and `eval()`."""
        if micro_input.ndim == 1:
            micro_input = micro_input.unsqueeze(0)
        bsz = micro_input.shape[0]
        if self.ca.shape[0] != bsz or self.ca.device != micro_input.device or self.ca.dtype != micro_input.dtype:
            self.reset_state(batch_size=bsz, device=micro_input.device, dtype=micro_input.dtype)

        nxt = self.step_functional(self.ca, self.ref, micro_input=micro_input, surprise=surprise)
        self.ca = nxt.c.detach()
        self.ref = nxt.r.detach()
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
