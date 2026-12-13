"""First-Principles Dynamic-Spine Deep Dendritic-Astrocytic Operators & Metaplastic Optimizer.

Exact 1-to-1 PyTorch translation of the 5-Layer Lean 4 formal specification (`formal/mgdan/MGDAN/`):
- `Primitives.lean`: `P0` (PV+ Lateral Centering shift-invariance), `P1/P1c` (BCM sliding vigilance
  radius), `P2` (non-dead sensitivity; strongest case `ZeroAct` df/dz = 1), `P4-P8` (two-timescale
  continuous-mass astrocyte state), `P9a/P9b/P10` (commutative Astrocytic Associative Memory).
- `ForwardFlow.lean`: `F1` (`trainForward == evalForward`, zero `targets`), `F2` (zero-init static
  equivalence), `F4` (pool parity `2*S*d = 2*d*d`), `F5` (Dynamic Spine Pool conservation
  `sum_m r_m(t) + r_free(t) = S`), `F6` (zero-init synaptogenesis continuity), `F7` (strict
  free-spine silence), `F8` (multi-layer sparse glial orthogonality), `F9` (inter-laminar `C`).
- `OptimizerStep.lean`: `O1` (bit-exact zero drift), `O4` (LC-NE fast state reset clearing `mom` & `var`),
  `O5a/O5b` (dynamic per-spine metaplastic inheritance from `A_owner[m, s]`).
- `DynamicalSystem.lean`: `S1/S2` (Safety), `L1/L2/H1` (Liveness & Homeostasis), `D1a/D1b`
  (Synaptogenesis & MEGF10 pruning), `PNN1` (Track-2 Bio-PNN shared-backbone zero drift).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Dict, Iterable, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class CascadeConfig:
    """Typed Benna–Fusi 3-compartment cascade configuration enforcing Lean `MC2` CFL stability at construction.

    Makes unstable / non-Lyapunov cascade states unrepresentable:
    - `c1, c2, c3 > 0`, `g12, g23 >= 0`, `omega_scale >= 0`, `cascade_stride >= 1`
    - Exact CFL conditions (`MultiTimescaleCascade.lean` `MC2`):
      `dt * g12 <= c1`, `dt * (g12 + g23) <= c2`, `dt * g23 <= c3` where `dt = float(cascade_stride)`.
    """

    omega_scale: float = 0.05
    c1: float = 1.0
    c2: float = 8.0
    c3: float = 64.0
    g12: float = 0.20
    g23: float = 0.05
    cascade_stride: int = 4

    def __post_init__(self) -> None:
        if self.c1 <= 0.0 or self.c2 <= 0.0 or self.c3 <= 0.0:
            raise ValueError(f"Cascade capacities must be > 0, got ({self.c1}, {self.c2}, {self.c3})")
        if self.g12 < 0.0 or self.g23 < 0.0 or self.omega_scale < 0.0:
            raise ValueError("Cascade conductances and omega_scale must be >= 0")
        if self.cascade_stride < 1:
            raise ValueError(f"cascade_stride must be >= 1, got {self.cascade_stride}")
        dt = float(self.cascade_stride)
        if dt * self.g12 > self.c1 + 1e-9:
            raise ValueError(f"Violates Lean MC2 CFL1: dt*g12={dt * self.g12} > c1={self.c1}")
        if dt * (self.g12 + self.g23) > self.c2 + 1e-9:
            raise ValueError(f"Violates Lean MC2 CFL2: dt*(g12+g23)={dt * (self.g12 + self.g23)} > c2={self.c2}")
        if dt * self.g23 > self.c3 + 1e-9:
            raise ValueError(f"Violates Lean MC2 CFL3: dt*g23={dt * self.g23} > c3={self.c3}")


def assert_quadratic_step_regime(lr: float, curvature: float) -> None:
    """Sufficient condition `η·μ ≤ 1` for Lean `OS2a`/`CL1a` exponential IID convergence.

    `lr` is the deployed step size and `curvature` is the local quadratic loss curvature `μ`
    (data-dependent; estimate from the loss landscape before relying on the convergence bound).
    """
    if lr <= 0.0:
        raise ValueError(f"Step size must be > 0 for VD1a/OS2a, got lr={lr}")
    if lr * curvature > 1.0 + 1e-9:
        raise ValueError(
            f"Violates Lean OS2a/CL1a step regime: eta*mu={lr * curvature} > 1 "
            f"(lr={lr}, curvature={curvature})"
        )


def _validate_adam_hyperparams(lr: float, betas: Tuple[float, float], eps: float, weight_decay: float = 0.0) -> None:
    """Shared sufficient conditions for the variational bio-optimizers (Lean VD1a/VD1b/O1)."""
    if lr <= 0.0:
        raise ValueError(f"lr must be > 0 (Lean VD1a requires eta > 0), got {lr}")
    beta1, beta2 = betas
    if not (0.0 < beta1 < 1.0) or not (0.0 < beta2 < 1.0):
        raise ValueError(f"betas must lie in (0, 1), got {betas}")
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")


class HomeostaticBioAct(nn.Module):
    """Smooth non-dead homeostatic dendritic activation (Lean P2): derivative >= eps_homeo everywhere, h(0)=0."""

    def __init__(self, eps_homeo: float = 0.1) -> None:
        super().__init__()
        self.eps_homeo = eps_homeo
        self._zero_shift = (1.0 - eps_homeo) * (math.log(2.0) / 2.0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return (1.0 - self.eps_homeo) * F.softplus(z, beta=2.0) + self.eps_homeo * z - self._zero_shift


class BioDivisiveNorm(nn.Module):
    """Parameter-free biologically motivated divisive normalization (Carandini & Heeger, 2012)."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms


class DynamicSpineSyncytiumLayer(nn.Module):
    """Dynamic-Spine Cortical Layer with Astrocyte-Owned Spine Pool & Inter-Laminar Coupling.

    Exact 1-to-1 PyTorch implementation of Lean 4 Layers 1-4:
    - Contiguous cortical spine pool of size `S` (`W_down [S, d_in]`, `W_up [S, d_out]`, 2 cuBLAS GEMMs).
    - Non-overlapping astrocyte ownership matrix `A_owner [M, S]` (`sum_m r_m(t) + r_free(t) == S`, Lean F5).
    - Default `act_type='zero'` (`Identity`, df/dz = 1 everywhere): verified Stage-Ib winner because
      combinatorial inter-laminar astrocyte routing + divisive norm provides full deep nonlinearity!
    - ZERO host-device sync anywhere in `route()`, `_vectorized_key_update()`, or `post_step_update()`.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_territories: int = 16,
        num_spines: Optional[int] = None,
        rank: Optional[int] = None,
        top_k: int = 4,
        act_type: Literal["zero", "homeo"] = "zero",
        dynamic_rank: bool = True,
        use_inter_laminar: bool = False,
        prev_territories: Optional[int] = None,
        route_temp: float = 8.0,
        inv_two_sigma_sq: float = 2.5,
        bcm_kappa: float = 0.85,
        ood_batch_frac: float = 0.15,
        lambda_sync: float = 0.65,
        alpha_res: float = 0.75,
        tau_a: float = 3.0,
        theta_a: Optional[float] = None,
        alpha_spend: Optional[float] = None,
        loss_thresh: float = 0.85,
        sat_thresh: float = 0.20,
        e_min_replenish: float = 0.85,
        key_lr: float = 0.20,
        astro_stride: int = 8,
        min_maturity_steps: Optional[float] = None,
        eps_homeo: float = 0.1,
        use_astrocyte: bool = True,
        use_forward_gain: bool = True,
        use_metabolic_gate: bool = True,
        use_structural_updates: bool = True,
        zero_init_up: bool = False,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.M = num_territories
        if num_spines is not None:
            self.S = num_spines
        elif rank is not None:
            self.S = num_territories * rank
        else:
            self.S = max(d_out, num_territories * 8)
        self.r = max(1, self.S // max(1, num_territories))
        self.top_k = min(top_k, num_territories)
        if act_type not in ("zero", "homeo"):
            raise ValueError(f"Illegal act_type={act_type!r}; expected 'zero' or 'homeo'")
        if num_territories < 1 or top_k < 1:
            raise ValueError(f"num_territories and top_k must be >= 1, got {num_territories}/{top_k}")
        eff_theta = (0.5 / float(num_territories)) if theta_a is None else float(theta_a)
        eff_alpha = (1.5 * float(num_territories)) if alpha_spend is None else float(alpha_spend)
        # Sufficient conditions backed by Lean hypotheses (P4-P8, CT1, P2, VD1d, CL1, SF1-SF2):
        if tau_a <= 1.0:
            raise ValueError(f"tau_a must be > 1.0 so inv_tau=1/tau_a in (0,1) (Lean CT1b), got {tau_a}")
        if eff_alpha < 0.0:
            raise ValueError(f"alpha_spend must be >= 0 (Lean astroSpend/SF2), got {eff_alpha}")
        if not (0.0 <= eff_theta <= 1.0):
            raise ValueError(f"theta_a spend threshold must lie in [0,1] (Lean SF1), got {eff_theta}")
        if not (0.0 <= eps_homeo < 1.0):
            raise ValueError(f"eps_homeo must lie in [0,1) (Lean P2 non-dead derivative), got {eps_homeo}")
        if route_temp <= 0.0:
            raise ValueError(f"route_temp must be > 0 (softmax temperature), got {route_temp}")
        if inv_two_sigma_sq <= 0.0:
            raise ValueError(f"inv_two_sigma_sq must be > 0, got {inv_two_sigma_sq}")
        if not (0.0 <= bcm_kappa):
            raise ValueError(f"bcm_kappa must be >= 0, got {bcm_kappa}")
        if not (0.0 <= ood_batch_frac <= 1.0):
            raise ValueError(f"ood_batch_frac must lie in [0,1], got {ood_batch_frac}")
        if lambda_sync < 0.0:
            raise ValueError(f"lambda_sync must be >= 0 (Lean F9 coupling), got {lambda_sync}")
        if alpha_res < 0.0:
            raise ValueError(f"alpha_res must be >= 0, got {alpha_res}")
        if not (0.0 <= key_lr <= 1.0):
            raise ValueError(f"key_lr is a convex lerp weight, must lie in [0,1] (Lean P1), got {key_lr}")
        if not (0.0 <= sat_thresh <= 1.0):
            raise ValueError(f"sat_thresh must lie in [0,1] (budget range), got {sat_thresh}")
        if loss_thresh <= 0.0:
            raise ValueError(f"loss_thresh must be > 0, got {loss_thresh}")
        if not (0.0 <= e_min_replenish <= 1.0):
            raise ValueError(f"e_min_replenish is a budget fraction, must lie in [0,1] (Lean H1), got {e_min_replenish}")
        if num_territories < 1 or top_k < 1:
            raise ValueError(f"num_territories and top_k must be >= 1, got {num_territories}/{top_k}")
        self.act_type = act_type
        self.dynamic_rank = dynamic_rank and use_astrocyte
        self.use_inter_laminar = use_inter_laminar and (prev_territories is not None)
        self.route_temp = route_temp
        self.inv_two_sigma_sq = inv_two_sigma_sq
        self.bcm_kappa = bcm_kappa
        self.ood_batch_frac = ood_batch_frac
        self.lambda_sync = lambda_sync
        self.alpha_res = alpha_res
        self.tau_a = tau_a
        self.theta_a = eff_theta
        self.alpha_spend = eff_alpha
        self.loss_thresh = loss_thresh
        self.sat_thresh = sat_thresh
        self.e_min_replenish = e_min_replenish
        self.key_lr = key_lr
        self.astro_stride = max(1, astro_stride)
        self.min_maturity_steps = float(12.0 * self.astro_stride) if min_maturity_steps is None else float(min_maturity_steps)
        self.use_astrocyte = use_astrocyte
        self.use_forward_gain = use_forward_gain
        self.use_metabolic_gate = use_metabolic_gate
        self.use_structural_updates = use_structural_updates
        self.residual = residual and (d_in == d_out)

        # Contiguous cortical spine pool (axis 0 == spine s for O1/O5 per-spine metaplastic gating)
        self.W_down = nn.Parameter(torch.empty(self.S, d_in))
        self.b_down = nn.Parameter(torch.zeros(self.S))
        self.W_up = nn.Parameter(torch.empty(self.S, d_out))
        nn.init.kaiming_uniform_(self.W_down, a=math.sqrt(5))
        if zero_init_up:
            nn.init.zeros_(self.W_up)
        else:
            bound = 1.0 / math.sqrt(max(1, self.r * self.top_k))
            nn.init.uniform_(self.W_up, -bound, bound)

        self.act: nn.Module = nn.Identity() if act_type == "zero" else HomeostaticBioAct(eps_homeo=eps_homeo)
        self.norm = BioDivisiveNorm(d_out)

        # Astrocyte-to-Spine Non-Overlapping Ownership Matrix A_owner [M, S] (Lean F5 & D1)
        A_init = torch.zeros(num_territories, self.S)
        if not self.dynamic_rank:
            per_m = self.S // num_territories
            self.r_min = per_m
            self.r_max = per_m
            for m in range(num_territories):
                lo = m * per_m
                hi = self.S if m == num_territories - 1 else (m + 1) * per_m
                A_init[m, lo:hi] = 1.0
        else:
            max_per_m = max(1, self.S // num_territories)
            r_seed = min(max_per_m, max(4, (3 * self.S) // (4 * num_territories)))
            self.r_min = min(r_seed, max(4, self.S // (2 * num_territories)))
            self.r_max = min(self.S, max(r_seed, min(max(r_seed, self.S // 3), max(r_seed * 2, 2 * max_per_m))))
            for m in range(num_territories):
                A_init[m, m * r_seed : (m + 1) * r_seed] = 1.0
        self.register_buffer("A_owner", A_init)
        self.register_buffer("spine_util", torch.ones(self.S) * 0.1)
        self.register_buffer("spine_age", torch.zeros(self.S))
        self.register_buffer("_spine_gamma", torch.ones(self.S))
        self.register_buffer("_spine_reset", torch.zeros(self.S))

        # Unsupervised self-organizing dendritic keys + BCM sliding receptive radius (Lean P0, P1, P1c)
        self.register_buffer("keys", F.normalize(torch.randn(num_territories, d_in), dim=-1, eps=1e-6))
        self.register_buffer("key_committed", torch.zeros(num_territories))
        self.register_buffer("bcm_d2_mean", torch.full((num_territories,), 1.0))
        self.register_buffer("bcm_d2_var", torch.full((num_territories,), 0.06))
        self.register_buffer("_frontier_tie", -1e-3 * torch.arange(num_territories, dtype=torch.float32).unsqueeze(0))
        self.register_buffer("_cached_uncomm_aff", torch.full((1, num_territories), -1.1 * inv_two_sigma_sq))
        self.register_buffer("_cached_is_comm", torch.zeros(1, num_territories, dtype=torch.bool))
        self.register_buffer("_default_eff_r", torch.tensor(1.1))
        self.register_buffer("_neg_inf_util", torch.full((self.S,), -1e9))

        # Inter-laminar Hebbian gap-junction coupling C [M_prev, M] (Lean F9)
        if self.use_inter_laminar and prev_territories is not None:
            if prev_territories == num_territories:
                C0 = torch.eye(prev_territories, num_territories)
            else:
                C0 = torch.full((prev_territories, num_territories), 1.0 / float(num_territories))
            self.register_buffer("C_laminar", C0)
        else:
            self.C_laminar = None

        # Two-timescale continuous-mass astrocyte state (Lean P4-P8, S1, L1, H1)
        self.register_buffer("astro_ca", torch.zeros(num_territories))
        self.register_buffer("metabolic_budget", torch.ones(num_territories))
        self.register_buffer("last_active_step", torch.zeros(num_territories))
        self.register_buffer("_cached_gamma", torch.ones(num_territories))
        self.register_buffer("loss_fast", torch.tensor(2.0))
        self.register_buffer("loss_slow", torch.tensor(2.0))
        self.register_buffer("loss_init", torch.tensor(2.0))
        self.register_buffer("loss_min", torch.tensor(2.0))
        self.register_buffer("loss_initialized", torch.tensor(0.0))
        self.register_buffer("shift_trace", torch.tensor(0.0))
        self.register_buffer("_one_scalar", torch.tensor(1.0))

        self._step_int: int = 0
        self._has_reset: bool = False
        self._last_pi: Optional[torch.Tensor] = None
        self._last_prev_pi: Optional[torch.Tensor] = None
        self._last_h_hat: Optional[torch.Tensor] = None
        self._last_u_abs: Optional[torch.Tensor] = None
        self._refresh_gamma()

    @torch.no_grad()
    def _refresh_gamma(self) -> None:
        """Refresh domain gamma, per-spine inherited gamma (Lean O5a/O5b), and routing caches."""
        if (not self.use_astrocyte) or (not self.use_metabolic_gate):
            self._cached_gamma.fill_(1.0)
        else:
            self._cached_gamma.copy_(((self.metabolic_budget - 0.05) / 0.50).clamp(0.0, 1.0))

        # Exact Lean O5: gamma_spine[s] = sum_m A[m, s] * gamma_m + (1 - sum_m A[m, s])
        owned_mask = self.A_owner.sum(dim=0).clamp(0.0, 1.0)
        owned_gamma = self._cached_gamma @ self.A_owner
        self._spine_gamma.copy_(owned_gamma + (1.0 - owned_mask))

        # Cache routing metadata so route() runs in minimal GPU ops
        self._cached_is_comm.copy_((self.key_committed > 0.5).unsqueeze(0))
        bcm_r = (self.bcm_d2_mean + self.bcm_kappa * torch.sqrt(self.bcm_d2_var.clamp(min=1e-4))).clamp(0.20, 1.95)
        cnt = self.key_committed.sum()
        mean_r = (bcm_r * self.key_committed).sum() / cnt.clamp(min=1.0)
        eff_r = torch.where(cnt > 0.5, mean_r, self._default_eff_r)
        self._cached_uncomm_aff.copy_((-eff_r * self.inv_two_sigma_sq) + self._frontier_tie)

    def get_domain_gammas(self) -> torch.Tensor:
        return self._cached_gamma

    def get_spine_gammas(self) -> torch.Tensor:
        return self._spine_gamma

    def get_spine_reset_mask(self) -> torch.Tensor:
        return self._spine_reset

    def metaplastic_param_specs(
        self,
    ) -> List[Tuple[nn.Parameter, Callable[[], torch.Tensor], Callable[[], torch.Tensor]]]:
        """Return `(param, gamma_getter, reset_getter)` pairs aligned with axis 0 == spine s (Lean O1/O4/O5)."""
        return [
            (self.W_down, self.get_spine_gammas, self.get_spine_reset_mask),
            (self.b_down, self.get_spine_gammas, self.get_spine_reset_mask),
            (self.W_up, self.get_spine_gammas, self.get_spine_reset_mask),
        ]

    @staticmethod
    def _pv_lateral_center(h: torch.Tensor) -> torch.Tensor:
        """Zero-state PV+ lateral centering (Lean P0: exact positive-cone shift & permutation invariance)."""
        return F.normalize(h - h.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)

    def _route_with_hat(
        self,
        h: torch.Tensor,
        prev_pi: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure localized dendritic affinity routing returning cached `h_hat` (ZERO duplicate centering)."""
        h_hat = self._pv_lateral_center(h.detach())
        # d^2 = 2*(1 - cos) => -d^2 * inv = 2*inv*(cos - 1)
        comm_aff = (F.linear(h_hat, self.keys) - 1.0) * (2.0 * self.inv_two_sigma_sq)
        if self.use_astrocyte:
            affinity = torch.where(self._cached_is_comm, comm_aff, self._cached_uncomm_aff)
        else:
            affinity = comm_aff

        # Inter-laminar Hebbian gap-junction coupling C^(l-1 -> l) (Lean F9)
        if prev_pi is not None and self.lambda_sync > 0.0:
            if self.use_inter_laminar and self.C_laminar is not None and prev_pi.shape[-1] == self.C_laminar.shape[0]:
                coupled = prev_pi.detach() @ self.C_laminar
                coupled = coupled / coupled.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                affinity = affinity + self.lambda_sync * coupled
            elif prev_pi.shape[-1] == self.M:
                affinity = affinity + self.lambda_sync * prev_pi.detach()

        if not self.use_forward_gain:
            pi_full = torch.full((h.shape[0], self.M), 1.0 / float(self.M), device=h.device, dtype=h.dtype)
            topk_vals, topk_idx = torch.topk(affinity, k=self.top_k, dim=-1)
            topk_pi = F.softmax(topk_vals * self.route_temp, dim=-1)
            return pi_full, topk_pi, topk_idx, h_hat

        topk_vals, topk_idx = torch.topk(affinity, k=self.top_k, dim=-1)
        topk_pi = F.softmax(topk_vals * self.route_temp, dim=-1)
        pi_full = torch.zeros_like(affinity)
        pi_full.scatter_(1, topk_idx, topk_pi)
        return pi_full, topk_pi, topk_idx, h_hat

    def route(
        self,
        h: torch.Tensor,
        prev_pi: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure localized dendritic affinity routing (ZERO targets, ZERO host sync, Lean P0/P1/F1)."""
        pi_full, topk_pi, topk_idx, _ = self._route_with_hat(h, prev_pi=prev_pi)
        return pi_full, topk_pi, topk_idx

    @torch.no_grad()
    def _vectorized_key_update(self, h_hat: torch.Tensor, pi_full: torch.Tensor) -> None:
        """Error-guided BCM-adaptive OOD-cluster recruitment & WTA refinement (Lean E3 + R1, ZERO host sync)."""
        comm_mask = self.key_committed > 0.5
        dist_sq = (2.0 * (1.0 - F.linear(h_hat, self.keys))).clamp(min=0.0)
        # Error-guided territory splitting (Lean E3): tighten BCM radius during high residual error spikes
        # so entangled intra-territory clusters recruit a fresh territory instead of staying linear!
        err_spike = (self.loss_fast > 1.25 * self.loss_slow).to(h_hat.dtype)
        eff_kappa = self.bcm_kappa * (1.0 - 0.35 * err_spike)
        bcm_r = (self.bcm_d2_mean + eff_kappa * torch.sqrt(self.bcm_d2_var.clamp(min=1e-4))).clamp(0.20, 1.95)

        excess = torch.where(comm_mask.unsqueeze(0), dist_sq - bcm_r.unsqueeze(0), torch.full_like(dist_sq, 4.0))
        min_ex = excess.min(dim=-1).values
        ood_mask = min_ex > 0.0
        has_ood = ood_mask.to(h_hat.dtype).mean() >= self.ood_batch_frac
        uncomm = (~comm_mask) & (self._cached_gamma > 0.0)
        should_rec = (has_ood & uncomm.any()).to(h_hat.dtype)
        slot_oh = F.one_hot(uncomm.to(torch.long).argmax(), num_classes=self.M).to(h_hat.dtype)

        anc = h_hat[min_ex.argmax()]
        ood_w = ood_mask.to(h_hat.dtype) * F.relu(h_hat @ anc).pow(2)
        ood_sum = ood_w.sum().clamp(min=1e-6)
        new_c = F.normalize((ood_w.unsqueeze(-1) * h_hat).sum(dim=0) / ood_sum, dim=-1, eps=1e-6)

        rec_w = (should_rec * slot_oh).unsqueeze(-1)
        rec_keys = self.keys * (1.0 - rec_w) + rec_w * new_c.unsqueeze(0)
        new_comm = torch.maximum(self.key_committed, should_rec * slot_oh)

        # Initialize newly recruited territory's BCM receptive radius from its local OOD cluster spread
        d2_n = (2.0 * (1.0 - h_hat @ new_c)).clamp(min=0.0)
        im = ((ood_w * d2_n).sum() / ood_sum).clamp(min=0.20)
        iv = ((ood_w * (d2_n - im).pow(2)).sum() / ood_sum).clamp(min=0.02)
        sm = should_rec * slot_oh
        self.bcm_d2_mean.copy_(self.bcm_d2_mean * (1.0 - sm) + sm * im)
        self.bcm_d2_var.copy_(self.bcm_d2_var * (1.0 - sm) + sm * iv)

        # Winner-take-all refinement ONLY for already-committed plastic territories (gamma_m > 0)
        win_oh = F.one_hot(pi_full.argmax(dim=-1), num_classes=self.M).to(h_hat.dtype)
        wm = win_oh.sum(dim=0)
        hw = ((wm > 0.5) & comm_mask).to(h_hat.dtype)
        cent = (win_oh.t() @ h_hat) / wm.clamp(min=1.0).unsqueeze(-1)
        elr = (self.key_lr * self._cached_gamma * hw).unsqueeze(-1)
        self.keys.copy_(F.normalize((1.0 - elr) * rec_keys + elr * cent, dim=-1, eps=1e-6))
        self.key_committed.copy_(new_comm)

        # Track BCM intra-territory distance mean & variance ONLY for plastic territories
        d2_wm = (win_oh * dist_sq).sum(dim=0) / wm.clamp(min=1.0)
        d2_wv = (win_oh * (dist_sq - self.bcm_d2_mean.unsqueeze(0)).pow(2)).sum(dim=0) / wm.clamp(min=1.0)
        slr = 0.15 * self._cached_gamma * hw
        self.bcm_d2_mean.copy_((1.0 - slr) * self.bcm_d2_mean + slr * d2_wm)
        self.bcm_d2_var.copy_((1.0 - slr) * self.bcm_d2_var + slr * d2_wv.clamp(min=0.01))

    def forward(
        self,
        h: torch.Tensor,
        prev_pi: Optional[torch.Tensor] = None,
        return_glia: bool = False,
    ):
        """Forward pass (Lean F1: strictly pure of targets -> train == eval bit-identically; Lean F7: zero free leak)."""
        orig_shape = h.shape
        if h.ndim > 2:
            h_2d = h.reshape(-1, orig_shape[-1])
            prev_2d = prev_pi.reshape(-1, prev_pi.shape[-1]) if prev_pi is not None else None
        else:
            h_2d = h
            prev_2d = prev_pi

        pi_full, _, _, h_hat = self._route_with_hat(h_2d, prev_pi=prev_2d)

        # Exact Lean F7: spine_gate = pi @ A_owner ONLY (free spines stay strictly silent = 0!)
        spine_gate = torch.matmul(pi_full, self.A_owner)  # [N, S]
        u = self.act(F.linear(h_2d, self.W_down, self.b_down))  # [N, S]
        z_glia = u * spine_gate  # [N, S] sparse astrocyte-gated dendritic code (Lean F8)
        comp_out = torch.matmul(z_glia, self.W_up)  # [N, d_out]

        if self.training and (self._step_int == 0 or (self._step_int + 1) % self.astro_stride == 0):
            self._last_pi = pi_full.detach()
            self._last_prev_pi = prev_2d.detach() if prev_2d is not None else None
            self._last_h_hat = h_hat
            self._last_u_abs = z_glia.detach().abs().mean(dim=0)

        out_2d = self.norm(h_2d + self.alpha_res * comp_out) if self.residual else self.norm(comp_out)

        if len(orig_shape) > 2:
            out = out_2d.reshape(*orig_shape[:-1], self.d_out)
            pi_out = pi_full.reshape(*orig_shape[:-1], self.M)
            if return_glia:
                return out, pi_out, z_glia.reshape(*orig_shape[:-1], self.S)
            return out, pi_out
        if return_glia:
            return out_2d, pi_full, z_glia
        return out_2d, pi_full

    @torch.no_grad()
    def set_last_loss(self, loss_val: float | torch.Tensor) -> None:
        if isinstance(loss_val, torch.Tensor):
            l_t = loss_val.detach()
            if l_t.device != self.loss_fast.device or l_t.dtype != self.loss_fast.dtype:
                l_t = l_t.to(device=self.loss_fast.device, dtype=self.loss_fast.dtype)
        else:
            l_t = self.loss_fast.new_tensor(float(loss_val))

        is_init = self.loss_initialized > 0.5
        init_next = torch.where(is_init, self.loss_init, l_t.clamp(min=1e-6))
        fast_next = torch.where(is_init, 0.5 * self.loss_fast + 0.5 * l_t, l_t)
        slow_next = torch.where(is_init, 0.9 * self.loss_slow + 0.1 * l_t, l_t)
        min_next = torch.where(is_init, torch.minimum(self.loss_min, slow_next), l_t.clamp(min=1e-6))

        # Scale-free endogenous regime-shift trigger (Lean CL1a/CL1b/SF3):
        base_min = min_next.clamp(min=1e-6)
        base_init = init_next.clamp(min=1e-6)
        mastered = (base_min / base_init) < 0.55
        shifted = (l_t > 2.2 * base_min) & (l_t > 0.35 * base_init)
        is_shift = is_init & mastered & shifted

        self.loss_init.copy_(torch.where(is_shift, l_t.clamp(min=1e-6), init_next))
        self.loss_fast.copy_(fast_next)
        self.loss_slow.copy_(torch.where(is_shift, l_t, slow_next))
        self.loss_min.copy_(torch.where(is_shift, l_t.clamp(min=1e-6), min_next))
        self.loss_initialized.fill_(1.0)
        self.shift_trace.copy_(torch.where(is_shift, self._one_scalar, self.shift_trace))

    @torch.no_grad()
    def post_step_update(self) -> None:
        """Slow-Timescale Zero-Sync Biological Astrocyte Transition (Lean L1 + H1 + D1a/D1b + SF1-SF3)."""
        self._step_int += 1
        if self._has_reset:
            self._spine_reset.zero_()
            self._has_reset = False

        if self._step_int > 1 and (self._step_int % self.astro_stride != 0):
            return
        if self._last_pi is None or self._last_h_hat is None:
            return

        pi_full = self._last_pi
        h_hat = self._last_h_hat
        prev_pi = self._last_prev_pi
        self._last_pi = None
        self._last_prev_pi = None
        self._last_h_hat = None

        # 1. Per-spine utility tracking for MEGF10 structural pruning (stride-invariant age in steps)
        if self._last_u_abs is not None:
            self.spine_util.mul_(0.85).add_(0.15 * self._last_u_abs * self.W_up.detach().norm(dim=-1))
            self.spine_age.add_(float(self.astro_stride))
            self._last_u_abs = None

        # 2. Unsupervised BCM key recruitment & WTA refinement
        if self.use_astrocyte:
            self._vectorized_key_update(h_hat, pi_full)

        # 3. Inter-laminar Hebbian gap-junction coupling update (only on plastic target columns!)
        if self.use_inter_laminar and prev_pi is not None and self.C_laminar is not None:
            if prev_pi.shape[0] == pi_full.shape[0] and prev_pi.shape[1] == self.C_laminar.shape[0]:
                co_act = (prev_pi.t() @ pi_full) / float(max(1, pi_full.shape[0]))
                c_lr = 0.08 * self._cached_gamma.unsqueeze(0)
                self.C_laminar.copy_((1.0 - c_lr) * self.C_laminar + c_lr * co_act)

        pi_bar = pi_full.mean(dim=0)

        # 4. Scale-Free Dynamic Structural Plasticity (Lean D1a/D1b + F6 + SF1/SF3)
        if self.dynamic_rank and self.use_structural_updates:
            owned_sum = self.A_owner.sum(dim=0)
            free_mask = owned_sum < 0.5
            r_per_m = self.A_owner.sum(dim=1)
            need_cap = (self.loss_fast > (1.15 * self.loss_min.clamp(min=1e-6))) | (self.loss_initialized < 0.5)
            demand = (
                pi_bar
                * self._cached_gamma
                * (self.key_committed > 0.5).to(h_hat.dtype)
                * (r_per_m < float(self.r_max)).to(h_hat.dtype)
            )
            do_grow = (need_cap & ((float(self.M) * demand.max()) > 0.5) & free_mask.any()).to(h_hat.dtype)
            m_oh = F.one_hot(demand.argmax(), num_classes=self.M).to(h_hat.dtype)
            s_oh = F.one_hot(free_mask.to(torch.long).argmax(), num_classes=self.S).to(h_hat.dtype)
            self.A_owner.add_(do_grow * torch.outer(m_oh, s_oh)).clamp_(0.0, 1.0)
            # Zero-init W_up on newly claimed spine -> exact forward continuity (Lean F6!)
            self.W_up.mul_((1.0 - do_grow * s_oh).unsqueeze(-1))
            self._spine_reset.copy_(torch.maximum(self._spine_reset, do_grow * s_oh))

            # MEGF10 pruning with full orthogonal W_down rebirth (Lean D1b + CL2b -> discharges LoP3!)
            free_frac = (1.0 - self.A_owner.sum(dim=0)).clamp(min=0.0).mean()
            elig_m = ((self._cached_gamma > 0.5) & (self.A_owner.sum(dim=1) > float(self.r_min + 2))).to(h_hat.dtype)
            elig_s = ((elig_m @ self.A_owner) > 0.5) & (self.spine_age > self.min_maturity_steps)
            do_prune = ((free_frac < 0.25) & elig_s.any()).to(h_hat.dtype)
            p_s = torch.where(elig_s, -self.spine_util, self._neg_inf_util).argmax()
            p_oh = F.one_hot(p_s, num_classes=self.S).to(h_hat.dtype)
            prune_mask = do_prune * p_oh
            self.A_owner.mul_(1.0 - prune_mask.unsqueeze(0))
            self.W_up.mul_((1.0 - prune_mask).unsqueeze(-1))
            fresh_w = torch.randn(1, self.d_in, device=self.W_down.device, dtype=self.W_down.dtype) * math.sqrt(
                2.0 / float(max(1, self.d_in))
            )
            prune_row = prune_mask.unsqueeze(-1)
            self.W_down.copy_(self.W_down * (1.0 - prune_row) + prune_row * fresh_w)
            self.b_down.mul_(1.0 - prune_mask)
            self._spine_reset.copy_(torch.maximum(self._spine_reset, prune_mask))
            self.spine_age.mul_(1.0 - prune_mask)
            self._has_reset = True

        # 5. Shift-Gated Atomic Consolidation on PRIOR Ca2+ memory, then Ca2+ integration (Lean CL1a/CL1b + L1!)
        if self.use_astrocyte and self.use_metabolic_gate:
            # Spend ONLY using pre-shift `astro_ca` so newly recruited post-shift territories stay 100% plastic!
            spend = self.alpha_spend * F.relu(self.astro_ca - self.theta_a) * self.shift_trace
            self.shift_trace.zero_()

            # Targeted Minimal LC-NE burst recovery (Lean H1 + CL3b: reclaim top_k LRU slots, NOT M // 2!)
            do_rep = ((self.metabolic_budget.max() < self.sat_thresh) & (self.loss_fast >= self.loss_thresh)).to(h_hat.dtype)
            k_rec = self.top_k
            lru_idx = torch.topk(-self.last_active_step, k=k_rec).indices
            rep_mask = torch.zeros_like(self.metabolic_budget)
            rep_mask.scatter_(0, lru_idx, do_rep.expand(k_rec))

            self.metabolic_budget.sub_(spend).add_(rep_mask * self.e_min_replenish).clamp_(0.0, 1.0)
            self.astro_ca.mul_(1.0 - rep_mask)
            self.key_committed.mul_(1.0 - rep_mask)

            rep_spines = (rep_mask @ self.A_owner).clamp(0.0, 1.0)
            self._spine_reset.copy_(torch.maximum(self._spine_reset, rep_spines))
            self._has_reset = True

        # Continuous-mass Ca2+ integration ONLY on committed territories (strict Lean L1!)
        pi_bar_comm = pi_bar * self.key_committed if self.use_astrocyte else pi_bar
        inv_tau = 1.0 / self.tau_a
        self.astro_ca.mul_(1.0 - inv_tau).add_(inv_tau * pi_bar_comm)
        self.last_active_step.copy_(
            torch.where(
                pi_bar_comm > self.theta_a,
                self.last_active_step.new_tensor(float(self._step_int)),
                self.last_active_step,
            )
        )

        self._refresh_gamma()

    def active_flops_per_sample(self) -> int:
        """Theoretical sparse active FLOPs per sample if block-sparse gather is used (Lean F4b)."""
        route = 2 * self.M * self.d_in
        active_spines = max(1, int(round(self.S * (float(self.top_k) / float(max(1, self.M))))))
        comp = 2 * active_spines * (self.d_in + self.d_out)
        return route + comp

    def dense_flops_per_sample(self) -> int:
        """Honest executed dense FLOPs per sample matching actual dense GEMMs in `forward()`."""
        route = 2 * self.M * self.d_in
        comp = 2 * self.S * (self.d_in + self.d_out)
        return route + comp

    def rank_stats(self) -> Tuple[int, float, int, int]:
        """Return `(r_min, r_mean, r_max, free_spines)` across all `M` territories."""
        r = self.A_owner.sum(dim=1)
        free = int((1.0 - self.A_owner.sum(dim=0)).clamp(min=0.0).sum().item())
        return int(r.min().item()), float(r.mean().item()), int(r.max().item()), free


class AstrocyticAssociativeReadout(nn.Module):
    """Dual-Timescale Fast Teaching Head + Decoupled Two-Stream Astrocytic Associative Memory (Lean P9/P10).

    - Fast plastic linear head `W_fast` drives deep gradient credit assignment during training and
      handles 1-epoch continual plasticity (Permuted MNIST) when episode capture is not invoked.
    - Slow astrocytic associative memory decouples the anchored sensory stream (`f_sens`) from the
      adaptive multi-layer sparse glial stream (`f_glia`) into two compact block-diagonal Gram
      matrices `(G_sens, M_sens)` and `(G_glia, M_glia)` — cutting memory 2x, accelerating solve 8x,
      and preventing non-stationary glial eigenvalues from inverting sensory weights!
    - Both streams accumulate exact additive Hebbian outer products -> BIT-EXACT task-order
      commutativity (Lean P9a/P9b) and guaranteed PSD ridge floor (Lean P10).
    """

    def __init__(
        self,
        d_fast: int,
        d_sens: int,
        d_out: int,
        d_glia: int = 0,
        ridge_frac: float = 0.05,
        ridge_min: float = 1.0,
        glia_weight: float = 0.65,
        use_associative_eval: bool = True,
        use_zero_mean_targets: bool = True,
    ) -> None:
        super().__init__()
        self.d_fast = d_fast
        self.d_sens = d_sens
        self.d_glia = d_glia
        self.d_assoc = d_sens + d_glia
        self.d_out = d_out
        self.ridge_frac = ridge_frac
        self.ridge_min = ridge_min
        self.glia_weight = glia_weight
        self.use_associative_eval = use_associative_eval
        self.use_zero_mean_targets = use_zero_mean_targets

        self.W_fast = nn.Parameter(torch.empty(d_out, d_fast))
        self.b_fast = nn.Parameter(torch.zeros(d_out))
        nn.init.kaiming_uniform_(self.W_fast, a=math.sqrt(5))

        # Stream 1: Anchored sensory / PNN-protected associative memory
        self.register_buffer("G_gram", torch.zeros(d_sens, d_sens))
        self.register_buffer("M_assoc", torch.zeros(d_sens, d_out))
        self.register_buffer("W_assoc_cache", torch.zeros(d_sens, d_out))

        # Stream 2: Multi-layer sparse dendritic-glial associative memory (optional when d_glia > 0)
        if d_glia > 0:
            self.register_buffer("G_glia", torch.zeros(d_glia, d_glia))
            self.register_buffer("M_glia", torch.zeros(d_glia, d_out))
            self.register_buffer("W_glia_cache", torch.zeros(d_glia, d_out))
        else:
            self.G_glia = None
            self.M_glia = None
            self.W_glia_cache = None

        self.register_buffer("assoc_samples", torch.tensor(0.0))
        self._has_assoc: bool = False
        self._assoc_dirty: bool = False

    def forward(
        self,
        h_fast: torch.Tensor,
        f_sens: Optional[torch.Tensor] = None,
        f_glia: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.training or (not self.use_associative_eval) or (f_sens is None) or (not self._has_assoc):
            return F.linear(h_fast, self.W_fast, self.b_fast)
        if self._assoc_dirty:
            self._solve_assoc()
        logits = F.normalize(f_sens, dim=-1, eps=1e-6) @ self.W_assoc_cache
        if self.d_glia > 0 and f_glia is not None and self.W_glia_cache is not None:
            logits = logits + self.glia_weight * (F.normalize(f_glia, dim=-1, eps=1e-6) @ self.W_glia_cache)
        return logits

    @torch.no_grad()
    def _solve_stream(
        self, G: torch.Tensor, M: torch.Tensor, out_buf: torch.Tensor, ridge_frac: float
    ) -> None:
        d = G.shape[0]
        eye = torch.eye(d, device=G.device, dtype=G.dtype)
        mean_diag = G.diagonal().mean().clamp(min=0.0)
        lam = (ridge_frac * mean_diag).clamp(min=self.ridge_min)
        W = torch.linalg.solve(G + lam * eye, M)
        W_norm = F.normalize(W, dim=0, eps=1e-6)
        col_has_mass = (M.abs().sum(dim=0, keepdim=True) > 1e-6).to(W.dtype)
        out_buf.copy_(W_norm * col_has_mass)

    @torch.no_grad()
    def _solve_assoc(self) -> None:
        self._solve_stream(self.G_gram, self.M_assoc, self.W_assoc_cache, self.ridge_frac)
        if self.d_glia > 0 and self.G_glia is not None and self.M_glia is not None and self.W_glia_cache is not None:
            self._solve_stream(self.G_glia, self.M_glia, self.W_glia_cache, max(0.10, self.ridge_frac * 2.0))
        self._assoc_dirty = False

    @torch.no_grad()
    def _build_targets(self, y_all: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Equiangular Zero-Mean Multi-Class Targets (Lean OS1a: zero sum, margin 1 for every C >= 2)."""
        y_oh = F.one_hot(y_all.long(), num_classes=self.d_out).to(device=device, dtype=dtype)
        if self.use_zero_mean_targets and self.d_out >= 2:
            y_oh = y_oh - (1.0 / float(self.d_out))
        return y_oh

    @torch.no_grad()
    def online_hebbian_capture(
        self, f_sens_batch: torch.Tensor, y_batch: torch.Tensor, f_glia_batch: Optional[torch.Tensor] = None
    ) -> None:
        """Streaming mini-batch Hebbian accumulation bit-identical to full-task consolidation (Lean MG3b)."""
        fs = F.normalize(f_sens_batch.detach(), dim=-1, eps=1e-6)
        y_t = self._build_targets(y_batch, fs.device, fs.dtype)
        self.G_gram.add_(fs.t() @ fs)
        self.M_assoc.add_(fs.t() @ y_t)
        if self.d_glia > 0 and f_glia_batch is not None and self.G_glia is not None and self.M_glia is not None:
            fg = F.normalize(f_glia_batch.detach(), dim=-1, eps=1e-6)
            self.G_glia.add_(fg.t() @ fg)
            self.M_glia.add_(fg.t() @ y_t)
        self.assoc_samples.add_(float(fs.shape[0]))
        self._has_assoc = True
        self._assoc_dirty = True

    @torch.no_grad()
    def consolidate_episode(
        self, f_sens_all: torch.Tensor, y_all: torch.Tensor, f_glia_all: Optional[torch.Tensor] = None
    ) -> None:
        """Exact replay-free additive Hebbian capture (Lean P9a/P9b + OS1a + MG3a/MG3b)."""
        self.online_hebbian_capture(f_sens_all, y_all, f_glia_all)
        self._solve_assoc()


class TerritoryLocalAssociativeReadout(nn.Module):
    """Block-Diagonal Territory-Local Astrocytic Associative Memory (1-to-1 with Lean `DC3`).

    Each non-overlapping astrocyte territory `m in 0..M-1` maintains its OWN independent local
    Gram matrix `(G_local[m], M_local[m])` of shape `[r_feat, r_feat]` and `[r_feat, d_out]`:
    - Strict `M`-fold Gram memory reduction (`M * r^2 < (M * r)^2`, Lean `DC3`).
    - Zero cross-territory eigenvalue inversion (per-territory trace-scaled ridge `lam_m`).
    - Exact task-order commutativity (`P9b`) and streaming == batch equivalence (`MG3b`/`DC3`).
    """

    def __init__(
        self,
        num_territories: int,
        r_feat: int,
        d_fast: int,
        d_out: int,
        ridge_frac: float = 0.05,
        ridge_min: float = 1.0,
        use_associative_eval: bool = True,
        use_zero_mean_targets: bool = True,
    ) -> None:
        super().__init__()
        self.M = num_territories
        self.r_feat = r_feat
        self.d_fast = d_fast
        self.d_out = d_out
        self.ridge_frac = ridge_frac
        self.ridge_min = ridge_min
        self.use_associative_eval = use_associative_eval
        self.use_zero_mean_targets = use_zero_mean_targets

        self.W_fast = nn.Parameter(torch.empty(d_out, d_fast))
        self.b_fast = nn.Parameter(torch.zeros(d_out))
        nn.init.kaiming_uniform_(self.W_fast, a=math.sqrt(5))

        self.register_buffer("G_local", torch.zeros(num_territories, r_feat, r_feat))
        self.register_buffer("M_local", torch.zeros(num_territories, r_feat, d_out))
        self.register_buffer("W_local_cache", torch.zeros(num_territories, r_feat, d_out))
        self.register_buffer("assoc_samples", torch.tensor(0.0))
        self._has_assoc: bool = False
        self._assoc_dirty: bool = False

    @torch.no_grad()
    def _build_targets(self, y_all: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        y_oh = F.one_hot(y_all.long(), num_classes=self.d_out).to(device=device, dtype=dtype)
        if self.use_zero_mean_targets and self.d_out >= 2:
            y_oh = y_oh - (1.0 / float(self.d_out))
        return y_oh

    @torch.no_grad()
    def _solve_assoc(self) -> None:
        eye = torch.eye(self.r_feat, device=self.G_local.device, dtype=self.G_local.dtype).unsqueeze(0)
        mean_diag = self.G_local.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp(min=0.0)
        lam = (self.ridge_frac * mean_diag).clamp(min=self.ridge_min).view(self.M, 1, 1)
        W = torch.linalg.solve(self.G_local + lam * eye, self.M_local)
        self.W_local_cache.copy_(W)
        self._assoc_dirty = False

    @torch.no_grad()
    def online_hebbian_capture(
        self, pi_batch: torch.Tensor, u_local_batch: torch.Tensor, y_batch: torch.Tensor
    ) -> None:
        """Streaming per-territory Hebbian accumulation bit-identical to batch consolidation (Lean DC3)."""
        u_n = F.normalize(u_local_batch.detach(), dim=-1, eps=1e-6)
        y_t = self._build_targets(y_batch, u_n.device, u_n.dtype)
        w = pi_batch.detach().unsqueeze(-1)
        wu = w * u_n
        self.G_local.add_(torch.einsum("bmr,bms->mrs", wu, wu))
        self.M_local.add_(torch.einsum("bmr,bc->mrc", wu * w, y_t))
        self.assoc_samples.add_(float(u_n.shape[0]))
        self._has_assoc = True
        self._assoc_dirty = True

    @torch.no_grad()
    def consolidate_episode(
        self, pi_all: torch.Tensor, u_local_all: torch.Tensor, y_all: torch.Tensor
    ) -> None:
        """Exact replay-free per-territory commutative consolidation (Lean DC3)."""
        self.online_hebbian_capture(pi_all, u_local_all, y_all)
        self._solve_assoc()

    def forward(
        self,
        h_fast: torch.Tensor,
        pi: Optional[torch.Tensor] = None,
        u_local: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.training or (not self.use_associative_eval) or (pi is None) or (u_local is None) or (not self._has_assoc):
            return F.linear(h_fast, self.W_fast, self.b_fast)
        if self._assoc_dirty:
            self._solve_assoc()
        u_n = F.normalize(u_local, dim=-1, eps=1e-6)
        loc_logits = torch.einsum("bmr,mrc->bmc", u_n, self.W_local_cache)
        return torch.einsum("bm,bmc->bc", pi, loc_logits)


class MetaplasticAdamW(torch.optim.Optimizer):
    """Vectorized GPU `_foreach` Per-Spine Metaplastic AdamW with LC-NE State Reset (Lean O1 + O4 + O5).

    Supports both:
    - `gamma_map: Dict[int, Callable[[], torch.Tensor]]` (backward compatible), AND
    - `reset_map: Dict[int, Callable[[], torch.Tensor]]` (LC-NE / MEGF10 state reset clearing `exp_avg` & `exp_avg_sq`).

    Guarantee (Lean O1): `gamma == 0.0` => `exp_avg' == 0.0` AND `theta' == theta` BIT-EXACT!
    Guarantee (Lean O4): `reset == 1.0` (`keep == 0.0`) => prior `exp_avg` & `exp_avg_sq` completely erased!
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 2e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        gamma_map: Optional[Dict[int, Callable[[], torch.Tensor]]] = None,
        reset_map: Optional[Dict[int, Callable[[], torch.Tensor]]] = None,
    ) -> None:
        _validate_adam_hyperparams(lr, betas, eps, weight_decay)
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self._gamma_map: Dict[int, Callable[[], torch.Tensor]] = gamma_map or {}
        self._reset_map: Dict[int, Callable[[], torch.Tensor]] = reset_map or {}

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            ps: List[torch.Tensor] = []
            gs: List[torch.Tensor] = []
            ms: List[torch.Tensor] = []
            vs: List[torch.Tensor] = []
            gammas: List[torch.Tensor] = []
            keeps: List[torch.Tensor] = []
            has_any_reset = False
            step_val = 0

            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if len(st) == 0:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                    st["_ones"] = torch.ones([1] * p.ndim, device=p.device, dtype=p.dtype)
                st["step"] += 1
                step_val = st["step"]

                g_fn = self._gamma_map.get(id(p))
                if g_fn is not None:
                    gv = g_fn()
                    if gv.device != p.device or gv.dtype != p.dtype:
                        gv = gv.to(device=p.device, dtype=p.dtype)
                    gammas.append(gv.view([gv.shape[0]] + [1] * (p.ndim - 1)))
                else:
                    gammas.append(st["_ones"])

                r_fn = self._reset_map.get(id(p))
                if r_fn is not None:
                    rv = r_fn()
                    if rv.device != p.device or rv.dtype != p.dtype:
                        rv = rv.to(device=p.device, dtype=p.dtype)
                    keeps.append((1.0 - rv).view([rv.shape[0]] + [1] * (p.ndim - 1)))
                    has_any_reset = True
                else:
                    keeps.append(st["_ones"])

                ps.append(p)
                gs.append(p.grad)
                ms.append(st["exp_avg"])
                vs.append(st["exp_avg_sq"])

            if not ps:
                continue

            bc1 = 1.0 - beta1 ** step_val
            bc2 = 1.0 - beta2 ** step_val

            # Exact Lean O4: clear stale momentum & second-moment variance on reset spines/domains
            if has_any_reset:
                torch._foreach_mul_(ms, keeps)
                torch._foreach_mul_(vs, keeps)

            # Exact Lean O1: mom' = gamma * (beta1 * mom0 + (1 - beta1) * grad)
            torch._foreach_mul_(ms, beta1)
            torch._foreach_add_(ms, gs, alpha=1.0 - beta1)
            torch._foreach_mul_(ms, gammas)

            # var' = beta2 * var0 + (1 - beta2) * grad^2
            torch._foreach_mul_(vs, beta2)
            torch._foreach_addcmul_(vs, gs, gs, value=1.0 - beta2)

            denom = torch._foreach_sqrt(vs)
            torch._foreach_div_(denom, math.sqrt(bc2))
            torch._foreach_add_(denom, eps)
            steps = torch._foreach_div(ms, denom)
            torch._foreach_div_(steps, bc1)
            if wd != 0.0:
                torch._foreach_add_(steps, torch._foreach_mul(ps, wd))

            # Exact Lean O1: theta' = theta - lr * (gamma * upd)
            torch._foreach_mul_(steps, gammas)
            torch._foreach_add_(ps, steps, alpha=-lr)

        return loss


class HomeostaticCascadeOptimizer(torch.optim.Optimizer):
    """Group-Vectorized Local-Clock Homeostatic Benna–Fusi Cascade Optimizer (1-to-1 with Lean 4).

    Direct PyTorch realization of Level 3–4 Mathlib4 theorems:
    - `VD1a/VD1b`: Closed-form unique variational minimizer `(θ - η·g + η·ω·θ_a) / (1 + η·ω)`.
    - `VD1c`: Eliminates static weight decay toward `0` (strictly zero forgetting drift at anchor).
    - `VD1d & LoP3`: Endogenous per-spine biological age clock (`local_age`, reset on MEGF10/LC-NE),
      removing dependence on static global `CosineAnnealingLR(T_max)`.
    - `MC1/MC2/MC3`: CFL-safe strided 3-compartment conservative cascade (`θ ↔ θ_a ↔ θ_p`).
    - `OS2a/OS2b`: `ω = 0` when unlocked (`γ = 1`) -> ZERO Static IID bias!
    - `O1/O4/O5`: Bit-exact `γ = 0 -> m' = 0, θ' = θ` and LC-NE reset clearing `m`, `v`, and `local_age`.

    GPU Optimization: Shares per-block `(gamma_getter, reset_getter)` scalar computations once per
    unique group (2–3 groups total instead of per-parameter launches) and runs fused `torch._foreach_*`
    kernels with CFL-safe strided cascade diffusion (`cascade_stride = 4`) — zero `.item()` syncs!
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 2e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        omega_scale: float = 0.05,
        c1: float = 1.0,
        c2: float = 8.0,
        c3: float = 64.0,
        g12: float = 0.20,
        g23: float = 0.05,
        cascade_stride: int = 4,
        local_decay_k: float = 0.0,
        local_clock_power: float = 1.0,
        cascade_cfg: Optional[CascadeConfig] = None,
        gamma_map: Optional[Dict[int, Callable[[], torch.Tensor]]] = None,
        reset_map: Optional[Dict[int, Callable[[], torch.Tensor]]] = None,
        has_reset_fns: Optional[List[Callable[[], bool]]] = None,
    ) -> None:
        _validate_adam_hyperparams(lr, betas, eps)
        if omega_scale < 0.0:
            raise ValueError(f"omega_scale must be >= 0 (Lean VD1a/VD1b require omega >= 0), got {omega_scale}")
        if local_decay_k < 0.0:
            raise ValueError(f"local_decay_k must be >= 0 (Lean VD1d), got {local_decay_k}")
        if local_clock_power < 1.0:
            raise ValueError(f"local_clock_power must be >= 1.0 (Lean SF4/SF4b), got {local_clock_power}")
        cfg = cascade_cfg or CascadeConfig(
            omega_scale=omega_scale,
            c1=c1,
            c2=c2,
            c3=c3,
            g12=g12,
            g23=g23,
            cascade_stride=cascade_stride,
        )
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            omega_scale=cfg.omega_scale,
            c1=cfg.c1,
            c2=cfg.c2,
            c3=cfg.c3,
            g12=cfg.g12,
            g23=cfg.g23,
            cascade_stride=cfg.cascade_stride,
            local_decay_k=local_decay_k,
            local_clock_power=float(local_clock_power),
        )
        super().__init__(params, defaults)
        self._gamma_map: Dict[int, Callable[[], torch.Tensor]] = gamma_map or {}
        self._reset_map: Dict[int, Callable[[], torch.Tensor]] = reset_map or {}
        self._has_reset_fns: Optional[List[Callable[[], bool]]] = has_reset_fns
        self._packed_state: Dict[Tuple[int, torch.device, torch.dtype], Dict[str, object]] = {}
        self._step_count: int = 0

    def extra_memory_bytes(self) -> int:
        """Exact auxiliary memory bytes in packed 1D clock/power state for honest 4-axis Pareto accounting."""
        total = 0
        for pst in self._packed_state.values():
            for v in pst.values():
                if isinstance(v, torch.Tensor):
                    total += v.numel() * v.element_size()
        return total

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._step_count += 1

        for g_idx, group in enumerate(self.param_groups):
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            omega_scale = group["omega_scale"]
            c1, c2, c3 = group["c1"], group["c2"], group["c3"]
            g12, g23 = group["g12"], group["g23"]
            c_stride = group["cascade_stride"]
            decay_k = group["local_decay_k"]
            clock_pow = group["local_clock_power"]
            do_diffuse = (omega_scale > 0.0) and (self._step_count % c_stride == 0)
            dt = float(c_stride)

            # Collect active params and unique (gamma_getter, reset_getter) descriptors
            ps: List[torch.Tensor] = []
            gs: List[torch.Tensor] = []
            ms: List[torch.Tensor] = []
            vs: List[torch.Tensor] = []
            p_grp_idx: List[int] = []
            p_has_meta: List[bool] = []
            p_has_reset: List[bool] = []

            uniq_keys: List[Tuple[int, int]] = []
            uniq_key_to_idx: Dict[Tuple[int, int], int] = {}
            uniq_g_fns: List[Optional[Callable[[], torch.Tensor]]] = []
            uniq_r_fns: List[Optional[Callable[[], torch.Tensor]]] = []
            uniq_has_meta: List[bool] = []

            ref_dev: Optional[torch.device] = None
            ref_dtype: Optional[torch.dtype] = None

            for p in group["params"]:
                if p.grad is None:
                    continue
                if ref_dev is None:
                    ref_dev, ref_dtype = p.device, p.dtype
                g_fn = self._gamma_map.get(id(p))
                r_fn = self._reset_map.get(id(p))
                has_meta = g_fn is not None

                st = self.state[p]
                if len(st) == 0:
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                    if has_meta:
                        st["theta_a"] = p.detach().clone()
                        st["theta_p"] = p.detach().clone()

                ukey = (id(g_fn) if g_fn is not None else 0, id(r_fn) if r_fn is not None else 0)
                uidx = uniq_key_to_idx.get(ukey)
                if uidx is None:
                    uidx = len(uniq_keys)
                    uniq_key_to_idx[ukey] = uidx
                    uniq_keys.append(ukey)
                    uniq_g_fns.append(g_fn)
                    uniq_r_fns.append(r_fn)
                    uniq_has_meta.append(has_meta)

                ps.append(p)
                gs.append(p.grad)
                ms.append(st["exp_avg"])
                vs.append(st["exp_avg_sq"])
                p_grp_idx.append(uidx)
                p_has_meta.append(has_meta)
                p_has_reset.append(r_fn is not None)

            if not ps or ref_dev is None or ref_dtype is None:
                continue

            # Fast zero-sync check: if caller supplies `has_reset_fns` and none fired, skip reset kernels!
            skip_reset = (self._has_reset_fns is not None) and (not any(fn() for fn in self._has_reset_fns))

            # Pack ALL unique groups' 1D vectors into ONE single contiguous [total_S] buffer!
            g_vecs: List[torch.Tensor] = []
            r_vecs: List[torch.Tensor] = []
            slices: List[Tuple[int, int]] = []
            offset = 0
            any_reset = False
            for g_fn, r_fn in zip(uniq_g_fns, uniq_r_fns):
                if g_fn is not None:
                    gv = g_fn()
                    if gv.device != ref_dev or gv.dtype != ref_dtype:
                        gv = gv.to(device=ref_dev, dtype=ref_dtype)
                else:
                    gv = torch.ones(1, device=ref_dev, dtype=ref_dtype)
                n_u = int(gv.shape[0])
                g_vecs.append(gv)
                if (not skip_reset) and (r_fn is not None):
                    rv = r_fn()
                    if rv.device != ref_dev or rv.dtype != ref_dtype:
                        rv = rv.to(device=ref_dev, dtype=ref_dtype)
                    r_vecs.append(rv)
                    any_reset = True
                elif not skip_reset:
                    r_vecs.append(torch.zeros(n_u, device=ref_dev, dtype=ref_dtype))
                slices.append((offset, offset + n_u))
                offset += n_u

            pkey = (g_idx, ref_dev, ref_dtype)
            pst = self._packed_state.get(pkey)
            if pst is None or int(pst["total"]) != offset or pst["keys"] != uniq_keys:
                meta_mask = torch.zeros(offset, device=ref_dev, dtype=ref_dtype)
                for (lo, hi), hm in zip(slices, uniq_has_meta):
                    if hm:
                        meta_mask[lo:hi] = 1.0
                pst = {
                    "total": offset,
                    "keys": list(uniq_keys),
                    "age": torch.zeros(offset, device=ref_dev, dtype=ref_dtype),
                    "b_pow": torch.ones(2, offset, device=ref_dev, dtype=ref_dtype),
                    "betas_col": torch.tensor([[beta1], [beta2]], device=ref_dev, dtype=ref_dtype),
                    "meta_mask": meta_mask,
                }
                self._packed_state[pkey] = pst

            g_all = torch.cat(g_vecs, dim=0)
            r_all = torch.cat(r_vecs, dim=0) if any_reset else None
            age_all: torch.Tensor = pst["age"]  # type: ignore[assignment]
            b_pow: torch.Tensor = pst["b_pow"]  # type: ignore[assignment]
            betas_col: torch.Tensor = pst["betas_col"]  # type: ignore[assignment]
            meta_mask: torch.Tensor = pst["meta_mask"]  # type: ignore[assignment]

            if r_all is not None:
                k_all = 1.0 - r_all
                age_all.mul_(k_all)
                b_pow.mul_(k_all).add_(r_all)
            else:
                k_all = None

            act_all = (g_all > 0.0).to(ref_dtype)
            age_all.add_(act_all)
            # Single fused 2-row power update for BOTH beta1^age and beta2^age!
            b_pow.mul_(1.0 - (1.0 - betas_col) * act_all)
            bc_all = (1.0 - b_pow).clamp(min=1e-6)
            inv_bc1_all = 1.0 / bc_all[0]
            inv_sbc2_all = torch.rsqrt(bc_all[1])
            if decay_k > 0.0:
                if clock_pow == 2.0:
                    eta_all = lr / (1.0 + (decay_k * age_all).pow(2))
                elif clock_pow == 1.0:
                    eta_all = lr / (1.0 + decay_k * age_all)
                else:
                    eta_all = lr / (1.0 + (decay_k * age_all).pow(clock_pow))
            else:
                eta_all = lr

            if omega_scale > 0.0:
                eo_all = eta_all * (omega_scale * meta_mask * (1.0 - g_all))
                inv_den_all = act_all / (1.0 + eo_all)
                step_scale_all = -(eta_all * inv_bc1_all * inv_den_all)
                pull_all = eo_all * inv_den_all
            else:
                step_scale_all = -(eta_all * inv_bc1_all * act_all)
                pull_all = None

            # Slice zero-cost views into per-param broadcast shapes
            gammas: List[torch.Tensor] = []
            inv_sbc2s: List[torch.Tensor] = []
            step_scales: List[torch.Tensor] = []
            reset_ms: List[torch.Tensor] = []
            reset_vs: List[torch.Tensor] = []
            reset_keeps: List[torch.Tensor] = []
            reset_meta_ps: List[torch.Tensor] = []
            reset_tas: List[torch.Tensor] = []
            reset_tps: List[torch.Tensor] = []
            reset_meta_invs: List[torch.Tensor] = []
            cas_ps: List[torch.Tensor] = []
            cas_tas: List[torch.Tensor] = []
            cas_tps: List[torch.Tensor] = []
            cas_pulls: List[torch.Tensor] = []
            cas_acts: List[torch.Tensor] = []

            for p, m, v, uidx, has_meta, has_rst in zip(ps, ms, vs, p_grp_idx, p_has_meta, p_has_reset):
                lo, hi = slices[uidx]
                vshape = [hi - lo] + [1] * (p.ndim - 1)
                gammas.append(g_all[lo:hi].view(*vshape))
                inv_sbc2s.append(inv_sbc2_all[lo:hi].view(*vshape))
                step_scales.append(step_scale_all[lo:hi].view(*vshape))

                if has_rst and k_all is not None and r_all is not None:
                    reset_ms.append(m)
                    reset_vs.append(v)
                    reset_keeps.append(k_all[lo:hi].view(*vshape))
                    if has_meta:
                        st_p = self.state[p]
                        reset_meta_ps.append(p)
                        reset_tas.append(st_p["theta_a"])
                        reset_tps.append(st_p["theta_p"])
                        reset_meta_invs.append(r_all[lo:hi].view(*vshape))

                if has_meta and pull_all is not None:
                    st_p = self.state[p]
                    cas_ps.append(p)
                    cas_tas.append(st_p["theta_a"])
                    cas_tps.append(st_p["theta_p"])
                    cas_pulls.append(pull_all[lo:hi].view(*vshape))
                    cas_acts.append(act_all[lo:hi].view(*vshape))

            # 1. LC-NE / MEGF10 state reset (Lean O4 + LoP3)
            if reset_ms:
                torch._foreach_mul_(reset_ms, reset_keeps)
                torch._foreach_mul_(reset_vs, reset_keeps)
                if reset_tas:
                    torch._foreach_lerp_(reset_tas, reset_meta_ps, reset_meta_invs)
                    torch._foreach_lerp_(reset_tps, reset_meta_ps, reset_meta_invs)

            # 2. Vectorized moment update with exact gamma gating (Lean O1)
            torch._foreach_mul_(ms, beta1)
            torch._foreach_add_(ms, gs, alpha=1.0 - beta1)
            torch._foreach_mul_(ms, gammas)

            torch._foreach_mul_(vs, beta2)
            torch._foreach_addcmul_(vs, gs, gs, value=1.0 - beta2)

            # 3. Fused Variational Homeostatic Bio-Step (Lean VD1a + OS2a + O1)
            if cas_ps:
                torch._foreach_lerp_(cas_ps, cas_tas, cas_pulls)
            denom = torch._foreach_sqrt(vs)
            torch._foreach_mul_(denom, inv_sbc2s)
            torch._foreach_add_(denom, eps)
            upd = torch._foreach_div(ms, denom)
            torch._foreach_addcmul_(ps, upd, step_scales)

            # 4. CFL-safe strided bidirectional Benna–Fusi 3-compartment diffusion (Lean MC1/MC2 + O1)
            # Effective conductance g12_eff = act * g12: locked spines (gamma=0 -> act=0) have j12=0
            # (bit-exact O1 zero drift) while active spines exchange exact conservative bidirectional flux!
            if cas_ps and do_diffuse:
                j12s = torch._foreach_mul(torch._foreach_sub(cas_ps, cas_tas), dt * g12)
                torch._foreach_mul_(j12s, cas_acts)
                j23s = torch._foreach_mul(torch._foreach_sub(cas_tas, cas_tps), dt * g23)
                torch._foreach_add_(cas_ps, j12s, alpha=-1.0 / c1)
                torch._foreach_add_(cas_tas, torch._foreach_sub(j12s, j23s), alpha=1.0 / c2)
                torch._foreach_add_(cas_tps, j23s, alpha=1.0 / c3)

        return loss


# Canonical aliases preserving guardrail & external import contracts
TripartiteDendriticBlock = DynamicSpineSyncytiumLayer
TripartiteAstrocyteSyncytium = DynamicSpineSyncytiumLayer
