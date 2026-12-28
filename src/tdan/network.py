"""Task 4 — Unified TDAN Architecture (`TDANLayer`, `TDANNet`) & Anti-Metaphor Ablation Modes.

Unifies all 3 verified Bio-Operators into a single consistent multi-layer online dynamical network
matching `docs/tdan_master_spec.md` §1.2 1-to-1 (zero undocumented hacks, zero train/eval splits):
  1. Pillar 1 (`DendriticLayer`): Compact sparse `[H, K, F]` dCaAP/NMDA branches + D-serine dynamic
     threshold shift `theta_eff(c_a)` + batched factorized tripartite conductance `W_mod` + E/I Divisive Norm.
  2. Pillar 2 (`ExcitableAstrocyteSyncytium`): Monostable excitable 2-variable `(c, r)` astrocyte syncytium
     with Hill SERCA + CICR + Cx43 diffusion (`L_Cx43`), sensing pure local microdomain activity
     `I_a(t) = mean_{(i,k) in T_a} |d_{ik}(t)|` and running identically during BOTH `train()` AND `eval()`.
  3. Pillar 3 (`ThreeFactorSynapticPlasticity`): Zero-Backprop, zero-AdamW, zero-weight-transport 3-factor
     local learning with factorized reciprocal feedback `B_eff = B + psi * B_mod`, Ca2+-gated capture
     `Phi_cap(c_a)`, A1R heterosynaptic structural stabilization `(1 - alpha_A1R * psi)`, bidirectional
     metaplasticity, and delayed-reward eligibility tagging (`tag_eligibility -> decay -> consolidate`).

Supports 5 exact parameter-parity ablation modes (`<= 5%` parameter budget difference):
  - `"none"` (`TDAN_Full`): Full unified TDAN operator.
  - `"wo_dendrite"`: Replaces non-monotonic dCaAP with monotone `tanh(a / theta_eff)` point-like transfer.
  - `"wo_excitable_ca"`: Replaces 2-var excitable Ca2+ with fair tuned 1-var Linear EMA (+ optional linear Cx43).
  - `"wo_tripartite_synapse"`: Un-sabotaged neuron-level signed FiLM `(1 + gamma * psi_soma) * v_basal + beta * psi_soma`
    with symmetric `gain in [-3, 3]`, exact pre-FiLM `v_basal`, and full 3-factor eligibility + `Phi_cap` traces.
  - `"wo_eval_ca"`: Freezes `c(t) = 0, psi = 0` during `eval()` (reproducing the historical SDAS bug).

Also provides full honest resource auditing: `memory_audit()`, `flops_per_sample()`, `effective_synops()`.
Strictly adheres to the TDAN ML Blacklist (zero AdamW/SGD/ReLU/RMSNorm/LayerNorm/softmax/.backward()/.item()).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from .astrocyte_ca import (
    AstrocyteState,
    ExcitableAstrocyteSyncytium,
    HeterogeneousAstrocyteProfile,
    build_cx43_laplacian,
)
from .dendrite import BasalState, DendriticLayer
from .plasticity import LayerPlasticityTrace, ThreeFactorSynapticPlasticity

VALID_ABLATIONS = (
    "none",
    "wo_dendrite",
    "wo_excitable_ca",
    "wo_tripartite_synapse",
    "wo_eval_ca",
)


@dataclass
class _DelayedEligibilityBuffer:
    """Per-sample label-free Early-LTP eligibility tags bridging Probe -> Delayed Reward (`O(1)` in delay `T`)."""

    z_struct: List[torch.Tensor]  # each [B, H, K, F]
    z_mod: List[Optional[torch.Tensor]]  # each [B, H, K, F] or None
    z_b_branch: List[Optional[torch.Tensor]]  # each [B, H, K] or None
    z_b_soma: List[Optional[torch.Tensor]]  # each [B, H] or None
    z_film_gamma: List[Optional[torch.Tensor]]  # each [B, H] or None
    z_film_beta: List[Optional[torch.Tensor]]  # each [B, H] or None
    psi_at_probe: List[torch.Tensor]  # each [B, H, K]


class LinearEMAAstrocyte(nn.Module):
    """Fair ablation control (`wo_excitable_ca`): 1-var or 2-timescale Linear EMA with optional linear diffusion.

    When `ema_eta_slow is None`, preserves exact v1.0 1-variable Linear EMA behavior.
    When `ema_eta_slow` is provided (e.g. `eta=0.25` [tau_fast=4 epochs=2m], `ema_eta_slow=0.025`
    [tau_slow=40 epochs=20m]), maintains two purely linear leaky integrators `(c_fast, c_slow)` so
    the ablation serves as a non-strawman 2-timescale linear control ("2-Timescale Linear-Nonlinear
    Decoupling" falsification test):
      - `ema_two_scale_mode == "dual_bank"`: alternates fast/slow territories across the `A` nodes,
        giving downstream tripartite `W_mod` simultaneous access to both linear timescales.
      - `ema_two_scale_mode == "bandpass"`: computes `clamp(c_fast - ema_adapt_alpha * c_slow, 0, 1)`,
        the direct 2-pole linear adaptation analog of excitable `(c, r)` dynamics.
      - `ema_two_scale_mode == "multi_scale"`: assigns each of the `A` territories its own log-spaced
        linear decay rate `eta_a = eta * (ema_eta_slow / eta)^(a / max(1, A - 1))` (e.g., 5-Scale
        Heterogeneous Linear EMA Bank matching `A = 5` astrocyte territories).
    """

    def __init__(
        self,
        num_astrocytes: int,
        topology: str = "line",
        eta: float = 0.08,
        alpha_mod: float = 2.0,
        c_base: float = 0.15,
        kappa_ne: float = 0.5,
        kappa_gap_linear: float = 0.0,
        ema_eta_slow: Optional[float] = None,
        ema_two_scale_mode: str = "dual_bank",
        ema_adapt_alpha: float = 0.65,
    ) -> None:
        super().__init__()
        if ema_two_scale_mode not in ("dual_bank", "bandpass", "multi_scale"):
            raise ValueError(
                f"ema_two_scale_mode must be 'dual_bank', 'bandpass', or 'multi_scale', got '{ema_two_scale_mode}'"
            )
        if not (0.0 < eta <= 1.0):
            raise ValueError(f"eta must be in (0, 1], got {eta}")
        if ema_eta_slow is not None and not (0.0 < ema_eta_slow <= 1.0):
            raise ValueError(f"ema_eta_slow must be in (0, 1], got {ema_eta_slow}")
        self.num_astrocytes = int(num_astrocytes)
        self.eta = float(eta)
        self.alpha_mod = float(alpha_mod)
        self.c_base = float(c_base)
        self.kappa_ne = float(kappa_ne)
        self.kappa_gap_linear = float(kappa_gap_linear)
        self.ema_eta_slow = None if ema_eta_slow is None else float(ema_eta_slow)
        self.ema_two_scale_mode = str(ema_two_scale_mode)
        self.ema_adapt_alpha = float(ema_adapt_alpha)
        lap = build_cx43_laplacian(num_astrocytes=self.num_astrocytes, topology=topology)
        self.register_buffer("laplacian", lap)
        slow_mask = (torch.arange(self.num_astrocytes, dtype=torch.int64) % 2) == 1
        self.register_buffer("slow_mask", slow_mask)
        if self.ema_eta_slow is not None and self.ema_two_scale_mode == "multi_scale":
            denom = float(max(1, self.num_astrocytes - 1))
            etas_list = [
                float(
                    self.eta
                    * ((self.ema_eta_slow / self.eta) ** (0.5 if self.num_astrocytes == 1 else float(a) / denom))
                )
                for a in range(self.num_astrocytes)
            ]
            self._eta_tuple: tuple[float, ...] = tuple(etas_list)
            self.register_buffer("eta_vec", torch.tensor(etas_list, dtype=torch.float32))
        else:
            self._eta_tuple = tuple(self.eta for _ in range(self.num_astrocytes))
            self.register_buffer("eta_vec", torch.full((self.num_astrocytes,), self.eta, dtype=torch.float32))
        self.register_buffer("ca", torch.zeros(1, self.num_astrocytes), persistent=False)
        self.register_buffer("ca_fast", torch.zeros(1, self.num_astrocytes), persistent=False)
        self.register_buffer("ref", torch.zeros(1, self.num_astrocytes), persistent=False)

    def reset_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> AstrocyteState:
        dev = self.ca.device if device is None else device
        dtp = self.ca.dtype if dtype is None else dtype
        target_shape = (batch_size, self.num_astrocytes)
        if self.ca.shape == target_shape and self.ca.device == dev and self.ca.dtype == dtp:
            self.ca.zero_()
            self.ca_fast.zero_()
            self.ref.zero_()
        else:
            self.ca = torch.zeros(batch_size, self.num_astrocytes, device=dev, dtype=dtp)
            self.ca_fast = torch.zeros(batch_size, self.num_astrocytes, device=dev, dtype=dtp)
            self.ref = torch.zeros(batch_size, self.num_astrocytes, device=dev, dtype=dtp)
        c_snap = self.ca.clone()
        r_snap = self.ref.clone()
        return AstrocyteState(c=c_snap, r=r_snap, mod_gain=self.modulation_gain(c_snap))

    def modulation_gain(self, c: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.alpha_mod * torch.clamp(c - self.c_base, min=0.0))

    def step(self, micro_input: torch.Tensor, surprise: Optional[torch.Tensor] = None) -> AstrocyteState:
        if micro_input.ndim == 1:
            micro_input = micro_input.unsqueeze(0)
        bsz = micro_input.shape[0]
        if self.ca.shape[0] != bsz or self.ca.device != micro_input.device or self.ca.dtype != micro_input.dtype:
            self.reset_state(batch_size=bsz, device=micro_input.device, dtype=micro_input.dtype)
        drive = micro_input
        if surprise is not None:
            s_t = surprise.to(device=micro_input.device, dtype=micro_input.dtype)
            if s_t.ndim == 1:
                s_t = s_t.unsqueeze(-1)
            drive = drive + self.kappa_ne * s_t
        if self.ema_eta_slow is None:
            c_next = (1.0 - self.eta) * self.ca + self.eta * drive
            if self.kappa_gap_linear > 0.0 and self.num_astrocytes > 1:
                lap = self.laplacian.to(device=micro_input.device, dtype=micro_input.dtype)
                c_next = c_next - self.kappa_gap_linear * (self.ca.unsqueeze(-1) * lap.unsqueeze(0)).sum(dim=1)
            c_out = torch.clamp(c_next, min=0.0, max=1.0).detach()
            self.ca.copy_(c_out)
            return AstrocyteState(c=c_out, r=self.ref.clone(), mod_gain=self.modulation_gain(c_out))

        if self.ema_two_scale_mode == "multi_scale":
            if micro_input.dtype == torch.float64:
                ev = torch.tensor(self._eta_tuple, device=micro_input.device, dtype=torch.float64).unsqueeze(0)
            else:
                ev = self.eta_vec.to(device=micro_input.device, dtype=micro_input.dtype).unsqueeze(0)
            c_next = (1.0 - ev) * self.ca + ev * drive
            if self.kappa_gap_linear > 0.0 and self.num_astrocytes > 1:
                lap = self.laplacian.to(device=micro_input.device, dtype=micro_input.dtype)
                c_next = c_next - self.kappa_gap_linear * (self.ca.unsqueeze(-1) * lap.unsqueeze(0)).sum(dim=1)
            c_out = torch.clamp(c_next, min=0.0, max=1.0).detach()
            self.ca.copy_(c_out)
            return AstrocyteState(c=c_out, r=self.ref.clone(), mod_gain=self.modulation_gain(c_out))

        c_fast_next = (1.0 - self.eta) * self.ca_fast + self.eta * drive
        c_slow_next = (1.0 - self.ema_eta_slow) * self.ref + self.ema_eta_slow * drive
        if self.kappa_gap_linear > 0.0 and self.num_astrocytes > 1:
            lap = self.laplacian.to(device=micro_input.device, dtype=micro_input.dtype)
            c_fast_next = c_fast_next - self.kappa_gap_linear * (self.ca_fast.unsqueeze(-1) * lap.unsqueeze(0)).sum(dim=1)
            c_slow_next = c_slow_next - self.kappa_gap_linear * (self.ref.unsqueeze(-1) * lap.unsqueeze(0)).sum(dim=1)
        cf_out = torch.clamp(c_fast_next, min=0.0, max=1.0).detach()
        ref_out = torch.clamp(c_slow_next, min=0.0, max=1.0).detach()
        self.ca_fast.copy_(cf_out)
        self.ref.copy_(ref_out)
        if self.ema_two_scale_mode == "dual_bank":
            sm = self.slow_mask.to(device=micro_input.device).unsqueeze(0)
            c_out = torch.where(sm, ref_out, cf_out).detach()
        else:
            c_out = torch.clamp(cf_out - self.ema_adapt_alpha * ref_out, min=0.0, max=1.0).detach()
        self.ca.copy_(c_out)
        return AstrocyteState(c=c_out, r=ref_out, mod_gain=self.modulation_gain(c_out))


class MonotoneDendriticLayer(DendriticLayer):
    """Ablation control (`wo_dendrite`): replaces non-monotonic dCaAP with monotone `tanh(a / theta_eff)`."""

    def branch_nonlinearity(
        self,
        a: torch.Tensor,
        theta_eff: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        th_d = self.theta_d if theta_eff is None else theta_eff
        u = a / th_d
        th = torch.tanh(u)
        return th, (1.0 - th * th) / th_d


class NeuronFiLMDendriticLayer(DendriticLayer):
    """Un-sabotaged ablation (`wo_tripartite_synapse`): signed neuron-level FiLM with exact pre-FiLM `v_basal`.

    Allows symmetric signed gain `gain = clamp(1 + film_gamma * psi_soma, -3.0, 3.0)` (no positive-only clamp!),
    caches pre-FiLM `last_v_pre` for exact `dL/d(film_gamma) = delta_v * v_pre * psi_soma`, and integrates its
    eligibility traces `(e_film_gamma, e_film_beta)` through the same 3-factor + `Phi_cap` engine as `TDAN_Full`.
    """

    def __init__(self, *args, **kwargs) -> None:
        kwargs["use_tripartite_mod"] = False
        kwargs["beta_theta"] = 0.0
        super().__init__(*args, **kwargs)
        self.film_gamma = nn.Parameter(torch.zeros(self.d_out))
        self.film_beta = nn.Parameter(torch.zeros(self.d_out))
        self.register_buffer("e_film_gamma", torch.zeros(self.d_out), persistent=False)
        self.register_buffer("e_film_beta", torch.zeros(self.d_out), persistent=False)
        self.last_v_pre: Optional[torch.Tensor] = None

    def reset_film_traces(self) -> None:
        self.e_film_gamma.zero_()
        self.e_film_beta.zero_()

    def forward_basal(
        self,
        x: torch.Tensor,
        tripartite_mod: Optional[torch.Tensor] = None,
        astro_psi: Optional[torch.Tensor] = None,
    ) -> BasalState:
        st = super().forward_basal(x, tripartite_mod=tripartite_mod, astro_psi=None)
        self.last_v_pre = st.v_basal
        if astro_psi is None:
            return st
        psi_hk = self._align_astro_psi(astro_psi.to(device=x.device, dtype=x.dtype), batch_size=x.shape[0])
        psi_soma = psi_hk.mean(dim=-1)  # [B, H]
        gain = torch.clamp(1.0 + self.film_gamma.unsqueeze(0) * psi_soma, min=-3.0, max=3.0)
        v_film = gain * st.v_basal + self.film_beta.unsqueeze(0) * psi_soma
        if self.readout_mode == "divisive_wta" and self.wta_norm is not None:
            r_film, _, denom, rms = self.wta_norm.forward_with_stats(v_film)
        else:
            r_film, denom, rms = self.ei_norm.forward_with_stats(v_film)
        return BasalState(
            a=st.a,
            a_mod=None,
            psi=psi_hk,
            theta_eff=st.theta_eff,
            d=st.d,
            d_prime=st.d_prime * gain.unsqueeze(-1),
            v_basal=v_film,
            r_basal=r_film,
            ei_denom=denom,
            ei_rms=rms,
        )


class TDANLayer(nn.Module):
    """Single Tripartite Dendrite-Astrocyte Layer coupling a `DendriticLayer` with its astrocyte syncytium."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_branches: int = 2,
        branch_fan_in: Optional[int] = None,
        num_astrocytes: int = 4,
        topology: str = "line",
        theta_d: float = 1.0,
        beta_theta: float = 0.35,
        use_tripartite_mod: bool = True,
        use_branch_bias: bool = True,
        use_soma_bias: bool = True,
        use_dale_ei: bool = False,
        ablation: str = "none",
        pool_size: int = 3,
        sigma_ei: float = 0.25,
        mask_seed: int = 0,
        astro_dt: float = 0.12,
        astro_tau_ref: float = 8.0,
        astro_kappa_gap: float = 0.65,
        astro_c_base: float = 0.15,
        astro_kappa_ne: float = 0.50,
        astro_refractory_mode: str = "symmetric",
        astro_k_inact: Optional[float | Sequence[float]] = None,
        astro_k_rec: Optional[float | Sequence[float]] = None,
        astro_profile: Optional[HeterogeneousAstrocyteProfile] = None,
        astro_alpha_micro: float = 0.0,
        astro_eta_micro: float | Sequence[float] = 0.15,
        astro_m_base: float | Sequence[float] = 0.08,
        astro_w_micro_obs: float = 0.0,
        ema_eta: float = 0.06,
        ema_kappa_gap_linear: float = 0.05,
        ema_eta_slow: Optional[float] = None,
        ema_two_scale_mode: str = "dual_bank",
        ema_adapt_alpha: float = 0.65,
        contiguous_territory: bool = True,
        excitatory_microdomain: bool = False,
        num_monotone_branches: int = 0,
        beta_nmda: float = 0.50,
        readout_mode: str = "ei_divisive",
        sigma_wta: float = 0.25,
        eps_wta: float = 0.25,
    ) -> None:
        super().__init__()
        if ablation not in VALID_ABLATIONS:
            raise ValueError(f"Unsupported ablation '{ablation}'; choose from {VALID_ABLATIONS}")

        self.ablation = ablation
        self.num_astrocytes = int(num_astrocytes)
        self.pool_size = pool_size if d_out >= pool_size else 1
        self.contiguous_territory = bool(contiguous_territory)
        self.excitatory_microdomain = bool(excitatory_microdomain)

        # Strict parameter-parity adjustment for `wo_tripartite_synapse` (always within <= 5%!)
        eff_branches = num_branches
        eff_fan_in = d_in if branch_fan_in is None else min(int(branch_fan_in), d_in)
        use_film = ablation == "wo_tripartite_synapse" and use_tripartite_mod
        if use_film:
            b_br_p = 1 if use_branch_bias else 0
            b_sm_p = 1 if use_soma_bias else 0
            target_l = 2 * d_out * num_branches * eff_fan_in + b_br_p * d_out * num_branches + b_sm_p * d_out
            best_kf = (eff_branches, eff_fan_in)
            best_diff = 10**9
            min_f = max(1, eff_fan_in - 2)
            for cand_k in range(num_branches, num_branches * 2 + 2):
                for cand_f in range(min_f, d_in + 1):
                    cand_p = d_out * cand_k * cand_f + b_br_p * d_out * cand_k + (b_sm_p + 2) * d_out
                    diff = abs(cand_p - target_l)
                    if diff < best_diff:
                        best_diff = diff
                        best_kf = (cand_k, cand_f)
            eff_branches, eff_fan_in = best_kf

        eff_mono_branches = int(num_monotone_branches)
        if use_film and eff_mono_branches > 0 and num_branches > 0:
            eff_mono_branches = min(eff_branches, int(round(eff_branches * (eff_mono_branches / float(num_branches)))))

        dend_kwargs = dict(
            d_in=d_in,
            d_out=d_out,
            num_branches=eff_branches,
            branch_fan_in=eff_fan_in,
            theta_d=theta_d,
            beta_theta=0.0 if ablation == "wo_tripartite_synapse" else beta_theta,
            alpha_tail=0.05,
            lambda_ap=0.4,
            lambda_coinc=0.4,
            pool_size=self.pool_size,
            sigma_ei=sigma_ei,
            use_branch_bias=use_branch_bias,
            use_soma_bias=use_soma_bias,
            use_dale_ei=use_dale_ei,
            use_tripartite_mod=False if ablation == "wo_tripartite_synapse" else use_tripartite_mod,
            mask_seed=mask_seed,
            num_monotone_branches=eff_mono_branches,
            beta_nmda=beta_nmda,
            readout_mode=readout_mode,
            sigma_wta=sigma_wta,
            eps_wta=eps_wta,
        )

        if ablation == "wo_dendrite":
            self.dendrite: DendriticLayer = MonotoneDendriticLayer(**dend_kwargs)
        elif use_film:
            self.dendrite = NeuronFiLMDendriticLayer(**dend_kwargs)
        else:
            self.dendrite = DendriticLayer(**dend_kwargs)

        if ablation == "wo_excitable_ca":
            self.astrocyte: nn.Module = LinearEMAAstrocyte(
                num_astrocytes=num_astrocytes,
                topology=topology,
                eta=ema_eta,
                c_base=astro_c_base,
                kappa_ne=astro_kappa_ne,
                kappa_gap_linear=ema_kappa_gap_linear,
                ema_eta_slow=ema_eta_slow,
                ema_two_scale_mode=ema_two_scale_mode,
                ema_adapt_alpha=ema_adapt_alpha,
            )
        else:
            self.astrocyte = ExcitableAstrocyteSyncytium(
                num_astrocytes=num_astrocytes,
                topology=topology,
                dt=astro_dt,
                kappa_gap=astro_kappa_gap,
                tau_ref=astro_tau_ref,
                c_base=astro_c_base,
                kappa_ne=astro_kappa_ne,
                refractory_mode=astro_refractory_mode,
                k_inact=astro_k_inact,
                k_rec=astro_k_rec,
                heterogeneous_profile=astro_profile,
                alpha_micro=astro_alpha_micro,
                eta_micro=astro_eta_micro,
                m_base=astro_m_base,
                w_micro_obs=astro_w_micro_obs,
            )

        total_branches = d_out * eff_branches
        if self.contiguous_territory and total_branches >= num_astrocytes:
            # Contiguous cortical column territory: branch index mapped monotonically to [0, A-1]
            b2a = ((torch.arange(total_branches, dtype=torch.int64) * num_astrocytes) // total_branches).to(
                dtype=torch.int32
            )
        else:
            b2a = (torch.arange(total_branches, dtype=torch.int64) % num_astrocytes).to(dtype=torch.int32)
        self.register_buffer("branch_to_astro", b2a)
        # Precomputed exact integer territory counts (exact in both fp32 and fp64!)
        counts_t = torch.zeros(num_astrocytes, dtype=torch.float32)
        counts_t.scatter_add_(0, b2a.long(), torch.ones(total_branches, dtype=torch.float32))
        self.register_buffer("territory_counts", torch.clamp(counts_t, min=1.0).unsqueeze(0), persistent=False)

    def reset_astrocyte(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> AstrocyteState:
        return self.astrocyte.reset_state(batch_size=batch_size, device=device, dtype=dtype)

    def map_astro_to_branches(self, astro_tensor: torch.Tensor) -> torch.Tensor:
        """Map `[B, A]` astrocyte signal to `[B, H, K]` using exact `branch_to_astro` territory ownership."""
        bsz = astro_tensor.shape[0]
        idx = self.branch_to_astro.to(device=astro_tensor.device, dtype=torch.long)
        gathered = astro_tensor.index_select(dim=1, index=idx)
        return gathered.view(bsz, self.dendrite.d_out, self.dendrite.num_branches)

    def current_psi(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return live astrocyte modulation `psi(c_a, [m_a])` `[B, A]` (or exact `0` in `wo_eval_ca` during `eval()`)."""
        if self.ablation == "wo_eval_ca" and not self.training:
            return torch.zeros(batch_size, self.num_astrocytes, device=device, dtype=dtype)
        ca = self.astrocyte.ca
        if ca.shape[0] != batch_size or ca.device != device or ca.dtype != dtype:
            self.reset_astrocyte(batch_size=batch_size, device=device, dtype=dtype)
            ca = self.astrocyte.ca
        if getattr(self.astrocyte, "use_dual_compartment", False):
            return self.astrocyte.modulation_gain(ca, m=self.astrocyte.micro)
        return self.astrocyte.modulation_gain(ca)

    def sense_microdomains(self, d_branch: torch.Tensor) -> torch.Tensor:
        """Pure local microdomain Glutamate sensing: `mean_{(i,k) in T_a} |d_{ik}|` (or `max(0, d_{ik})` excitatory)."""
        bsz = d_branch.shape[0]
        act = torch.clamp(d_branch, min=0.0) if self.excitatory_microdomain else d_branch.abs()
        flat_act = act.reshape(bsz, -1)
        idx = self.branch_to_astro.to(device=d_branch.device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        sums = flat_act.new_zeros(bsz, self.num_astrocytes)
        sums.scatter_add_(dim=1, index=idx, src=flat_act)
        return sums / self.territory_counts.to(device=d_branch.device, dtype=d_branch.dtype)

    def step_astrocyte(
        self,
        micro_input: torch.Tensor,
        external_drive: Optional[torch.Tensor] = None,
        surprise: Optional[torch.Tensor] = None,
    ) -> AstrocyteState:
        """Advance live astrocyte `(c, r)` state (disabled only in `wo_eval_ca` during `eval()`)."""
        bsz = micro_input.shape[0]
        if self.ablation == "wo_eval_ca" and not self.training:
            zeros = micro_input.new_zeros(bsz, self.num_astrocytes)
            return AstrocyteState(c=zeros, r=zeros, mod_gain=zeros)
        total_in = micro_input if external_drive is None else micro_input + external_drive
        return self.astrocyte.step(total_in, surprise=surprise)


class TDANNet(nn.Module):
    """Unified multi-layer Tripartite Dendrite-Astrocyte Network with online & delayed-reward 3-factor learning."""

    def __init__(
        self,
        dims: Sequence[int],
        num_branches: int = 2,
        branch_fan_in: Optional[int | Sequence[int]] = None,
        num_astrocytes: int = 4,
        topology: str = "line",
        theta_d: float = 1.0,
        beta_theta: float = 0.35,
        use_tripartite_mod: bool = True,
        dale_layer0: bool = False,
        ablation: str = "none",
        lr_struct: float = 0.20,
        lr_mod: float = 0.25,
        lambda_e: float = 0.60,
        gamma_meta: float = 0.40,
        eta_homeo: float = 0.01,
        lambda_mod_decay: float = 0.01,
        lambda_kp: float = 0.05,
        c_cap: float = 0.15,
        struct_protect: float = 0.85,
        micro_gain: float = 0.78,
        tonic_background: float = 0.0,
        cue_node_only: bool = True,
        shared_batch_astrocyte: bool = False,
        astro_dt: float = 0.12,
        astro_tau_ref: float = 8.0,
        astro_kappa_gap: float = 0.65,
        astro_c_base: float = 0.15,
        astro_kappa_ne: float = 0.50,
        astro_refractory_mode: str = "symmetric",
        astro_k_inact: Optional[float | Sequence[float]] = None,
        astro_k_rec: Optional[float | Sequence[float]] = None,
        astro_profile: Optional[HeterogeneousAstrocyteProfile] = None,
        astro_alpha_micro: float = 0.0,
        astro_eta_micro: float | Sequence[float] = 0.15,
        astro_m_base: float | Sequence[float] = 0.08,
        astro_w_micro_obs: float = 0.0,
        ema_eta: float = 0.06,
        ema_kappa_gap_linear: float = 0.05,
        ema_eta_slow: Optional[float] = None,
        ema_two_scale_mode: str = "dual_bank",
        ema_adapt_alpha: float = 0.65,
        share_upstream_microdomain: bool = True,
        excitatory_microdomain: bool = False,
        num_monotone_branches: int | Sequence[int] = 0,
        beta_nmda: float = 0.50,
        readout_mode: str = "ei_divisive",
        sigma_wta: float = 0.25,
        eps_wta: float = 0.25,
        bias_metaplasticity: bool = False,
        gamma_meta_mod: float = 0.0,
        eta_homeo_mod: float = 0.0,
        rho_target_mod: Optional[float] = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if len(dims) < 2:
            raise ValueError(f"dims must have at least [d_in, d_out], got {dims}")
        if ablation not in VALID_ABLATIONS:
            raise ValueError(f"Unsupported ablation '{ablation}'; choose from {VALID_ABLATIONS}")
        if readout_mode not in ("ei_divisive", "divisive_wta"):
            raise ValueError(f"readout_mode must be 'ei_divisive' or 'divisive_wta', got '{readout_mode}'")
        if readout_mode == "divisive_wta" and int(dims[-1]) < 2:
            raise ValueError(f"readout_mode='divisive_wta' requires final d_out >= 2, got {dims[-1]}")

        self.dims = [int(d) for d in dims]
        self.ablation = ablation
        self.micro_gain = float(micro_gain)
        self.tonic_background = float(tonic_background)
        self.cue_node_only = bool(cue_node_only)
        self.shared_batch_astrocyte = bool(shared_batch_astrocyte)
        self.share_upstream_microdomain = bool(share_upstream_microdomain)
        self.excitatory_microdomain = bool(excitatory_microdomain)
        self.num_astrocytes = int(num_astrocytes)
        self._delayed_buf: Optional[_DelayedEligibilityBuffer] = None

        # Match total hidden capacity for `wo_tripartite_synapse` when single-layer K step exceeds 5%
        eff_dims = list(self.dims)
        if ablation == "wo_tripartite_synapse" and use_tripartite_mod and len(eff_dims) == 3 and eff_dims[1] > 4:
            def _est_full(h_val: int) -> int:
                f0 = eff_dims[0] if branch_fan_in is None else min(int(branch_fan_in[0] if isinstance(branch_fan_in, (list, tuple)) else branch_fan_in), eff_dims[0])
                f1 = h_val if branch_fan_in is None else min(int(branch_fan_in[1] if isinstance(branch_fan_in, (list, tuple)) else branch_fan_in), h_val)
                return (2 * h_val * num_branches * f0 + h_val * num_branches + h_val) + (
                    2 * eff_dims[2] * num_branches * f1 + eff_dims[2] * num_branches + eff_dims[2]
                )
            target_total = _est_full(eff_dims[1])
            best_h = eff_dims[1]
            best_gap = 10**9
            for cand_h in range(max(2, eff_dims[1] - 2), eff_dims[1] + 2):
                f0 = eff_dims[0] if branch_fan_in is None else min(int(branch_fan_in[0] if isinstance(branch_fan_in, (list, tuple)) else branch_fan_in), eff_dims[0])
                f1 = cand_h if branch_fan_in is None else min(int(branch_fan_in[1] if isinstance(branch_fan_in, (list, tuple)) else branch_fan_in), cand_h)
                # Best (K, F) for L0 and L1 under NeuronFiLM
                t0 = 2 * cand_h * num_branches * f0 + cand_h * num_branches + cand_h
                p0 = min(
                    (cand_h * ck * cf + cand_h * ck + 3 * cand_h for ck in range(num_branches, num_branches * 2 + 2) for cf in range(max(1, f0 - 2), eff_dims[0] + 1)),
                    key=lambda v: abs(v - t0),
                )
                t1 = 2 * eff_dims[2] * num_branches * f1 + eff_dims[2] * num_branches + eff_dims[2]
                p1 = min(
                    (eff_dims[2] * ck * cf + eff_dims[2] * ck + 3 * eff_dims[2] for ck in range(num_branches, num_branches * 2 + 2) for cf in range(max(1, f1 - 2), cand_h + 1)),
                    key=lambda v: abs(v - t1),
                )
                gap = abs((p0 + p1) - target_total)
                if gap < best_gap:
                    best_gap = gap
                    best_h = cand_h
            eff_dims[1] = best_h

        tdan_layers: List[TDANLayer] = []
        n_layers = len(eff_dims) - 1
        for idx in range(n_layers):
            d_in, d_out = eff_dims[idx], eff_dims[idx + 1]
            if isinstance(branch_fan_in, (list, tuple)):
                fan = min(int(branch_fan_in[idx]), d_in)
            elif branch_fan_in is None:
                fan = d_in
            else:
                fan = min(int(branch_fan_in), d_in)
            if isinstance(num_monotone_branches, (list, tuple)):
                k_mono = int(num_monotone_branches[idx])
            else:
                k_mono = int(num_monotone_branches)
            layer_readout_mode = readout_mode if (idx == n_layers - 1 and d_out >= 2) else "ei_divisive"
            torch.manual_seed(seed * 41 + idx)
            tdan_layers.append(
                TDANLayer(
                    d_in=d_in,
                    d_out=d_out,
                    num_branches=num_branches,
                    branch_fan_in=fan,
                    num_astrocytes=num_astrocytes,
                    topology=topology,
                    theta_d=theta_d,
                    beta_theta=beta_theta,
                    use_tripartite_mod=use_tripartite_mod,
                    use_dale_ei=(dale_layer0 and idx == 0),
                    ablation=ablation,
                    mask_seed=seed * 19 + idx,
                    astro_dt=astro_dt,
                    astro_tau_ref=astro_tau_ref,
                    astro_kappa_gap=astro_kappa_gap,
                    astro_c_base=astro_c_base,
                    astro_kappa_ne=astro_kappa_ne,
                    astro_refractory_mode=astro_refractory_mode,
                    astro_k_inact=astro_k_inact,
                    astro_k_rec=astro_k_rec,
                    astro_profile=astro_profile,
                    astro_alpha_micro=astro_alpha_micro,
                    astro_eta_micro=astro_eta_micro,
                    astro_m_base=astro_m_base,
                    astro_w_micro_obs=astro_w_micro_obs,
                    ema_eta=ema_eta,
                    ema_kappa_gap_linear=ema_kappa_gap_linear,
                    ema_eta_slow=ema_eta_slow,
                    ema_two_scale_mode=ema_two_scale_mode,
                    ema_adapt_alpha=ema_adapt_alpha,
                    excitatory_microdomain=excitatory_microdomain,
                    num_monotone_branches=k_mono,
                    beta_nmda=beta_nmda,
                    readout_mode=layer_readout_mode,
                    sigma_wta=sigma_wta,
                    eps_wta=eps_wta,
                )
            )
        self.layers = nn.ModuleList(tdan_layers)
        self.dendrite_layers: List[DendriticLayer] = [lyr.dendrite for lyr in self.layers]

        self.plasticity = ThreeFactorSynapticPlasticity(
            layers=self.dendrite_layers,
            lr_struct=lr_struct,
            lr_mod=lr_mod,
            lambda_e=lambda_e,
            gamma_meta=gamma_meta,
            eta_homeo=eta_homeo,
            lambda_mod_decay=lambda_mod_decay,
            lambda_kp=lambda_kp,
            c_cap=c_cap,
            struct_protect=struct_protect,
            bias_metaplasticity=bias_metaplasticity,
            gamma_meta_mod=gamma_meta_mod,
            eta_homeo_mod=eta_homeo_mod,
            rho_target_mod=rho_target_mod,
            feedback_seed=seed * 97 + 13,
        )

    def rebuild_plasticity(self, **overrides: float) -> None:
        """Rebuild `ThreeFactorSynapticPlasticity` after layer configuration changes."""
        self.dendrite_layers = [lyr.dendrite for lyr in self.layers]
        p = self.plasticity
        self.plasticity = ThreeFactorSynapticPlasticity(
            layers=self.dendrite_layers,
            lr_struct=float(overrides.get("lr_struct", p.lr_struct)),
            lr_mod=float(overrides.get("lr_mod", p.lr_mod)),
            lambda_e=float(overrides.get("lambda_e", p.lambda_e)),
            gamma_meta=float(overrides.get("gamma_meta", p.gamma_meta)),
            eta_homeo=float(overrides.get("eta_homeo", p.eta_homeo)),
            lambda_mod_decay=float(overrides.get("lambda_mod_decay", p.lambda_mod_decay)),
            lambda_kp=float(overrides.get("lambda_kp", p.lambda_kp)),
            c_cap=float(overrides.get("c_cap", p.c_cap)),
            struct_protect=float(overrides.get("struct_protect", p.struct_protect)),
            bias_metaplasticity=bool(overrides.get("bias_metaplasticity", p.bias_metaplasticity)),
            gamma_meta_mod=float(overrides.get("gamma_meta_mod", p.gamma_meta_mod)),
            eta_homeo_mod=float(overrides.get("eta_homeo_mod", p.eta_homeo_mod)),
            rho_target_mod=overrides.get("rho_target_mod", p.rho_target_mod),
            feedback_seed=int(overrides.get("feedback_seed", 1234)),
        )

    def _format_external_drive(
        self,
        context_drive: torch.Tensor,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Format external afferent cue drive: 1D cue injects into boundary node `a=0` (requiring Cx43 diffusion)."""
        ext = context_drive.to(device=device, dtype=dtype)
        if ext.ndim == 1:
            ext = ext.unsqueeze(-1)
        if ext.shape[1] == 1 and self.num_astrocytes > 1:
            if self.cue_node_only:
                full = ext.new_full((batch_size, self.num_astrocytes), self.tonic_background)
                full[:, 0] = full[:, 0] + ext[:, 0]
                return full
            return ext.expand(batch_size, self.num_astrocytes) + self.tonic_background
        return ext + self.tonic_background

    @torch.no_grad()
    def reset_state(
        self,
        batch_size: int = 1,
        reset_traces: bool = True,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        """Reset all live astrocyte `(c, r)` states (and optionally Early-LTP traces)."""
        eff_b = 1 if self.shared_batch_astrocyte else batch_size
        for lyr in self.layers:
            lyr.reset_astrocyte(batch_size=eff_b, device=device, dtype=dtype)
            if isinstance(lyr.dendrite, NeuronFiLMDendriticLayer) and reset_traces:
                lyr.dendrite.reset_film_traces()
        if reset_traces:
            self.plasticity.reset_traces(self.dendrite_layers)
            self._delayed_buf = None

    @torch.no_grad()
    def forward_step(
        self,
        x: torch.Tensor,
        context_drive: Optional[torch.Tensor] = None,
        surprise: Optional[torch.Tensor] = None,
        update_astrocytes: bool = True,
    ) -> tuple[torch.Tensor, List[torch.Tensor], List[BasalState], List[torch.Tensor], List[torch.Tensor]]:
        """Run one live online timestep (100% identical in `train()` and `eval()`, zero labels!)."""
        bsz = x.shape[0]
        dev, dtp = x.device, x.dtype
        astro_b = 1 if self.shared_batch_astrocyte else bsz

        if update_astrocytes and context_drive is not None:
            ext = self._format_external_drive(context_drive, batch_size=astro_b, device=dev, dtype=dtp)
            for lyr in self.layers:
                lyr.step_astrocyte(
                    micro_input=ext.new_zeros(astro_b, self.num_astrocytes),
                    external_drive=ext,
                    surprise=surprise,
                )

        layer_inputs: List[torch.Tensor] = []
        basal_states: List[BasalState] = []
        psi_hk_list: List[torch.Tensor] = []
        ca_hk_list: List[torch.Tensor] = []
        upstream_micro: Optional[torch.Tensor] = None

        h = x
        for idx, lyr in enumerate(self.layers):
            layer_inputs.append(h)
            psi_a = lyr.current_psi(batch_size=astro_b, device=dev, dtype=dtp)
            if self.shared_batch_astrocyte and bsz != 1:
                psi_a_b = psi_a.expand(bsz, self.num_astrocytes)
            else:
                psi_a_b = psi_a
            psi_hk = lyr.map_astro_to_branches(psi_a_b)  # [B, H, K]
            st = lyr.dendrite.forward_basal(h, astro_psi=psi_hk)
            basal_states.append(st)

            if update_astrocytes and context_drive is None:
                raw_micro = lyr.sense_microdomains(st.d)  # [B, A]
                if idx == 0:
                    upstream_micro = raw_micro
                elif (
                    self.share_upstream_microdomain
                    and upstream_micro is not None
                    and raw_micro.shape[1] == upstream_micro.shape[1]
                ):
                    # Downstream cortical readout territory shares local sensory column drive
                    raw_micro = upstream_micro
                if self.shared_batch_astrocyte:
                    micro = self.micro_gain * raw_micro.mean(dim=0, keepdim=True)  # [1, A]
                else:
                    micro = self.micro_gain * raw_micro
                if self.tonic_background > 0.0:
                    micro = micro + self.tonic_background
                st_a = lyr.step_astrocyte(micro_input=micro, external_drive=None, surprise=surprise)
                ca_a_b = st_a.c.expand(bsz, self.num_astrocytes) if self.shared_batch_astrocyte else st_a.c
                psi_post_a = st_a.mod_gain.expand(bsz, self.num_astrocytes) if self.shared_batch_astrocyte else st_a.mod_gain
                ca_hk_list.append(lyr.map_astro_to_branches(ca_a_b))
                psi_hk_list.append(lyr.map_astro_to_branches(psi_post_a))
            else:
                ca_a = (
                    torch.zeros(astro_b, self.num_astrocytes, device=dev, dtype=dtp)
                    if (self.ablation == "wo_eval_ca" and not self.training)
                    else lyr.astrocyte.ca
                )
                ca_a_b = ca_a.expand(bsz, self.num_astrocytes) if self.shared_batch_astrocyte else ca_a
                ca_hk_list.append(lyr.map_astro_to_branches(ca_a_b))
                psi_hk_list.append(psi_hk)
            h = st.r_basal

        return h, layer_inputs, basal_states, psi_hk_list, ca_hk_list

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        context_drive: Optional[torch.Tensor] = None,
        surprise: Optional[torch.Tensor] = None,
        update_astrocytes: bool = True,
    ) -> torch.Tensor:
        """Online inference step with live excitable Ca2+ integration (zero labels, zero autograd)."""
        out, _, _, _, _ = self.forward_step(
            x,
            context_drive=context_drive,
            surprise=surprise,
            update_astrocytes=update_astrocytes,
        )
        return out

    @torch.no_grad()
    def _consolidate_film_layers(
        self,
        ca_hk_list: Sequence[torch.Tensor],
        e_gammas: Sequence[Optional[torch.Tensor]],
        e_betas: Sequence[Optional[torch.Tensor]],
        use_ca_gating: bool,
    ) -> None:
        """Apply exact 3-factor Ca2+-gated consolidation to un-sabotaged `NeuronFiLMDendriticLayer` params."""
        for idx, lyr in enumerate(self.layers):
            dend = lyr.dendrite
            if not isinstance(dend, NeuronFiLMDendriticLayer):
                continue
            eg = e_gammas[idx]
            eb = e_betas[idx]
            if eg is None or eb is None:
                continue
            ca_arg = ca_hk_list[idx].mean(dim=0).unsqueeze(-1) if use_ca_gating else None
            _, g_soma = self.plasticity._align_layer_capture_gate(dend, ca_arg)
            dend.film_gamma.add_(g_soma * self.plasticity.lr_mod * (eg - self.plasticity.lambda_mod_decay * dend.film_gamma))
            dend.film_beta.add_(g_soma * self.plasticity.lr_mod * (eb - self.plasticity.lambda_mod_decay * dend.film_beta))

    @torch.no_grad()
    def learn_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        context_drive: Optional[torch.Tensor] = None,
        surprise: Optional[torch.Tensor] = None,
        use_ca_gating: bool = True,
        update_astrocytes: bool = True,
    ) -> torch.Tensor:
        """Single bio-native online forward + 3-factor local update inside `torch.no_grad()` (zero Backprop/AdamW)."""
        out, layer_inputs, basal_states, psi_hk_list, ca_hk_list = self.forward_step(
            x,
            context_drive=context_drive,
            surprise=surprise,
            update_astrocytes=update_astrocytes,
        )
        _, delta_vs, delta_as = self.plasticity.compute_apical_local_errors(
            self.dendrite_layers, basal_states, target=target
        )
        self.plasticity.update_traces(self.dendrite_layers, layer_inputs, basal_states, delta_vs, delta_as)

        ca_arg = [c.mean(dim=0).unsqueeze(-1) for c in ca_hk_list] if use_ca_gating else None
        psi_arg = [p.mean(dim=0).unsqueeze(-1) for p in psi_hk_list]
        self.plasticity.consolidate_with_ca(self.dendrite_layers, ca_states=ca_arg, psi_states=psi_arg)

        if self.ablation == "wo_tripartite_synapse":
            keep = 1.0 - self.plasticity.lambda_e
            e_gs: List[Optional[torch.Tensor]] = []
            e_bs: List[Optional[torch.Tensor]] = []
            for idx, lyr in enumerate(self.layers):
                dend = lyr.dendrite
                if isinstance(dend, NeuronFiLMDendriticLayer) and basal_states[idx].psi is not None and dend.last_v_pre is not None:
                    psi_soma = basal_states[idx].psi.mean(dim=-1)
                    dv = delta_vs[idx]
                    inst_g = (dv * dend.last_v_pre * psi_soma).mean(dim=0)
                    inst_b = (dv * psi_soma).mean(dim=0)
                    dend.e_film_gamma.mul_(keep).add_(inst_g)
                    dend.e_film_beta.mul_(keep).add_(inst_b)
                    e_gs.append(dend.e_film_gamma)
                    e_bs.append(dend.e_film_beta)
                else:
                    e_gs.append(None)
                    e_bs.append(None)
            self._consolidate_film_layers(ca_hk_list, e_gs, e_bs, use_ca_gating=use_ca_gating)
        return out

    @torch.no_grad()
    def learn_step_masked(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        context_drive: Optional[torch.Tensor] = None,
        surprise: Optional[torch.Tensor] = None,
        use_ca_gating: bool = True,
        update_astrocytes: bool = True,
        rewirer: Optional[object] = None,
    ) -> tuple[torch.Tensor, List[torch.Tensor]]:
        """100% branchless, static-shape, CUDA-Graph-safe online 3-factor learning step with optional `valid_mask`.

        When `valid_mask` (`[B]`) has any valid entries, computes the exact valid-weighted update
        (matching `sleep_staging.py` bit-for-bit without host-sync `float(mt.sum())`). When all entries
        are False (`has_valid == 0`), performs an exact in-place no-op on weights, traces, astrocytes,
        and `rewirer.observe(...)` so padded chunk tails cause zero drift.
        """
        if self.ablation == "wo_tripartite_synapse":
            raise NotImplementedError(
                "learn_step_masked() does not support ablation='wo_tripartite_synapse'; use learn_step()."
            )
        bsz = x.shape[0]
        dev, dtp = x.device, x.dtype

        if valid_mask is None:
            out, ins, sts, psis, cas = self.forward_step(
                x, context_drive=context_drive, surprise=surprise, update_astrocytes=update_astrocytes
            )
            _, dvs, das = self.plasticity.compute_apical_local_errors(self.dendrite_layers, sts, target=target)
            self.plasticity.update_traces(self.dendrite_layers, ins, sts, dvs, das)
            ca_arg = [c.mean(dim=0).unsqueeze(-1) for c in cas] if use_ca_gating else None
            psi_arg = [p.mean(dim=0).unsqueeze(-1) for p in psis]
            self.plasticity.consolidate_with_ca(self.dendrite_layers, ca_states=ca_arg, psi_states=psi_arg)
            if rewirer is not None:
                rewirer.observe(self, ins, sts, valid_mask=None)  # type: ignore[attr-defined]
            return out, cas

        mt_f = valid_mask.to(device=dev, dtype=dtp)  # [B]
        n_val = mt_f.sum()
        has_valid = (n_val > 0.0).to(dtype=dtp)  # scalar 0.0 or 1.0 (zero host sync!)
        denom = n_val.clamp(min=1.0)

        # Snapshot astrocyte buffers before stepping so all-False padded tail steps are an exact no-op
        prev_astro: List[tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        if update_astrocytes:
            for lyr in self.layers:
                ca_prev = lyr.astrocyte.ca.clone()
                ref_prev = lyr.astrocyte.ref.clone()
                cf_prev = lyr.astrocyte.ca_fast.clone() if hasattr(lyr.astrocyte, "ca_fast") else None
                mi_prev = lyr.astrocyte.micro.clone() if hasattr(lyr.astrocyte, "micro") else None
                prev_astro.append((ca_prev, ref_prev, cf_prev, mi_prev))

        out, ins, sts, psis, cas = self.forward_step(
            x, context_drive=context_drive, surprise=surprise, update_astrocytes=update_astrocytes
        )

        if update_astrocytes:
            hv_bool = has_valid > 0.0
            for idx, lyr in enumerate(self.layers):
                ca_prev, ref_prev, cf_prev, mi_prev = prev_astro[idx]
                if lyr.astrocyte.ca.shape == ca_prev.shape:
                    lyr.astrocyte.ca.copy_(torch.where(hv_bool, lyr.astrocyte.ca, ca_prev))
                    lyr.astrocyte.ref.copy_(torch.where(hv_bool, lyr.astrocyte.ref, ref_prev))
                    if cf_prev is not None and hasattr(lyr.astrocyte, "ca_fast"):
                        lyr.astrocyte.ca_fast.copy_(torch.where(hv_bool, lyr.astrocyte.ca_fast, cf_prev))
                    if mi_prev is not None and hasattr(lyr.astrocyte, "micro"):
                        lyr.astrocyte.micro.copy_(torch.where(hv_bool, lyr.astrocyte.micro, mi_prev))
                    ca_prev_b = ca_prev.expand(bsz, self.num_astrocytes) if self.shared_batch_astrocyte else ca_prev
                    cas[idx] = torch.where(hv_bool, cas[idx], lyr.map_astro_to_branches(ca_prev_b))

        _, dvs, das = self.plasticity.compute_apical_local_errors(self.dendrite_layers, sts, target=target)
        m_scale = (float(bsz) * has_valid / denom) * mt_f
        dvs_m = [dv * m_scale.unsqueeze(-1) for dv in dvs]
        das_m = [da * m_scale.view(bsz, 1, 1) for da in das]
        self.plasticity.update_traces(self.dendrite_layers, ins, sts, dvs_m, das_m, step_gate=has_valid)

        m_w = (mt_f * has_valid / denom).view(bsz, 1, 1)
        if use_ca_gating:
            ca_arg_m: Optional[List[torch.Tensor]] = [(c * m_w).sum(dim=0).unsqueeze(-1) for c in cas]
        else:
            ca_arg_m = [
                has_valid.view(1, 1, 1).expand(lyr.dendrite.d_out, lyr.dendrite.num_branches, 1)
                for lyr in self.layers
            ]
        psi_arg_m = [(p * m_w).sum(dim=0).unsqueeze(-1) for p in psis]
        self.plasticity.consolidate_with_ca(self.dendrite_layers, ca_states=ca_arg_m, psi_states=psi_arg_m)
        if rewirer is not None:
            rewirer.observe(self, ins, sts, valid_mask=valid_mask)  # type: ignore[attr-defined]
        return out, cas

    @torch.no_grad()
    def tag_eligibility(
        self,
        x: torch.Tensor,
        context_drive: Optional[torch.Tensor] = None,
        update_astrocytes: bool = True,
    ) -> torch.Tensor:
        """Label-free Early-LTP eligibility tagging at probe step `t_probe` (ZERO target/reward access!).

        Supports BOTH scalar (`d_out == 1`) and multi-output (`d_out > 1`) heads:
        - When `d_out == 1`: stores `[B, H, K, F]` sensitivity for unit drive `e_0 = +1` (exact O(1) e-prop).
        - When `d_out > 1`: stores exact per-channel sensitivities `[B, O, H, K, F]` for each output
          basis vector `e_o`, preventing cross-class interference when delayed vector error arrives.
        """
        out, layer_inputs, basal_states, psi_hk_list, _ = self.forward_step(
            x, context_drive=context_drive, surprise=None, update_astrocytes=update_astrocytes
        )
        d_out = int(out.shape[-1])
        z_struct: List[torch.Tensor] = []
        z_mod: List[Optional[torch.Tensor]] = []
        z_bb: List[Optional[torch.Tensor]] = []
        z_bs: List[Optional[torch.Tensor]] = []
        z_fg: List[Optional[torch.Tensor]] = []
        z_fb: List[Optional[torch.Tensor]] = []

        if d_out == 1:
            _, dvs_u, das_u = self.plasticity.compute_apical_local_errors(
                self.dendrite_layers, basal_states, target=out + 1.0
            )
            for idx, lyr in enumerate(self.layers):
                dend = lyr.dendrite
                x_b = dend._gather_branch_inputs(layer_inputs[idx])  # [B, H, K, F]
                da = das_u[idx]  # [B, H, K]
                dv = dvs_u[idx]  # [B, H]
                z_struct.append(da.unsqueeze(-1) * x_b)
                if dend.W_mod is not None and basal_states[idx].psi is not None:
                    z_mod.append((da * basal_states[idx].psi).unsqueeze(-1) * x_b)
                else:
                    z_mod.append(None)
                z_bb.append(da if dend.b_branch is not None else None)
                z_bs.append(dv if dend.b_soma is not None else None)
                if (
                    isinstance(dend, NeuronFiLMDendriticLayer)
                    and basal_states[idx].psi is not None
                    and dend.last_v_pre is not None
                ):
                    psi_soma = basal_states[idx].psi.mean(dim=-1)
                    z_fg.append(dv * dend.last_v_pre * psi_soma)
                    z_fb.append(dv * psi_soma)
                else:
                    z_fg.append(None)
                    z_fb.append(None)
        else:
            # Multi-output exact basis sensitivities `[B, O, ...]` (zero label access!)
            dvs_per_o: List[List[torch.Tensor]] = [[] for _ in self.layers]
            das_per_o: List[List[torch.Tensor]] = [[] for _ in self.layers]
            for ch in range(d_out):
                probe_target = out.clone()
                probe_target[:, ch] = probe_target[:, ch] + 1.0
                _, dvs_c, das_c = self.plasticity.compute_apical_local_errors(
                    self.dendrite_layers, basal_states, target=probe_target
                )
                for idx in range(len(self.layers)):
                    dvs_per_o[idx].append(dvs_c[idx])
                    das_per_o[idx].append(das_c[idx])

            for idx, lyr in enumerate(self.layers):
                dend = lyr.dendrite
                x_b = dend._gather_branch_inputs(layer_inputs[idx]).unsqueeze(1)  # [B, 1, H, K, F]
                da_o = torch.stack(das_per_o[idx], dim=1)  # [B, O, H, K]
                dv_o = torch.stack(dvs_per_o[idx], dim=1)  # [B, O, H]
                z_struct.append(da_o.unsqueeze(-1) * x_b)  # [B, O, H, K, F]
                if dend.W_mod is not None and basal_states[idx].psi is not None:
                    psi_o = basal_states[idx].psi.unsqueeze(1)  # [B, 1, H, K]
                    z_mod.append((da_o * psi_o).unsqueeze(-1) * x_b)
                else:
                    z_mod.append(None)
                z_bb.append(da_o if dend.b_branch is not None else None)
                z_bs.append(dv_o if dend.b_soma is not None else None)
                if (
                    isinstance(dend, NeuronFiLMDendriticLayer)
                    and basal_states[idx].psi is not None
                    and dend.last_v_pre is not None
                ):
                    psi_soma = basal_states[idx].psi.mean(dim=-1).unsqueeze(1)
                    v_pre = dend.last_v_pre.unsqueeze(1)
                    z_fg.append(dv_o * v_pre * psi_soma)
                    z_fb.append(dv_o * psi_soma)
                else:
                    z_fg.append(None)
                    z_fb.append(None)

        self._delayed_buf = _DelayedEligibilityBuffer(
            z_struct=z_struct,
            z_mod=z_mod,
            z_b_branch=z_bb,
            z_b_soma=z_bs,
            z_film_gamma=z_fg,
            z_film_beta=z_fb,
            psi_at_probe=[p.clone() for p in psi_hk_list],
        )
        return out

    @torch.no_grad()
    def decay_delayed_eligibility(self) -> None:
        """Decay stored Early-LTP eligibility tags by `(1 - lambda_e)` during each silent/distractor delay step."""
        if self._delayed_buf is None:
            return
        keep = 1.0 - self.plasticity.lambda_e
        buf = self._delayed_buf
        buf.z_struct = [keep * z for z in buf.z_struct]
        buf.z_mod = [None if z is None else keep * z for z in buf.z_mod]
        buf.z_b_branch = [None if z is None else keep * z for z in buf.z_b_branch]
        buf.z_b_soma = [None if z is None else keep * z for z in buf.z_b_soma]
        buf.z_film_gamma = [None if z is None else keep * z for z in buf.z_film_gamma]
        buf.z_film_beta = [None if z is None else keep * z for z in buf.z_film_beta]

    @torch.no_grad()
    def consolidate_delayed_error(
        self,
        delayed_error: torch.Tensor,
        surprise: Optional[torch.Tensor] = None,
        context_drive: Optional[torch.Tensor] = None,
        use_ca_gating: bool = True,
    ) -> None:
        """Consolidate decayed Early-LTP eligibility tags upon delayed scalar or vector error inside `Phi_cap`."""
        if self._delayed_buf is None:
            raise RuntimeError("consolidate_delayed_error() called before tag_eligibility().")
        buf = self._delayed_buf
        bsz = delayed_error.shape[0]
        dev, dtp = delayed_error.device, delayed_error.dtype
        multi_out = buf.z_struct[0].ndim == 5
        d_out = int(buf.z_struct[0].shape[1]) if multi_out else 1
        err = delayed_error.reshape(bsz, d_out)

        # Advance astrocytes with delayed neuromodulatory NE pulse (`surprise`) so `Phi_cap(c_a)` gates capture!
        ca_hk_list: List[torch.Tensor] = []
        ext = (
            self._format_external_drive(context_drive, batch_size=bsz, device=dev, dtype=dtp)
            if context_drive is not None
            else torch.full((bsz, self.num_astrocytes), self.tonic_background, device=dev, dtype=dtp)
        )
        for lyr in self.layers:
            st_a = lyr.step_astrocyte(micro_input=ext.new_zeros(bsz, self.num_astrocytes), external_drive=ext, surprise=surprise)
            ca_hk_list.append(lyr.map_astro_to_branches(st_a.c))

        # Contract per-sample delayed error (scalar or multi-output vector) with decayed eligibility tags!
        traces: List[LayerPlasticityTrace] = []
        e_gs: List[Optional[torch.Tensor]] = []
        e_bs: List[Optional[torch.Tensor]] = []
        for idx in range(len(self.layers)):
            if not multi_out:
                e_s = (err.view(bsz, 1, 1, 1) * buf.z_struct[idx]).mean(dim=0)
                zm = buf.z_mod[idx]
                e_m = None if zm is None else (err.view(bsz, 1, 1, 1) * zm).mean(dim=0)
                zbb = buf.z_b_branch[idx]
                e_bb = None if zbb is None else (err.view(bsz, 1, 1) * zbb).mean(dim=0)
                zbs = buf.z_b_soma[idx]
                e_bs_i = None if zbs is None else (err * zbs).mean(dim=0)
                zfg, zfb = buf.z_film_gamma[idx], buf.z_film_beta[idx]
                e_gs.append(None if zfg is None else (err * zfg).mean(dim=0))
                e_bs.append(None if zfb is None else (err * zfb).mean(dim=0))
            else:
                e_s = (err.view(bsz, d_out, 1, 1, 1) * buf.z_struct[idx]).sum(dim=1).mean(dim=0)
                zm = buf.z_mod[idx]
                e_m = None if zm is None else (err.view(bsz, d_out, 1, 1, 1) * zm).sum(dim=1).mean(dim=0)
                zbb = buf.z_b_branch[idx]
                e_bb = None if zbb is None else (err.view(bsz, d_out, 1, 1) * zbb).sum(dim=1).mean(dim=0)
                zbs = buf.z_b_soma[idx]
                e_bs_i = None if zbs is None else (err.view(bsz, d_out, 1) * zbs).sum(dim=1).mean(dim=0)
                zfg, zfb = buf.z_film_gamma[idx], buf.z_film_beta[idx]
                e_gs.append(None if zfg is None else (err.view(bsz, d_out, 1) * zfg).sum(dim=1).mean(dim=0))
                e_bs.append(None if zfb is None else (err.view(bsz, d_out, 1) * zfb).sum(dim=1).mean(dim=0))
            traces.append(LayerPlasticityTrace(e_struct=e_s, e_mod=e_m, e_b_branch=e_bb, e_b_soma=e_bs_i))

        self.plasticity._traces = traces
        ca_arg = [c.mean(dim=0).unsqueeze(-1) for c in ca_hk_list] if use_ca_gating else None
        psi_arg = [p.mean(dim=0).unsqueeze(-1) for p in buf.psi_at_probe]
        self.plasticity.consolidate_with_ca(self.dendrite_layers, ca_states=ca_arg, psi_states=psi_arg)
        if self.ablation == "wo_tripartite_synapse":
            self._consolidate_film_layers(ca_hk_list, e_gs, e_bs, use_ca_gating=use_ca_gating)
        self._delayed_buf = None

    def count_learnable_params(self) -> int:
        """Count forward inference parameters (matched <= 5% against ML baselines)."""
        return sum(p.numel() for lyr in self.layers for p in lyr.dendrite.parameters())

    def count_feedback_params(self) -> int:
        """Count local apical reciprocal feedback weights (`B` and `B_mod`) used only during training."""
        return sum(p.numel() for p in self.plasticity.feedback_weights) + sum(
            p.numel() for p in self.plasticity.feedback_mod_weights
        )

    def memory_audit(self, batch_size: int = 1, seq_len: int = 1, delayed_mode: bool = False) -> Dict[str, float]:
        """Full honest VRAM audit in KB including ALL weights, buffers, feedback, traces, `(c, r)`, & live activations.

        When `delayed_mode=True` (e.g. Suite B2), also accounts for the per-sample `_DelayedEligibilityBuffer`
        (`z_struct`, `z_mod`, `z_b_branch`, `z_b_soma`) held in `O(1)` memory across arbitrary reward delay `T`.
        """
        _ = seq_len  # Strictly O(1) in sequence length (zero BPTT activation tape!)
        weight_bytes = sum(p.numel() * p.element_size() for lyr in self.layers for p in lyr.dendrite.parameters())
        # Include ALL registered static buffers (dendrite buffers, branch_to_astro, and all static astrocyte buffers)
        dynamic_astro_names = {"ca", "ref", "ca_fast", "micro"}
        buffer_bytes = 0
        for lyr in self.layers:
            for buf in lyr.dendrite.buffers():
                buffer_bytes += buf.numel() * buf.element_size()
            buffer_bytes += lyr.branch_to_astro.numel() * lyr.branch_to_astro.element_size()
            for name, buf in lyr.astrocyte.named_buffers():
                if name in dynamic_astro_names:
                    continue
                is_ema_multi = getattr(lyr.astrocyte, "ema_two_scale_mode", None) == "multi_scale"
                has_ema_slow = getattr(lyr.astrocyte, "ema_eta_slow", None) is not None
                if name == "slow_mask" and ((not has_ema_slow) or is_ema_multi):
                    continue
                if name == "eta_vec" and not (has_ema_slow and is_ema_multi):
                    continue
                buffer_bytes += buf.numel() * buf.element_size()

        fb_bytes = sum(p.numel() * p.element_size() for p in self.plasticity.feedback_weights) + sum(
            p.numel() * p.element_size() for p in self.plasticity.feedback_mod_weights
        )
        trace_bytes = 0
        for idx, tr in enumerate(self.plasticity.traces):
            trace_bytes += tr.e_struct.numel() * tr.e_struct.element_size()
            if tr.e_mod is not None:
                trace_bytes += tr.e_mod.numel() * tr.e_mod.element_size()
            if tr.e_b_branch is not None:
                trace_bytes += tr.e_b_branch.numel() * tr.e_b_branch.element_size()
            if tr.e_b_soma is not None:
                trace_bytes += tr.e_b_soma.numel() * tr.e_b_soma.element_size()
            dend = self.layers[idx].dendrite
            if isinstance(dend, NeuronFiLMDendriticLayer):
                trace_bytes += dend.e_film_gamma.numel() * dend.e_film_gamma.element_size()
                trace_bytes += dend.e_film_beta.numel() * dend.e_film_beta.element_size()

        astro_b = 1 if self.shared_batch_astrocyte else batch_size
        astro_bytes = sum(
            (
                3
                if (
                    (
                        getattr(lyr.astrocyte, "ema_eta_slow", None) is not None
                        and getattr(lyr.astrocyte, "ema_two_scale_mode", None) != "multi_scale"
                    )
                    or getattr(lyr.astrocyte, "use_dual_compartment", False)
                )
                else 2
            )
            * astro_b
            * lyr.num_astrocytes
            * 4
            for lyr in self.layers
        )

        # Full honest live workspace in `learn_step` / `tag_eligibility`:
        # 7 branch tensors (a, a_mod, psi, theta_eff, d, d_prime, delta_a)
        # + 6 soma tensors (v_basal, r_basal, ei_denom, ei_rms, delta_v, delta_local)
        # + gathered `x_b [B,H,K,F]` (or in `delayed_mode=True`, the persistent `_DelayedEligibilityBuffer`
        #   `z_struct, z_mod, z_b_branch, z_b_soma` which replaces `x_b` once tagged, zero double-counting!)
        act_bytes = 0
        delayed_buf_bytes = 0
        d_out_head = self.dims[-1]
        for lyr in self.layers:
            d = lyr.dendrite
            hkf = d.d_out * d.num_branches * d.branch_fan_in
            hk = d.d_out * d.num_branches
            if delayed_mode:
                act_bytes += batch_size * (7 * hk + 6 * d.d_out) * 4
                n_w_tags = 2 if d.W_mod is not None else 1
                # Multi-output tag_eligibility stores [B, O, ...] when d_out_head > 1, plus psi_at_probe [B, H, K]
                delayed_buf_bytes += batch_size * (d_out_head * (n_w_tags * hkf + hk + d.d_out) + hk) * 4
            else:
                act_bytes += batch_size * (hkf + 7 * hk + 6 * d.d_out) * 4

        total_infer_bytes = weight_bytes + buffer_bytes + astro_bytes
        total_train_bytes = total_infer_bytes + fb_bytes + trace_bytes + act_bytes + delayed_buf_bytes
        return {
            "learnable_params": float(self.count_learnable_params()),
            "feedback_params": float(self.count_feedback_params()),
            "weights_kb": weight_bytes / 1024.0,
            "buffers_kb": buffer_bytes / 1024.0,
            "astro_state_kb": astro_bytes / 1024.0,
            "feedback_and_traces_kb": (fb_bytes + trace_bytes + delayed_buf_bytes) / 1024.0,
            "activations_kb": act_bytes / 1024.0,
            "infer_total_kb": total_infer_bytes / 1024.0,
            "train_total_kb": total_train_bytes / 1024.0,
        }

    def flops_per_sample(self) -> int:
        """Full honest per-sample forward FLOP count across dendrites, E/I norm, microdomains & astrocyte ODE."""
        total = 0
        for lyr in self.layers:
            d = lyr.dendrite
            hkf = d.d_out * d.num_branches * d.branch_fan_in
            hk = d.d_out * d.num_branches
            # Sparse branch MACs (W + W_mod if present)
            total += 2 * hkf * (2 if d.W_mod is not None else 1)
            # Non-monotonic dCaAP (or tanh) + branch summation + microdomain abs/mean
            total += 16 * hk
            # Local E/I Divisive Normalization (2*P + 5 ops) or Quadratic Divisive Soft-WTA (8 ops/class)
            if d.readout_mode == "divisive_wta":
                total += 8 * d.d_out
            else:
                total += (2 * lyr.pool_size + 5) * d.d_out
            # Astrocyte ODE (Cx43 Laplacian matvec 2*A^2 + Hill SERCA + CICR + refractory 18*A;
            # +4*A for bilinear Li-Rinzel mass-action refractory `k_inact*c*(1-r) - k_rec*r`)
            ode_ops_per_node = 22 if getattr(lyr.astrocyte, "refractory_mode", "symmetric") == "asymmetric" else 18
            total += 2 * lyr.num_astrocytes * lyr.num_astrocytes + ode_ops_per_node * lyr.num_astrocytes
        return int(total)

    def effective_synops(self) -> int:
        total = 0
        for lyr in self.layers:
            d = lyr.dendrite
            hkf = d.d_out * d.num_branches * d.branch_fan_in
            total += hkf * (2 if d.W_mod is not None else 1)
        return int(total)
