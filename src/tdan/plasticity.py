"""Task 3 — Three-Factor Local Synaptic Plasticity (Zero AdamW, Zero Global Backpropagation).

Exact 1-to-1 implementation of `docs/tdan_master_spec.md` §1.2 (Pillar 3) & §3:
- Dendritic Apical-Basal Credit Assignment (Larkum 2013; Sacramento 2018; Payeur Nat. Neurosci. 2021)
  with Equilibrium-Propagation / Burstprop normalized phase difference and compact sparse branch-level
  reciprocal feedback `B_eff^(l) = B^(l) + psi * B_mod^(l)` (`[H_{l+1}, K, F]`, zero weight transport):
      delta_local^(l) = (r_soma^(l) - r_basal^(l)) / lambda_ap^(l)
      delta_v^(l)     = J_EI^(l)^T delta_local^(l)
      delta_a^(l)_ik  = (1 / sqrt(K)) * phi'_ik(a_ik) * delta_v^(l)_i
      u_apical^(l)_j  = apical_gain * sum_{i,k,f: idx(i,k,f)=j}
                            (B^(l)_ikf + psi^(l+1)_ik * B_mod^(l)_ikf) * delta_a^(l+1)_ik
  *(Honest L2 Reduction disclosed in §3: propagating per-branch `phi'_ik` through `B_ikf` bypasses the
  single-axon somatic bottleneck of biological pyramidal cells to preserve exact non-monotonic dCaAP sign.)*
- Early-LTP Eligibility Traces (compact synapse level `[H, K, F]`, Bellec et al. Nat. Comm. 2020):
      e_struct_ikf(t) = (1 - lambda_e) * e_struct_ikf(t-1) + mean_b(delta_a_bik * x_b,idx(i,k,f))
      e_mod_ikf(t)    = (1 - lambda_e) * e_mod_ikf(t-1)    + mean_b(delta_a_bik * psi_bik * x_b,idx(i,k,f))
      e_bb_ik(t)      = (1 - lambda_e) * e_bb_ik(t-1)      + mean_b(delta_a_bik)
      e_bs_i(t)       = (1 - lambda_e) * e_bs_i(t-1)       + mean_b(delta_v_bi)
- Late-LTP Ca2+-Gated Capture + Bidirectional Metaplasticity + Gated Homeostatic Scaling +
  Zero-Weight-Transport Kolen-Pollack Reciprocal Alignment (Frey & Morris 1997; Benna & Fusi 2016):
      Phi_cap(c) = clip_[0,1]( max(0, c - c_cap) / (1 - c_cap) ),   g_soma = mean_k Phi_cap_ik
      dW_struct^(l) = Phi_cap * lr_struct * [ e_struct / (1 + gamma_m * W_struct^2)
                                              - eta_homeo * (||W_struct_ik||^2 - rho_0) * W_struct
                                              - 1_{l > 0} * lambda_kp * W_struct ]
      dW_mod^(l)    = Phi_cap * lr_mod    * [ e_mod - lambda_mod_decay * W_mod ]
      db_branch^(l) = Phi_cap * lr_struct * e_bb,    db_soma^(l) = g_soma * lr_struct * e_bs
      dB^(l-1)      = Phi_cap * lr_struct * [ e_struct^(l) / (1 + gamma_m * B^(l-1)^2)
                                              - eta_homeo * (||B^(l-1)_ik||^2 - rho_0) * B^(l-1)
                                              - lambda_kp * B^(l-1) ]
      dB_mod^(l-1)  = Phi_cap * lr_mod    * [ e_mod^(l) - lambda_mod_decay * B_mod^(l-1) ]
  Notice: `B^(l-1)` and `B_mod^(l-1)` NEVER read `W^(l)` or `W_mod^(l)` (100% zero weight transport!),
  and when `Phi_cap(c) == 0`, ALL parameters (`W_struct, W_mod, b_branch, b_soma, B, B_mod`) have
  EXACT `0.0` drift.

Strictly adheres to the TDAN ML Blacklist (zero AdamW/SGD, zero ReLU/RMSNorm, zero `.backward()` /
`autograd.grad`, zero `.item()/.tolist()/.cpu()/.numpy()/.data`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch
import torch.nn as nn

from .dendrite import BasalState, DendriticLayer


@dataclass(frozen=True)
class LayerPlasticityTrace:
    """Compact online Early-LTP eligibility trace bundle for a single `DendriticLayer`."""

    e_struct: torch.Tensor  # [H, K, F]
    e_mod: Optional[torch.Tensor]  # [H, K, F] or None
    e_b_branch: Optional[torch.Tensor]  # [H, K] or None
    e_b_soma: Optional[torch.Tensor]  # [H] or None


def capture_gate(ca: torch.Tensor, c_cap: float = 0.25) -> torch.Tensor:
    """Thresholded Late-LTP Ca2+ capture gate `Phi_cap(c) in [0, 1]` with EXACT `0.0` for `c <= c_cap`."""
    if not (0.0 <= c_cap < 1.0):
        raise ValueError(f"c_cap must be in [0, 1), got {c_cap}")
    excess = torch.clamp(ca - c_cap, min=0.0)
    return torch.clamp(excess / (1.0 - c_cap), min=0.0, max=1.0)


def sparse_apical_feedback(
    delta_a_next: torch.Tensor,
    feedback_weights: torch.Tensor,
    branch_idx_next: torch.Tensor,
    d_prev: int,
    feedback_mod_weights: Optional[torch.Tensor] = None,
    psi_next: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Vectorized compact sparse apical projection `[B, H_next, K] -> [B, d_prev]` (zero dense allocation).

    Computes factorized effective reciprocal feedback without materializing 4D weights:
        u_apical[b, j] = sum_{i,k,f: idx[i,k,f] == j} (B[i,k,f] + psi[b,i,k] * B_mod[i,k,f]) * delta_a[b,i,k]
    """
    bsz = delta_a_next.shape[0]
    contrib = delta_a_next.unsqueeze(-1) * feedback_weights.unsqueeze(0)  # [B, H_next, K, F]
    if feedback_mod_weights is not None and psi_next is not None:
        contrib = contrib + (delta_a_next * psi_next).unsqueeze(-1) * feedback_mod_weights.unsqueeze(0)
    u_apical = contrib.new_zeros(bsz, d_prev)
    idx_flat = branch_idx_next.long().reshape(1, -1).expand(bsz, -1)
    u_apical.scatter_add_(dim=1, index=idx_flat, src=contrib.reshape(bsz, -1))
    return u_apical


class ThreeFactorSynapticPlasticity(nn.Module):
    """Bio-native 3-factor local learning engine for multi-layer `DendriticLayer` stacks (zero Backprop/AdamW)."""

    def __init__(
        self,
        layers: Sequence[DendriticLayer],
        lr_struct: float = 0.25,
        lr_mod: float = 0.15,
        lambda_e: float = 0.5,
        gamma_meta: float = 0.5,
        eta_homeo: float = 0.002,
        rho_target: Optional[float] = None,
        lambda_mod_decay: float = 0.01,
        lambda_kp: float = 0.05,
        c_cap: float = 0.25,
        apical_gain: float = 1.0,
        struct_protect: float = 0.0,
        bias_metaplasticity: bool = False,
        gamma_meta_mod: float = 0.0,
        eta_homeo_mod: float = 0.0,
        rho_target_mod: Optional[float] = None,
        feedback_seed: int = 1234,
    ) -> None:
        super().__init__()
        if not layers:
            raise ValueError("layers must be non-empty")
        for idx, lyr in enumerate(layers[:-1]):
            if lyr.readout_mode == "divisive_wta":
                raise ValueError(
                    f"readout_mode='divisive_wta' is only valid on the final readout layer, got hidden layer {idx}"
                )
        if lr_struct < 0.0 or lr_mod < 0.0 or (lr_struct == 0.0 and lr_mod == 0.0):
            raise ValueError(f"lr_struct and lr_mod must be >= 0 (not both 0), got {lr_struct}, {lr_mod}")
        if not (0.0 < lambda_e <= 1.0):
            raise ValueError(f"lambda_e must be in (0, 1], got {lambda_e}")
        if gamma_meta < 0.0 or eta_homeo < 0.0 or lambda_mod_decay < 0.0 or lambda_kp < 0.0:
            raise ValueError("gamma_meta, eta_homeo, lambda_mod_decay, lambda_kp must be >= 0")
        if gamma_meta_mod < 0.0 or eta_homeo_mod < 0.0:
            raise ValueError("gamma_meta_mod and eta_homeo_mod must be >= 0")
        if rho_target is not None and rho_target <= 0.0:
            raise ValueError(f"rho_target must be > 0 when specified, got {rho_target}")
        if rho_target_mod is not None and rho_target_mod <= 0.0:
            raise ValueError(f"rho_target_mod must be > 0 when specified, got {rho_target_mod}")
        if apical_gain <= 0.0:
            raise ValueError(f"apical_gain must be > 0, got {apical_gain}")
        if not (0.0 <= c_cap < 1.0):
            raise ValueError(f"c_cap must be in [0, 1), got {c_cap}")
        if not (0.0 <= struct_protect <= 1.0):
            raise ValueError(f"struct_protect must be in [0, 1], got {struct_protect}")

        self.num_layers = len(layers)
        self.lr_struct = float(lr_struct)
        self.lr_mod = float(lr_mod)
        self.lambda_e = float(lambda_e)
        self.gamma_meta = float(gamma_meta)
        self.eta_homeo = float(eta_homeo)
        self.rho_target = None if rho_target is None else float(rho_target)
        self.lambda_mod_decay = float(lambda_mod_decay)
        self.lambda_kp = float(lambda_kp)
        self.c_cap = float(c_cap)
        self.apical_gain = float(apical_gain)
        self.struct_protect = float(struct_protect)
        self.bias_metaplasticity = bool(bias_metaplasticity)
        self.gamma_meta_mod = float(gamma_meta_mod)
        self.eta_homeo_mod = float(eta_homeo_mod)
        self.rho_target_mod = None if rho_target_mod is None else float(rho_target_mod)

        # Independent compact sparse apical feedback weights B^(l) & B_mod^(l) mirroring W^(l+1) / W_mod^(l+1)
        # (100% ZERO weight transport: initialized from independent RNG, never read W^(l+1) or W_mod^(l+1)!)
        gen = torch.Generator(device="cpu").manual_seed(int(feedback_seed))
        fb_list: List[nn.Parameter] = []
        fb_mod_list: List[nn.Parameter] = []
        self._has_fb_mod: List[bool] = []
        for idx in range(self.num_layers - 1):
            nxt = layers[idx + 1]
            init_std = nxt.theta_d / math.sqrt(float(nxt.branch_fan_in))
            if nxt.use_dale_ei:
                b_mag = (0.8 + 0.6 * torch.rand(nxt.W.shape, generator=gen, dtype=nxt.W.dtype)) * init_std
                b_init = b_mag * nxt.branch_dale_signs.to(dtype=nxt.W.dtype)
            else:
                b_init = torch.randn(nxt.W.shape, generator=gen, dtype=nxt.W.dtype) * init_std
            fb_list.append(nn.Parameter(b_init.to(device=nxt.W.device), requires_grad=False))

            has_mod = nxt.W_mod is not None
            self._has_fb_mod.append(has_mod)
            if has_mod:
                fb_mod_list.append(
                    nn.Parameter(torch.zeros(nxt.W.shape, device=nxt.W.device, dtype=nxt.W.dtype), requires_grad=False)
                )
            else:
                fb_mod_list.append(nn.Parameter(torch.empty(0, device=nxt.W.device, dtype=nxt.W.dtype), requires_grad=False))

        self.feedback_weights = nn.ParameterList(fb_list)
        self.feedback_mod_weights = nn.ParameterList(fb_mod_list)

        # Online Early-LTP eligibility trace buffers (non-persistent runtime state)
        self._traces: List[LayerPlasticityTrace] = []
        self.reset_traces(layers)

    def _validate_layers(self, layers: Sequence[DendriticLayer]) -> None:
        if len(layers) != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} layers matching plasticity init, got {len(layers)}")

    def _rho_for_layer(self, layer: DendriticLayer) -> float:
        """Homeostatic branch L2-norm target coupled to `theta_d^2` (keeps branches inside active dCaAP range)."""
        if self.rho_target is not None:
            return float(self.rho_target)
        return float(layer.theta_d * layer.theta_d)

    def _rho_mod_for_layer(self, layer: DendriticLayer) -> float:
        """Homeostatic branch L2-norm target for fast tripartite `W_mod` (defaults to `0.5 * theta_d^2`)."""
        if self.rho_target_mod is not None:
            return float(self.rho_target_mod)
        return 0.5 * self._rho_for_layer(layer)

    @torch.no_grad()
    def reset_traces(self, layers: Sequence[DendriticLayer]) -> None:
        """Zero all Early-LTP synaptic eligibility traces across the stack (in-place when shapes match)."""
        self._validate_layers(layers)
        if len(self._traces) == len(layers):
            all_match = True
            for idx, lyr in enumerate(layers):
                tr = self._traces[idx]
                if (
                    tr.e_struct.shape != lyr.W.shape
                    or tr.e_struct.device != lyr.W.device
                    or tr.e_struct.dtype != lyr.W.dtype
                ):
                    all_match = False
                    break
                if (lyr.W_mod is not None) != (tr.e_mod is not None):
                    all_match = False
                    break
                if (lyr.b_branch is not None) != (tr.e_b_branch is not None):
                    all_match = False
                    break
                if (lyr.b_soma is not None) != (tr.e_b_soma is not None):
                    all_match = False
                    break
            if all_match:
                for tr in self._traces:
                    tr.e_struct.zero_()
                    if tr.e_mod is not None:
                        tr.e_mod.zero_()
                    if tr.e_b_branch is not None:
                        tr.e_b_branch.zero_()
                    if tr.e_b_soma is not None:
                        tr.e_b_soma.zero_()
                return

        traces: List[LayerPlasticityTrace] = []
        for lyr in layers:
            e_struct = torch.zeros_like(lyr.W)
            e_mod = torch.zeros_like(lyr.W_mod) if lyr.W_mod is not None else None
            e_bb = torch.zeros_like(lyr.b_branch) if lyr.b_branch is not None else None
            e_bs = torch.zeros_like(lyr.b_soma) if lyr.b_soma is not None else None
            traces.append(LayerPlasticityTrace(e_struct=e_struct, e_mod=e_mod, e_b_branch=e_bb, e_b_soma=e_bs))
        self._traces = traces

    @property
    def traces(self) -> List[LayerPlasticityTrace]:
        return self._traces

    def _align_layer_capture_gate(
        self,
        layer: DendriticLayer,
        ca_state: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unambiguously map astrocyte `ca` to branch `[H, K, 1]` and soma `[H]` capture gates.

        Accepted shapes (ZERO `[B, A]` vs `[H, K]` ambiguity):
          - `None`: full capture (`1.0`)
          - `0D` scalar `[]`: uniform global capture gate
          - `1D` `[A]`: astrocyte territory vector tiled deterministically over `H * K` branches
          - `2D` `[B, A]`: ALWAYS treated as batched astrocyte states -> batch-mean territory gate `[A]`
          - `3D` `[H, K, 1]`: explicit per-branch capture gate
        """
        dev, dtp = layer.W.device, layer.W.dtype
        if ca_state is None:
            return torch.ones(layer.d_out, layer.num_branches, 1, device=dev, dtype=dtp), torch.ones(
                layer.d_out, device=dev, dtype=dtp
            )

        phi_raw = capture_gate(ca_state.to(device=dev, dtype=dtp), c_cap=self.c_cap)
        if phi_raw.ndim == 0:
            g_branch = phi_raw.view(1, 1, 1).expand(layer.d_out, layer.num_branches, 1)
            g_soma = phi_raw.view(1).expand(layer.d_out)
            return g_branch, g_soma
        if phi_raw.ndim == 3 and phi_raw.shape == (layer.d_out, layer.num_branches, 1):
            return phi_raw, phi_raw.squeeze(-1).mean(dim=-1)
        if phi_raw.ndim == 2:
            # Always batched astrocyte territory states [B, A] (never guessed as [H, K]!)
            phi_1d = phi_raw.mean(dim=0)
        elif phi_raw.ndim == 1:
            phi_1d = phi_raw
        else:
            raise ValueError(
                f"Unsupported ca_state shape {tuple(ca_state.shape)}; expected scalar, [A], [B, A], or [H, K, 1]"
            )

        n_a = phi_1d.shape[0]
        total_b = layer.d_out * layer.num_branches
        tile_idx = torch.arange(total_b, device=dev) % n_a
        g_hk = phi_1d[tile_idx].view(layer.d_out, layer.num_branches)
        return g_hk.unsqueeze(-1), g_hk.mean(dim=-1)

    @torch.no_grad()
    def forward_basal_stack(
        self,
        layers: Sequence[DendriticLayer],
        x: torch.Tensor,
        astro_psis: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> tuple[List[torch.Tensor], List[BasalState]]:
        """Run forward Basal pass through a multi-layer `DendriticLayer` stack strictly inside `torch.no_grad()`."""
        self._validate_layers(layers)
        inputs: List[torch.Tensor] = []
        states: List[BasalState] = []
        h = x
        for idx, lyr in enumerate(layers):
            inputs.append(h)
            psi_l = None if astro_psis is None else astro_psis[idx]
            st = lyr.forward_basal(h, astro_psi=psi_l)
            states.append(st)
            h = st.r_basal
        return inputs, states

    @torch.no_grad()
    def compute_apical_local_errors(
        self,
        layers: Sequence[DendriticLayer],
        basal_states: Sequence[BasalState],
        target: torch.Tensor,
    ) -> tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """Propagate local Apical-Basal phase differences top-down via sparse `B_eff^(l)` (ZERO `loss.backward()`)."""
        self._validate_layers(layers)
        n_l = len(layers)
        delta_locals: List[Optional[torch.Tensor]] = [None] * n_l
        delta_vs: List[Optional[torch.Tensor]] = [None] * n_l
        delta_as: List[Optional[torch.Tensor]] = [None] * n_l

        u_ap_cur = self.apical_gain * (target - basal_states[-1].r_basal)

        for idx in range(n_l - 1, -1, -1):
            lyr = layers[idx]
            st = basal_states[idx]
            if idx == n_l - 1 and lyr.readout_mode == "divisive_wta" and lyr.wta_norm is not None:
                # Direct algebraic PV divisive-entropy update at readout soma (ZERO double-Jacobian, ZERO softmax!)
                delta_local = target - st.r_basal
                delta_v = self.apical_gain * lyr.wta_norm.local_entropy_error(
                    v=st.v_basal, p=st.r_basal, target=target, sqrt_v=st.ei_rms
                )
            else:
                _, r_soma = lyr.forward_soma(st, u_apical=u_ap_cur)
                # Equilibrium-Propagation / Burstprop normalized Apical-Basal phase difference
                delta_local = (r_soma - st.r_basal) / lyr.lambda_ap
                delta_v = lyr.ei_norm.local_vjp(
                    v=st.v_basal,
                    denom=st.ei_denom,
                    rms=st.ei_rms,
                    grad_r=delta_local,
                )
            inv_sqrt_k = 1.0 / math.sqrt(float(lyr.num_branches))
            delta_a = delta_v.unsqueeze(-1) * (st.d_prime * inv_sqrt_k)

            delta_locals[idx] = delta_local
            delta_vs[idx] = delta_v
            delta_as[idx] = delta_a

            if idx > 0:
                fb_w = self.feedback_weights[idx - 1].to(device=delta_a.device, dtype=delta_a.dtype)
                fb_mod_w: Optional[torch.Tensor] = None
                if self._has_fb_mod[idx - 1] and st.psi is not None:
                    fb_mod_w = self.feedback_mod_weights[idx - 1].to(device=delta_a.device, dtype=delta_a.dtype)
                    if lyr.use_dale_ei:
                        signs = lyr.branch_dale_signs.to(device=fb_mod_w.device, dtype=fb_mod_w.dtype)
                        fb_mod_w = torch.clamp(fb_mod_w * signs, min=0.0) * signs
                u_ap_cur = self.apical_gain * sparse_apical_feedback(
                    delta_a_next=delta_a,
                    feedback_weights=fb_w,
                    branch_idx_next=lyr.branch_idx,
                    d_prev=layers[idx - 1].d_out,
                    feedback_mod_weights=fb_mod_w,
                    psi_next=st.psi,
                )

        return (
            [t for t in delta_locals if t is not None],
            [t for t in delta_vs if t is not None],
            [t for t in delta_as if t is not None],
        )

    @torch.no_grad()
    def update_traces(
        self,
        layers: Sequence[DendriticLayer],
        layer_inputs: Sequence[torch.Tensor],
        basal_states: Sequence[BasalState],
        delta_vs: Sequence[torch.Tensor],
        delta_as: Sequence[torch.Tensor],
        step_gate: Optional[torch.Tensor] = None,
    ) -> List[LayerPlasticityTrace]:
        """Update Early-LTP eligibility traces in-place `(e_struct, e_mod, e_b_branch, e_b_soma)`."""
        self._validate_layers(layers)
        keep_scalar = 1.0 - self.lambda_e

        for idx, lyr in enumerate(layers):
            prev = self._traces[idx]
            st_l = basal_states[idx]
            x_b = st_l.x_branch if st_l.x_branch is not None else lyr._gather_branch_inputs(layer_inputs[idx])  # [B, H, K, F]
            da = delta_as[idx]  # [B, H, K]
            dv = delta_vs[idx]  # [B, H]

            inst_struct = (da.unsqueeze(-1) * x_b).mean(dim=0)  # [H, K, F]
            keep: float | torch.Tensor = (
                keep_scalar
                if step_gate is None
                else (1.0 - self.lambda_e * step_gate.to(device=inst_struct.device, dtype=inst_struct.dtype))
            )
            gate_t: Optional[torch.Tensor] = (
                None if step_gate is None else step_gate.to(device=inst_struct.device, dtype=inst_struct.dtype)
            )
            if gate_t is not None:
                inst_struct = inst_struct * gate_t

            rebind = False
            if (
                prev.e_struct.device == inst_struct.device
                and prev.e_struct.dtype == inst_struct.dtype
                and prev.e_struct.shape == inst_struct.shape
            ):
                prev.e_struct.mul_(keep).add_(inst_struct)
                e_struct = prev.e_struct
            else:
                e_struct = keep * prev.e_struct.to(device=inst_struct.device, dtype=inst_struct.dtype) + inst_struct
                rebind = True

            e_mod: Optional[torch.Tensor] = prev.e_mod
            if lyr.W_mod is not None and prev.e_mod is not None:
                if st_l.psi is not None:
                    inst_mod = ((da * st_l.psi).unsqueeze(-1) * x_b).mean(dim=0)
                    if gate_t is not None:
                        inst_mod = inst_mod * gate_t
                    if (
                        prev.e_mod.device == inst_mod.device
                        and prev.e_mod.dtype == inst_mod.dtype
                        and prev.e_mod.shape == inst_mod.shape
                    ):
                        prev.e_mod.mul_(keep).add_(inst_mod)
                    else:
                        e_mod = keep * prev.e_mod.to(device=inst_mod.device, dtype=inst_mod.dtype) + inst_mod
                        rebind = True
                else:
                    if prev.e_mod.device == inst_struct.device and prev.e_mod.dtype == inst_struct.dtype:
                        prev.e_mod.mul_(keep)
                    else:
                        e_mod = keep * prev.e_mod.to(device=inst_struct.device, dtype=inst_struct.dtype)
                        rebind = True

            e_bb: Optional[torch.Tensor] = prev.e_b_branch
            if lyr.b_branch is not None and prev.e_b_branch is not None:
                inst_bb = da.mean(dim=0)
                if gate_t is not None:
                    inst_bb = inst_bb * gate_t
                if (
                    prev.e_b_branch.device == inst_bb.device
                    and prev.e_b_branch.dtype == inst_bb.dtype
                    and prev.e_b_branch.shape == inst_bb.shape
                ):
                    prev.e_b_branch.mul_(keep).add_(inst_bb)
                else:
                    e_bb = keep * prev.e_b_branch.to(device=inst_bb.device, dtype=inst_bb.dtype) + inst_bb
                    rebind = True

            e_bs: Optional[torch.Tensor] = prev.e_b_soma
            if lyr.b_soma is not None and prev.e_b_soma is not None:
                inst_bs = dv.mean(dim=0)
                if gate_t is not None:
                    inst_bs = inst_bs * gate_t
                if (
                    prev.e_b_soma.device == inst_bs.device
                    and prev.e_b_soma.dtype == inst_bs.dtype
                    and prev.e_b_soma.shape == inst_bs.shape
                ):
                    prev.e_b_soma.mul_(keep).add_(inst_bs)
                else:
                    e_bs = keep * prev.e_b_soma.to(device=inst_bs.device, dtype=inst_bs.dtype) + inst_bs
                    rebind = True

            if rebind:
                self._traces[idx] = LayerPlasticityTrace(
                    e_struct=e_struct, e_mod=e_mod, e_b_branch=e_bb, e_b_soma=e_bs
                )

        return self._traces

    @torch.no_grad()
    def decay_traces_only(self) -> List[LayerPlasticityTrace]:
        """Decay Early-LTP eligibility traces in-place during silent delay steps (no new apical error)."""
        keep = 1.0 - self.lambda_e
        for tr in self._traces:
            tr.e_struct.mul_(keep)
            if tr.e_mod is not None:
                tr.e_mod.mul_(keep)
            if tr.e_b_branch is not None:
                tr.e_b_branch.mul_(keep)
            if tr.e_b_soma is not None:
                tr.e_b_soma.mul_(keep)
        return self._traces

    @torch.no_grad()
    def consolidate_with_ca(
        self,
        layers: Sequence[DendriticLayer],
        ca_states: Optional[Sequence[Optional[torch.Tensor]]] = None,
        psi_states: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> List[torch.Tensor]:
        """Consolidate traces into `(W_struct, W_mod, biases, B, B_mod)` strictly inside Ca2+ gate `Phi_cap(c_a)`.

        When `struct_protect > 0` and `psi_states` are provided, astrocyte gliotransmission endogenously
        stabilizes `W_struct` by `(1 - struct_protect * psi)` while `W_mod` adapts rapidly (zero task-ID!).
        """
        self._validate_layers(layers)
        applied_dw: List[torch.Tensor] = []
        for idx, lyr in enumerate(layers):
            tr = self._traces[idx]
            ca_l = None if ca_states is None else ca_states[idx]
            g_branch, g_soma = self._align_layer_capture_gate(lyr, ca_l)
            rho_0 = self._rho_for_layer(lyr)

            # Endogenous adenosine/A1R-style stabilization of W_struct during high astrocyte modulation psi
            if self.struct_protect > 0.0 and psi_states is not None and psi_states[idx] is not None:
                psi_l = psi_states[idx].to(device=lyr.W.device, dtype=lyr.W.dtype)
                if psi_l.ndim == 0:
                    psi_hk = psi_l.view(1, 1, 1).expand(lyr.d_out, lyr.num_branches, 1)
                elif psi_l.ndim == 3 and tuple(psi_l.shape) == (lyr.d_out, lyr.num_branches, 1):
                    psi_hk = psi_l
                elif psi_l.ndim == 2:
                    psi_mean = psi_l.mean(dim=0)
                    tile_idx = torch.arange(lyr.d_out * lyr.num_branches, device=lyr.W.device) % psi_mean.shape[0]
                    psi_hk = psi_mean[tile_idx].view(lyr.d_out, lyr.num_branches, 1)
                elif psi_l.ndim == 1:
                    tile_idx = torch.arange(lyr.d_out * lyr.num_branches, device=lyr.W.device) % psi_l.shape[0]
                    psi_hk = psi_l[tile_idx].view(lyr.d_out, lyr.num_branches, 1)
                else:
                    raise ValueError(
                        f"Expected psi_states[{idx}] shape (), (A,), (B, A), or ({lyr.d_out}, {lyr.num_branches}, 1), "
                        f"got {tuple(psi_l.shape)}"
                    )
                protect_factor = torch.clamp(1.0 - self.struct_protect * psi_hk, min=0.0, max=1.0)
                g_struct_branch = g_branch * protect_factor
                g_struct_soma = g_struct_branch.squeeze(-1).mean(dim=-1)
            else:
                g_struct_branch = g_branch
                g_struct_soma = g_soma

            w = lyr.W
            e_s = tr.e_struct.to(device=w.device, dtype=w.dtype)
            # 1. Bidirectional metaplastic capture + gated homeostatic branch-norm scaling + KP decay (idx > 0)
            meta_scale = 1.0 / (1.0 + self.gamma_meta * (w * w))
            branch_norm_sq = (w * w).sum(dim=-1, keepdim=True)
            homeo_term = self.eta_homeo * (branch_norm_sq - rho_0) * w
            kp_term = (self.lambda_kp * w) if idx > 0 else 0.0
            dw_struct = g_struct_branch * self.lr_struct * (e_s * meta_scale - homeo_term - kp_term)

            lyr.W.add_(dw_struct)
            if lyr.use_dale_ei:
                signs = lyr.branch_dale_signs.to(device=lyr.W.device, dtype=lyr.W.dtype)
                lyr.W.copy_(torch.clamp(lyr.W * signs, min=0.0) * signs)
            applied_dw.append(dw_struct)

            # 2. Fast tripartite conductance weight W_mod consolidation (strictly inside Phi_cap,
            #    with optional Benna-Fusi bidirectional metaplasticity & Turrigiano homeostatic norm scaling)
            e_m: Optional[torch.Tensor] = None
            if lyr.W_mod is not None and tr.e_mod is not None:
                e_m = tr.e_mod.to(device=lyr.W_mod.device, dtype=lyr.W_mod.dtype)
                wm = lyr.W_mod
                eff_em = e_m / (1.0 + self.gamma_meta_mod * (wm * wm)) if self.gamma_meta_mod > 0.0 else e_m
                if self.eta_homeo_mod > 0.0:
                    rho_m = self._rho_mod_for_layer(lyr)
                    wm_norm_sq = (wm * wm).sum(dim=-1, keepdim=True)
                    wm_homeo = self.eta_homeo_mod * (wm_norm_sq - rho_m) * wm
                else:
                    wm_homeo = 0.0
                dw_mod = g_branch * self.lr_mod * (eff_em - wm_homeo - self.lambda_mod_decay * wm)
                lyr.W_mod.add_(dw_mod)
                if lyr.use_dale_ei:
                    signs = lyr.branch_dale_signs.to(device=lyr.W_mod.device, dtype=lyr.W_mod.dtype)
                    lyr.W_mod.copy_(torch.clamp(lyr.W_mod * signs, min=0.0) * signs)

            # 3. Biases (strictly inside Phi_cap -> 0.0 drift when gate is closed; optional Turrigiano homeostasis)
            if lyr.b_branch is not None and tr.e_b_branch is not None:
                e_bb = tr.e_b_branch.to(device=lyr.b_branch.device, dtype=lyr.b_branch.dtype)
                if self.bias_metaplasticity:
                    bb_meta = 1.0 / (1.0 + self.gamma_meta * (lyr.b_branch * lyr.b_branch))
                    eff_bb = e_bb * bb_meta - self.eta_homeo * lyr.b_branch
                else:
                    eff_bb = e_bb
                lyr.b_branch.add_(g_struct_branch.squeeze(-1) * (self.lr_struct * eff_bb))
            if lyr.b_soma is not None and tr.e_b_soma is not None:
                e_bs = tr.e_b_soma.to(device=lyr.b_soma.device, dtype=lyr.b_soma.dtype)
                if self.bias_metaplasticity:
                    bs_meta = 1.0 / (1.0 + self.gamma_meta * (lyr.b_soma * lyr.b_soma))
                    eff_bs = e_bs * bs_meta - self.eta_homeo * lyr.b_soma
                else:
                    eff_bs = e_bs
                lyr.b_soma.add_(g_struct_soma * (self.lr_struct * eff_bs))

            # 4. Zero-weight-transport Kolen-Pollack reciprocal alignment on B^(idx - 1) & B_mod^(idx - 1)
            if idx > 0:
                fb = self.feedback_weights[idx - 1]
                fb_t = fb.to(device=w.device, dtype=w.dtype)
                fb_meta = 1.0 / (1.0 + self.gamma_meta * (fb_t * fb_t))
                fb_norm_sq = (fb_t * fb_t).sum(dim=-1, keepdim=True)
                fb_homeo = self.eta_homeo * (fb_norm_sq - rho_0) * fb_t
                dfb = g_struct_branch * self.lr_struct * (e_s * fb_meta - fb_homeo - self.lambda_kp * fb_t)
                fb_next = fb_t + dfb
                if lyr.use_dale_ei:
                    signs = lyr.branch_dale_signs.to(device=w.device, dtype=w.dtype)
                    fb_next = torch.clamp(fb_next * signs, min=0.0) * signs
                fb.copy_(fb_next.to(device=fb.device, dtype=fb.dtype))

                if self._has_fb_mod[idx - 1] and e_m is not None:
                    fbm = self.feedback_mod_weights[idx - 1]
                    fbm_t = fbm.to(device=w.device, dtype=w.dtype)
                    eff_fbm = (
                        e_m / (1.0 + self.gamma_meta_mod * (fbm_t * fbm_t)) if self.gamma_meta_mod > 0.0 else e_m
                    )
                    if self.eta_homeo_mod > 0.0:
                        rho_m = self._rho_mod_for_layer(lyr)
                        fbm_norm_sq = (fbm_t * fbm_t).sum(dim=-1, keepdim=True)
                        fbm_homeo = self.eta_homeo_mod * (fbm_norm_sq - rho_m) * fbm_t
                    else:
                        fbm_homeo = 0.0
                    dfbm = g_branch * self.lr_mod * (eff_fbm - fbm_homeo - self.lambda_mod_decay * fbm_t)
                    fbm_next = fbm_t + dfbm
                    if lyr.use_dale_ei:
                        signs = lyr.branch_dale_signs.to(device=w.device, dtype=w.dtype)
                        fbm_next = torch.clamp(fbm_next * signs, min=0.0) * signs
                    fbm.copy_(fbm_next.to(device=fbm.device, dtype=fbm.dtype))

        return applied_dw

    @torch.no_grad()
    def step(
        self,
        layers: Sequence[DendriticLayer],
        x: torch.Tensor,
        target: torch.Tensor,
        ca_states: Optional[Sequence[Optional[torch.Tensor]]] = None,
        astro_psis: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> tuple[torch.Tensor, List[torch.Tensor]]:
        """Single online 3-factor local learning step inside `torch.no_grad()` (zero Backprop, zero AdamW)."""
        layer_inputs, basal_states = self.forward_basal_stack(layers, x, astro_psis=astro_psis)
        _, delta_vs, delta_as = self.compute_apical_local_errors(layers, basal_states, target=target)
        self.update_traces(layers, layer_inputs, basal_states, delta_vs, delta_as)
        applied_dw = self.consolidate_with_ca(layers, ca_states=ca_states, psi_states=astro_psis)
        return basal_states[-1].r_basal, applied_dw
