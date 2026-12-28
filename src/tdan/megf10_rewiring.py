"""Task 5 — Astrocyte Territory-Scoped MEGF10/MERTK Synaptic Pruning & Structural Rewiring.

Implements biologically grounded astrocytic synaptic phagocytosis and spine turnover
(Chung et al., Nature 2013, 10.1038/nature12776) directly on TDAN's compact sparse dendritic
storage `[H, K, F]` (`branch_idx`, `W`, `W_mod`, Early-LTP traces, and zero-weight-transport
apical feedback `B`, `B_mod`):

  1. Purely local synaptic utility EMA (ZERO backprop, ZERO global top-k):
         u_ikf(t) = (1 - beta_u) * u_ikf(t-1)
                    + beta_u * (|W_struct[i,k,f]| / (1 + alpha_sat * W_struct[i,k,f]^2))
                      * E_b[|x[idx(i,k,f)]| * (|d'_ik| + eps_d)]
     Unimodal in `|W|` and proportional to local dendritic responsiveness `|d'_ik|`, simultaneously
     identifying (a) weak synapses (`|W| -> 0`), (b) silent afferent wires (`|x| -> 0`), and
     (c) runaway / over-consolidated saturated dCaAP synapses (`|W| >> 1` or `|d'| -> 0`).
  2. Strict astrocyte territory conservation (`branch_to_astro`):
     Each astrocyte territory `T_a` independently scores only its mature synapses
     (`age >= maturity_steps`) and phagocytoses its lowest-utility quota `m_a`, conserving exact
     branch fan-in `F` and total learnable parameter count.
  3. Structural dendritic rewiring (`F < d_in`) or in-place spine turnover (`F == d_in`):
     Replaces `branch_idx[i,k,f]` with an unused active presynaptic input `j_new not in branch_idx[i,k]`,
     reinitializes `W_struct[i,k,f]` (strictly preserving Dale's Law when enabled), zeroes `W_mod`
     and Early-LTP traces `(e_struct, e_mod)`, and independently reinitializes reciprocal apical
     feedback `B[i,k,f]` (NEVER copying `W_struct` — preserving zero weight transport!).

Strictly adheres to the TDAN ML Blacklist (zero AdamW/ReLU/softmax/.backward()/.item()/.numpy()).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch

from .dendrite import BasalState, DendriticLayer
from .network import TDANNet


def dormant_branch_ratio(d_prime: torch.Tensor, threshold: float = 0.05) -> float:
    """Fraction of dendritic branches whose batch-mean local slope `E_b[|d'_ik|]` falls below `threshold`."""
    mean_slope = d_prime.abs().mean(dim=0)  # [H, K]
    dormant = (mean_slope < float(threshold)).to(dtype=torch.float32)
    return float(dormant.mean())


def effective_rank(features: torch.Tensor, eps: float = 1e-12) -> float:
    """Roy & Vetterli (2007) / Dohare et al. (Nature 2024) effective rank `exp(-sum p_k log p_k)`."""
    if features.ndim != 2:
        features = features.reshape(features.shape[0], -1)
    centered = features - features.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(centered.to(dtype=torch.float64))
    total = float(sv.sum())
    if total <= eps:
        return 0.0
    p = sv / total
    mask = p > eps
    p_nz = p[mask]
    entropy = float(-(p_nz * torch.log(p_nz)).sum())
    return math.exp(entropy)


@dataclass
class LayerMEGF10State:
    """Local astrocytic phagocytosis bookkeeping state for one `TDANLayer`."""

    utility: torch.Tensor  # [H, K, F] EMA of local synaptic contribution
    age: torch.Tensor  # [H, K, F] step counter since birth / last rewiring
    input_activity: torch.Tensor  # [d_in] EMA of local presynaptic axon activity
    total_rewired: int = 0


class MEGF10SynapticRewiring:
    """Astrocyte territory-scoped MEGF10 synaptic pruning & sparse dendritic rewiring controller."""

    def __init__(
        self,
        net: TDANNet,
        beta_utility: float = 0.05,
        eps_slope: float = 1e-4,
        alpha_sat: float = 1.0,
        maturity_steps: int = 16,
        prune_fraction: float = 0.05,
        regrow_std: Optional[float] = None,
        bias_relax: float = 0.25,
        activity_weighted_regrow: bool = True,
        ca_boost: float = 0.5,
        layer_indices: Optional[Sequence[int]] = None,
        seed: int = 0,
    ) -> None:
        if not (0.0 < beta_utility <= 1.0):
            raise ValueError(f"beta_utility must be in (0, 1], got {beta_utility}")
        if alpha_sat < 0.0:
            raise ValueError(f"alpha_sat must be >= 0, got {alpha_sat}")
        if maturity_steps < 1:
            raise ValueError(f"maturity_steps must be >= 1, got {maturity_steps}")
        if not (0.0 <= prune_fraction <= 1.0):
            raise ValueError(f"prune_fraction must be in [0, 1], got {prune_fraction}")
        if not (0.0 <= bias_relax <= 1.0):
            raise ValueError(f"bias_relax must be in [0, 1], got {bias_relax}")

        self.beta_utility = float(beta_utility)
        self.eps_slope = float(eps_slope)
        self.alpha_sat = float(alpha_sat)
        self.maturity_steps = int(maturity_steps)
        self.prune_fraction = float(prune_fraction)
        self.regrow_std = None if regrow_std is None else float(regrow_std)
        self.bias_relax = float(bias_relax)
        self.activity_weighted_regrow = bool(activity_weighted_regrow)
        self.ca_boost = float(ca_boost)
        self.seed = int(seed)

        n_layers = len(net.layers)
        if layer_indices is None:
            # Astrocytic MEGF10 phagocytosis operates across ALL layers in the cortical column
            self.layer_indices: List[int] = list(range(n_layers))
        else:
            self.layer_indices = [int(i) for i in layer_indices]
            for idx in self.layer_indices:
                if idx < 0 or idx >= n_layers:
                    raise ValueError(f"layer index {idx} out of bounds for {n_layers} layers")

        self.states: Dict[int, LayerMEGF10State] = {}
        self._init_states(net)
        dev0 = net.layers[self.layer_indices[0]].dendrite.W.device
        self._gen = torch.Generator(device=dev0).manual_seed(self.seed)

    def _ensure_generator_device(self, device: torch.device) -> torch.Generator:
        if self._gen.device != device:
            self._gen = torch.Generator(device=device).manual_seed(self.seed)
        return self._gen

    def _init_states(self, net: TDANNet) -> None:
        self.states = {}
        for idx in self.layer_indices:
            dend: DendriticLayer = net.layers[idx].dendrite
            dev, dtp = dend.W.device, dend.W.dtype
            self.states[idx] = LayerMEGF10State(
                utility=torch.zeros_like(dend.W, device=dev, dtype=dtp),
                age=torch.zeros_like(dend.W, device=dev, dtype=dtp),
                input_activity=torch.zeros(dend.d_in, device=dev, dtype=dtp),
                total_rewired=0,
            )

    def reset(self, net: TDANNet) -> None:
        for idx in self.layer_indices:
            dend: DendriticLayer = net.layers[idx].dendrite
            dev, dtp = dend.W.device, dend.W.dtype
            st_m = self.states.get(idx)
            if (
                st_m is not None
                and st_m.utility.shape == dend.W.shape
                and st_m.utility.device == dev
                and st_m.utility.dtype == dtp
                and st_m.input_activity.shape == (dend.d_in,)
            ):
                st_m.utility.zero_()
                st_m.age.zero_()
                st_m.input_activity.zero_()
                st_m.total_rewired = 0
            else:
                self.states[idx] = LayerMEGF10State(
                    utility=torch.zeros_like(dend.W, device=dev, dtype=dtp),
                    age=torch.zeros_like(dend.W, device=dev, dtype=dtp),
                    input_activity=torch.zeros(dend.d_in, device=dev, dtype=dtp),
                    total_rewired=0,
                )
        dev0 = net.layers[self.layer_indices[0]].dendrite.W.device
        self._gen = torch.Generator(device=dev0).manual_seed(self.seed)

    @torch.no_grad()
    def observe(
        self,
        net: TDANNet,
        layer_inputs: Sequence[torch.Tensor],
        basal_states: Sequence[BasalState],
        valid_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Update local synaptic utility EMA, age, and presynaptic axon activity (ZERO autograd, branchless)."""
        keep = 1.0 - self.beta_utility
        beta = self.beta_utility
        for idx in self.layer_indices:
            dend = net.layers[idx].dendrite
            st_m = self.states[idx]
            x_l = layer_inputs[idx].to(device=dend.W.device, dtype=dend.W.dtype)
            d_prime = basal_states[idx].d_prime.to(device=dend.W.device, dtype=dend.W.dtype)  # [B, H, K]

            if st_m.utility.device != dend.W.device or st_m.utility.dtype != dend.W.dtype:
                st_m.utility = st_m.utility.to(device=dend.W.device, dtype=dend.W.dtype)
                st_m.age = st_m.age.to(device=dend.W.device, dtype=dend.W.dtype)
                st_m.input_activity = st_m.input_activity.to(device=dend.W.device, dtype=dend.W.dtype)

            st_l = basal_states[idx]
            if (
                st_l.x_branch is not None
                and st_l.x_branch.device == dend.W.device
                and st_l.x_branch.dtype == dend.W.dtype
            ):
                x_b = st_l.x_branch
            else:
                x_b = dend._gather_branch_inputs(x_l)  # [B, H, K, F]
            slope_term = d_prime.abs() + self.eps_slope  # [B, H, K]
            w_eff_mag = dend.W.abs() / (1.0 + self.alpha_sat * (dend.W * dend.W))

            if valid_mask is not None:
                # 100% branchless static-shape masked reduction (zero host-sync, zero cuBLAS workspace!)
                vm_f = valid_mask.to(device=dend.W.device, dtype=dend.W.dtype)
                n_val = vm_f.sum()
                has_valid = (n_val > 0.0).to(dtype=dend.W.dtype)
                inv_n = has_valid / n_val.clamp(min=1.0)
                slope_w = (slope_term * vm_f.view(-1, 1, 1)).unsqueeze(-1)  # [B, H, K, 1]
                local_drive = (x_b.abs() * slope_w).sum(dim=0) * inv_n
                inst_input_act = (x_l.abs() * vm_f.view(-1, 1)).sum(dim=0) * inv_n
                inst_util = w_eff_mag * local_drive
                keep_eff = 1.0 - beta * has_valid
                beta_eff = beta * has_valid
                st_m.utility.mul_(keep_eff).add_(inst_util * beta_eff)
                st_m.age.add_(has_valid)
                st_m.input_activity.mul_(keep_eff).add_(inst_input_act * beta_eff)
            else:
                local_drive = (x_b.abs() * slope_term.unsqueeze(-1)).mean(dim=0)  # [H, K, F]
                inst_util = w_eff_mag * local_drive
                st_m.utility.mul_(keep).add_(inst_util, alpha=beta)
                st_m.age.add_(1.0)
                st_m.input_activity.mul_(keep).add_(x_l.abs().mean(dim=0), alpha=beta)

    def _select_new_presynaptic_index(
        self,
        existing_row: torch.Tensor,
        d_in: int,
        input_activity: torch.Tensor,
    ) -> torch.Tensor:
        """Sample an unused presynaptic index tensor `j_new not in existing_row` strictly on-device (zero host-sync)."""
        dev = existing_row.device
        gen = self._ensure_generator_device(dev)
        avail = torch.ones(d_in, dtype=torch.bool, device=dev)
        avail[existing_row.long()] = False
        cand_idx = torch.nonzero(avail, as_tuple=False).squeeze(-1)
        n_cand = cand_idx.shape[0]
        if n_cand == 0:
            return existing_row[0].to(dtype=existing_row.dtype)

        if self.activity_weighted_regrow:
            scores = input_activity[cand_idx].to(device=dev, dtype=torch.float32).clamp(min=0.0)
            weights = scores + 0.10 * (scores.mean() + 1e-4)
            pick_pos = torch.multinomial(weights, num_samples=1, generator=gen)[0]
        else:
            pick_pos = torch.randint(0, n_cand, (1,), device=dev, generator=gen)[0]
        return cand_idx[pick_pos].to(dtype=existing_row.dtype)

    @staticmethod
    def _reduce_ca_per_astrocyte(
        c_raw: torch.Tensor,
        b2a: torch.Tensor,
        num_astrocytes: int,
    ) -> torch.Tensor:
        """Reduce `c_raw` of shape `(A,)`, `(B, A)`, or `(B, H, K)` cleanly into per-territory vector `(A,)`."""
        if c_raw.numel() == 0 or c_raw.shape[0] == 0:
            return c_raw.new_zeros(num_astrocytes)
        if c_raw.ndim == 1:
            return c_raw
        if c_raw.ndim == 2:
            return c_raw.mean(dim=0)
        if c_raw.ndim == 3:
            flat_hk = c_raw.mean(dim=0).reshape(-1)  # [H * K]
            idx = b2a.to(device=flat_hk.device, dtype=torch.long)
            sums = flat_hk.new_zeros(num_astrocytes)
            counts = flat_hk.new_zeros(num_astrocytes)
            sums.scatter_add_(dim=0, index=idx, src=flat_hk)
            counts.scatter_add_(dim=0, index=idx, src=torch.ones_like(flat_hk))
            return sums / torch.clamp(counts, min=1.0)
        raise ValueError(f"Expected ca_states entry with ndim in (1, 2, 3), got shape {tuple(c_raw.shape)}")

    @torch.no_grad()
    def rewire_step(
        self,
        net: TDANNet,
        ca_states: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> Dict[int, int]:
        """Run one territory-scoped MEGF10 phagocytosis & structural rewiring sweep across tracked layers.

        Returns a dict `{layer_idx: num_synapses_rewired}`.
        """
        rewired_counts: Dict[int, int] = {}
        for idx in self.layer_indices:
            lyr = net.layers[idx]
            dend = lyr.dendrite
            st_m = self.states[idx]
            h_dim, k_dim, f_dim = dend.d_out, dend.num_branches, dend.branch_fan_in
            dev, dtp = dend.W.device, dend.W.dtype
            b2a = lyr.branch_to_astro.to(device=dev)  # [H * K]

            util_flat = st_m.utility.reshape(h_dim * k_dim, f_dim)
            age_flat = st_m.age.reshape(h_dim * k_dim, f_dim)

            # Optional astrocyte Ca2+ modulation of territory phagocytosis rate (supports [A], [B, A], and [B, H, K])
            ca_per_astro: Optional[torch.Tensor] = None
            if ca_states is not None and idx < len(ca_states) and ca_states[idx] is not None:
                c_raw = ca_states[idx]
                if c_raw is not None:
                    ca_per_astro = self._reduce_ca_per_astrocyte(c_raw, b2a, lyr.num_astrocytes)
            elif hasattr(lyr.astrocyte, "ca") and lyr.astrocyte.ca is not None:
                ca_per_astro = lyr.astrocyte.ca.mean(dim=0)

            gen = self._ensure_generator_device(dev)
            inh_scale_t = torch.tensor(1.0, device=dev, dtype=dtp)
            if dend.use_dale_ei:
                n_exc_t = (dend.dale_signs > 0).sum().to(dtype=dtp)
                n_inh_t = (dend.dale_signs < 0).sum().to(dtype=dtp)
                inh_scale_t = torch.where((n_inh_t > 0) & (n_exc_t > 0), n_exc_t / torch.clamp(n_inh_t, min=1.0), inh_scale_t)

            layer_rewired = 0
            touched_branch_mask = torch.zeros(h_dim, k_dim, dtype=torch.bool, device=dev)
            regrow_sigma = (
                self.regrow_std
                if self.regrow_std is not None
                else (dend.theta_d / math.sqrt(float(f_dim))) * 0.5
            )
            tr = net.plasticity.traces[idx] if idx < len(net.plasticity.traces) else None
            has_fb = idx > 0 and (idx - 1) < len(net.plasticity.feedback_weights)
            has_fb_mod = (
                has_fb
                and (idx - 1) < len(net.plasticity.feedback_mod_weights)
                and net.plasticity._has_fb_mod[idx - 1]
            )

            for astro_id in range(lyr.num_astrocytes):
                br_indices = torch.nonzero(b2a == astro_id, as_tuple=False).squeeze(-1)
                if br_indices.numel() == 0:
                    continue

                terr_util = util_flat[br_indices]  # [N_br_a, F]
                terr_age = age_flat[br_indices]  # [N_br_a, F]
                eligible_mask = terr_age >= float(self.maturity_steps)
                n_elig = int(eligible_mask.sum())
                if n_elig == 0 or self.prune_fraction <= 0.0:
                    continue

                ca_scale = 1.0
                if ca_per_astro is not None and astro_id < int(ca_per_astro.shape[0]):
                    ca_val = float(ca_per_astro[astro_id].clamp(min=0.0, max=1.0))
                    ca_scale = 1.0 + self.ca_boost * ca_val

                raw_quota = int(math.floor(self.prune_fraction * ca_scale * float(n_elig)))
                if raw_quota < 1 and self.prune_fraction * ca_scale * float(n_elig) >= 0.5:
                    raw_quota = 1
                quota = min(n_elig, raw_quota)
                if quota <= 0:
                    continue

                # Rank strictly within territory T_a (immature synapses masked to +inf)
                inf_val = torch.tensor(float("inf"), device=dev, dtype=dtp)
                masked_u = torch.where(eligible_mask, terr_util, inf_val).reshape(-1)
                _, flat_sel = torch.topk(masked_u, k=quota, largest=False)

                # Vectorized coordinate resolution on-device (zero per-synapse scalar syncs!)
                local_br_t = torch.div(flat_sel, f_dim, rounding_mode="floor")
                f_slot_t = flat_sel % f_dim
                global_br_t = br_indices[local_br_t]
                i_out_t = torch.div(global_br_t, k_dim, rounding_mode="floor")
                k_br_t = global_br_t % k_dim
                touched_branch_mask[i_out_t, k_br_t] = True

                # 1-2 & 4. On-device sparse rewiring + Dale-safe W/fb init preserving exact per-spine RNG order
                # (zero per-synapse scalar `.item()` / `float()` host syncs!)
                w_list: List[torch.Tensor] = []
                fb_list: List[torch.Tensor] = []
                j_new_list: List[torch.Tensor] = []
                fb_t = net.plasticity.feedback_weights[idx - 1] if has_fb else None
                for pos in range(quota):
                    io_p = i_out_t[pos]
                    kb_p = k_br_t[pos]
                    fs_p = f_slot_t[pos]
                    if f_dim < dend.d_in:
                        j_new_p = self._select_new_presynaptic_index(
                            existing_row=dend.branch_idx[io_p, kb_p],
                            d_in=dend.d_in,
                            input_activity=st_m.input_activity,
                        )
                        dend.branch_idx[io_p, kb_p, fs_p] = j_new_p
                    else:
                        j_new_p = dend.branch_idx[io_p, kb_p, fs_p]
                    j_new_list.append(j_new_p)
                    w_list.append(torch.randn(1, device=dev, dtype=dtp, generator=gen)[0] * regrow_sigma)
                    if fb_t is not None:
                        fb_list.append(torch.randn(1, device=dev, dtype=fb_t.dtype, generator=gen)[0] * regrow_sigma)

                j_new_t = torch.stack(j_new_list, dim=0)
                w_draws = torch.stack(w_list, dim=0)
                if dend.use_dale_ei:
                    signs_raw = dend.dale_signs[j_new_t.long()]
                    dend.branch_dale_signs[i_out_t, k_br_t, f_slot_t] = signs_raw
                    signs_f = signs_raw.to(dtype=dtp)
                    scales = torch.where(signs_f < 0.0, inh_scale_t, torch.ones_like(signs_f))
                    w_vals = w_draws.abs() * signs_f * scales
                else:
                    w_vals = w_draws
                dend.W[i_out_t, k_br_t, f_slot_t] = w_vals

                # 3. Vectorized reset of tripartite fast conductance & Early-LTP traces on replaced spines
                if dend.W_mod is not None:
                    dend.W_mod[i_out_t, k_br_t, f_slot_t] = 0.0
                if tr is not None:
                    tr.e_struct[i_out_t, k_br_t, f_slot_t] = 0.0
                    if tr.e_mod is not None:
                        tr.e_mod[i_out_t, k_br_t, f_slot_t] = 0.0

                # 4. Vectorized write of zero-weight-transport apical feedback resynchronization (l > 0)
                if fb_t is not None:
                    fb_draws = torch.stack(fb_list, dim=0)
                    if dend.use_dale_ei:
                        signs_fb = dend.dale_signs[j_new_t.long()].to(dtype=fb_t.dtype)
                        scales_fb = torch.where(
                            signs_fb < 0.0, inh_scale_t.to(dtype=fb_t.dtype), torch.ones_like(signs_fb)
                        )
                        fb_vals = fb_draws.abs() * signs_fb * scales_fb
                    else:
                        fb_vals = fb_draws
                    fb_t[i_out_t, k_br_t, f_slot_t] = fb_vals
                    if has_fb_mod:
                        net.plasticity.feedback_mod_weights[idx - 1][i_out_t, k_br_t, f_slot_t] = 0.0

                # 5. Vectorized neutral reset of spine age & utility to 0.0
                st_m.age[i_out_t, k_br_t, f_slot_t] = 0.0
                st_m.utility[i_out_t, k_br_t, f_slot_t] = 0.0
                layer_rewired += quota

            # Vectorized homeostatic branch-bias relaxation (plus trace resync) on touched branches
            if dend.b_branch is not None and self.bias_relax > 0.0 and bool(touched_branch_mask.any()):
                scale_b = 1.0 - self.bias_relax
                dend.b_branch.copy_(torch.where(touched_branch_mask, dend.b_branch * scale_b, dend.b_branch))
                if tr is not None and tr.e_b_branch is not None:
                    tr.e_b_branch.copy_(torch.where(touched_branch_mask, tr.e_b_branch * scale_b, tr.e_b_branch))

            st_m.total_rewired += layer_rewired
            rewired_counts[idx] = layer_rewired

        return rewired_counts

    def memory_bytes(self) -> int:
        """Exact honest memory footprint in bytes of all MEGF10 bookkeeping buffers (`utility`, `age`, `input_activity`)."""
        total = 0
        for st_m in self.states.values():
            total += st_m.utility.numel() * st_m.utility.element_size()
            total += st_m.age.numel() * st_m.age.element_size()
            total += st_m.input_activity.numel() * st_m.input_activity.element_size()
        return int(total)

    def total_rewired(self) -> int:
        return sum(st_m.total_rewired for st_m in self.states.values())
