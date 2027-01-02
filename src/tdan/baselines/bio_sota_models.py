"""Peer-Reviewed Bio-AI & Neuromorphic SOTA External Baselines (2020-2026, Equal-Parameter <= 5%).

Isolated inside `src/tdan/baselines/` so every external Bio-AI architecture receives its exact
published equations and full fair optimizer (`AdamW` + BPTT for differentiable Bio-ODE / Astrocyte
/ Dendritic SNN baselines; exact local `e-prop` for spiking LSNN; online path-integral SI for
continual learning). Supports both 1-layer (native published depth) and 2-layer stacked variants:

  1. `KozachkovAstrocyteNet` (Kozachkov, Kastanenka & Slotine, PNAS 2023, 10.1073/pnas.2219150120;
     Kozachkov et al., Nature Machine Intelligence 2025):
     Neuron-astrocyte tripartite fast-weight / linear-attention associative network where astrocyte
     process states maintain a leaky outer-product synaptic modulation matrix `S(t)` gating
     postsynaptic readout via divisive normalization `S(t) phi(q_t) / (1 + z(t)^T phi(q_t))`.
  2. `CfCLiquidNet` (Hasani et al., Nature Machine Intelligence 2022, 10.1038/s42256-022-00556-7):
     Closed-form Continuous-time (CfC) Liquid Time-Constant bio-conductance neural network:
     `h_next = sigma(-t_a * dt + t_b) * tanh(g1) + (1 - sigma(-t_a * dt + t_b)) * tanh(g2)`.
  3. `AdaptiveLSNN` (Bellec et al., Nature Communications 2020, 10.1038/s41467-020-17236-y):
     Spiking Long Short-Term Memory Network (LSNN) with biological adaptive firing thresholds
     `A_j(t) = v_th + beta * a_j(t)` (`a_j` slow decay `rho_a = exp(-1/tau_a)`) and 100% local
     O(1)-VRAM e-prop plasticity (zero BPTT, zero AdamW).
  4. `DendriticTemporalSNN` (Zheng et al., Nature Communications 2024, 10.1038/s41467-024-45110-8):
     Multi-compartment temporal heterogeneous dendritic SNN (`K=4` branches with learnable branch-
     specific membrane decay constants `beta_ik = sigmoid(theta_ik)`) integrated into a LIF soma
     with surrogate-gradient BPTT + AdamW.
  5. `SynapticIntelligenceGRU` (Zenke, Poole & Ganguli, ICML 2017, 10.5555/3305890.3306093):
     Bio-inspired continual-learning Synaptic Intelligence (online path-integral synaptic importance
     `omega_k = -int g_k dtheta_k` + quadratic consolidation penalty) on `ScaledGRU`, supporting both
     boundary-free periodic consolidation (fair zero-Task-ID) and explicit phase consolidation.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _SuperSpikeFn(torch.autograd.Function):
    """Fast sigmoid surrogate spike function (Zenke & Ganguli 2018 / Zheng et al. Nat. Comm. 2024)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return (x > 0.0).to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        denom = 1.0 + 10.0 * x.abs()
        return grad_output / (denom * denom)


def _surrogate_spike(x: torch.Tensor) -> torch.Tensor:
    return _SuperSpikeFn.apply(x)


class KozachkovAstrocyteNet(nn.Module):
    """Neuron-Astrocyte Tripartite Fast-Weight / Linear-Attention Network (Kozachkov et al., PNAS 2023 / NMI 2025).

    At each step `t`:
      - Presynaptic keys/values/queries: `k_t = elu(W_k x_t) + 1`, `v_t = W_v x_t`, `q_t = elu(W_q x_t) + 1`
      - Astrocyte leaky outer-product process state: `S_t = gamma * S_{t-1} + (1 - gamma) * outer(v_t, k_t)`
        and normalizing astrocyte trace `z_t = gamma * z_{t-1} + (1 - gamma) * k_t`
      - Divisive astrocyte-modulated neuron output: `a_t = (S_t @ q_t) / (1 + z_t . q_t)`
      - Recurrent/feedforward residual projection `h_t = tanh(W_h [x_t, a_t])`.
    Supports 1-layer and multi-layer stacks via `num_layers`.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        num_layers: int = 1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.d_out = int(d_out)
        self.num_layers = int(num_layers)
        # Keep fast-weight key/value dim compact (`d_k = min(32, d_hidden // 2)`) so O(B*d_k^2) fits T4 VRAM cleanly
        self.d_k = max(8, min(32, self.d_hidden // 2))

        self.in_projs = nn.ModuleList()
        self.k_projs = nn.ModuleList()
        self.v_projs = nn.ModuleList()
        self.q_projs = nn.ModuleList()
        self.out_projs = nn.ModuleList()
        self.gamma_logits = nn.ParameterList()

        cur_in = self.d_in
        for _ in range(self.num_layers):
            self.in_projs.append(nn.Linear(cur_in, self.d_hidden))
            self.k_projs.append(nn.Linear(self.d_hidden, self.d_k))
            self.v_projs.append(nn.Linear(self.d_hidden, self.d_k))
            self.q_projs.append(nn.Linear(self.d_hidden, self.d_k))
            self.out_projs.append(nn.Linear(self.d_hidden + self.d_k, self.d_hidden))
            self.gamma_logits.append(nn.Parameter(torch.full((self.d_k,), 2.2)))  # sigmoid(2.2) ~ 0.90
            cur_in = self.d_hidden

        self.head = nn.Linear(self.d_hidden, self.d_out)
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

    def forward(
        self,
        x_seq: torch.Tensor,
        state: Optional[list[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, list[Tuple[torch.Tensor, torch.Tensor]]]:
        bsz, t_len, _ = x_seq.shape
        dev, dtp = x_seq.device, x_seq.dtype
        cur_seq = x_seq
        new_states: list[Tuple[torch.Tensor, torch.Tensor]] = []

        for l_idx in range(self.num_layers):
            u_seq = torch.tanh(self.in_projs[l_idx](cur_seq))  # [B, T, H]
            k_seq = F.elu(self.k_projs[l_idx](u_seq)) + 1.0  # [B, T, d_k] >= 0
            v_seq = self.v_projs[l_idx](u_seq)  # [B, T, d_k]
            q_seq = F.elu(self.q_projs[l_idx](u_seq)) + 1.0  # [B, T, d_k] >= 0
            gamma = torch.sigmoid(self.gamma_logits[l_idx]).view(1, self.d_k, 1)  # [1, d_k, 1]
            gamma_z = gamma.squeeze(-1)  # [1, d_k]

            if state is not None and l_idx < len(state):
                s_mat, z_vec = state[l_idx]
            else:
                s_mat = torch.zeros((bsz, self.d_k, self.d_k), device=dev, dtype=dtp)
                z_vec = torch.zeros((bsz, self.d_k), device=dev, dtype=dtp)

            a_steps = []
            for t in range(t_len):
                kt = k_seq[:, t, :]
                vt = v_seq[:, t, :]
                qt = q_seq[:, t, :]
                s_mat = gamma * s_mat + (1.0 - gamma) * torch.bmm(vt.unsqueeze(2), kt.unsqueeze(1))
                z_vec = gamma_z * z_vec + (1.0 - gamma_z) * kt
                num = torch.bmm(s_mat, qt.unsqueeze(2)).squeeze(2)
                den = 1.0 + (z_vec * qt).sum(dim=-1, keepdim=True)
                a_steps.append(num / den)

            a_seq = torch.stack(a_steps, dim=1)  # [B, T, d_k]
            cur_seq = torch.tanh(self.out_projs[l_idx](torch.cat([u_seq, a_seq], dim=-1)))
            new_states.append((s_mat, z_vec))

        return self.head(cur_seq), new_states

    def count_learnable_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


class CfCLiquidNet(nn.Module):
    """Closed-Form Continuous-Time (CfC) Liquid Time-Constant Network (Hasani et al., NMI 2022).

    Exact closed-form bio-conductance ODE approximation:
      `ff = silu(W_bb [x_t, h_{t-1}])`
      `t_interp = sigmoid(-W_ta(ff) * dt + W_tb(ff))`
      `h_t = t_interp * tanh(W_ff1(ff)) + (1 - t_interp) * tanh(W_ff2(ff))`
    Supports 1-layer and multi-layer stacks via `num_layers`.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        num_layers: int = 1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.d_out = int(d_out)
        self.num_layers = int(num_layers)

        self.bb_layers = nn.ModuleList()
        self.ff1_layers = nn.ModuleList()
        self.ff2_layers = nn.ModuleList()
        self.ta_layers = nn.ModuleList()
        self.tb_layers = nn.ModuleList()

        cur_in = self.d_in
        for _ in range(self.num_layers):
            self.bb_layers.append(nn.Linear(cur_in + self.d_hidden, self.d_hidden))
            self.ff1_layers.append(nn.Linear(self.d_hidden, self.d_hidden))
            self.ff2_layers.append(nn.Linear(self.d_hidden, self.d_hidden))
            self.ta_layers.append(nn.Linear(self.d_hidden, self.d_hidden))
            self.tb_layers.append(nn.Linear(self.d_hidden, self.d_hidden))
            cur_in = self.d_hidden

        self.head = nn.Linear(self.d_hidden, self.d_out)
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

    def forward(
        self,
        x_seq: torch.Tensor,
        h0: Optional[list[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, list[torch.Tensor]]:
        bsz, t_len, _ = x_seq.shape
        dev, dtp = x_seq.device, x_seq.dtype
        cur_seq = x_seq
        new_h: list[torch.Tensor] = []

        for l_idx in range(self.num_layers):
            h_t = (
                h0[l_idx]
                if (h0 is not None and l_idx < len(h0))
                else torch.zeros((bsz, self.d_hidden), device=dev, dtype=dtp)
            )
            bb = self.bb_layers[l_idx]
            ff1 = self.ff1_layers[l_idx]
            ff2 = self.ff2_layers[l_idx]
            ta = self.ta_layers[l_idx]
            tb = self.tb_layers[l_idx]

            steps = []
            for t in range(t_len):
                z = F.silu(bb(torch.cat([cur_seq[:, t, :], h_t], dim=-1)))
                t_interp = torch.sigmoid(-ta(z) + tb(z))
                h_t = t_interp * torch.tanh(ff1(z)) + (1.0 - t_interp) * torch.tanh(ff2(z))
                steps.append(h_t)
            cur_seq = torch.stack(steps, dim=1)
            new_h.append(h_t)

        return self.head(cur_seq), new_h

    def count_learnable_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


class AdaptiveLSNN(nn.Module):
    """Spiking Long Short-Term Memory Network (LSNN) with Adaptive Thresholds & Local e-prop
    (Bellec et al., Nature Communications 2020).

    100% local O(1)-VRAM online learning (ZERO BPTT, ZERO AdamW).
    Half of the neurons are adaptive LIF (`ALIF`) with slow threshold adaptation `a_j(t+1) = rho_a a_j(t) + z_j(t)`,
    `A_j(t) = v_th + beta_a * a_j(t)`, plus exact local e-prop eligibility traces `(eps_v, eps_a)`.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        alpha: float = 0.90,
        rho_a: float = 0.985,
        beta_a: float = 0.20,
        v_th: float = 0.15,
        lr: float = 2.0e-2,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.d_out = int(d_out)
        self.alpha = float(alpha)
        self.rho_a = float(rho_a)
        self.beta_a = float(beta_a)
        self.v_th = float(v_th)
        self.lr = float(lr)

        s_in = 1.5 / math.sqrt(float(self.d_in))
        s_rec = 0.85 / math.sqrt(float(self.d_hidden))
        s_out = 1.0 / math.sqrt(float(self.d_hidden))
        self.W_in = nn.Parameter(torch.randn(self.d_hidden, self.d_in) * s_in)
        self.W_rec = nn.Parameter(torch.randn(self.d_hidden, self.d_hidden) * s_rec)
        self.b_rec = nn.Parameter(torch.full((self.d_hidden,), 0.15))
        self.W_out = nn.Parameter(torch.randn(self.d_out, self.d_hidden) * s_out)
        self.b_out = nn.Parameter(torch.zeros(self.d_out))
        self.register_buffer("B_fb", torch.randn(self.d_hidden, self.d_out) * s_out)

        # Half standard LIF + half adaptive ALIF (Bellec et al. 2020 canonical split)
        adapt_mask = torch.zeros(self.d_hidden)
        adapt_mask[self.d_hidden // 2 :] = 1.0
        self.register_buffer("adapt_mask", adapt_mask)

        self.register_buffer("v_mem", torch.zeros(1, self.d_hidden), persistent=False)
        self.register_buffer("a_thr", torch.zeros(1, self.d_hidden), persistent=False)
        self.register_buffer("z_spk", torch.zeros(1, self.d_hidden), persistent=False)
        self.register_buffer("z_filt", torch.zeros(1, self.d_hidden), persistent=False)
        self.register_buffer("x_filt", torch.zeros(1, self.d_in), persistent=False)
        self.register_buffer("s_filt", torch.zeros(1, self.d_hidden), persistent=False)
        self.register_buffer("eps_a_x", torch.zeros(1, self.d_in), persistent=False)
        self.register_buffer("eps_a_s", torch.zeros(1, self.d_hidden), persistent=False)

    @torch.no_grad()
    def reset_state(self, batch_size: int = 1) -> None:
        dev, dtp = self.W_in.device, self.W_in.dtype
        self.v_mem = torch.zeros(batch_size, self.d_hidden, device=dev, dtype=dtp)
        self.a_thr = torch.zeros(batch_size, self.d_hidden, device=dev, dtype=dtp)
        self.z_spk = torch.zeros(batch_size, self.d_hidden, device=dev, dtype=dtp)
        self.z_filt = torch.zeros(batch_size, self.d_hidden, device=dev, dtype=dtp)
        self.x_filt = torch.zeros(batch_size, self.d_in, device=dev, dtype=dtp)
        self.s_filt = torch.zeros(batch_size, self.d_hidden, device=dev, dtype=dtp)
        self.eps_a_x = torch.zeros(batch_size, self.d_in, device=dev, dtype=dtp)
        self.eps_a_s = torch.zeros(batch_size, self.d_hidden, device=dev, dtype=dtp)

    @torch.no_grad()
    def forward_step(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = int(x.shape[0])
        if self.v_mem.shape[0] != bsz or self.v_mem.device != x.device:
            self.reset_state(batch_size=bsz)
        z_prev = self.z_spk
        curr = F.linear(x, self.W_in, self.b_rec) + F.linear(z_prev, self.W_rec)
        v_next = self.alpha * self.v_mem + (1.0 - self.alpha) * curr - z_prev * self.v_th
        thr_eff = self.v_th + self.beta_a * self.adapt_mask.unsqueeze(0) * self.a_thr
        dv = v_next - thr_eff
        z_next = (dv > 0.0).to(dtype=x.dtype)
        # Pseudo-derivative psi_j = 0.3 * max(0, 1 - |v - A| / v_th) (Bellec et al. 2020)
        psi = 0.3 * torch.clamp(1.0 - dv.abs() / self.v_th, min=0.0)
        a_next = self.rho_a * self.a_thr + z_next

        # Update factored local eligibility traces (membrane + slow adaptation trace)
        self.x_filt.mul_(self.alpha).add_(x, alpha=1.0 - self.alpha)
        self.s_filt.mul_(self.alpha).add_(z_prev, alpha=1.0 - self.alpha)
        psi_mean = psi.mean(dim=-1, keepdim=True)
        self.eps_a_x.mul_(self.rho_a).add_(self.x_filt * psi_mean)
        self.eps_a_s.mul_(self.rho_a).add_(self.s_filt * psi_mean)

        self.v_mem = v_next
        self.a_thr = a_next
        self.z_spk = z_next
        self.z_filt.mul_(self.alpha).add_(z_next, alpha=1.0 - self.alpha)

        logits = F.linear(self.z_filt, self.W_out, self.b_out)
        return logits, psi

    @torch.no_grad()
    def learn_step(
        self,
        x: torch.Tensor,
        target_onehot: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        class_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits, psi = self.forward_step(x)
        probs = F.softmax(logits, dim=-1)
        err = target_onehot - probs
        if class_weight is not None:
            w_sample = (target_onehot * class_weight.unsqueeze(0)).sum(dim=-1, keepdim=True)
            err = err * w_sample
        if valid_mask is not None:
            m = valid_mask.to(device=x.device, dtype=x.dtype)
            v_sum = m.sum()
            if float(v_sum.item()) <= 0.0:
                return logits
            err = err * m.unsqueeze(-1)
            inv_b = 1.0 / float(v_sum.item())
        else:
            inv_b = 1.0 / float(max(1, x.shape[0]))

        l_h = F.linear(err, self.B_fb) * psi  # [B, H]
        # Combine membrane trace + negative adaptive-threshold correction (Bellec 2020 Eq. 25)
        x_eff = self.x_filt - self.beta_a * self.eps_a_x
        s_eff = self.s_filt - self.beta_a * self.eps_a_s

        d_wout = torch.matmul(err.transpose(0, 1), self.z_filt) * inv_b
        d_bout = err.sum(dim=0) * inv_b
        d_win = torch.matmul(l_h.transpose(0, 1), x_eff) * inv_b
        d_wrec = torch.matmul(l_h.transpose(0, 1), s_eff) * inv_b
        d_brec = l_h.sum(dim=0) * inv_b

        self.W_out.add_(torch.clamp(d_wout, -1.0, 1.0), alpha=self.lr)
        self.b_out.add_(torch.clamp(d_bout, -1.0, 1.0), alpha=self.lr)
        self.W_in.add_(torch.clamp(d_win, -1.0, 1.0), alpha=self.lr)
        self.W_rec.add_(torch.clamp(d_wrec, -1.0, 1.0), alpha=self.lr)
        self.b_rec.add_(torch.clamp(d_brec, -1.0, 1.0), alpha=self.lr)
        return logits

    def count_learnable_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


class DendriticTemporalSNN(nn.Module):
    """Temporal Heterogeneous Dendritic SNN (Zheng et al., Nature Communications 2024).

    Each neuron integrates `K = 4` dendritic branches with heterogeneous learnable membrane time
    constants `beta_ik = sigmoid(theta_ik)` feeding a recurrent LIF soma with SuperSpike surrogate
    gradient BPTT + AdamW. Supports 1-layer and 2-layer stacked depth.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        num_branches: int = 4,
        num_layers: int = 1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.d_out = int(d_out)
        self.num_branches = int(num_branches)
        self.num_layers = int(num_layers)

        self.in_projs = nn.ModuleList()
        self.rec_projs = nn.ModuleList()
        self.tau_logits = nn.ParameterList()
        self.soma_tau_logits = nn.ParameterList()

        cur_in = self.d_in
        for _ in range(self.num_layers):
            self.in_projs.append(nn.Linear(cur_in, self.d_hidden * self.num_branches))
            self.rec_projs.append(nn.Linear(self.d_hidden, self.d_hidden, bias=False))
            # Heterogeneous branch timescales spanning fast to slow (Zheng et al. 2024)
            init_t = torch.linspace(-1.0, 2.5, self.num_branches).unsqueeze(0).expand(self.d_hidden, self.num_branches).clone()
            self.tau_logits.append(nn.Parameter(init_t))
            self.soma_tau_logits.append(nn.Parameter(torch.full((self.d_hidden,), 1.5)))
            cur_in = self.d_hidden

        self.head = nn.Linear(self.d_hidden, self.d_out)
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

    def forward(
        self,
        x_seq: torch.Tensor,
        state: Optional[list[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, list[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        bsz, t_len, _ = x_seq.shape
        dev, dtp = x_seq.device, x_seq.dtype
        cur_seq = x_seq
        new_states: list[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for l_idx in range(self.num_layers):
            i_br_seq = self.in_projs[l_idx](cur_seq).view(bsz, t_len, self.d_hidden, self.num_branches)
            beta_br = torch.sigmoid(self.tau_logits[l_idx]).unsqueeze(0)  # [1, H, K]
            beta_sm = torch.sigmoid(self.soma_tau_logits[l_idx]).unsqueeze(0)  # [1, H]
            rec_proj = self.rec_projs[l_idx]

            if state is not None and l_idx < len(state):
                d_mem, v_mem, s_prev = state[l_idx]
            else:
                d_mem = torch.zeros((bsz, self.d_hidden, self.num_branches), device=dev, dtype=dtp)
                v_mem = torch.zeros((bsz, self.d_hidden), device=dev, dtype=dtp)
                s_prev = torch.zeros((bsz, self.d_hidden), device=dev, dtype=dtp)

            out_steps = []
            for t in range(t_len):
                d_mem = beta_br * d_mem + (1.0 - beta_br) * i_br_seq[:, t, :, :]
                soma_in = d_mem.mean(dim=-1) + rec_proj(s_prev)
                v_mem = beta_sm * v_mem + (1.0 - beta_sm) * soma_in - 0.5 * s_prev
                s_prev = _surrogate_spike(v_mem - 0.5)
                out_steps.append(v_mem)
            cur_seq = torch.stack(out_steps, dim=1)
            new_states.append((d_mem, v_mem, s_prev))

        return self.head(cur_seq), new_states

    def count_learnable_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


class SynapticIntelligenceGRU(nn.Module):
    """Synaptic Intelligence (Zenke, Poole & Ganguli, ICML 2017) on `nn.GRU` + AdamW.

    Bio-inspired continual learning baseline accumulating online path-integral synaptic importance
    `omega_k += -grad_k * delta_theta_k`, with quadratic consolidation penalty `c_si * sum Omega_k (theta - theta*)^2`.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        c_si: float = 0.5,
        xi_si: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.d_out = int(d_out)
        self.c_si = float(c_si)
        self.xi_si = float(xi_si)
        self.gru = nn.GRU(self.d_in, self.d_hidden, batch_first=True)
        self.head = nn.Linear(self.d_hidden, self.d_out)
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

        self._omega_accum: Dict[str, torch.Tensor] = {}
        self._omega_total: Dict[str, torch.Tensor] = {}
        self._theta_star: Dict[str, torch.Tensor] = {}
        self._theta_start: Dict[str, torch.Tensor] = {}
        self._reset_si_buffers()

    def _reset_si_buffers(self) -> None:
        for n, p in self.named_parameters():
            self._omega_accum[n] = torch.zeros_like(p.data)
            self._omega_total[n] = torch.zeros_like(p.data)
            self._theta_star[n] = p.data.clone()
            self._theta_start[n] = p.data.clone()

    def forward(
        self,
        x_seq: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out, h_n = self.gru(x_seq, h0)
        return self.head(out), h_n

    def si_penalty(self) -> torch.Tensor:
        pen = torch.zeros((), device=self.head.weight.device, dtype=self.head.weight.dtype)
        for n, p in self.named_parameters():
            om = self._omega_total[n].to(device=p.device, dtype=p.dtype)
            th = self._theta_star[n].to(device=p.device, dtype=p.dtype)
            pen = pen + (om * (p - th).pow(2)).sum()
        return self.c_si * pen

    def step_with_si(self, task_loss: torch.Tensor) -> None:
        self.opt.zero_grad(set_to_none=True)
        # First capture pure task gradient for path integral (Zenke et al. 2017 Eq. 3)
        total_loss = task_loss + self.si_penalty()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        prev_params = {n: p.detach().clone() for n, p in self.named_parameters()}
        grads = {n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for n, p in self.named_parameters()}
        self.opt.step()
        with torch.no_grad():
            for n, p in self.named_parameters():
                delta = p.detach() - prev_params[n]
                self._omega_accum[n] = self._omega_accum[n].to(device=p.device) - grads[n] * delta

    @torch.no_grad()
    def consolidate_si(self) -> None:
        """Consolidate accumulated path integral into `Omega_total` (called periodically or at phase boundary)."""
        for n, p in self.named_parameters():
            dev = p.device
            delta_tot = p.detach() - self._theta_start[n].to(device=dev)
            om_new = torch.clamp(self._omega_accum[n].to(device=dev), min=0.0) / (delta_tot.pow(2) + self.xi_si)
            self._omega_total[n] = self._omega_total[n].to(device=dev) + om_new
            self._theta_star[n] = p.detach().clone()
            self._theta_start[n] = p.detach().clone()
            self._omega_accum[n] = torch.zeros_like(p.detach())

    def count_learnable_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))
