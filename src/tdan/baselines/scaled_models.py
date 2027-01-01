"""Parameter-Matched (`100k-250k`) Non-Strawman Baselines for Task 20-21 Scaled Benchmarks.

Isolated inside `src/tdan/baselines/` (exempt from Bio core ML Blacklist) so every ML & bio-peer
baseline receives its full fair advantage (`CrossEntropyLoss`, class weighting, `AdamW`, `GELU`,
and full/truncated BPTT) at equal learnable parameter budget (`<= 5%` parity vs `TripartiteRecurrentNet`):
  - `ScaledDenseMLP`: 2-layer `Linear -> GELU -> Linear` + `AdamW` + `CrossEntropyLoss`
  - `ScaledGRU`: 1-layer `nn.GRU` + `Linear` readout + `AdamW` + full/truncated BPTT `CrossEntropyLoss`
  - `ScaledEPropRSNN`: Online O(1)-VRAM `e-prop` leaky-integrator RSNN (Bellec et al., Nat. Comm. 2020)
    with softmax Cross-Entropy local readout error & random broadcast alignment `B_fb` (zero BPTT)
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def match_scaled_width(
    target_params: int,
    builder: Callable[[int], nn.Module],
    min_w: int = 8,
    max_w: int = 4096,
) -> int:
    """Binary-search monotonic hidden width matching `target_params` as closely as possible."""
    lo, hi = int(min_w), int(max_w)
    while lo < hi:
        mid = (lo + hi) // 2
        n_p = sum(p.numel() for p in builder(mid).parameters())
        if n_p < target_params:
            lo = mid + 1
        else:
            hi = mid
    best_w = lo
    best_diff = abs(sum(p.numel() for p in builder(lo).parameters()) - target_params)
    if lo > min_w:
        prev_diff = abs(sum(p.numel() for p in builder(lo - 1).parameters()) - target_params)
        if prev_diff < best_diff:
            best_w = lo - 1
    return best_w


class ScaledDenseMLP(nn.Module):
    """Non-strawman parameter-matched 2-hidden-layer GELU MLP (`O(W^2)` scaling) trained with CE + AdamW."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.d_out = int(d_out)
        self.fc1 = nn.Linear(self.d_in, self.d_hidden)
        self.fc2 = nn.Linear(self.d_hidden, self.d_hidden)
        self.fc3 = nn.Linear(self.d_hidden, self.d_out)
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(F.gelu(self.fc2(F.gelu(self.fc1(x)))))

    def count_learnable_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def flops_per_step(self) -> int:
        return 2 * (self.d_in * self.d_hidden + self.d_hidden * self.d_hidden + self.d_hidden * self.d_out) + 8 * self.d_hidden

    def synops_per_step(self) -> int:
        return self.d_in * self.d_hidden + self.d_hidden * self.d_hidden + self.d_hidden * self.d_out


class ScaledGRU(nn.Module):
    """Non-strawman parameter-matched `nn.GRU` + Linear readout trained with BPTT/TBPTT + AdamW."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.d_out = int(d_out)
        self.gru = nn.GRU(self.d_in, self.d_hidden, batch_first=True)
        self.head = nn.Linear(self.d_hidden, self.d_out)
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

    def forward(
        self,
        x_seq: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out, h_n = self.gru(x_seq, h0)
        return self.head(out), h_n

    def count_learnable_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def flops_per_step(self) -> int:
        return 6 * (self.d_in * self.d_hidden + self.d_hidden * self.d_hidden) + 2 * self.d_hidden * self.d_out

    def synops_per_step(self) -> int:
        return 3 * (self.d_in * self.d_hidden + self.d_hidden * self.d_hidden) + self.d_hidden * self.d_out


class ScaledEPropRSNN(nn.Module):
    """Online O(1)-VRAM e-prop RSNN (Bellec et al. 2020) with exact Softmax-CE local readout error.

    Uses rank-1 factored trace accumulation over mini-batches (identical O(H*D + H^2) memory per step,
    zero BPTT unroll) so it scales smoothly to `100k-250k` params on `B=32..128` without OOM.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        alpha: float = 0.90,
        lr: float = 1.5e-2,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.d_out = int(d_out)
        self.alpha = float(alpha)
        self.lr = float(lr)

        s_in = 1.0 / (self.d_in ** 0.5)
        s_rec = 0.85 / (self.d_hidden ** 0.5)
        s_out = 1.0 / (self.d_hidden ** 0.5)
        self.W_in = nn.Parameter(torch.randn(self.d_hidden, self.d_in) * s_in)
        self.W_rec = nn.Parameter(torch.randn(self.d_hidden, self.d_hidden) * s_rec)
        self.b_rec = nn.Parameter(torch.zeros(self.d_hidden))
        self.W_out = nn.Parameter(torch.randn(self.d_out, self.d_hidden) * s_out)
        self.b_out = nn.Parameter(torch.zeros(self.d_out))
        self.register_buffer("B_fb", torch.randn(self.d_hidden, self.d_out) * s_out)

        self.register_buffer("h_state", torch.zeros(1, self.d_hidden), persistent=False)
        self.register_buffer("x_filt", torch.zeros(1, self.d_in), persistent=False)
        self.register_buffer("h_filt", torch.zeros(1, self.d_hidden), persistent=False)
        self.register_buffer("psi_filt", torch.zeros(1, self.d_hidden), persistent=False)

    @torch.no_grad()
    def reset_state(self, batch_size: int = 1) -> None:
        dev, dtp = self.W_in.device, self.W_in.dtype
        self.h_state = torch.zeros(batch_size, self.d_hidden, device=dev, dtype=dtp)
        self.x_filt = torch.zeros(batch_size, self.d_in, device=dev, dtype=dtp)
        self.h_filt = torch.zeros(batch_size, self.d_hidden, device=dev, dtype=dtp)
        self.psi_filt = torch.zeros(batch_size, self.d_hidden, device=dev, dtype=dtp)

    @torch.no_grad()
    def forward_step(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance 1 causal online step; returns `(logits [B, C], psi_h [B, H])`."""
        bsz = int(x.shape[0])
        if self.h_state.shape[0] != bsz or self.h_state.device != x.device:
            self.reset_state(batch_size=bsz)
        h_prev = self.h_state
        pre = F.linear(x, self.W_in, self.b_rec) + F.linear(h_prev, self.W_rec)
        act = torch.tanh(pre)
        psi_h = (1.0 - self.alpha) * (1.0 - act * act)
        h_next = self.alpha * h_prev + (1.0 - self.alpha) * act

        # Low-memory O(B*(D+H)) filtered pre-synaptic traces for scalable e-prop on 100k-250k params
        self.x_filt.mul_(self.alpha).add_(x, alpha=1.0 - self.alpha)
        self.h_filt.mul_(self.alpha).add_(h_prev, alpha=1.0 - self.alpha)
        self.psi_filt.mul_(self.alpha).add_(psi_h)
        self.h_state = h_next
        logits = F.linear(h_next, self.W_out, self.b_out)
        return logits, psi_h

    @torch.no_grad()
    def learn_step(
        self,
        x: torch.Tensor,
        target_onehot: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        class_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits, psi_h = self.forward_step(x)
        probs = F.softmax(logits, dim=-1)
        err = target_onehot - probs  # exact negative gradient of CrossEntropy w.r.t. logits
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

        l_h = F.linear(err, self.B_fb) * psi_h  # local learning signal [B, H]
        d_wout = torch.matmul(err.transpose(0, 1), self.h_state) * inv_b
        d_bout = err.sum(dim=0) * inv_b
        d_win = torch.matmul(l_h.transpose(0, 1), self.x_filt) * inv_b
        d_wrec = torch.matmul(l_h.transpose(0, 1), self.h_filt) * inv_b
        d_brec = (F.linear(err, self.B_fb) * self.psi_filt).sum(dim=0) * inv_b

        self.W_out.add_(torch.clamp(d_wout, -1.0, 1.0), alpha=self.lr)
        self.b_out.add_(torch.clamp(d_bout, -1.0, 1.0), alpha=self.lr)
        self.W_in.add_(torch.clamp(d_win, -1.0, 1.0), alpha=self.lr)
        self.W_rec.add_(torch.clamp(d_wrec, -1.0, 1.0), alpha=self.lr)
        self.b_rec.add_(torch.clamp(d_brec, -1.0, 1.0), alpha=self.lr)
        return logits

    def count_learnable_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def flops_per_step(self) -> int:
        return 2 * (self.d_in * self.d_hidden + self.d_hidden * self.d_hidden + self.d_hidden * self.d_out) + 4 * self.d_hidden

    def synops_per_step(self) -> int:
        return self.d_in * self.d_hidden + self.d_hidden * self.d_hidden + self.d_hidden * self.d_out


def build_matched_scaled_baselines(
    d_in: int,
    d_out: int,
    target_params: int,
    seed: int = 0,
    lr_adam: float = 1e-3,
    lr_eprop: float = 1.5e-2,
) -> Dict[str, nn.Module]:
    """Build parameter-matched (`<= 5%`) `DenseMLP`, `SmallGRU`, and `EPropRSNN` at `100k-250k` scale."""
    w_mlp = match_scaled_width(target_params, lambda w: ScaledDenseMLP(d_in, w, d_out, lr=lr_adam, seed=seed))
    w_gru = match_scaled_width(target_params, lambda w: ScaledGRU(d_in, w, d_out, lr=lr_adam, seed=seed))
    w_ep = match_scaled_width(target_params, lambda w: ScaledEPropRSNN(d_in, w, d_out, lr=lr_eprop, seed=seed))
    return {
        "DenseMLP": ScaledDenseMLP(d_in, w_mlp, d_out, lr=lr_adam, seed=seed),
        "SmallGRU": ScaledGRU(d_in, w_gru, d_out, lr=lr_adam, seed=seed),
        "EPropRSNN": ScaledEPropRSNN(d_in, w_ep, d_out, lr=lr_eprop, seed=seed),
    }
