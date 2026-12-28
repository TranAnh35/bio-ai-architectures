"""Equal-Parameter ML Control Baselines (`DenseMLP`, `SoftMoE`, `FastWeightsFiLM`, `SmallGRU`).

Isolated inside `src/tdan/baselines/` (exempt from the Bio core ML Blacklist) so ML competitors
receive their full fair advantage (`AdamW`, `ReLU`, `softmax`, outer-product fast weights, and
full-sequence BPTT) while keeping `src/tdan/` 100% pure Bio-AI.

Every baseline exposes a uniform interface:
  - `reset_state(batch_size=1)`
  - `predict(x, context_drive=None)`
  - `learn_step(x, target, context_drive=None)` (online single-step update)
  - `train_sequence_step(x_seq, target_final, context_seq=None)` (full BPTT to final step)
  - `train_sequence_multi_step(x_seq, target_seq, loss_mask, context_seq=None)` (full BPTT over masked steps)
  - `count_learnable_params()`, `memory_audit(batch_size, seq_len)`, `flops_per_sample()`
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _adamw_memory_audit(
    model: nn.Module,
    batch_size: int,
    seq_len: int,
    hidden_dim: int,
    bptt_unroll: bool = False,
    extra_state_bytes: int = 0,
) -> Dict[str, float]:
    """Transparent VRAM audit in KB for standard Backprop/BPTT + AdamW (weights + grad + m_t + v_t + tape)."""
    n_params = sum(p.numel() for p in model.parameters())
    w_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    # AdamW stores: weights (1x) + grads (1x) + first moment m_t (1x) + second moment v_t (1x) = 4x weights
    opt_and_grad_bytes = 3 * w_bytes
    eff_steps = seq_len if bptt_unroll else 1
    tape_bytes = batch_size * eff_steps * hidden_dim * 6 * 4  # saved activations/gates for backward
    return {
        "learnable_params": float(n_params),
        "weights_kb": w_bytes / 1024.0,
        "opt_and_grad_kb": opt_and_grad_bytes / 1024.0,
        "bptt_tape_kb": (tape_bytes + extra_state_bytes) / 1024.0,
        "infer_total_kb": (w_bytes + extra_state_bytes) / 1024.0,
        "train_total_kb": (w_bytes + opt_and_grad_bytes + tape_bytes + extra_state_bytes) / 1024.0,
    }


class DenseMLPBaseline(nn.Module):
    """Standard 2-layer Dense MLP (`Linear -> ReLU -> Linear`) trained with `AdamW`.

    When `d_ctx > 0`, concatenates `context_drive` directly to the input so the MLP is NOT cue-blind
    on contextual working-memory tasks (while still lacking recurrent temporal state).
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        d_ctx: int = 0,
        lr: float = 1e-2,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_ctx = int(d_ctx)
        self.d_hidden = int(d_hidden)
        self.d_out = int(d_out)
        self.fc1 = nn.Linear(d_in + d_ctx, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-3)

    def reset_state(self, batch_size: int = 1) -> None:
        _ = batch_size

    def _concat_in(self, x: torch.Tensor, context_drive: Optional[torch.Tensor]) -> torch.Tensor:
        if self.d_ctx == 0:
            return x
        if context_drive is None:
            return torch.cat([x, x.new_zeros(*x.shape[:-1], self.d_ctx)], dim=-1)
        drv = context_drive.to(device=x.device, dtype=x.dtype)
        if drv.ndim == x.ndim - 1:
            drv = drv.unsqueeze(-1)
        if drv.shape[-1] == 1 and self.d_ctx > 1:
            drv = drv.expand(*x.shape[:-1], self.d_ctx)
        elif drv.shape[-1] > self.d_ctx:
            drv = drv[..., : self.d_ctx]
        return torch.cat([x, drv], dim=-1)

    def forward(self, x: torch.Tensor, context_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = F.relu(self.fc1(self._concat_in(x, context_drive)))
        return torch.tanh(self.fc2(h))

    @torch.no_grad()
    def predict(self, x: torch.Tensor, context_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.forward(x, context_drive=context_drive)

    def learn_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        context_drive: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.opt.zero_grad()
        pred = self.forward(x, context_drive=context_drive)
        loss = F.mse_loss(pred, target)
        loss.backward()
        self.opt.step()
        return pred.detach()

    def train_sequence_step(
        self,
        x_seq: torch.Tensor,
        target_final: torch.Tensor,
        context_seq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        c_last = None if context_seq is None else context_seq[:, -1, :]
        return self.learn_step(x_seq[:, -1, :], target_final, context_drive=c_last)

    def train_sequence_multi_step(
        self,
        x_seq: torch.Tensor,
        target_seq: torch.Tensor,
        loss_mask: torch.Tensor,
        context_seq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.opt.zero_grad()
        bsz, t_len, _ = x_seq.shape
        x_flat = x_seq.reshape(bsz * t_len, self.d_in)
        c_flat = None if context_seq is None else context_seq.reshape(bsz * t_len, context_seq.shape[-1])
        preds = self.forward(x_flat, context_drive=c_flat).view(bsz, t_len, self.d_out)
        diff = (preds - target_seq) ** 2
        loss = (diff * loss_mask.unsqueeze(-1)).sum() / loss_mask.sum().clamp(min=1.0)
        loss.backward()
        self.opt.step()
        return preds[:, -1, :].detach()

    def count_learnable_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def memory_audit(self, batch_size: int = 1, seq_len: int = 1) -> Dict[str, float]:
        return _adamw_memory_audit(self, batch_size, seq_len, self.d_hidden, bptt_unroll=False)

    def flops_per_sample(self) -> int:
        return 2 * ((self.d_in + self.d_ctx) * self.d_hidden + self.d_hidden * self.d_out) + 2 * self.d_hidden

    def effective_synops(self) -> int:
        return (self.d_in + self.d_ctx) * self.d_hidden + self.d_hidden * self.d_out

    @torch.no_grad()
    def hidden_representation(self, x: torch.Tensor, context_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        return F.relu(self.fc1(self._concat_in(x, context_drive)))

    @torch.no_grad()
    def dormant_unit_ratio(
        self,
        x: torch.Tensor,
        threshold: float = 0.01,
        context_drive: Optional[torch.Tensor] = None,
    ) -> float:
        h = self.hidden_representation(x, context_drive=context_drive)
        return float((h.abs().mean(dim=0) < threshold).float().mean())


class CBPBaseline(nn.Module):
    """Continual Backpropagation (Dohare et al., Nature 2024) on equal-parameter 2-layer ReLU MLP + AdamW.

    Tracks per-hidden-unit contribution utility:
        u_i(t) = decay * u_i(t-1) + (1 - decay) * E_b[|h_i|] * (sum_j |W_out[j, i]|) / (sum_k |W_in[i, k]| + eps)
    and replaces the lowest-utility mature hidden units at rate `replacement_rate`, reinitializing `W_in[i]`,
    zeroing `W_out[:, i]` and `b[i]`, and resetting AdamW moments (`exp_avg`, `exp_avg_sq`) for replaced units.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        lr: float = 1e-2,
        replacement_rate: float = 0.02,
        decay_rate: float = 0.95,
        maturity_threshold: int = 20,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.d_out = int(d_out)
        self.replacement_rate = float(replacement_rate)
        self.decay_rate = float(decay_rate)
        self.maturity_threshold = int(maturity_threshold)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-3)
        self.register_buffer("utility", torch.zeros(d_hidden), persistent=False)
        self.register_buffer("age", torch.zeros(d_hidden), persistent=False)
        self._accum_replace = 0.0
        self._gen = torch.Generator(device="cpu").manual_seed(seed + 1009)
        self.total_replaced = 0

    def reset_state(self, batch_size: int = 1) -> None:
        _ = batch_size

    def forward(self, x: torch.Tensor, context_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        _ = context_drive
        h = F.relu(self.fc1(x))
        return torch.tanh(self.fc2(h))

    @torch.no_grad()
    def predict(self, x: torch.Tensor, context_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.forward(x, context_drive=context_drive)

    @torch.no_grad()
    def hidden_representation(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.fc1(x))

    @torch.no_grad()
    def dormant_unit_ratio(self, x: torch.Tensor, threshold: float = 0.01) -> float:
        h = self.hidden_representation(x)
        return float((h.abs().mean(dim=0) < threshold).float().mean())

    @torch.no_grad()
    def _cbp_update_and_replace(self, h: torch.Tensor) -> None:
        in_norm = self.fc1.weight.abs().sum(dim=1) + 1e-8  # [H]
        out_norm = self.fc2.weight.abs().sum(dim=0)  # [H]
        inst_util = h.abs().mean(dim=0) * (out_norm / in_norm)
        self.utility.mul_(self.decay_rate).add_(inst_util, alpha=1.0 - self.decay_rate)
        self.age.add_(1.0)

        eligible = self.age >= float(self.maturity_threshold)
        n_elig = int(eligible.sum().item())
        if n_elig == 0 or self.replacement_rate <= 0.0:
            return
        self._accum_replace += self.replacement_rate * float(n_elig)
        n_rep = min(n_elig, int(self._accum_replace))
        if n_rep <= 0:
            return
        self._accum_replace -= float(n_rep)

        bias_corr = 1.0 - (self.decay_rate ** self.age.clamp(min=1.0))
        corr_util = self.utility / bias_corr.clamp(min=1e-6)
        masked = torch.where(eligible, corr_util, torch.full_like(corr_util, float("inf")))
        _, sel = torch.topk(masked, k=n_rep, largest=False)

        bound = 1.0 / (float(self.d_in) ** 0.5)
        for u_idx in sel.tolist():
            new_w = (torch.rand(self.d_in, generator=self._gen) * 2.0 - 1.0) * bound
            self.fc1.weight[u_idx].copy_(new_w.to(device=self.fc1.weight.device, dtype=self.fc1.weight.dtype))
            self.fc1.bias[u_idx].zero_()
            self.fc2.weight[:, u_idx].zero_()
            self.age[u_idx] = 0.0
            self.utility[u_idx] = 0.0
            # Reset AdamW first & second moments for the replaced unit
            st1_w = self.opt.state.get(self.fc1.weight)
            if st1_w and "exp_avg" in st1_w:
                st1_w["exp_avg"][u_idx].zero_()
                st1_w["exp_avg_sq"][u_idx].zero_()
            st1_b = self.opt.state.get(self.fc1.bias)
            if st1_b and "exp_avg" in st1_b:
                st1_b["exp_avg"][u_idx].zero_()
                st1_b["exp_avg_sq"][u_idx].zero_()
            st2_w = self.opt.state.get(self.fc2.weight)
            if st2_w and "exp_avg" in st2_w:
                st2_w["exp_avg"][:, u_idx].zero_()
                st2_w["exp_avg_sq"][:, u_idx].zero_()
            self.total_replaced += 1

    def learn_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        context_drive: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _ = context_drive
        self.opt.zero_grad()
        h = F.relu(self.fc1(x))
        pred = torch.tanh(self.fc2(h))
        loss = F.mse_loss(pred, target)
        loss.backward()
        self.opt.step()
        self._cbp_update_and_replace(h.detach())
        return pred.detach()

    def count_learnable_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def memory_audit(self, batch_size: int = 1, seq_len: int = 1) -> Dict[str, float]:
        extra = (self.utility.numel() + self.age.numel()) * 4
        return _adamw_memory_audit(
            self, batch_size, seq_len, self.d_hidden, bptt_unroll=False, extra_state_bytes=extra
        )

    def flops_per_sample(self) -> int:
        return 2 * (self.d_in * self.d_hidden + self.d_hidden * self.d_out) + 4 * self.d_hidden


class DenseMLPClassifierBaseline(nn.Module):
    """Equal-parameter 2-layer ReLU MLP trained with standard `CrossEntropyLoss` + `AdamW` (full ML fairness on ECG)."""

    def __init__(self, d_in: int, d_hidden: int, n_classes: int, lr: float = 5e-3, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.n_classes = int(n_classes)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, n_classes)
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-3)

    def reset_state(self, batch_size: int = 1) -> None:
        _ = batch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))

    @torch.no_grad()
    def predict_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    @torch.no_grad()
    def hidden_representation(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.fc1(x))

    @torch.no_grad()
    def dormant_unit_ratio(self, x: torch.Tensor, threshold: float = 0.01) -> float:
        h = self.hidden_representation(x)
        return float((h.abs().mean(dim=0) < threshold).float().mean())

    def learn_step(self, x: torch.Tensor, class_idx: torch.Tensor) -> torch.Tensor:
        self.opt.zero_grad()
        logits = self.forward(x)
        loss = F.cross_entropy(logits, class_idx)
        loss.backward()
        self.opt.step()
        return logits.detach()

    def count_learnable_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def memory_audit(self, batch_size: int = 1, seq_len: int = 1) -> Dict[str, float]:
        return _adamw_memory_audit(self, batch_size, seq_len, self.d_hidden, bptt_unroll=False)

    def flops_per_sample(self) -> int:
        return 2 * (self.d_in * self.d_hidden + self.d_hidden * self.n_classes) + 2 * self.d_hidden

    def effective_synops(self) -> int:
        return self.d_in * self.d_hidden + self.d_hidden * self.n_classes


class SmallGRUClassifierBaseline(nn.Module):
    """Equal-parameter `nn.GRU` + Linear classifier trained with full BPTT + `CrossEntropyLoss` + `AdamW`."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        n_classes: int,
        lr: float = 1e-3,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.n_classes = int(n_classes)
        self.gru = nn.GRU(d_in, d_hidden, batch_first=True)
        self.head = nn.Linear(d_hidden, n_classes)
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-3)

    def reset_state(self, batch_size: int = 1) -> None:
        _ = batch_size

    def forward_sequence(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.gru(x_seq)  # [B, T, H]
        logits_seq = self.head(out)  # [B, T, C]
        return logits_seq, out

    @torch.no_grad()
    def predict_sequence_logits(self, x_seq: torch.Tensor) -> torch.Tensor:
        logits_seq, _ = self.forward_sequence(x_seq)
        return logits_seq.mean(dim=1)

    @torch.no_grad()
    def hidden_representation(self, x_seq: torch.Tensor) -> torch.Tensor:
        inp = x_seq if x_seq.ndim == 3 else x_seq.unsqueeze(1)
        _, out = self.forward_sequence(inp)
        return out[:, -1, :]

    @torch.no_grad()
    def dormant_unit_ratio(self, x_seq: torch.Tensor, threshold: float = 0.01) -> float:
        h = self.hidden_representation(x_seq)
        return float((h.abs().mean(dim=0) < threshold).float().mean())

    def learn_sequence_step(self, x_seq: torch.Tensor, class_idx: torch.Tensor) -> torch.Tensor:
        """Full BPTT over all `T` streaming frames with per-frame `CrossEntropyLoss`."""
        bsz, t_len, _ = x_seq.shape
        self.opt.zero_grad()
        logits_seq, _ = self.forward_sequence(x_seq)
        targets_rep = class_idx.unsqueeze(1).expand(bsz, t_len).reshape(bsz * t_len)
        loss = F.cross_entropy(logits_seq.reshape(bsz * t_len, self.n_classes), targets_rep)
        loss.backward()
        self.opt.step()
        return logits_seq.mean(dim=1).detach()

    def learn_tbptt_chunk(
        self,
        x_chunk: torch.Tensor,
        y_chunk: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        h_init: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stateful Truncated BPTT over a chunk `[B, T_chunk, D]` with detached hidden carry-over."""
        bsz, t_len, _ = x_chunk.shape
        self.opt.zero_grad()
        out, h_next = self.gru(x_chunk, None if h_init is None else h_init.detach())
        logits = self.head(out)  # [B, T_chunk, C]
        flat_logits = logits.reshape(bsz * t_len, self.n_classes)
        flat_y = y_chunk.reshape(bsz * t_len)
        if valid_mask is None:
            loss = F.cross_entropy(flat_logits, flat_y)
        else:
            per_step = F.cross_entropy(flat_logits, flat_y, reduction="none")
            m = valid_mask.reshape(bsz * t_len).to(dtype=per_step.dtype)
            denom = m.sum().clamp(min=1.0)
            loss = (per_step * m).sum() / denom
        loss.backward()
        self.opt.step()
        return logits.detach(), h_next.detach()

    @torch.no_grad()
    def predict_night_logits(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Frozen-weight streaming inference over a full night `[B, T_night, D]` -> `[B, T_night, C]`."""
        logits_seq, _ = self.forward_sequence(x_seq)
        return logits_seq

    @torch.no_grad()
    def predict_night_logits_and_hidden(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Frozen-weight streaming inference returning BOTH `[B, T_night, C]` logits and `[B, T_night, H]` hidden."""
        return self.forward_sequence(x_seq)

    def count_learnable_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def memory_audit(self, batch_size: int = 1, seq_len: int = 10) -> Dict[str, float]:
        return _adamw_memory_audit(self, batch_size, seq_len, self.d_hidden, bptt_unroll=(seq_len > 1))

    def flops_per_sample(self) -> int:
        return 6 * (self.d_in * self.d_hidden + self.d_hidden * self.d_hidden) + 2 * self.d_hidden * self.n_classes

    def effective_synops(self) -> int:
        return 3 * (self.d_in * self.d_hidden + self.d_hidden * self.d_hidden) + self.d_hidden * self.n_classes


class EPropRSNNClassifierBaseline(nn.Module):
    """Canonical multi-class online O(1)-VRAM e-prop RNN classifier (Bellec et al., Nat. Comm. 2020).

    Strictly ZERO BPTT & ZERO autograd: propagates leaky recurrent state `h_t` and forward eligibility
    traces `(e_in, e_rec, e_b)` across streaming frames, broadcasting canonical multi-class softmax
    errors `(y_onehot - softmax(logits))` through fixed random feedback `B_fb` (random e-prop).
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        n_classes: int,
        alpha: float = 0.80,
        lr: float = 2.0e-2,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.n_classes = int(n_classes)
        self.alpha = float(alpha)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)

        s_in = 1.0 / (self.d_in ** 0.5)
        s_rec = 0.85 / (self.d_hidden ** 0.5)
        s_out = 1.0 / (self.d_hidden ** 0.5)
        self.W_in = nn.Parameter(torch.randn(self.d_hidden, self.d_in) * s_in)
        self.W_rec = nn.Parameter(torch.randn(self.d_hidden, self.d_hidden) * s_rec)
        self.b_rec = nn.Parameter(torch.zeros(self.d_hidden))
        self.W_out = nn.Parameter(torch.randn(self.n_classes, self.d_hidden) * s_out)
        self.b_out = nn.Parameter(torch.zeros(self.n_classes))
        self.register_buffer("B_fb", torch.randn(self.d_hidden, self.n_classes) * s_out)

        self.register_buffer("h_state", torch.zeros(1, self.d_hidden), persistent=False)
        self.register_buffer("e_in", torch.zeros(1, self.d_hidden, self.d_in), persistent=False)
        self.register_buffer("e_rec", torch.zeros(1, self.d_hidden, self.d_hidden), persistent=False)
        self.register_buffer("e_b", torch.zeros(1, self.d_hidden), persistent=False)

    def reset_state(self, batch_size: int = 1) -> None:
        dev, dtp = self.W_in.device, self.W_in.dtype
        if self.h_state.shape == (batch_size, self.d_hidden) and self.h_state.device == dev and self.h_state.dtype == dtp:
            self.h_state.zero_()
            self.e_in.zero_()
            self.e_rec.zero_()
            self.e_b.zero_()
        else:
            self.h_state = torch.zeros(batch_size, self.d_hidden, device=dev, dtype=dtp)
            self.e_in = torch.zeros(batch_size, self.d_hidden, self.d_in, device=dev, dtype=dtp)
            self.e_rec = torch.zeros(batch_size, self.d_hidden, self.d_hidden, device=dev, dtype=dtp)
            self.e_b = torch.zeros(batch_size, self.d_hidden, device=dev, dtype=dtp)

    @torch.no_grad()
    def _step_eprop(self, x_t: torch.Tensor) -> torch.Tensor:
        bsz = x_t.shape[0]
        if self.h_state.shape[0] != bsz or self.h_state.device != x_t.device:
            self.reset_state(batch_size=bsz)
        h_prev = self.h_state
        pre = F.linear(x_t, self.W_in, self.b_rec) + F.linear(h_prev, self.W_rec)
        act = torch.tanh(pre)
        psi_h = (1.0 - self.alpha) * (1.0 - act * act)
        h_next = self.alpha * h_prev + (1.0 - self.alpha) * act

        self.e_in.mul_(self.alpha).add_(psi_h.unsqueeze(-1) * x_t.unsqueeze(1))
        self.e_rec.mul_(self.alpha).add_(psi_h.unsqueeze(-1) * h_prev.unsqueeze(1))
        self.e_b.mul_(self.alpha).add_(psi_h)
        self.h_state.copy_(h_next)
        return F.linear(self.h_state, self.W_out, self.b_out)

    @torch.no_grad()
    def learn_step(self, x_t: torch.Tensor, class_idx: torch.Tensor) -> torch.Tensor:
        logits = self._step_eprop(x_t)
        probs = F.softmax(logits, dim=-1)
        y_oh = F.one_hot(class_idx, num_classes=self.n_classes).to(dtype=logits.dtype)
        err = y_oh - probs  # Canonical Bellec 2020 multi-class e-prop error
        L_h = F.linear(err, self.B_fb)
        inv_b = 1.0 / float(x_t.shape[0])

        d_wout = torch.einsum("bo,bh->oh", err, self.h_state) * inv_b - self.weight_decay * self.W_out
        d_bout = err.mean(dim=0) - self.weight_decay * self.b_out
        d_win = torch.einsum("bh,bhi->hi", L_h, self.e_in) * inv_b - self.weight_decay * self.W_in
        d_wrec = torch.einsum("bh,bhj->hj", L_h, self.e_rec) * inv_b - self.weight_decay * self.W_rec
        d_brec = (L_h * self.e_b).mean(dim=0) - self.weight_decay * self.b_rec

        self.W_out.add_(torch.clamp(d_wout, -1.0, 1.0), alpha=self.lr)
        self.b_out.add_(torch.clamp(d_bout, -1.0, 1.0), alpha=self.lr)
        self.W_in.add_(torch.clamp(d_win, -1.0, 1.0), alpha=self.lr)
        self.W_rec.add_(torch.clamp(d_wrec, -1.0, 1.0), alpha=self.lr)
        self.b_rec.add_(torch.clamp(d_brec, -1.0, 1.0), alpha=self.lr)
        return logits

    @torch.no_grad()
    def learn_step_masked(
        self,
        x_t: torch.Tensor,
        class_idx: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Online O(1)-VRAM e-prop step masking padded tail epochs in variable-length whole nights."""
        logits = self._step_eprop(x_t)
        probs = F.softmax(logits, dim=-1)
        y_oh = F.one_hot(class_idx, num_classes=self.n_classes).to(dtype=logits.dtype)
        err = y_oh - probs
        if valid_mask is not None:
            m = valid_mask.to(device=logits.device, dtype=logits.dtype)
            denom = m.sum().clamp(min=1.0)
            err = err * m.unsqueeze(-1)
            inv_n = 1.0 / denom
        else:
            inv_n = logits.new_tensor(1.0 / float(x_t.shape[0]))
        L_h = F.linear(err, self.B_fb)

        d_wout = torch.einsum("bo,bh->oh", err, self.h_state) * inv_n - self.weight_decay * self.W_out
        d_bout = err.sum(dim=0) * inv_n - self.weight_decay * self.b_out
        d_win = torch.einsum("bh,bhi->hi", L_h, self.e_in) * inv_n - self.weight_decay * self.W_in
        d_wrec = torch.einsum("bh,bhj->hj", L_h, self.e_rec) * inv_n - self.weight_decay * self.W_rec
        d_brec = (L_h * self.e_b).sum(dim=0) * inv_n - self.weight_decay * self.b_rec

        self.W_out.add_(torch.clamp(d_wout, -1.0, 1.0), alpha=self.lr)
        self.b_out.add_(torch.clamp(d_bout, -1.0, 1.0), alpha=self.lr)
        self.W_in.add_(torch.clamp(d_win, -1.0, 1.0), alpha=self.lr)
        self.W_rec.add_(torch.clamp(d_wrec, -1.0, 1.0), alpha=self.lr)
        self.b_rec.add_(torch.clamp(d_brec, -1.0, 1.0), alpha=self.lr)
        return logits

    @torch.no_grad()
    def predict_night_logits(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Frozen-weight streaming inference over a full night `[B, T_night, D]` -> `[B, T_night, C]`."""
        outs, _ = self.predict_night_logits_and_hidden(x_seq)
        return outs

    @torch.no_grad()
    def predict_night_logits_and_hidden(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Frozen-weight streaming inference returning BOTH `[B, T_night, C]` logits and `[B, T_night, H]` hidden."""
        bsz, t_len, _ = x_seq.shape
        self.reset_state(batch_size=bsz)
        outs = x_seq.new_empty(bsz, t_len, self.n_classes)
        h_seq = x_seq.new_empty(bsz, t_len, self.d_hidden)
        for t in range(t_len):
            outs[:, t, :] = self._step_eprop(x_seq[:, t, :])
            h_seq[:, t, :] = self.h_state
        return outs, h_seq

    @torch.no_grad()
    def predict_sequence_logits(self, x_seq: torch.Tensor) -> torch.Tensor:
        bsz, t_len, _ = x_seq.shape
        self.reset_state(batch_size=bsz)
        accum = x_seq.new_zeros(bsz, self.n_classes)
        for t in range(t_len):
            accum = accum + self._step_eprop(x_seq[:, t, :])
        return accum / float(t_len)

    @torch.no_grad()
    def hidden_representation(self, x_seq: torch.Tensor) -> torch.Tensor:
        inp = x_seq if x_seq.ndim == 3 else x_seq.unsqueeze(1)
        self.reset_state(batch_size=inp.shape[0])
        for t in range(inp.shape[1]):
            self._step_eprop(inp[:, t, :])
        return self.h_state

    @torch.no_grad()
    def dormant_unit_ratio(self, x_seq: torch.Tensor, threshold: float = 0.01) -> float:
        h = self.hidden_representation(x_seq)
        return float((h.abs().mean(dim=0) < threshold).float().mean())

    def count_learnable_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def memory_audit(self, batch_size: int = 1, seq_len: int = 1) -> Dict[str, float]:
        _ = seq_len
        w_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        fb_bytes = self.B_fb.numel() * self.B_fb.element_size()
        state_bytes = batch_size * self.d_hidden * 4
        trace_bytes = batch_size * (self.d_hidden * self.d_in + self.d_hidden * self.d_hidden + self.d_hidden) * 4
        return {
            "learnable_params": float(self.count_learnable_params()),
            "weights_kb": w_bytes / 1024.0,
            "opt_and_grad_kb": 0.0,
            "bptt_tape_kb": (fb_bytes + state_bytes + trace_bytes) / 1024.0,
            "infer_total_kb": (w_bytes + state_bytes) / 1024.0,
            "train_total_kb": (w_bytes + fb_bytes + state_bytes + trace_bytes) / 1024.0,
        }

    def flops_per_sample(self) -> int:
        return 2 * (self.d_in * self.d_hidden + self.d_hidden * self.d_hidden + self.d_hidden * self.n_classes) + 4 * self.d_hidden

    def effective_synops(self) -> int:
        return self.d_in * self.d_hidden + self.d_hidden * self.d_hidden + self.d_hidden * self.n_classes


def build_matched_plasticity_baselines(
    d_in: int,
    d_out: int,
    target_params: int,
    lr: float = 1e-2,
    cbp_replacement_rate: float = 0.03,
    cbp_maturity: int = 20,
    seed: int = 0,
) -> Dict[str, nn.Module]:
    """Instantiate parameter-matched (`<= 5%`) `DenseMLP` and `CBP` (Dohare et al., Nature 2024)."""
    w_mlp = _match_width(target_params, lambda w: DenseMLPBaseline(d_in, w, d_out, lr=lr, seed=seed))
    return {
        "DenseMLP": DenseMLPBaseline(d_in, w_mlp, d_out, lr=lr, seed=seed),
        "CBP": CBPBaseline(
            d_in,
            w_mlp,
            d_out,
            lr=lr,
            replacement_rate=cbp_replacement_rate,
            maturity_threshold=cbp_maturity,
            seed=seed,
        ),
    }


def build_matched_ecg_mlp(
    d_in: int,
    n_classes: int,
    target_params: int,
    lr: float = 5e-3,
    seed: int = 0,
) -> DenseMLPClassifierBaseline:
    """Instantiate a parameter-matched (`<= 5%`) `DenseMLPClassifierBaseline` (CrossEntropy + AdamW)."""
    w_mlp = _match_width(
        target_params,
        lambda w: DenseMLPClassifierBaseline(d_in, w, n_classes, lr=lr, seed=seed),
        max_w=2048,
    )
    return DenseMLPClassifierBaseline(d_in, w_mlp, n_classes, lr=lr, seed=seed)


class FastWeightsFiLMClassifierBaseline(nn.Module):
    """Equal-parameter Outer-Product Fast Weights + Learnable-Decay Signed FiLM multi-class classifier.

    Trained with stateful Truncated BPTT + `CrossEntropyLoss` + `AdamW` across streaming whole nights,
    giving `FastWeightsFiLM` full fair multi-class capability on Sleep-EDF without any regression handicap.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        n_classes: int,
        lr: float = 1e-3,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.n_classes = int(n_classes)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.film_gamma = nn.Linear(d_in, d_hidden)
        self.film_beta = nn.Linear(d_in, d_hidden)
        self.head = nn.Linear(d_hidden, n_classes)
        self.eta_ctx_logit = nn.Parameter(torch.tensor(-2.6))
        self.lam_fast_logit = nn.Parameter(torch.tensor(1.8))
        self.eta_fast_logit = nn.Parameter(torch.tensor(-2.5))
        self.register_buffer("ctx_state", torch.zeros(1, d_in), persistent=False)
        self.register_buffer("fast_A", torch.zeros(1, d_hidden, d_hidden), persistent=False)
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-3)

    def reset_state(self, batch_size: int = 1) -> None:
        dev, dtp = self.fc1.weight.device, self.fc1.weight.dtype
        self.ctx_state = torch.zeros(batch_size, self.d_in, device=dev, dtype=dtp)
        self.fast_A = torch.zeros(batch_size, self.d_hidden, self.d_hidden, device=dev, dtype=dtp)

    def _step_core(
        self,
        x: torch.Tensor,
        ctx_prev: torch.Tensor,
        fast_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        eta_c = torch.sigmoid(self.eta_ctx_logit)
        lam_a = torch.sigmoid(self.lam_fast_logit)
        eta_a = 0.25 * torch.sigmoid(self.eta_fast_logit)
        ctx_next = (1.0 - eta_c) * ctx_prev + eta_c * x
        h_lin = self.fc1(x)
        gamma = torch.clamp(1.0 + self.film_gamma(ctx_next), min=-3.0, max=3.0)
        beta = self.film_beta(ctx_next)
        h_mod = F.relu(gamma * h_lin + beta)
        h_fast = h_mod + 0.25 * torch.bmm(fast_prev, h_mod.unsqueeze(-1)).squeeze(-1)
        h_norm = h_fast / (h_fast.norm(dim=-1, keepdim=True) + 1.0)
        fast_next = lam_a * fast_prev + eta_a * torch.bmm(h_norm.unsqueeze(-1), h_norm.unsqueeze(1))
        logits = self.head(h_fast)
        return logits, h_fast, ctx_next, fast_next

    def learn_tbptt_chunk(
        self,
        x_chunk: torch.Tensor,
        y_chunk: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Stateful Truncated BPTT over a chunk `[B, T_chunk, D]` carrying detached `(ctx_state, fast_A)`."""
        bsz, t_len, _ = x_chunk.shape
        if self.ctx_state.shape[0] != bsz or self.ctx_state.device != x_chunk.device:
            self.reset_state(batch_size=bsz)
        ctx = self.ctx_state.detach()
        fast = self.fast_A.detach()
        self.opt.zero_grad()
        logits_list = []
        for t in range(t_len):
            lg, _, ctx, fast = self._step_core(x_chunk[:, t, :], ctx, fast)
            logits_list.append(lg)
        logits_seq = torch.stack(logits_list, dim=1)
        flat_logits = logits_seq.reshape(bsz * t_len, self.n_classes)
        flat_y = y_chunk.reshape(bsz * t_len)
        if valid_mask is None:
            loss = F.cross_entropy(flat_logits, flat_y)
        else:
            per_step = F.cross_entropy(flat_logits, flat_y, reduction="none")
            m = valid_mask.reshape(bsz * t_len).to(dtype=per_step.dtype)
            loss = (per_step * m).sum() / m.sum().clamp(min=1.0)
        loss.backward()
        self.opt.step()
        self.ctx_state = ctx.detach()
        self.fast_A = fast.detach()
        return logits_seq.detach()

    @torch.no_grad()
    def predict_night_logits(self, x_seq: torch.Tensor) -> torch.Tensor:
        outs, _ = self.predict_night_logits_and_hidden(x_seq)
        return outs

    @torch.no_grad()
    def predict_night_logits_and_hidden(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Frozen-weight streaming inference returning BOTH `[B, T_night, C]` logits and `[B, T_night, H]` hidden."""
        bsz, t_len, _ = x_seq.shape
        self.reset_state(batch_size=bsz)
        ctx, fast = self.ctx_state, self.fast_A
        outs = x_seq.new_empty(bsz, t_len, self.n_classes)
        h_seq = x_seq.new_empty(bsz, t_len, self.d_hidden)
        for t in range(t_len):
            lg, h_t, ctx, fast = self._step_core(x_seq[:, t, :], ctx, fast)
            outs[:, t, :] = lg
            h_seq[:, t, :] = h_t
        self.ctx_state = ctx
        self.fast_A = fast
        return outs, h_seq

    @torch.no_grad()
    def hidden_representation(self, x_seq: torch.Tensor) -> torch.Tensor:
        inp = x_seq if x_seq.ndim == 3 else x_seq.unsqueeze(1)
        bsz, t_len, _ = inp.shape
        self.reset_state(batch_size=bsz)
        ctx, fast = self.ctx_state, self.fast_A
        h_last = inp.new_zeros(bsz, self.d_hidden)
        for t in range(t_len):
            _, h_last, ctx, fast = self._step_core(inp[:, t, :], ctx, fast)
        return h_last

    @torch.no_grad()
    def dormant_unit_ratio(self, x_seq: torch.Tensor, threshold: float = 0.01) -> float:
        h = self.hidden_representation(x_seq)
        return float((h.abs().mean(dim=0) < threshold).float().mean())

    def count_learnable_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def memory_audit(self, batch_size: int = 1, seq_len: int = 64) -> Dict[str, float]:
        extra = batch_size * (self.d_hidden * self.d_hidden + self.d_in) * 4
        return _adamw_memory_audit(
            self, batch_size, seq_len, self.d_hidden + self.d_in, bptt_unroll=(seq_len > 1), extra_state_bytes=extra
        )

    def flops_per_sample(self) -> int:
        return (
            2 * (self.d_in * self.d_hidden + 2 * self.d_in * self.d_hidden + self.d_hidden * self.n_classes)
            + 4 * self.d_hidden * self.d_hidden
        )

    def effective_synops(self) -> int:
        return 3 * self.d_in * self.d_hidden + self.d_hidden * self.n_classes + self.d_hidden * self.d_hidden


def warmup_cuda_baselines(device: torch.device) -> None:
    """Pre-initialize cuBLAS, cuDNN RNN, autograd, and AdamW handles once so isolated VRAM deltas are uncontaminated."""
    if device.type != "cuda":
        return
    g = nn.GRU(8, 8, batch_first=True).to(device=device)
    head = nn.Linear(8, 5).to(device=device)
    opt = torch.optim.AdamW(list(g.parameters()) + list(head.parameters()), lr=1e-3)
    x = torch.randn(2, 4, 8, device=device)
    y = torch.zeros(8, dtype=torch.long, device=device)
    opt.zero_grad()
    out, _ = g(x)
    loss = F.cross_entropy(head(out).reshape(8, 5), y)
    loss.backward()
    opt.step()
    del g, head, opt, x, y, out, loss
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()


def build_matched_sleep_baselines(
    d_in: int,
    n_classes: int,
    target_params: int,
    mlp_lr: float = 1e-3,
    mlp_slow_lr: float = 2e-4,
    gru_lr: float = 2e-3,
    gru_t128_fast_lr: float = 4e-3,
    eprop_lr: float = 4.0e-2,
    eprop_alpha: float = 0.85,
    film_lr: float = 2e-3,
    seed: int = 0,
) -> Dict[str, nn.Module]:
    """Instantiate parameter-matched (`<= 5%`) Sleep-EDF baselines (`DenseMLP`, `SmallGRU`, `EPropRSNN`, `FastWeightsFiLM`)."""
    w_mlp = _match_width(
        target_params,
        lambda w: DenseMLPClassifierBaseline(d_in, w, n_classes, lr=mlp_lr, seed=seed),
        max_w=2048,
    )
    w_gru = _match_width(
        target_params,
        lambda w: SmallGRUClassifierBaseline(d_in, w, n_classes, lr=gru_lr, seed=seed),
        max_w=1024,
    )
    w_ep = _match_width(
        target_params,
        lambda w: EPropRSNNClassifierBaseline(d_in, w, n_classes, alpha=eprop_alpha, lr=eprop_lr, seed=seed),
        max_w=1024,
    )
    w_film = _match_width(
        target_params,
        lambda w: FastWeightsFiLMClassifierBaseline(d_in, w, n_classes, lr=film_lr, seed=seed),
        max_w=1024,
    )
    return {
        "DenseMLP": DenseMLPClassifierBaseline(d_in, w_mlp, n_classes, lr=mlp_lr, seed=seed),
        "DenseMLP_Slow": DenseMLPClassifierBaseline(d_in, w_mlp, n_classes, lr=mlp_slow_lr, seed=seed),
        "SmallGRU_T64": SmallGRUClassifierBaseline(d_in, w_gru, n_classes, lr=gru_lr, seed=seed),
        "SmallGRU_T128": SmallGRUClassifierBaseline(d_in, w_gru, n_classes, lr=gru_lr, seed=seed),
        "SmallGRU_T128_4e3": SmallGRUClassifierBaseline(d_in, w_gru, n_classes, lr=gru_t128_fast_lr, seed=seed),
        "EPropRSNN": EPropRSNNClassifierBaseline(d_in, w_ep, n_classes, alpha=eprop_alpha, lr=eprop_lr, seed=seed),
        "FastWeightsFiLM": FastWeightsFiLMClassifierBaseline(d_in, w_film, n_classes, lr=film_lr, seed=seed),
    }


def build_matched_ecg_baselines(
    d_in: int,
    n_classes: int,
    target_params: int,
    mlp_lr: float = 1e-3,
    mlp_slow_lr: float = 1e-4,
    gru_lr: float = 1e-3,
    eprop_lr: float = 2.0e-2,
    eprop_alpha: float = 0.80,
    seed: int = 0,
) -> Dict[str, nn.Module]:
    """Instantiate parameter-matched (`<= 5%`) ECG baselines: `DenseMLP`, `DenseMLP_Slow`, `SmallGRU`, `EPropRSNN`."""
    w_mlp = _match_width(
        target_params,
        lambda w: DenseMLPClassifierBaseline(d_in, w, n_classes, lr=mlp_lr, seed=seed),
        max_w=2048,
    )
    w_gru = _match_width(
        target_params,
        lambda w: SmallGRUClassifierBaseline(d_in, w, n_classes, lr=gru_lr, seed=seed),
        max_w=1024,
    )
    w_ep = _match_width(
        target_params,
        lambda w: EPropRSNNClassifierBaseline(d_in, w, n_classes, alpha=eprop_alpha, lr=eprop_lr, seed=seed),
        max_w=1024,
    )
    return {
        "DenseMLP": DenseMLPClassifierBaseline(d_in, w_mlp, n_classes, lr=mlp_lr, seed=seed),
        "DenseMLP_Slow": DenseMLPClassifierBaseline(d_in, w_mlp, n_classes, lr=mlp_slow_lr, seed=seed),
        "SmallGRU": SmallGRUClassifierBaseline(d_in, w_gru, n_classes, lr=gru_lr, seed=seed),
        "EPropRSNN": EPropRSNNClassifierBaseline(d_in, w_ep, n_classes, alpha=eprop_alpha, lr=eprop_lr, seed=seed),
    }


class SoftMoEBaseline(nn.Module):
    """Equal-parameter Soft Mixture-of-Experts (`num_experts` MLP experts + softmax router) + `AdamW`."""

    def __init__(
        self,
        d_in: int,
        d_expert: int,
        d_out: int,
        num_experts: int = 4,
        lr: float = 1e-2,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_expert = int(d_expert)
        self.d_out = int(d_out)
        self.num_experts = int(num_experts)
        self.router = nn.Linear(d_in, num_experts)
        self.experts_fc1 = nn.ModuleList([nn.Linear(d_in, d_expert) for _ in range(num_experts)])
        self.experts_fc2 = nn.ModuleList([nn.Linear(d_expert, d_out) for _ in range(num_experts)])
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-3)

    def reset_state(self, batch_size: int = 1) -> None:
        _ = batch_size

    def forward(self, x: torch.Tensor, context_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        _ = context_drive
        gates = F.softmax(self.router(x), dim=-1)
        expert_outs = torch.stack(
            [torch.tanh(fc2(F.relu(fc1(x)))) for fc1, fc2 in zip(self.experts_fc1, self.experts_fc2)], dim=1
        )
        return (gates.unsqueeze(-1) * expert_outs).sum(dim=1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, context_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.forward(x, context_drive=context_drive)

    def learn_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        context_drive: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.opt.zero_grad()
        pred = self.forward(x, context_drive=context_drive)
        loss = F.mse_loss(pred, target)
        loss.backward()
        self.opt.step()
        return pred.detach()

    def train_sequence_step(
        self,
        x_seq: torch.Tensor,
        target_final: torch.Tensor,
        context_seq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _ = context_seq
        return self.learn_step(x_seq[:, -1, :], target_final)

    def train_sequence_multi_step(
        self,
        x_seq: torch.Tensor,
        target_seq: torch.Tensor,
        loss_mask: torch.Tensor,
        context_seq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _ = context_seq
        self.opt.zero_grad()
        bsz, t_len, _ = x_seq.shape
        preds = self.forward(x_seq.reshape(bsz * t_len, self.d_in)).view(bsz, t_len, self.d_out)
        diff = (preds - target_seq) ** 2
        loss = (diff * loss_mask.unsqueeze(-1)).sum() / loss_mask.sum().clamp(min=1.0)
        loss.backward()
        self.opt.step()
        return preds[:, -1, :].detach()

    def count_learnable_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def memory_audit(self, batch_size: int = 1, seq_len: int = 1) -> Dict[str, float]:
        return _adamw_memory_audit(self, batch_size, seq_len, self.d_expert * self.num_experts, bptt_unroll=False)

    def flops_per_sample(self) -> int:
        return (
            2 * (self.d_in * self.num_experts + self.num_experts * (self.d_in * self.d_expert + self.d_expert * self.d_out))
            + 4 * self.num_experts
        )

    def effective_synops(self) -> int:
        return self.d_in * self.num_experts + self.num_experts * (self.d_in * self.d_expert + self.d_expert * self.d_out)

    @torch.no_grad()
    def hidden_representation(self, x: torch.Tensor, context_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        _ = context_drive
        return torch.cat([F.relu(fc1(x)) for fc1 in self.experts_fc1], dim=-1)


class FastWeightsFiLMBaseline(nn.Module):
    """Real Outer-Product Fast Weights (Ba 2016 / Kozachkov 2023) + Learnable-Decay Signed FiLM + `AdamW`.

    Maintains BOTH:
      1. Associative outer-product fast-weight matrix `A(t) = lam * A(t-1) + eta_a * (h_norm h_norm^T)`
         (active on ALL suites including B3 when `d_ctx == 0`!), and
      2. Learnable-decay context EMA `ctx(t) = (1 - eta_c) * ctx(t-1) + eta_c * drv(t)` feeding signed FiLM
         `(1 + gamma(ctx)) * h + beta(ctx)` (using input magnitude summary when `d_ctx == 0` so zero dead params!).
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        d_ctx: int = 1,
        lr: float = 1e-2,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.d_out = int(d_out)
        self.d_ctx = int(d_ctx)
        self.eff_ctx = self.d_ctx if self.d_ctx > 0 else self.d_in
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.film_gamma = nn.Linear(self.eff_ctx, d_hidden)
        self.film_beta = nn.Linear(self.eff_ctx, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        # Learnable fast-weight decay, fast-weight rate, and context EMA rate
        self.eta_ctx_logit = nn.Parameter(torch.tensor(-2.6))  # sigmoid ~ 0.069
        self.lam_fast_logit = nn.Parameter(torch.tensor(1.8))  # sigmoid ~ 0.858
        self.eta_fast_logit = nn.Parameter(torch.tensor(-2.5))  # sigmoid ~ 0.076
        self.register_buffer("ctx_state", torch.zeros(1, self.eff_ctx), persistent=False)
        self.register_buffer("fast_A", torch.zeros(1, d_hidden, d_hidden), persistent=False)
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-3)

    def reset_state(self, batch_size: int = 1) -> None:
        dev, dtp = self.fc1.weight.device, self.fc1.weight.dtype
        self.ctx_state = torch.zeros(batch_size, self.eff_ctx, device=dev, dtype=dtp)
        self.fast_A = torch.zeros(batch_size, self.d_hidden, self.d_hidden, device=dev, dtype=dtp)

    def _step_core(
        self,
        x: torch.Tensor,
        ctx_prev: torch.Tensor,
        fast_prev: torch.Tensor,
        context_drive: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eta_c = torch.sigmoid(self.eta_ctx_logit)
        lam_a = torch.sigmoid(self.lam_fast_logit)
        eta_a = 0.25 * torch.sigmoid(self.eta_fast_logit)

        if self.d_ctx > 0:
            if context_drive is None:
                drv = x.new_zeros(x.shape[0], self.eff_ctx)
            else:
                drv = context_drive.to(device=x.device, dtype=x.dtype)
                if drv.ndim == 1:
                    drv = drv.unsqueeze(-1)
                if drv.shape[1] != self.eff_ctx:
                    drv = drv[:, : self.eff_ctx] if drv.shape[1] > self.eff_ctx else F.pad(drv, (0, self.eff_ctx - drv.shape[1]))
        else:
            # Active self-context from input magnitude summary when no external cue channel exists
            drv = x.abs()

        ctx_next = (1.0 - eta_c) * ctx_prev + eta_c * drv
        h_lin = self.fc1(x)
        gamma = torch.clamp(1.0 + self.film_gamma(ctx_next), min=-3.0, max=3.0)
        beta = self.film_beta(ctx_next)
        h_mod = F.relu(gamma * h_lin + beta)
        # Associative outer-product fast-weight retrieval: h_out = h_mod + 0.25 * (A @ h_mod)
        h_fast = h_mod + 0.25 * torch.bmm(fast_prev, h_mod.unsqueeze(-1)).squeeze(-1)
        h_norm = h_fast / (h_fast.norm(dim=-1, keepdim=True) + 1.0)
        fast_next = lam_a * fast_prev + eta_a * torch.bmm(h_norm.unsqueeze(-1), h_norm.unsqueeze(1))
        pred = torch.tanh(self.fc2(h_fast))
        return pred, ctx_next, fast_next

    def forward(self, x: torch.Tensor, context_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.ctx_state.shape[0] != x.shape[0]:
            self.reset_state(batch_size=x.shape[0])
        pred, ctx_next, fast_next = self._step_core(x, self.ctx_state.detach(), self.fast_A.detach(), context_drive)
        self.ctx_state = ctx_next.detach()
        self.fast_A = fast_next.detach()
        return pred

    @torch.no_grad()
    def predict(self, x: torch.Tensor, context_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.forward(x, context_drive=context_drive)

    def learn_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        context_drive: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.opt.zero_grad()
        pred = self.forward(x, context_drive=context_drive)
        loss = F.mse_loss(pred, target)
        loss.backward()
        self.opt.step()
        return pred.detach()

    def train_sequence_step(
        self,
        x_seq: torch.Tensor,
        target_final: torch.Tensor,
        context_seq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Full differentiable unroll through fast-weights `A(t)` & learnable context EMA `ctx(t)`."""
        bsz, t_len, _ = x_seq.shape
        dev, dtp = x_seq.device, x_seq.dtype
        ctx = torch.zeros(bsz, self.eff_ctx, device=dev, dtype=dtp)
        fast = torch.zeros(bsz, self.d_hidden, self.d_hidden, device=dev, dtype=dtp)
        self.opt.zero_grad()
        pred = x_seq.new_zeros(bsz, self.d_out)
        for t in range(t_len):
            c_t = None if context_seq is None else context_seq[:, t, :]
            pred, ctx, fast = self._step_core(x_seq[:, t, :], ctx, fast, c_t)
        loss = F.mse_loss(pred, target_final)
        loss.backward()
        self.opt.step()
        self.ctx_state = ctx.detach()
        self.fast_A = fast.detach()
        return pred.detach()

    def train_sequence_multi_step(
        self,
        x_seq: torch.Tensor,
        target_seq: torch.Tensor,
        loss_mask: torch.Tensor,
        context_seq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, t_len, _ = x_seq.shape
        dev, dtp = x_seq.device, x_seq.dtype
        ctx = torch.zeros(bsz, self.eff_ctx, device=dev, dtype=dtp)
        fast = torch.zeros(bsz, self.d_hidden, self.d_hidden, device=dev, dtype=dtp)
        self.opt.zero_grad()
        preds = []
        for t in range(t_len):
            c_t = None if context_seq is None else context_seq[:, t, :]
            pred, ctx, fast = self._step_core(x_seq[:, t, :], ctx, fast, c_t)
            preds.append(pred)
        pred_seq = torch.stack(preds, dim=1)
        diff = (pred_seq - target_seq) ** 2
        loss = (diff * loss_mask.unsqueeze(-1)).sum() / loss_mask.sum().clamp(min=1.0)
        loss.backward()
        self.opt.step()
        self.ctx_state = ctx.detach()
        self.fast_A = fast.detach()
        return pred_seq[:, -1, :].detach()

    def count_learnable_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def memory_audit(self, batch_size: int = 1, seq_len: int = 1) -> Dict[str, float]:
        # Outer-product fast-weight matrix A [B, H, H] + ctx_state [B, eff_ctx]
        extra = batch_size * (self.d_hidden * self.d_hidden + self.eff_ctx) * 4
        return _adamw_memory_audit(
            self, batch_size, seq_len, self.d_hidden + self.eff_ctx, bptt_unroll=(seq_len > 1), extra_state_bytes=extra
        )

    def flops_per_sample(self) -> int:
        return (
            2 * (self.d_in * self.d_hidden + 2 * self.eff_ctx * self.d_hidden + self.d_hidden * self.d_out)
            + 4 * self.d_hidden * self.d_hidden
        )

    def effective_synops(self) -> int:
        return (
            self.d_in * self.d_hidden
            + 2 * self.eff_ctx * self.d_hidden
            + self.d_hidden * self.d_out
            + self.d_hidden * self.d_hidden
        )

    @torch.no_grad()
    def hidden_representation(self, x: torch.Tensor, context_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz = x.shape[0]
        if self.ctx_state.shape[0] != bsz:
            self.reset_state(batch_size=bsz)
        eta_c = torch.sigmoid(self.eta_ctx_logit)
        if self.d_ctx > 0:
            if context_drive is None:
                drv = x.new_zeros(bsz, self.eff_ctx)
            else:
                drv = context_drive.to(device=x.device, dtype=x.dtype)
                if drv.ndim == 1:
                    drv = drv.unsqueeze(-1)
                if drv.shape[1] != self.eff_ctx:
                    drv = drv[:, : self.eff_ctx] if drv.shape[1] > self.eff_ctx else F.pad(drv, (0, self.eff_ctx - drv.shape[1]))
        else:
            drv = x.abs()
        ctx_next = (1.0 - eta_c) * self.ctx_state + eta_c * drv
        h_lin = self.fc1(x)
        gamma = torch.clamp(1.0 + self.film_gamma(ctx_next), min=-3.0, max=3.0)
        beta = self.film_beta(ctx_next)
        h_mod = F.relu(gamma * h_lin + beta)
        return h_mod + 0.25 * torch.bmm(self.fast_A, h_mod.unsqueeze(-1)).squeeze(-1)


class SmallGRUBaseline(nn.Module):
    """Equal-parameter `nn.GRU` + Linear readout trained with full BPTT + `AdamW` (strong recurrent upper bound)."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, d_ctx: int = 0, lr: float = 1e-2, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_ctx = int(d_ctx)
        self.d_hidden = int(d_hidden)
        self.d_out = int(d_out)
        self.gru = nn.GRU(d_in + d_ctx, d_hidden, batch_first=True)
        self.head = nn.Linear(d_hidden, d_out)
        self.register_buffer("h_state", torch.zeros(1, 1, d_hidden), persistent=False)
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-3)

    def reset_state(self, batch_size: int = 1) -> None:
        self.h_state = torch.zeros(
            1, batch_size, self.d_hidden, device=self.head.weight.device, dtype=self.head.weight.dtype
        )

    def _concat_in(self, x: torch.Tensor, context_drive: Optional[torch.Tensor]) -> torch.Tensor:
        if self.d_ctx == 0:
            return x
        if context_drive is None:
            zeros = x.new_zeros(*x.shape[:-1], self.d_ctx)
            return torch.cat([x, zeros], dim=-1)
        drv = context_drive.to(device=x.device, dtype=x.dtype)
        if drv.ndim == x.ndim - 1:
            drv = drv.unsqueeze(-1)
        if drv.shape[-1] == 1 and self.d_ctx > 1:
            drv = drv.expand(*x.shape[:-1], self.d_ctx)
        elif drv.shape[-1] > self.d_ctx:
            drv = drv[..., : self.d_ctx]
        return torch.cat([x, drv], dim=-1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, context_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.h_state.shape[1] != x.shape[0]:
            self.reset_state(batch_size=x.shape[0])
        inp = self._concat_in(x, context_drive).unsqueeze(1)
        out, h_next = self.gru(inp, self.h_state)
        self.h_state = h_next.detach()
        return torch.tanh(self.head(out[:, 0, :]))

    def learn_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        context_drive: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Online single-step update (resets state cleanly when `d_ctx == 0` so shuffled batches don't interfere)."""
        if self.d_ctx == 0 or self.h_state.shape[1] != x.shape[0]:
            self.reset_state(batch_size=x.shape[0])
        self.opt.zero_grad()
        inp = self._concat_in(x, context_drive).unsqueeze(1)
        out, h_next = self.gru(inp, self.h_state.detach())
        pred = torch.tanh(self.head(out[:, 0, :]))
        loss = F.mse_loss(pred, target)
        loss.backward()
        self.opt.step()
        self.h_state = h_next.detach()
        return pred.detach()

    def train_sequence_step(
        self,
        x_seq: torch.Tensor,
        target_final: torch.Tensor,
        context_seq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Full BPTT unroll over `seq_len` steps (requires `O(T * H)` activation tape)."""
        self.opt.zero_grad()
        inp = self._concat_in(x_seq, context_seq)
        out, _ = self.gru(inp)
        pred = torch.tanh(self.head(out[:, -1, :]))
        loss = F.mse_loss(pred, target_final)
        loss.backward()
        self.opt.step()
        return pred.detach()

    def train_sequence_multi_step(
        self,
        x_seq: torch.Tensor,
        target_seq: torch.Tensor,
        loss_mask: torch.Tensor,
        context_seq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Full BPTT unroll supervising all masked steps (gives `SmallGRU` full fair advantage on B1!)."""
        self.opt.zero_grad()
        inp = self._concat_in(x_seq, context_seq)
        out, _ = self.gru(inp)
        preds = torch.tanh(self.head(out))
        diff = (preds - target_seq) ** 2
        loss = (diff * loss_mask.unsqueeze(-1)).sum() / loss_mask.sum().clamp(min=1.0)
        loss.backward()
        self.opt.step()
        return preds[:, -1, :].detach()

    def count_learnable_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def memory_audit(self, batch_size: int = 1, seq_len: int = 1) -> Dict[str, float]:
        return _adamw_memory_audit(self, batch_size, seq_len, self.d_hidden, bptt_unroll=(seq_len > 1))

    def flops_per_sample(self) -> int:
        d_tot = self.d_in + self.d_ctx
        return 6 * (d_tot * self.d_hidden + self.d_hidden * self.d_hidden) + 2 * self.d_hidden * self.d_out


def _match_width(target_params: int, builder: Callable[[int], nn.Module], min_w: int = 2, max_w: int = 2048) -> int:
    """Binary-search monotonic hidden width closest to `target_params` (ensures <= 5% parity even at 10k-100k)."""
    lo, hi = min_w, max_w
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


class EPropRSNNBaseline(nn.Module):
    """Online O(1)-VRAM Recurrent Leaky-Integrator Network trained with e-prop (Bellec et al., Nat. Comm. 2020).

    Strictly ZERO BPTT: maintains local forward eligibility traces (`e_in`, `e_rec`, `e_b`) updated at each
    timestep with leak `alpha` and broadcasts output errors through fixed random feedback `B_fb` (broadcast
    alignment / random e-prop). Serves as the direct bio-plausible online RNN peer baseline on B1 & B2.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        d_ctx: int = 1,
        alpha: float = 0.90,
        lr: float = 1.5e-2,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_ctx = int(d_ctx)
        self.d_tot = self.d_in + self.d_ctx
        self.d_hidden = int(d_hidden)
        self.d_out = int(d_out)
        self.alpha = float(alpha)
        self.lr = float(lr)

        s_in = 1.0 / (self.d_tot ** 0.5)
        s_rec = 0.85 / (self.d_hidden ** 0.5)
        s_out = 1.0 / (self.d_hidden ** 0.5)
        self.W_in = nn.Parameter(torch.randn(self.d_hidden, self.d_tot) * s_in)
        self.W_rec = nn.Parameter(torch.randn(self.d_hidden, self.d_hidden) * s_rec)
        self.b_rec = nn.Parameter(torch.zeros(self.d_hidden))
        self.W_out = nn.Parameter(torch.randn(self.d_out, self.d_hidden) * s_out)
        self.b_out = nn.Parameter(torch.zeros(self.d_out))
        self.register_buffer("B_fb", torch.randn(self.d_hidden, self.d_out) * s_out)

        self.register_buffer("h_state", torch.zeros(1, self.d_hidden), persistent=False)
        self.register_buffer("e_in", torch.zeros(1, self.d_hidden, self.d_tot), persistent=False)
        self.register_buffer("e_rec", torch.zeros(1, self.d_hidden, self.d_hidden), persistent=False)
        self.register_buffer("e_b", torch.zeros(1, self.d_hidden), persistent=False)

    def reset_state(self, batch_size: int = 1) -> None:
        dev, dtp = self.W_in.device, self.W_in.dtype
        self.h_state = torch.zeros(batch_size, self.d_hidden, device=dev, dtype=dtp)
        self.e_in = torch.zeros(batch_size, self.d_hidden, self.d_tot, device=dev, dtype=dtp)
        self.e_rec = torch.zeros(batch_size, self.d_hidden, self.d_hidden, device=dev, dtype=dtp)
        self.e_b = torch.zeros(batch_size, self.d_hidden, device=dev, dtype=dtp)

    def _concat_in(self, x: torch.Tensor, context_drive: Optional[torch.Tensor]) -> torch.Tensor:
        if self.d_ctx == 0:
            return x
        if context_drive is None:
            return torch.cat([x, x.new_zeros(*x.shape[:-1], self.d_ctx)], dim=-1)
        drv = context_drive.to(device=x.device, dtype=x.dtype)
        if drv.ndim == x.ndim - 1:
            drv = drv.unsqueeze(-1)
        if drv.shape[-1] == 1 and self.d_ctx > 1:
            drv = drv.expand(*x.shape[:-1], self.d_ctx)
        elif drv.shape[-1] > self.d_ctx:
            drv = drv[..., : self.d_ctx]
        return torch.cat([x, drv], dim=-1)

    @torch.no_grad()
    def _step_eprop(self, x: torch.Tensor, context_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz = x.shape[0]
        if self.h_state.shape[0] != bsz:
            self.reset_state(batch_size=bsz)
        u = self._concat_in(x, context_drive)
        h_prev = self.h_state
        pre = F.linear(u, self.W_in, self.b_rec) + F.linear(h_prev, self.W_rec)
        act = torch.tanh(pre)
        psi_h = (1.0 - self.alpha) * (1.0 - act * act)
        h_next = self.alpha * h_prev + (1.0 - self.alpha) * act

        self.e_in = self.alpha * self.e_in + psi_h.unsqueeze(-1) * u.unsqueeze(1)
        self.e_rec = self.alpha * self.e_rec + psi_h.unsqueeze(-1) * h_prev.unsqueeze(1)
        self.e_b = self.alpha * self.e_b + psi_h
        self.h_state = h_next
        return torch.tanh(F.linear(h_next, self.W_out, self.b_out))

    @torch.no_grad()
    def predict(self, x: torch.Tensor, context_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self._step_eprop(x, context_drive=context_drive)

    @torch.no_grad()
    def _apply_local_error(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        err = (target - pred) * (1.0 - pred * pred)
        L_h = F.linear(err, self.B_fb)
        inv_b = 1.0 / float(pred.shape[0])
        d_wout = torch.einsum("bo,bh->oh", err, self.h_state) * inv_b
        d_bout = err.mean(dim=0)
        d_win = torch.einsum("bh,bhi->hi", L_h, self.e_in) * inv_b
        d_wrec = torch.einsum("bh,bhj->hj", L_h, self.e_rec) * inv_b
        d_brec = (L_h * self.e_b).mean(dim=0)
        self.W_out.add_(torch.clamp(d_wout, -1.0, 1.0), alpha=self.lr)
        self.b_out.add_(torch.clamp(d_bout, -1.0, 1.0), alpha=self.lr)
        self.W_in.add_(torch.clamp(d_win, -1.0, 1.0), alpha=self.lr)
        self.W_rec.add_(torch.clamp(d_wrec, -1.0, 1.0), alpha=self.lr)
        self.b_rec.add_(torch.clamp(d_brec, -1.0, 1.0), alpha=self.lr)

    @torch.no_grad()
    def learn_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        context_drive: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pred = self._step_eprop(x, context_drive=context_drive)
        self._apply_local_error(pred, target)
        return pred

    @torch.no_grad()
    def train_sequence_step(
        self,
        x_seq: torch.Tensor,
        target_final: torch.Tensor,
        context_seq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, t_len, _ = x_seq.shape
        self.reset_state(batch_size=bsz)
        pred = torch.zeros(bsz, self.d_out, device=x_seq.device, dtype=x_seq.dtype)
        for t in range(t_len):
            c_t = None if context_seq is None else context_seq[:, t, :]
            pred = self._step_eprop(x_seq[:, t, :], context_drive=c_t)
        self._apply_local_error(pred, target_final)
        return pred

    @torch.no_grad()
    def train_sequence_multi_step(
        self,
        x_seq: torch.Tensor,
        target_seq: torch.Tensor,
        loss_mask: torch.Tensor,
        context_seq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, t_len, _ = x_seq.shape
        self.reset_state(batch_size=bsz)
        pred = torch.zeros(bsz, self.d_out, device=x_seq.device, dtype=x_seq.dtype)
        for t in range(t_len):
            c_t = None if context_seq is None else context_seq[:, t, :]
            pred = self._step_eprop(x_seq[:, t, :], context_drive=c_t)
            if float(loss_mask[:, t].max().item()) > 0.0:
                m_t = loss_mask[:, t].unsqueeze(-1)
                self._apply_local_error(pred, pred + m_t * (target_seq[:, t, :] - pred))
        return pred

    def count_learnable_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def memory_audit(self, batch_size: int = 1, seq_len: int = 1) -> Dict[str, float]:
        _ = seq_len
        w_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        fb_bytes = self.B_fb.numel() * self.B_fb.element_size()
        state_bytes = batch_size * self.d_hidden * 4
        trace_bytes = batch_size * (self.d_hidden * self.d_tot + self.d_hidden * self.d_hidden + self.d_hidden) * 4
        return {
            "learnable_params": float(self.count_learnable_params()),
            "weights_kb": w_bytes / 1024.0,
            "opt_and_grad_kb": 0.0,
            "bptt_tape_kb": (fb_bytes + state_bytes + trace_bytes) / 1024.0,
            "infer_total_kb": (w_bytes + state_bytes) / 1024.0,
            "train_total_kb": (w_bytes + fb_bytes + state_bytes + trace_bytes) / 1024.0,
        }

    def flops_per_sample(self) -> int:
        return 2 * (self.d_tot * self.d_hidden + self.d_hidden * self.d_hidden + self.d_hidden * self.d_out) + 4 * self.d_hidden

    def effective_synops(self) -> int:
        return self.d_tot * self.d_hidden + self.d_hidden * self.d_hidden + self.d_hidden * self.d_out


class EWCMLPBaseline(nn.Module):
    """Online Diagonal-Fisher EWC 2-layer MLP (Kirkpatrick et al., PNAS 2017; Schwarz et al., ICML 2018)."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        lr: float = 1.5e-2,
        lambda_ewc: float = 25.0,
        fisher_decay: float = 0.985,
        anchor_ema: float = 0.005,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.d_in = int(d_in)
        self.d_hidden = int(d_hidden)
        self.d_out = int(d_out)
        self.lambda_ewc = float(lambda_ewc)
        self.fisher_decay = float(fisher_decay)
        self.anchor_ema = float(anchor_ema)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
        self._fisher: Dict[str, torch.Tensor] = {n: torch.zeros_like(p) for n, p in self.named_parameters()}
        self._anchor: Dict[str, torch.Tensor] = {n: p.detach().clone() for n, p in self.named_parameters()}

    def reset_state(self, batch_size: int = 1) -> None:
        _ = batch_size

    def forward(self, x: torch.Tensor, context_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        _ = context_drive
        return torch.tanh(self.fc2(F.relu(self.fc1(x))))

    @torch.no_grad()
    def predict(self, x: torch.Tensor, context_drive: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.forward(x, context_drive=context_drive)

    def learn_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        context_drive: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.opt.zero_grad()
        pred = self.forward(x, context_drive=context_drive)
        task_loss = F.mse_loss(pred, target)
        ewc_pen = pred.new_tensor(0.0)
        for name, p in self.named_parameters():
            f_p = self._fisher[name].to(device=p.device, dtype=p.dtype)
            a_p = self._anchor[name].to(device=p.device, dtype=p.dtype)
            ewc_pen = ewc_pen + (f_p * (p - a_p) ** 2).sum()
        total_loss = task_loss + 0.5 * self.lambda_ewc * ewc_pen
        total_loss.backward()
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.grad is not None:
                    g2 = p.grad.detach() ** 2
                    self._fisher[name] = self.fisher_decay * self._fisher[name].to(device=p.device) + (
                        1.0 - self.fisher_decay
                    ) * g2
        self.opt.step()
        with torch.no_grad():
            for name, p in self.named_parameters():
                self._anchor[name] = (1.0 - self.anchor_ema) * self._anchor[name].to(
                    device=p.device
                ) + self.anchor_ema * p.detach()
        return pred.detach()

    def count_learnable_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def memory_audit(self, batch_size: int = 1, seq_len: int = 1) -> Dict[str, float]:
        w_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        return _adamw_memory_audit(
            self, batch_size, seq_len, self.d_hidden, bptt_unroll=False, extra_state_bytes=2 * w_bytes
        )

    def flops_per_sample(self) -> int:
        return 2 * (self.d_in * self.d_hidden + self.d_hidden * self.d_out) + 2 * self.d_hidden

    def effective_synops(self) -> int:
        return self.d_in * self.d_hidden + self.d_hidden * self.d_out

    @torch.no_grad()
    def hidden_representation(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.fc1(x))

    @torch.no_grad()
    def dormant_unit_ratio(self, x: torch.Tensor, threshold: float = 0.01) -> float:
        h = self.hidden_representation(x)
        return float((h.abs().mean(dim=0) < threshold).float().mean())


def build_matched_baselines(
    d_in: int,
    d_out: int,
    target_params: int,
    d_ctx: int = 1,
    lr: float = 1.5e-2,
    seed: int = 0,
) -> Dict[str, nn.Module]:
    """Instantiate all 4 ML baselines parameter-matched strictly within <= 5% of `target_params`."""
    w_mlp = _match_width(target_params, lambda w: DenseMLPBaseline(d_in, w, d_out, lr=lr, seed=seed))
    w_moe = _match_width(target_params, lambda w: SoftMoEBaseline(d_in, w, d_out, num_experts=4, lr=lr, seed=seed))
    w_film = _match_width(
        target_params, lambda w: FastWeightsFiLMBaseline(d_in, w, d_out, d_ctx=d_ctx, lr=lr, seed=seed)
    )
    w_gru = _match_width(
        target_params, lambda w: SmallGRUBaseline(d_in, w, d_out, d_ctx=d_ctx, lr=lr, seed=seed)
    )
    return {
        "DenseMLP": DenseMLPBaseline(d_in, w_mlp, d_out, lr=lr, seed=seed),
        "SoftMoE": SoftMoEBaseline(d_in, w_moe, d_out, num_experts=4, lr=lr, seed=seed),
        "FastWeightsFiLM": FastWeightsFiLMBaseline(d_in, w_film, d_out, d_ctx=d_ctx, lr=lr, seed=seed),
        "SmallGRU": SmallGRUBaseline(d_in, w_gru, d_out, d_ctx=d_ctx, lr=lr, seed=seed),
    }


def build_extended_peer_baselines(
    d_in: int,
    d_out: int,
    target_params: int,
    d_ctx: int = 1,
    lr: float = 1.5e-2,
    seed: int = 0,
) -> Dict[str, nn.Module]:
    """Instantiate extended peer baselines (`DenseMLP_CtxAware`, `EPropRSNN`, `EWCMLP`) matched within <= 5%."""
    out: Dict[str, nn.Module] = {}
    if d_ctx > 0:
        w_ctx = _match_width(
            target_params, lambda w: DenseMLPBaseline(d_in, w, d_out, d_ctx=d_ctx, lr=lr, seed=seed)
        )
        out["DenseMLP_CtxAware"] = DenseMLPBaseline(d_in, w_ctx, d_out, d_ctx=d_ctx, lr=lr, seed=seed)
        w_ep = _match_width(
            target_params, lambda w: EPropRSNNBaseline(d_in, w, d_out, d_ctx=d_ctx, lr=lr, seed=seed)
        )
        out["EPropRSNN"] = EPropRSNNBaseline(d_in, w_ep, d_out, d_ctx=d_ctx, lr=lr, seed=seed)
    else:
        w_ewc = _match_width(target_params, lambda w: EWCMLPBaseline(d_in, w, d_out, lr=lr, seed=seed))
        out["EWCMLP"] = EWCMLPBaseline(d_in, w_ewc, d_out, lr=lr, seed=seed)
    return out
