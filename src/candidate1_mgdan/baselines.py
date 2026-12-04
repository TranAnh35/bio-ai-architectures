"""Parameter- and FLOP-matched baselines & Anti-Metaphor controls for Candidate 1 (MGDAN).

Models included:
1. DenseMLPBaseline: Standard SiLU MLP + AdamW (parameter-matched).
2. SwiGLUSnPBaseline: 2-layer SwiGLU MLP + Shrink-and-Perturb (Anti-Metaphor for dendrites + metabolic decay).
3. CBPBaseline: Standard MLP + Continual Backpropagation (Dohare et al., Nature 2024).
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContinualModelBase(nn.Module):
    """Unified interface for MGDAN and all Anti-Metaphor / SOTA CL baselines."""

    def post_backward_gate(self) -> None:
        pass

    def post_step_update(self) -> None:
        pass

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return None

    def memory_audit(self) -> Dict[str, int]:
        trainable = sum(p.numel() for p in self.parameters())
        buffers = sum(b.numel() for b in self.buffers())
        return {
            "main_weights": trainable,
            "aux_buffers": buffers,
            "total_trainable": trainable,
            "total_footprint_elements": trainable + buffers,
        }

    def flops_per_sample(self) -> int:
        raise NotImplementedError

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        """NeuroBench Effective SynOps (MACs weighted by empirical activation density)."""
        return 0.5 * float(self.flops_per_sample()) * (1.0 - 0.5 * act_sparsity)


class DenseMLPBaseline(ContinualModelBase):
    """Parameter-matched Dense SiLU MLP baseline."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        self._last_h = h.detach()
        return self.fc2(h)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        return 2 * (self.d_in * self.d_hidden + self.d_hidden * self.d_out)

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        return float(self.d_in * self.d_hidden) + float(self.d_hidden * self.d_out) * (1.0 - act_sparsity)


class SwiGLUSnPBaseline(ContinualModelBase):
    """Anti-Metaphor Baseline: Parameter-matched SwiGLU MLP + Shrink-and-Perturb."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        shrink: float = 1e-3,
        noise_std: float = 1e-3,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.shrink = shrink
        self.noise_std = noise_std
        self.w_val = nn.Linear(d_in, d_hidden)
        self.w_gate = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.w_gate(x)) * self.w_val(x)
        self._last_h = h.detach()
        return self.fc2(h)

    @torch.no_grad()
    def post_step_update(self) -> None:
        for p in self.parameters():
            if p.ndim >= 2:
                p.mul_(1.0 - self.shrink)
                p.add_(torch.randn_like(p) * self.noise_std)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        return 2 * (2 * self.d_in * self.d_hidden + self.d_hidden * self.d_out)

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        return float(2 * self.d_in * self.d_hidden) + float(self.d_hidden * self.d_out) * (1.0 - act_sparsity)


class CBPBaseline(ContinualModelBase):
    """Continual Backpropagation (Dohare et al., Nature 2024) on parameter-matched MLP."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        replacement_rate: float = 5e-3,
        maturity_threshold: int = 40,
        decay_rate: float = 0.99,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.replacement_rate = replacement_rate
        self.maturity_threshold = maturity_threshold
        self.decay_rate = decay_rate

        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)

        self.register_buffer("ages", torch.zeros(d_hidden, dtype=torch.long))
        self.register_buffer("utility", torch.zeros(d_hidden))
        self.register_buffer("mean_act", torch.zeros(d_hidden))
        self.register_buffer("num_to_replace_accum", torch.tensor(0.0))
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        self._last_h = h.detach()
        return self.fc2(h)

    @torch.no_grad()
    def post_step_update(self) -> None:
        if self._last_h is None:
            return
        self.ages.add_(1)
        batch_mean = self._last_h.mean(dim=0)
        self.mean_act.mul_(self.decay_rate).add_((1.0 - self.decay_rate) * batch_mean)

        out_mag = self.fc2.weight.abs().sum(dim=0)
        in_mag = self.fc1.weight.abs().sum(dim=1).clamp(min=1e-6)
        inst_util = (self._last_h - self.mean_act.unsqueeze(0)).abs().mean(dim=0) * (out_mag / in_mag)
        self.utility.mul_(self.decay_rate).add_((1.0 - self.decay_rate) * inst_util)

        eligible = self.ages > self.maturity_threshold
        num_eligible = int(eligible.sum().item())
        if num_eligible == 0:
            return

        self.num_to_replace_accum.add_(num_eligible * self.replacement_rate)
        n_replace = int(self.num_to_replace_accum.item())
        if n_replace <= 0:
            return
        self.num_to_replace_accum.sub_(n_replace)
        n_replace = min(n_replace, num_eligible)

        scores = torch.where(eligible, self.utility, torch.full_like(self.utility, 1e9))
        _, idx = torch.topk(scores, k=n_replace, largest=False)

        bound = 1.0 / math.sqrt(self.d_in)
        self.fc1.weight[idx].uniform_(-bound, bound)
        self.fc1.bias[idx].zero_()
        self.fc2.weight[:, idx].zero_()
        self.ages[idx] = 0
        self.utility[idx] = 0.0
        self.mean_act[idx] = 0.0

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        return 2 * (self.d_in * self.d_hidden + self.d_hidden * self.d_out)

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        return float(self.d_in * self.d_hidden) + float(self.d_hidden * self.d_out) * (1.0 - act_sparsity)


def match_mlp_hidden(target_params: int, d_in: int, d_out: int, is_swiglu: bool = False) -> int:
    """Solve hidden width H so baseline trainable params match target_params within ~1%."""
    if is_swiglu:
        denom = 2 * d_in + d_out + 2
    else:
        denom = d_in + d_out + 1
    return max(16, int(round((target_params - d_out) / denom)))
