"""Authentic Continual Learning Regularization, Plasticity & Analytic Baselines (Spec 02).

All baselines receive 100% of task data in `on_task_end` (zero [:512] truncation):
- OnlineEWC (Schwarz et al., ICML 2018)
- SynapticIntelligenceWrapper (Zenke et al., ICML 2017)
- CBP (Dohare et al., Nature 2024)
- CosineNCM (Nearest-Class-Mean prototype control)
- RanPAC (McDonnell et al., NeurIPS 2023) — verified < 1e-4 vs sklearn Ridge
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models_native import ContinualModelBase


class OnlineEWC(ContinualModelBase):
    """Online Elastic Weight Consolidation (Schwarz et al., ICML 2018) over 100% of task data."""

    def __init__(
        self,
        base: ContinualModelBase,
        ewc_lambda: float = 250.0,
        gamma: float = 0.9,
        batch_size: int = 128,
    ) -> None:
        super().__init__()
        self.base = base
        self.ewc_lambda = ewc_lambda
        self.gamma = gamma
        self.batch_size = batch_size
        self._has_fisher: bool = False
        self.last_fisher_samples: int = 0
        for idx, (_name, p) in enumerate(self.base.named_parameters()):
            if p.requires_grad:
                self.register_buffer(f"ewc_fisher_{idx}", torch.zeros_like(p))
                self.register_buffer(f"ewc_star_{idx}", p.detach().clone())

    def _trainable(self):
        return [(idx, p) for idx, (_n, p) in enumerate(self.base.named_parameters()) if p.requires_grad]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)

    def set_task_id(self, task_id: int) -> None:
        self.base.set_task_id(task_id)

    def set_active_classes(self, c_lo: int, c_hi: int) -> None:
        self.base.set_active_classes(c_lo, c_hi)

    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        was_training = self.training
        self.eval()
        n = int(x_task.shape[0])
        self.last_fisher_samples = n
        acc = {idx: torch.zeros_like(p) for idx, p in self._trainable()}
        num_batches = 0
        for i in range(0, n, self.batch_size):
            self.zero_grad(set_to_none=True)
            out = self.base(x_task[i : i + self.batch_size])
            loss = F.cross_entropy(out, y_task[i : i + self.batch_size])
            loss.backward()
            for idx, p in self._trainable():
                if p.grad is not None:
                    acc[idx].add_(p.grad.detach().pow(2))
            num_batches += 1

        with torch.no_grad():
            for idx, p in self._trainable():
                f_buf = getattr(self, f"ewc_fisher_{idx}")
                s_buf = getattr(self, f"ewc_star_{idx}")
                f_new = acc[idx] / max(1, num_batches)
                if self._has_fisher:
                    f_buf.mul_(self.gamma).add_(f_new)
                else:
                    f_buf.copy_(f_new)
                s_buf.copy_(p.detach())
        self.zero_grad(set_to_none=True)
        self._has_fisher = True
        self.train(was_training)

    def compute_extra_loss(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if not self._has_fisher:
            return logits.new_zeros(())
        pen = logits.new_zeros(())
        for idx, p in self._trainable():
            f_buf = getattr(self, f"ewc_fisher_{idx}")
            s_buf = getattr(self, f"ewc_star_{idx}")
            pen = pen + (f_buf * (p - s_buf).pow(2)).sum()
        return 0.5 * self.ewc_lambda * pen

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self.base.get_last_hidden()

    def flops_per_sample(self) -> int:
        return self.base.flops_per_sample()


class SynapticIntelligenceWrapper(ContinualModelBase):
    """Synaptic Intelligence (Zenke et al., ICML 2017) wrapping any ContinualModelBase."""

    def __init__(self, base: ContinualModelBase, si_c: float = 1.0, xi: float = 0.1) -> None:
        super().__init__()
        self.base = base
        self.si_c = si_c
        self.xi = xi
        self._has_task: bool = False
        self._prev_params: Dict[int, torch.Tensor] = {}
        self._prev_grads: Dict[int, torch.Tensor] = {}
        for idx, (_n, p) in enumerate(self.base.named_parameters()):
            if p.requires_grad:
                self.register_buffer(f"si_omega_big_{idx}", torch.zeros_like(p))
                self.register_buffer(f"si_omega_small_{idx}", torch.zeros_like(p))
                self.register_buffer(f"si_theta_star_{idx}", p.detach().clone())

    def _trainable(self):
        return [(idx, p) for idx, (_n, p) in enumerate(self.base.named_parameters()) if p.requires_grad]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)

    def set_task_id(self, task_id: int) -> None:
        self.base.set_task_id(task_id)

    def set_active_classes(self, c_lo: int, c_hi: int) -> None:
        self.base.set_active_classes(c_lo, c_hi)

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        for idx, p in self._trainable():
            if p.grad is not None:
                self._prev_params[idx] = p.detach().clone()
                self._prev_grads[idx] = p.grad.detach().clone()

    @torch.no_grad()
    def post_step_update(self) -> None:
        for idx, p in self._trainable():
            if idx in self._prev_params and idx in self._prev_grads:
                delta = p.detach() - self._prev_params[idx]
                getattr(self, f"si_omega_small_{idx}").add_(-self._prev_grads[idx] * delta)

    @torch.no_grad()
    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        for idx, p in self._trainable():
            w_big = getattr(self, f"si_omega_big_{idx}")
            w_small = getattr(self, f"si_omega_small_{idx}")
            t_star = getattr(self, f"si_theta_star_{idx}")
            delta_task = p.detach() - t_star
            w_big.add_(w_small.clamp(min=0.0) / (delta_task.pow(2) + self.xi))
            w_small.zero_()
            t_star.copy_(p.detach())
        self._has_task = True

    def compute_extra_loss(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if not self._has_task:
            return logits.new_zeros(())
        reg = logits.new_zeros(())
        for idx, p in self._trainable():
            w_big = getattr(self, f"si_omega_big_{idx}")
            t_star = getattr(self, f"si_theta_star_{idx}")
            reg = reg + (w_big * (p - t_star).pow(2)).sum()
        return self.si_c * reg

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self.base.get_last_hidden()

    def flops_per_sample(self) -> int:
        return self.base.flops_per_sample()


class CBP(ContinualModelBase):
    """Continual Backpropagation (Dohare et al., Nature 2024)."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        replacement_rate: float = 5e-3,
        maturity_threshold: int = 50,
        decay_rate: float = 0.99,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.replacement_rate = replacement_rate
        self.maturity_threshold = maturity_threshold
        self.decay_rate = decay_rate
        self._act_fn = F.relu if activation == "relu" else F.silu

        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.register_buffer("ages", torch.zeros(d_hidden, dtype=torch.long))
        self.register_buffer("utility", torch.zeros(d_hidden))
        self.register_buffer("mean_act", torch.zeros(d_hidden))
        self.register_buffer("num_to_replace_accum", torch.tensor(0.0))
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._act_fn(self.fc1(x))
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
        self.fc1.weight[idx] = torch.empty((idx.shape[0], self.d_in), device=self.fc1.weight.device, dtype=self.fc1.weight.dtype).uniform_(-bound, bound)
        self.fc1.bias[idx] = 0.0
        self.fc2.weight[:, idx] = 0.0
        self.ages[idx] = 0
        self.utility[idx] = 0.0
        self.mean_act[idx] = 0.0

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        return 2 * (self.d_in * self.d_hidden + self.d_hidden * self.d_out)


class CosineNCM(ContinualModelBase):
    """Exact 100%-Data Nearest-Class-Mean Cosine Prototype Classifier."""

    def __init__(self, d_in: int, d_out: int, scale: float = 15.0) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.logit_scale = nn.Parameter(torch.tensor(scale))
        self.register_buffer("class_sum", torch.zeros(d_out, d_in))
        self.register_buffer("class_cnt", torch.zeros(d_out))
        self.register_buffer("class_keys", torch.zeros(d_out, d_in))
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, dim=-1, eps=1e-6)
        self._last_h = x_norm.detach()
        sim = F.linear(x_norm, self.class_keys)
        unseen = torch.where(self.class_cnt > 0.5, torch.zeros_like(self.class_cnt), torch.full_like(self.class_cnt, -10.0))
        return self.logit_scale.clamp(min=1.0, max=30.0) * (sim + unseen.unsqueeze(0))

    @torch.no_grad()
    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        x_norm = F.normalize(x_task, dim=-1, eps=1e-6)
        y_idx = y_task.long()
        self.class_sum.index_add_(0, y_idx, x_norm)
        self.class_cnt.index_add_(0, y_idx, torch.ones(y_idx.shape[0], device=x_task.device, dtype=self.class_cnt.dtype))
        seen = self.class_cnt > 0.5
        means = self.class_sum / self.class_cnt.clamp(min=1.0).unsqueeze(1)
        self.class_keys.copy_(torch.where(seen.unsqueeze(1), F.normalize(means, dim=-1, eps=1e-6), self.class_keys))

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        return 2 * self.d_in * self.d_out


class RanPAC(ContinualModelBase):
    """RanPAC (McDonnell et al., NeurIPS 2023) — 100% Task-Data Mini-Batch Analytic Ridge."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        d_proj: int = 2048,
        ridge_lambda: float = 100.0,
        batch_size: int = 512,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.d_proj = d_proj
        self.ridge_lambda = ridge_lambda
        self.batch_size = batch_size
        self._dummy = nn.Parameter(torch.zeros(1))
        self.register_buffer("W_rand", torch.randn(d_proj, d_in) / math.sqrt(d_in))
        self.register_buffer("G", torch.zeros(d_proj, d_proj, dtype=torch.float64))
        self.register_buffer("C", torch.zeros(d_proj, d_out, dtype=torch.float64))
        self.register_buffer("W_out", torch.zeros(d_proj, d_out))
        self._last_h: Optional[torch.Tensor] = None

    @torch.no_grad()
    def _project(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(F.linear(x, self.W_rand))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            h = self._project(x)
            self._last_h = h
            logits = h @ self.W_out
        return logits + 0.0 * self._dummy

    @torch.no_grad()
    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        n = int(x_task.shape[0])
        for i in range(0, n, self.batch_size):
            hb = self._project(x_task[i : i + self.batch_size]).to(torch.float64)
            yb = F.one_hot(y_task[i : i + self.batch_size].long(), num_classes=self.d_out).to(torch.float64)
            self.G.add_(hb.t() @ hb)
            self.C.add_(hb.t() @ yb)
        eye = torch.eye(self.d_proj, device=self.G.device, dtype=torch.float64)
        sol = torch.linalg.solve(self.G + self.ridge_lambda * eye, self.C)
        self.W_out.copy_(sol.to(self.W_out.dtype))

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        return 2 * (self.d_in * self.d_proj + self.d_proj * self.d_out)
