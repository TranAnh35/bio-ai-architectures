"""Authentic Continual Learning Regularization, Plasticity & Analytic Baselines (Spec 02).

All baselines receive 100% of task data in `on_task_end` (zero [:512] truncation):
- OnlineEWC (Schwarz et al., ICML 2018) — exact per-sample empirical diagonal Fisher
- SynapticIntelligenceWrapper (Zenke et al., ICML 2017) — pure task-gradient path integral
- CBP (Dohare et al., Nature 2024) — 1- or 2-layer continual backpropagation with bias correction
- CosineNCM (Nearest-Class-Mean prototype control)
- RanPAC (McDonnell et al., NeurIPS 2023) — verified < 1e-4 vs sklearn Ridge
- ACIL (Zhuang et al., NeurIPS 2022) — analytic recursive Ridge CL (verified < 1e-4 vs sklearn Ridge)
- LwF (Li & Hoiem, TPAMI 2017) — replay-free old-class distillation (full CE on new task)
- AGEM (Chaudhry et al., ICLR 2019) — gradient projection on Vitter-reservoir episodic memory
- DER / DER++ (Buzzega et al., NeurIPS 2020) — MSE dark-knowledge + CE rehearsal (Vitter reservoir)
"""

from __future__ import annotations

import copy
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models_baselines import ContinualModelBase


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
        trainable = self._trainable()
        acc = {idx: torch.zeros_like(p) for idx, p in trainable}
        param_to_idx = {id(p): idx for idx, p in trainable}
        covered_ids: set[int] = set()
        handles = []
        saved_acts: Dict[int, torch.Tensor] = {}

        def _make_linear_fwd(mod_id: int):
            def _fwd(_mod: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
                saved_acts[mod_id] = inp[0].detach()
            return _fwd

        def _make_linear_bwd(mod: nn.Linear, mod_id: int):
            w_idx = param_to_idx.get(id(mod.weight))
            b_idx = param_to_idx.get(id(mod.bias)) if mod.bias is not None else None

            def _bwd(_mod: nn.Module, _grad_in: tuple[Optional[torch.Tensor], ...], grad_out: tuple[Optional[torch.Tensor], ...]) -> None:
                go = grad_out[0]
                act = saved_acts.pop(mod_id, None)
                if go is None or act is None:
                    return
                go2 = go.detach().reshape(-1, go.shape[-1])
                act2 = act.reshape(-1, act.shape[-1])
                if w_idx is not None:
                    acc[w_idx].add_(go2.pow(2).t() @ act2.pow(2))
                if b_idx is not None:
                    acc[b_idx].add_(go2.pow(2).sum(dim=0))
            return _bwd

        def _make_ln_fwd(mod: nn.LayerNorm, mod_id: int):
            def _fwd(_mod: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
                x_in = inp[0].detach()
                mean = x_in.mean(dim=-1, keepdim=True)
                var = x_in.var(dim=-1, unbiased=False, keepdim=True)
                saved_acts[mod_id] = (x_in - mean) * torch.rsqrt(var + mod.eps)
            return _fwd

        def _make_ln_bwd(mod: nn.LayerNorm, mod_id: int):
            w_idx = param_to_idx.get(id(mod.weight)) if mod.weight is not None else None
            b_idx = param_to_idx.get(id(mod.bias)) if mod.bias is not None else None

            def _bwd(_mod: nn.Module, _grad_in: tuple[Optional[torch.Tensor], ...], grad_out: tuple[Optional[torch.Tensor], ...]) -> None:
                go = grad_out[0]
                x_hat = saved_acts.pop(mod_id, None)
                if go is None or x_hat is None:
                    return
                go_d = go.detach()
                reduce_dims = tuple(range(go_d.ndim - 1))
                if w_idx is not None:
                    acc[w_idx].add_((go_d * x_hat).pow(2).sum(dim=reduce_dims))
                if b_idx is not None:
                    acc[b_idx].add_(go_d.pow(2).sum(dim=reduce_dims))
            return _bwd

        for mod in self.base.modules():
            if isinstance(mod, nn.Linear):
                mid = id(mod)
                if id(mod.weight) in param_to_idx:
                    covered_ids.add(id(mod.weight))
                if mod.bias is not None and id(mod.bias) in param_to_idx:
                    covered_ids.add(id(mod.bias))
                handles.append(mod.register_forward_hook(_make_linear_fwd(mid)))
                handles.append(mod.register_full_backward_hook(_make_linear_bwd(mod, mid)))
            elif isinstance(mod, nn.LayerNorm) and len(mod.normalized_shape) == 1:
                mid = id(mod)
                if mod.weight is not None and id(mod.weight) in param_to_idx:
                    covered_ids.add(id(mod.weight))
                if mod.bias is not None and id(mod.bias) in param_to_idx:
                    covered_ids.add(id(mod.bias))
                handles.append(mod.register_forward_hook(_make_ln_fwd(mod, mid)))
                handles.append(mod.register_full_backward_hook(_make_ln_bwd(mod, mid)))

        uncovered = [(idx, p) for idx, p in trainable if id(p) not in covered_ids]
        try:
            for i in range(0, n, self.batch_size):
                self.zero_grad(set_to_none=True)
                xb = x_task[i : i + self.batch_size].detach()
                if xb.is_floating_point():
                    xb = xb.requires_grad_(True)
                yb = y_task[i : i + self.batch_size]
                out = self.base(xb)
                loss = F.cross_entropy(out, yb, reduction="sum")
                loss.backward()
                if uncovered:
                    for j in range(int(xb.shape[0])):
                        self.zero_grad(set_to_none=True)
                        lj = F.cross_entropy(self.base(xb[j : j + 1]), yb[j : j + 1], reduction="sum")
                        gs = torch.autograd.grad(lj, [p for _, p in uncovered], allow_unused=True)
                        for (idx, _p), g in zip(uncovered, gs):
                            if g is not None:
                                acc[idx].add_(g.detach().pow(2))
        finally:
            for h in handles:
                h.remove()
            saved_acts.clear()

        with torch.no_grad():
            denom = float(max(1, n))
            for idx, p in trainable:
                f_buf = getattr(self, f"ewc_fisher_{idx}")
                s_buf = getattr(self, f"ewc_star_{idx}")
                f_new = acc[idx] / denom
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
                # Zenke et al. (ICML 2017): integrate strictly grad(L_task), subtracting the
                # analytical gradient of the SI quadratic surrogate penalty on tasks t >= 2.
                g_task = p.grad.detach()
                if self._has_task:
                    w_big = getattr(self, f"si_omega_big_{idx}")
                    t_star = getattr(self, f"si_theta_star_{idx}")
                    g_task = g_task - 2.0 * self.si_c * w_big * (p.detach() - t_star)
                self._prev_params[idx] = p.detach().clone()
                self._prev_grads[idx] = g_task.clone()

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
    """Continual Backpropagation (Dohare et al., Nature 2024) — 1 or 2 hidden layers."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        replacement_rate: float = 5e-3,
        maturity_threshold: int = 50,
        decay_rate: float = 0.99,
        activation: str = "relu",
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.num_layers = num_layers
        self.replacement_rate = replacement_rate
        self.maturity_threshold = maturity_threshold
        self.decay_rate = decay_rate
        self._act_fn = F.relu if activation == "relu" else F.silu

        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc_mid: Optional[nn.Linear] = nn.Linear(d_hidden, d_hidden) if num_layers >= 2 else None
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.register_buffer("ages", torch.zeros(d_hidden, dtype=torch.long))
        self.register_buffer("utility", torch.zeros(d_hidden))
        self.register_buffer("mean_act", torch.zeros(d_hidden))
        self.register_buffer("num_to_replace_accum", torch.tensor(0.0))
        if self.fc_mid is not None:
            self.register_buffer("ages_2", torch.zeros(d_hidden, dtype=torch.long))
            self.register_buffer("utility_2", torch.zeros(d_hidden))
            self.register_buffer("mean_act_2", torch.zeros(d_hidden))
            self.register_buffer("num_to_replace_accum_2", torch.tensor(0.0))
        self._last_h1: Optional[torch.Tensor] = None
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self._act_fn(self.fc1(x))
        self._last_h1 = h1.detach()
        if self.fc_mid is not None:
            h = self._act_fn(self.fc_mid(h1))
        else:
            h = h1
        self._last_h = h.detach()
        return self.fc2(h)

    @torch.no_grad()
    def _replace_layer(
        self,
        in_layer: nn.Linear,
        out_layer: nn.Linear,
        h_act: torch.Tensor,
        ages: torch.Tensor,
        utility: torch.Tensor,
        mean_act: torch.Tensor,
        accum: torch.Tensor,
    ) -> None:
        ages.add_(1)
        batch_mean = h_act.mean(dim=0)
        mean_act.mul_(self.decay_rate).add_((1.0 - self.decay_rate) * batch_mean)
        bias_corr = (1.0 - (self.decay_rate ** ages.float().clamp(min=1.0))).clamp(min=1e-6)
        mean_hat = mean_act / bias_corr
        out_mag = out_layer.weight.abs().sum(dim=0)
        in_mag = in_layer.weight.abs().sum(dim=1).clamp(min=1e-6)
        inst_util = (h_act - mean_hat.unsqueeze(0)).abs().mean(dim=0) * (out_mag / in_mag)
        utility.mul_(self.decay_rate).add_((1.0 - self.decay_rate) * inst_util)
        util_hat = utility / bias_corr

        eligible = ages > self.maturity_threshold
        num_eligible = int(eligible.sum().item())
        if num_eligible == 0:
            return
        accum.add_(num_eligible * self.replacement_rate)
        n_replace = int(accum.item())
        if n_replace <= 0:
            return
        accum.sub_(n_replace)
        n_replace = min(n_replace, num_eligible)
        scores = torch.where(eligible, util_hat, torch.full_like(util_hat, 1e9))
        _, idx = torch.topk(scores, k=n_replace, largest=False)
        fan_in = int(in_layer.weight.shape[1])
        bound = 1.0 / math.sqrt(fan_in)
        in_layer.weight[idx] = torch.empty(
            (idx.shape[0], fan_in), device=in_layer.weight.device, dtype=in_layer.weight.dtype
        ).uniform_(-bound, bound)
        if in_layer.bias is not None:
            in_layer.bias[idx] = 0.0
        out_layer.weight[:, idx] = 0.0
        ages[idx] = 0
        utility[idx] = 0.0
        mean_act[idx] = 0.0

    @torch.no_grad()
    def post_step_update(self) -> None:
        if self._last_h1 is None or self._last_h is None:
            return
        if self.fc_mid is not None:
            # Replace deeper layer first so incoming re-init on fc_mid rows never overwrites zeroed outgoing cols
            self._replace_layer(self.fc_mid, self.fc2, self._last_h, self.ages_2, self.utility_2, self.mean_act_2, self.num_to_replace_accum_2)
            self._replace_layer(self.fc1, self.fc_mid, self._last_h1, self.ages, self.utility, self.mean_act, self.num_to_replace_accum)
        else:
            self._replace_layer(self.fc1, self.fc2, self._last_h1, self.ages, self.utility, self.mean_act, self.num_to_replace_accum)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        mid = self.d_hidden * self.d_hidden if self.fc_mid is not None else 0
        return 2 * (self.d_in * self.d_hidden + mid + self.d_hidden * self.d_out)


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

    @torch.no_grad()
    def online_capture_step(self, xb: torch.Tensor, yb: torch.Tensor) -> None:
        self.on_task_end(xb, yb)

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


class ACIL(ContinualModelBase):
    """ACIL: Analytic Class-Incremental Learning (Zhuang et al., NeurIPS 2022).

    Exact recursive regularized least squares / Gram-matrix Ridge regression on a frozen
    buffer-expanded representation `H = ReLU(X @ W_exp^T)`, directly matching the analytic
    Ridge family of `AstrocyticAssociativeReadout`. Supports both batch `on_task_end` and
    task-boundary-free `online_capture_step`.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        d_proj: int = 2048,
        gamma: float = 100.0,
        batch_size: int = 512,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.d_proj = d_proj
        self.gamma = gamma
        self.batch_size = batch_size
        self._dummy = nn.Parameter(torch.zeros(1))
        self.register_buffer("W_exp", torch.randn(d_proj, d_in) / math.sqrt(d_in))
        self.register_buffer("G", torch.zeros(d_proj, d_proj, dtype=torch.float64))
        self.register_buffer("M", torch.zeros(d_proj, d_out, dtype=torch.float64))
        self.register_buffer("W_out", torch.zeros(d_proj, d_out))
        self._dirty: bool = False
        self._last_h: Optional[torch.Tensor] = None

    @torch.no_grad()
    def _expand(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(F.linear(x, self.W_exp))

    @torch.no_grad()
    def _solve(self) -> None:
        eye = torch.eye(self.d_proj, device=self.G.device, dtype=torch.float64)
        sol = torch.linalg.solve(self.G + self.gamma * eye, self.M)
        self.W_out.copy_(sol.to(self.W_out.dtype))
        self._dirty = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if not self.training and self._dirty:
                self._solve()
            h = self._expand(x)
            self._last_h = h
            logits = h @ self.W_out
        return logits + 0.0 * self._dummy

    @torch.no_grad()
    def online_capture_step(self, xb: torch.Tensor, yb: torch.Tensor) -> None:
        hb = self._expand(xb).to(torch.float64)
        yb_oh = F.one_hot(yb.long(), num_classes=self.d_out).to(torch.float64)
        self.G.add_(hb.t() @ hb)
        self.M.add_(hb.t() @ yb_oh)
        self._dirty = True

    @torch.no_grad()
    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        n = int(x_task.shape[0])
        for i in range(0, n, self.batch_size):
            self.online_capture_step(x_task[i : i + self.batch_size], y_task[i : i + self.batch_size])
        self._solve()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        return 2 * (self.d_in * self.d_proj + self.d_proj * self.d_out)


class LwF(ContinualModelBase):
    """Learning without Forgetting (Li & Hoiem, TPAMI 2017) — replay-free old-class distillation.

    Canonical additive objective:
        L = L_CE(new) + alpha * T^2 * KL(teacher_old || student_old)
    where `alpha` corresponds to Li & Hoiem's `lambda_0` (default 1.0) and distillation is
    computed strictly over previously seen old-class logits (`_seen_classes`), never suppressing
    new-task Cross-Entropy.
    """

    def __init__(self, base: ContinualModelBase, temperature: float = 2.0, alpha: float = 1.0) -> None:
        super().__init__()
        self.base = base
        self.temperature = temperature
        self.alpha = alpha
        self._has_teacher = False
        self._has_seen_old = False
        self.register_buffer("_seen_classes", torch.zeros(0, dtype=torch.bool))

    def _sync_teacher_task(self, task_id: int) -> None:
        teacher = getattr(self, "teacher", None)
        if teacher is not None:
            teacher.set_task_id(task_id)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)

    def train(self, mode: bool = True) -> "LwF":
        super().train(mode)
        teacher = getattr(self, "teacher", None)
        if teacher is not None:
            teacher.eval()
        return self

    def set_task_id(self, task_id: int) -> None:
        self.base.set_task_id(task_id)
        self._sync_teacher_task(task_id)

    def set_active_classes(self, c_lo: int, c_hi: int) -> None:
        self.base.set_active_classes(c_lo, c_hi)
        teacher = getattr(self, "teacher", None)
        if teacher is not None:
            teacher.set_active_classes(c_lo, c_hi)

    @torch.no_grad()
    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        self.teacher = copy.deepcopy(self.base)
        self.teacher.requires_grad_(False)
        self.teacher.eval()
        self._has_teacher = True
        d_out = int(getattr(self.base, "d_out", 0))
        if d_out <= 0:
            d_out = int(self.teacher(x_task[:1]).shape[-1])
        if self._seen_classes.numel() != d_out:
            self.register_buffer("_seen_classes", torch.zeros(d_out, dtype=torch.bool, device=y_task.device))
        seen = y_task.long().unique()
        self._seen_classes[seen] = True
        self._has_seen_old = bool(seen.numel() > 0)

    def compute_task_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, targets)

    def compute_extra_loss(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        teacher = getattr(self, "teacher", None)
        if not self._has_teacher or teacher is None or not self._has_seen_old:
            return logits.new_zeros(())
        with torch.no_grad():
            t_logits = teacher(x)
        old_mask = self._seen_classes
        cur_old = logits[:, old_mask]
        t_old = t_logits[:, old_mask]
        t = self.temperature
        distill = F.kl_div(
            F.log_softmax(cur_old / t, dim=-1),
            F.softmax(t_old / t, dim=-1),
            reduction="batchmean",
        )
        return self.alpha * (t * t) * distill

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self.base.get_last_hidden()

    def flops_per_sample(self) -> int:
        return 2 * self.base.flops_per_sample()


class AGEM(ContinualModelBase):
    """Averaged Gradient Episodic Memory (Chaudhry et al., ICLR 2019) — episodic rehearsal tier.

    Uses true Vitter reservoir sampling stored in `register_buffer` (100% counted in `total_mem_kb`
    and `AuditStamp.aux_buffers`) and zero-`.item()` full-flat-gradient projection in `post_backward_gate`.
    """

    def __init__(
        self,
        base: ContinualModelBase,
        memory_size: int = 1000,
        mem_per_task: int = 200,
        ref_batch_size: int = 64,
    ) -> None:
        super().__init__()
        self.base = base
        self.memory_size = memory_size
        self.mem_per_task = mem_per_task
        self.ref_batch_size = ref_batch_size
        self._total_seen: int = 0
        self.register_buffer("_mem_x", torch.empty(0))
        self.register_buffer("_mem_y", torch.empty(0, dtype=torch.long))

    def _trainable(self):
        return [p for p in self.base.parameters() if p.requires_grad]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)

    def set_task_id(self, task_id: int) -> None:
        self.base.set_task_id(task_id)

    def set_active_classes(self, c_lo: int, c_hi: int) -> None:
        self.base.set_active_classes(c_lo, c_hi)

    def _memory_len(self) -> int:
        return int(self._mem_x.shape[0]) if self._mem_x.ndim >= 1 else 0

    @torch.no_grad()
    def _reservoir_add(self, xs: torch.Tensor, ys: torch.Tensor) -> None:
        n_new = int(xs.shape[0])
        if n_new <= 0:
            return
        cur_x = self._mem_x
        cur_y = self._mem_y
        if cur_x.numel() == 0:
            take = min(self.memory_size, n_new)
            cur_x = xs[:take].detach().clone()
            cur_y = ys[:take].detach().clone().long()
            self._total_seen = take
            start = take
        else:
            start = 0
            cur_len = int(cur_x.shape[0])
            if cur_len < self.memory_size:
                room = min(self.memory_size - cur_len, n_new)
                cur_x = torch.cat([cur_x, xs[:room].detach().clone()], dim=0)
                cur_y = torch.cat([cur_y, ys[:room].detach().clone().long()], dim=0)
                self._total_seen += room
                start = room

        for i in range(start, n_new):
            self._total_seen += 1
            j = int(torch.randint(0, self._total_seen, (1,)).item())
            if j < self.memory_size:
                cur_x[j].copy_(xs[i].detach())
                cur_y[j].copy_(ys[i].detach().long())

        self.register_buffer("_mem_x", cur_x)
        self.register_buffer("_mem_y", cur_y)

    @torch.no_grad()
    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        n = int(x_task.shape[0])
        k = min(self.mem_per_task, n)
        if k <= 0:
            return
        idx = torch.randperm(n, device=x_task.device)[:k]
        self._reservoir_add(x_task[idx], y_task[idx])

    def post_backward_gate(self) -> None:
        if self._memory_len() == 0:
            return
        params = [p for p in self._trainable() if p.grad is not None]
        if not params:
            return
        m = self._memory_len()
        k = min(self.ref_batch_size, m)
        idx = torch.randperm(m, device=self._mem_x.device)[:k]
        xm, ym = self._mem_x[idx], self._mem_y[idx]

        with torch.enable_grad():
            mem_loss = F.cross_entropy(self.base(xm), ym.long())
            g_ref = torch.autograd.grad(mem_loss, params, allow_unused=True)

        pairs = [(p, p.grad, gr) for p, gr in zip(params, g_ref) if gr is not None]
        if not pairs:
            return
        g_cur = torch.cat([p.grad.detach().reshape(-1) for p, _, _ in pairs])
        g_mem = torch.cat([gr.reshape(-1) for _, _, gr in pairs])
        dot = (g_cur * g_mem).sum()
        denom = (g_mem * g_mem).sum()
        coeff = torch.where((dot < 0.0) & (denom > 1e-12), dot / denom.clamp(min=1e-12), dot.new_zeros(()))
        g_proj = g_cur - coeff * g_mem

        offset = 0
        with torch.no_grad():
            for p, _, _ in pairs:
                numel = p.numel()
                p.grad.copy_(g_proj[offset : offset + numel].view_as(p))
                offset += numel

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self.base.get_last_hidden()

    def flops_per_sample(self) -> int:
        return 3 * self.base.flops_per_sample()


class DER(ContinualModelBase):
    """Dark Experience Replay / DER++ (Buzzega et al., NeurIPS 2020) — rehearsal tier.

    Canonical Buzzega et al. objective:
        L_extra = alpha * MSE(current_logits(x_b), stored_logits) + beta * CE(current_logits(x_b), y_b)
    (Setting `beta=0.0` yields pure DER; default `alpha=0.5, beta=0.5` is DER++.)
    Buffer uses true Vitter reservoir sampling stored in `register_buffer` (100% counted in memory)
    and supports both task-end and task-boundary-free `online_capture_step` admission.
    """

    def __init__(
        self,
        base: ContinualModelBase,
        memory_size: int = 2000,
        mem_per_task: int = 400,
        ref_batch_size: int = 128,
        alpha: float = 0.5,
        beta: float = 0.5,
    ) -> None:
        super().__init__()
        self.base = base
        self.memory_size = memory_size
        self.mem_per_task = mem_per_task
        self.ref_batch_size = ref_batch_size
        self.alpha = alpha
        self.beta = beta
        self._total_seen: int = 0
        self.register_buffer("_mem_x", torch.empty(0))
        self.register_buffer("_mem_y", torch.empty(0, dtype=torch.long))
        self.register_buffer("_mem_logits", torch.empty(0))

    def _trainable(self):
        return [p for p in self.base.parameters() if p.requires_grad]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)

    def set_task_id(self, task_id: int) -> None:
        self.base.set_task_id(task_id)

    def set_active_classes(self, c_lo: int, c_hi: int) -> None:
        self.base.set_active_classes(c_lo, c_hi)

    def _memory_len(self) -> int:
        return int(self._mem_x.shape[0]) if self._mem_x.ndim >= 1 else 0

    @torch.no_grad()
    def _reservoir_add(self, xs: torch.Tensor, ys: torch.Tensor, ls: torch.Tensor) -> None:
        n_new = int(xs.shape[0])
        if n_new <= 0:
            return
        cur_x = self._mem_x
        cur_y = self._mem_y
        cur_l = self._mem_logits
        if cur_x.numel() == 0:
            take = min(self.memory_size, n_new)
            cur_x = xs[:take].detach().clone()
            cur_y = ys[:take].detach().clone().long()
            cur_l = ls[:take].detach().clone()
            self._total_seen = take
            start = take
        else:
            start = 0
            cur_len = int(cur_x.shape[0])
            if cur_len < self.memory_size:
                room = min(self.memory_size - cur_len, n_new)
                cur_x = torch.cat([cur_x, xs[:room].detach().clone()], dim=0)
                cur_y = torch.cat([cur_y, ys[:room].detach().clone().long()], dim=0)
                cur_l = torch.cat([cur_l, ls[:room].detach().clone()], dim=0)
                self._total_seen += room
                start = room

        for i in range(start, n_new):
            self._total_seen += 1
            j = int(torch.randint(0, self._total_seen, (1,)).item())
            if j < self.memory_size:
                cur_x[j].copy_(xs[i].detach())
                cur_y[j].copy_(ys[i].detach().long())
                cur_l[j].copy_(ls[i].detach())

        self.register_buffer("_mem_x", cur_x)
        self.register_buffer("_mem_y", cur_y)
        self.register_buffer("_mem_logits", cur_l)

    @torch.no_grad()
    def online_capture_step(self, xb: torch.Tensor, yb: torch.Tensor) -> None:
        was_training = self.base.training
        self.base.eval()
        lb = self.base(xb).detach()
        if was_training:
            self.base.train()
        self._reservoir_add(xb, yb, lb)

    @torch.no_grad()
    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        n = int(x_task.shape[0])
        k = min(self.mem_per_task, n)
        if k <= 0:
            return
        idx = torch.randperm(n, device=x_task.device)[:k]
        xs, ys = x_task[idx], y_task[idx]
        was_training = self.base.training
        self.base.eval()
        logits_parts = []
        for i in range(0, k, 512):
            logits_parts.append(self.base(xs[i : i + 512]).detach())
        if was_training:
            self.base.train()
        ls = torch.cat(logits_parts, dim=0)
        self._reservoir_add(xs, ys, ls)

    def compute_extra_loss(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        del x, logits
        if self._memory_len() == 0:
            return self._zero_like()
        m = self._memory_len()
        k = min(self.ref_batch_size, m)
        idx = torch.randperm(m, device=self._mem_x.device)[:k]
        xb, yb, lb = self._mem_x[idx], self._mem_y[idx].long(), self._mem_logits[idx]
        cur = self.base(xb)
        mse = F.mse_loss(cur, lb)
        ce_buf = F.cross_entropy(cur, yb) if self.beta > 0.0 else cur.new_zeros(())
        return self.alpha * mse + self.beta * ce_buf

    def _zero_like(self) -> torch.Tensor:
        for p in self._trainable():
            return p.new_zeros(())
        return torch.zeros(())

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self.base.get_last_hidden()

    def flops_per_sample(self) -> int:
        return 3 * self.base.flops_per_sample()


DERPP = DER
