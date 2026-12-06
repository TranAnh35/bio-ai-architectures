"""Parameter- and FLOP-matched baselines & SOTA Continual Learning controls for Candidate 1 (MGDAN).

Models included:
1. DenseMLPBaseline: Standard SiLU MLP + AdamW (lower bound).
2. SwiGLUSnPBaseline: 2-layer SwiGLU MLP + Shrink-and-Perturb (Anti-Metaphor for dendrites + metabolic decay).
3. CBPBaseline: Continual Backpropagation (Dohare et al., Nature 2024 — SOTA Plasticity).
4. OnlineEWCBaseline: Online Elastic Weight Consolidation (Schwarz et al., 2018 — SOTA Regularization CL).
5. LwFBaseline: Learning without Forgetting (Li & Hoiem, 2017 — SOTA Replay-Free Distillation CL).
6. AGMPBaseline: Astrocyte-Gated Metabolic Plasticity ANN (2026 neuron-level slow-gate CL).
7. CosineNCMBaseline: Nearest-Class-Mean EMA Prototype Classifier (critical Anti-Metaphor for Substrate 2 keys).
8. ConvStem & DeepContinualNet: Shared 3-block GroupNorm ConvStem for from-scratch Split CIFAR-100.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContinualModelBase(nn.Module):
    """Unified interface for MGDAN and all Anti-Metaphor / SOTA CL baselines."""

    def compute_extra_loss(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Optional regularization / distillation loss (used by Online EWC and LwF)."""
        return logits.new_zeros(())

    def post_backward_gate(self) -> None:
        pass

    def post_step_update(self) -> None:
        pass

    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        """Optional task-boundary consolidation hook (used ONLY by boundary-aware baselines like EWC/LwF;
        MGDAN never implements or uses this oracle!)."""
        pass

    def set_active_classes(self, c_lo: int, c_hi: int) -> None:
        """Optional hook for class-masked training baselines (e.g. L2P CVPR 2022); no-op for MGDAN."""
        pass

    def set_task_id(self, task_id: int) -> None:
        """Optional hook for Task-ID oracle upper-bound baselines (e.g. XdG PNAS 2018); no-op for MGDAN."""
        pass

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return None

    def get_syncytium_load(self) -> float:
        return 0.0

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
    """Parameter-matched Dense SiLU/ReLU MLP baseline."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, activation: str = "silu") -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self._act_fn = F.relu if activation == "relu" else F.silu
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._act_fn(self.fc1(x))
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
        activation: str = "silu",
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


class OnlineEWCBaseline(DenseMLPBaseline):
    """Online Elastic Weight Consolidation (Schwarz et al., 2018).

    Note: Receives explicit task-boundary signal via on_task_end() (stronger privilege than MGDAN),
    and stores full diagonal Fisher + anchor weights as buffers (counted transparently in VRAM audit).
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        ewc_lambda: float = 400.0,
        gamma: float = 0.9,
        fisher_samples: int = 512,
    ) -> None:
        super().__init__(d_in, d_hidden, d_out)
        self.ewc_lambda = ewc_lambda
        self.gamma = gamma
        self.fisher_samples = fisher_samples
        self._has_fisher: bool = False
        for name, p in self.named_parameters():
            safe = name.replace(".", "_")
            self.register_buffer(f"fisher_{safe}", torch.zeros_like(p))
            self.register_buffer(f"star_{safe}", torch.zeros_like(p))

    def compute_extra_loss(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if not self._has_fisher:
            return logits.new_zeros(())
        penalty = logits.new_zeros(())
        for name, p in self.named_parameters():
            safe = name.replace(".", "_")
            f_buf = getattr(self, f"fisher_{safe}")
            s_buf = getattr(self, f"star_{safe}")
            penalty = penalty + (f_buf * (p - s_buf).pow(2)).sum()
        return 0.5 * self.ewc_lambda * penalty

    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        was_training = self.training
        self.eval()
        n = min(self.fisher_samples, x_task.shape[0])
        idx = torch.randperm(x_task.shape[0], device=x_task.device)[:n]
        xb, yb = x_task[idx], y_task[idx]

        # Empirical Fisher diagonal estimated in mini-batches of 64
        fisher_acc = {name: torch.zeros_like(p) for name, p in self.named_parameters()}
        bs = 64
        num_batches = 0
        for i in range(0, n, bs):
            self.zero_grad(set_to_none=True)
            out = self.forward(xb[i : i + bs])
            loss = F.cross_entropy(out, yb[i : i + bs])
            loss.backward()
            for name, p in self.named_parameters():
                if p.grad is not None:
                    fisher_acc[name].add_(p.grad.detach().pow(2))
            num_batches += 1

        with torch.no_grad():
            for name, p in self.named_parameters():
                safe = name.replace(".", "_")
                f_buf = getattr(self, f"fisher_{safe}")
                s_buf = getattr(self, f"star_{safe}")
                f_new = fisher_acc[name] / max(1, num_batches)
                if self._has_fisher:
                    f_buf.mul_(self.gamma).add_(f_new)
                else:
                    f_buf.copy_(f_new)
                s_buf.copy_(p.detach())
        self.zero_grad(set_to_none=True)
        self._has_fisher = True
        self.train(was_training)


class LwFBaseline(DenseMLPBaseline):
    """Learning without Forgetting (Li & Hoiem, 2017) — Replay-Free Knowledge Distillation.

    Note: Receives explicit task-boundary signal via on_task_end(), snapshots frozen teacher weights
    (counted in VRAM buffers) and runs teacher forward pass every training step.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        kd_lambda: float = 2.0,
        temperature: float = 2.0,
    ) -> None:
        super().__init__(d_in, d_hidden, d_out)
        self.kd_lambda = kd_lambda
        self.temperature = temperature
        self._has_teacher: bool = False
        # Register teacher weights as non-trainable buffers so VRAM audit captures teacher footprint accurately
        self.register_buffer("t_fc1_w", torch.zeros_like(self.fc1.weight))
        self.register_buffer("t_fc1_b", torch.zeros_like(self.fc1.bias))
        self.register_buffer("t_fc2_w", torch.zeros_like(self.fc2.weight))
        self.register_buffer("t_fc2_b", torch.zeros_like(self.fc2.bias))

    def compute_extra_loss(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if not self._has_teacher:
            return logits.new_zeros(())
        with torch.no_grad():
            th = F.silu(F.linear(x, self.t_fc1_w, self.t_fc1_b))
            t_logits = F.linear(th, self.t_fc2_w, self.t_fc2_b)
        T = self.temperature
        p_old = F.softmax(t_logits / T, dim=-1)
        log_p_new = F.log_softmax(logits / T, dim=-1)
        return self.kd_lambda * (T * T) * F.kl_div(log_p_new, p_old, reduction="batchmean")

    @torch.no_grad()
    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        self.t_fc1_w.copy_(self.fc1.weight)
        self.t_fc1_b.copy_(self.fc1.bias)
        self.t_fc2_w.copy_(self.fc2.weight)
        self.t_fc2_b.copy_(self.fc2.bias)
        self._has_teacher = True

    def flops_per_sample(self) -> int:
        # Student + Teacher forward during continual training
        return 3 * (self.d_in * self.d_hidden + self.d_hidden * self.d_out)


class AGMPBaseline(DenseMLPBaseline):
    """Astrocyte-Gated Metabolic Plasticity ANN (neuron-level slow metabolic gate without dendritic branches
    or Substrate 2 associative keys). Tests whether neuron-level astrocyte gating alone suffices."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        alpha_g: float = 10.0,
        alpha_spend: float = 0.03,
        alpha_rec: float = 0.002,
        slow_update_every: int = 5,
    ) -> None:
        super().__init__(d_in, d_hidden, d_out)
        self.alpha_g = alpha_g
        self.alpha_spend = alpha_spend
        self.alpha_rec = alpha_rec
        self.slow_update_every = slow_update_every

        self.register_buffer("energy", torch.ones(d_hidden))
        self.register_buffer("act_ema", torch.zeros(d_hidden))
        self.register_buffer("_gamma", torch.ones(d_hidden))
        self._step_int: int = 0

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        g = self._gamma
        if self.fc1.weight.grad is not None:
            self.fc1.weight.grad.mul_(g.unsqueeze(1))
        if self.fc1.bias.grad is not None:
            self.fc1.bias.grad.mul_(g)
        if self.fc2.weight.grad is not None:
            self.fc2.weight.grad.mul_(g.unsqueeze(0))

    @torch.no_grad()
    def post_step_update(self) -> None:
        self._step_int += 1
        if self._step_int % self.slow_update_every != 0 or self._last_h is None:
            return
        act = self._last_h.abs().mean(dim=0)
        self.act_ema.mul_(0.9).add_(0.1 * act)
        act_norm = (self.act_ema / self.act_ema.mean().clamp(min=1e-6)).clamp(0.0, 2.0) / 2.0
        self.energy.sub_(self.alpha_spend * act_norm).add_(self.alpha_rec * (1.0 - act_norm)).clamp_(0.0, 1.0)
        score = 0.6 * (self.energy - 0.5) + 0.4 * (self.energy - self.energy.mean()) - 0.05
        self._gamma.copy_(torch.sigmoid(self.alpha_g * score))


class CosineNCMBaseline(ContinualModelBase):
    """Critical Anti-Metaphor Control for MGDAN Substrate 2:
    Nearest-Class-Mean (NCM) using the EXACT same unit-norm EMA key mechanism as MGDAN,
    but with ZERO dendritic branches, ZERO metabolic plasticity gate, and ZERO discriminative weights.
    """

    def __init__(self, d_in: int, d_out: int, ema_lr: float = 0.15, scale: float = 15.0) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.ema_lr = ema_lr
        self.scale = scale
        # Dummy 1-param temperature so AdamW optimizer works seamlessly without empty-param error
        self.logit_scale = nn.Parameter(torch.tensor(scale))
        self.register_buffer("class_keys", torch.zeros(d_out, d_in))
        self.register_buffer("class_seen", torch.zeros(d_out))
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, dim=-1, eps=1e-6)
        self._last_h = x_norm.detach()
        sim = F.linear(x_norm, self.class_keys)
        unseen_penalty = torch.where(
            self.class_seen > 0.5,
            torch.zeros_like(self.class_seen),
            torch.full_like(self.class_seen, -10.0),
        )
        return self.logit_scale.clamp(min=1.0, max=30.0) * (sim + unseen_penalty.unsqueeze(0))

    @torch.no_grad()
    def update_prototypes(self, x: torch.Tensor, y: torch.Tensor) -> None:
        x_norm = F.normalize(x, dim=-1, eps=1e-6)
        for c in y.unique():
            c_idx = int(c.item())
            mask = y == c
            centroid = F.normalize(x_norm[mask].mean(dim=0), dim=-1, eps=1e-6)
            if self.class_seen[c_idx] < 0.5:
                self.class_keys[c_idx] = centroid
                self.class_seen[c_idx] = 1.0
            else:
                updated = (1.0 - self.ema_lr) * self.class_keys[c_idx] + self.ema_lr * centroid
                self.class_keys[c_idx] = F.normalize(updated, dim=-1, eps=1e-6)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        return 2 * self.d_in * self.d_out

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        return float(self.d_in * self.d_out)


class ConvStem(nn.Module):
    """Lightweight 3-block GroupNorm ConvStem for from-scratch Split CIFAR-100 (3x32x32 -> 512-D).
    Uses GroupNorm (task- & batch-invariant) instead of BatchNorm (which suffers continual drift)."""

    def __init__(self, in_ch: int = 3, out_dim: int = 512) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),  # 4x4
            nn.AdaptiveAvgPool2d((2, 2)),  # 128 * 2 * 2 = 512
        )
        self.out_norm = nn.LayerNorm(out_dim, elementwise_affine=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_norm(self.net(x).flatten(1))

    def flops_per_sample(self) -> int:
        # Conv1: 3*32*9*32*32, Conv2: 32*64*9*16*16, Conv3: 64*128*9*8*8 (x2 for MAC->FLOP)
        c1 = 2 * 3 * 32 * 9 * 32 * 32
        c2 = 2 * 32 * 64 * 9 * 16 * 16
        c3 = 2 * 64 * 128 * 9 * 8 * 8
        return c1 + c2 + c3


class DeepContinualNet(ContinualModelBase):
    """Wraps a shared ConvStem + any ContinualModelBase head (MGDAN or SOTA CL baseline)
    for from-scratch visual Class-IL (Split CIFAR-100).

    For MGDAN (retrograde_stabilize=True): applies boundary-free Retrograde Astrocyte Syncytium
    Stabilization, scaling ConvStem gradients by (1 - 0.85 * syncytium_load) to prevent
    representation drift once upper MGDAN branches consolidate.
    """

    def __init__(
        self,
        stem: ConvStem,
        head: ContinualModelBase,
        retrograde_stabilize: bool = False,
        ewc_stem_lambda: float = 0.0,
        lwf_stem_lambda: float = 0.0,
    ) -> None:
        super().__init__()
        self.stem = stem
        self.head = head
        self.retrograde_stabilize = retrograde_stabilize
        self.ewc_stem_lambda = ewc_stem_lambda
        self.lwf_stem_lambda = lwf_stem_lambda
        self._has_stem_ewc: bool = False
        self._has_stem_teacher: bool = False

        if ewc_stem_lambda > 0.0:
            for name, p in self.stem.named_parameters():
                safe = name.replace(".", "_")
                self.register_buffer(f"s_fisher_{safe}", torch.zeros_like(p))
                self.register_buffer(f"s_star_{safe}", torch.zeros_like(p))
        if lwf_stem_lambda > 0.0:
            self._teacher_copy: Optional[nn.Module] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.stem(x)
        return self.head(z)

    def compute_extra_loss(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        z = self.stem(x) if (isinstance(self.head, LwFBaseline) and self.head._has_teacher) else None
        loss = self.head.compute_extra_loss(z if z is not None else x, logits) if not self.lwf_stem_lambda else logits.new_zeros(())
        if self.ewc_stem_lambda > 0.0 and self._has_stem_ewc:
            pen = logits.new_zeros(())
            for name, p in self.stem.named_parameters():
                safe = name.replace(".", "_")
                pen = pen + (getattr(self, f"s_fisher_{safe}") * (p - getattr(self, f"s_star_{safe}")).pow(2)).sum()
            loss = loss + 0.5 * self.ewc_stem_lambda * pen
        if self.lwf_stem_lambda > 0.0 and self._has_stem_teacher and self._teacher_copy is not None:
            with torch.no_grad():
                t_logits = self._teacher_copy(x)
            T = 2.0
            p_old = F.softmax(t_logits / T, dim=-1)
            log_p_new = F.log_softmax(logits / T, dim=-1)
            loss = loss + self.lwf_stem_lambda * (T * T) * F.kl_div(log_p_new, p_old, reduction="batchmean")
        return loss

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        self.head.post_backward_gate()
        if self.retrograde_stabilize:
            load = self.head.get_syncytium_load()
            if load > 0.20:
                stem_scale = max(0.25, 1.0 - 0.85 * (load - 0.20))
                for p in self.stem.parameters():
                    if p.grad is not None:
                        p.grad.mul_(stem_scale)

    def post_step_update(self) -> None:
        self.head.post_step_update()

    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        if self.lwf_stem_lambda > 0.0:
            # Full-network LwF teacher snapshot (counted in parameters/buffers via _teacher_copy)
            self._teacher_copy = copy.deepcopy(nn.Sequential(self.stem, self.head)).eval()
            for p in self._teacher_copy.parameters():
                p.requires_grad_(False)
            self._has_stem_teacher = True
            return

        if self.ewc_stem_lambda > 0.0:
            was_training = self.training
            self.eval()
            n = min(512, x_task.shape[0])
            idx = torch.randperm(x_task.shape[0], device=x_task.device)[:n]
            xb, yb = x_task[idx], y_task[idx]
            f_acc = {name: torch.zeros_like(p) for name, p in self.stem.named_parameters()}
            num_b = 0
            for i in range(0, n, 64):
                self.zero_grad(set_to_none=True)
                loss = F.cross_entropy(self.forward(xb[i : i + 64]), yb[i : i + 64])
                loss.backward()
                for name, p in self.stem.named_parameters():
                    if p.grad is not None:
                        f_acc[name].add_(p.grad.detach().pow(2))
                num_b += 1
            with torch.no_grad():
                for name, p in self.stem.named_parameters():
                    safe = name.replace(".", "_")
                    fb = getattr(self, f"s_fisher_{safe}")
                    sb = getattr(self, f"s_star_{safe}")
                    f_new = f_acc[name] / max(1, num_b)
                    if self._has_stem_ewc:
                        fb.mul_(0.9).add_(f_new)
                    else:
                        fb.copy_(f_new)
                    sb.copy_(p.detach())
            self.zero_grad(set_to_none=True)
            self._has_stem_ewc = True
            self.train(was_training)

        with torch.no_grad():
            z_task = self.stem(x_task[:512])
        self.head.on_task_end(z_task, y_task[:512])

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self.head.get_last_hidden()

    def flops_per_sample(self) -> int:
        base = self.stem.flops_per_sample() + self.head.flops_per_sample()
        return int(1.5 * base) if self.lwf_stem_lambda > 0.0 else base

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        return 0.5 * float(self.stem.flops_per_sample()) + self.head.effective_synops_per_sample(act_sparsity)


def match_mlp_hidden(target_params: int, d_in: int, d_out: int, is_swiglu: bool = False) -> int:
    """Solve hidden width H so baseline trainable params match target_params within ~1%."""
    if is_swiglu:
        denom = 2 * d_in + d_out + 2
    else:
        denom = d_in + d_out + 1
    return max(16, int(round((target_params - d_out) / denom)))


def _gpu_simclr_augment(x: torch.Tensor) -> torch.Tensor:
    """Fast vectorized GPU augmentations for unsupervised V1 development (flip + 4px crop + jitter + noise)."""
    N, C, H, W = x.shape
    # Random horizontal flip (p=0.5)
    flip_mask = (torch.rand(N, 1, 1, 1, device=x.device) < 0.5)
    x = torch.where(flip_mask, torch.flip(x, dims=[-1]), x)
    # Random 4-pixel padded crop back to HxW
    pad = 4
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    dy = int(torch.randint(0, 2 * pad + 1, (1,), device=x.device).item())
    dx = int(torch.randint(0, 2 * pad + 1, (1,), device=x.device).item())
    x = xp[:, :, dy : dy + H, dx : dx + W]
    # Light multiplicative brightness jitter + Gaussian sensor noise
    scale = 0.85 + 0.30 * torch.rand(N, 1, 1, 1, device=x.device)
    return x * scale + 0.05 * torch.randn_like(x)


def train_v1_critical_period_stem(
    X_tr: torch.Tensor,
    device: torch.device,
    out_dim: int = 512,
    epochs: int = 15,
    batch_size: int = 256,
    temperature: float = 0.2,
) -> ConvStem:
    """Biologically-grounded unsupervised V1 developmental critical period (ZERO labels, ZERO ImageNet).

    Trains a fresh ConvStem via 2-view SimCLR-lite NT-Xent contrastive learning on unlabeled images,
    then closes the critical period (eval + requires_grad_(False), modeling astrocyte PNNs/Cx30 closure).
    """
    stem = ConvStem(in_ch=3, out_dim=out_dim).to(device)
    proj = nn.Sequential(
        nn.Linear(out_dim, 256),
        nn.SiLU(inplace=True),
        nn.Linear(256, 128),
    ).to(device)

    params = list(stem.parameters()) + list(proj.parameters())
    optimizer = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    n = X_tr.shape[0]
    steps_per_epoch = max(1, n // batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)

    stem.train()
    proj.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n - batch_size + 1, batch_size):
            xb = X_tr[perm[i : i + batch_size]]
            v1 = _gpu_simclr_augment(xb)
            v2 = _gpu_simclr_augment(xb)

            z1 = F.normalize(proj(stem(v1)), dim=-1)
            z2 = F.normalize(proj(stem(v2)), dim=-1)
            z = torch.cat([z1, z2], dim=0)  # [2B, 128]
            B = xb.shape[0]
            sim = (z @ z.t()) / temperature
            sim.fill_diagonal_(-1e9)
            targets = torch.cat([torch.arange(B, 2 * B, device=device), torch.arange(0, B, device=device)], dim=0)
            loss = F.cross_entropy(sim, targets)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()

    # Close V1 critical period (astrocyte-mediated PNNs/Cx30 stabilization)
    stem.eval()
    for p in stem.parameters():
        p.requires_grad_(False)
    return stem


class FrozenSlotMoEBaseline(ContinualModelBase):
    """Critical Anti-Metaphor Baseline: Step-Counter Hard-Frozen Spherical K-Means MoE.

    Matches MGDANLayer's EXACT dendritic geometry, cosine key routing, active-branch-only
    sparse GEMM, Softplus excitatory readout, and novelty-gated plastic overflow,
    WITHOUT any astro_ca, metabolic_budget, branch_utility, or confidence modulation.
    Instead, freezes each branch permanently via a plain step counter (`branch_steps >= freeze_steps`).
    """

    def __init__(self, cfg, freeze_steps: int = 40) -> None:
        super().__init__()
        self.cfg = cfg
        self.freeze_steps = freeze_steps
        B = cfg.num_branches
        d_b = cfg.d_branch
        d_in = cfg.d_in
        d_out = cfg.d_out
        self.B = B
        self.d_b = d_b
        self.d_in = d_in
        self.d_out = d_out
        self.basis_rank = int(getattr(cfg, "basis_rank", 0))
        self.is_hidden_layer = bool(getattr(cfg, "is_hidden_layer", False))
        self.d_plastic = cfg.d_plastic if (cfg.use_plastic_residual and cfg.d_plastic > 0) else 0
        self.top_k = min(cfg.top_k_branches, B)
        self._act_fn = F.relu if cfg.activation == "relu" else F.silu

        if self.basis_rank > 0:
            self.V_basis = nn.Parameter(torch.empty(self.basis_rank, d_in))
            self.U_branch = nn.Parameter(torch.empty(B, d_b, self.basis_rank))
            nn.init.uniform_(self.V_basis, -1.0 / math.sqrt(d_in), 1.0 / math.sqrt(d_in))
            nn.init.uniform_(self.U_branch, -1.0 / math.sqrt(self.basis_rank), 1.0 / math.sqrt(self.basis_rank))
            self.W_slow = None
        else:
            self.V_basis = None
            self.U_branch = None
            self.W_slow = nn.Parameter(torch.empty(B * d_b, d_in))
            bound = 1.0 / math.sqrt(d_in)
            nn.init.uniform_(self.W_slow, -bound, bound)

        self.bias_b = nn.Parameter(torch.zeros(B, d_b))

        self.W_soma = nn.Parameter(torch.empty(B, d_out, d_b))
        nn.init.uniform_(self.W_soma, -1.0 / math.sqrt(d_b), 1.0 / math.sqrt(d_b))

        if self.d_plastic > 0:
            self.plastic_fc1 = nn.Linear(d_in, self.d_plastic)
            self.plastic_fc2 = nn.Linear(self.d_plastic, d_out, bias=False)
        else:
            self.plastic_fc1 = None
            self.plastic_fc2 = None

        keys = F.normalize(torch.randn(B, d_in), dim=-1)
        self.register_buffer("keys", keys)
        self.register_buffer("key_committed", torch.zeros(B))
        self.register_buffer("branch_steps", torch.zeros(B, dtype=torch.long))
        self.register_buffer("frozen", torch.zeros(B, dtype=torch.bool))
        self.register_buffer("locked_res_ema", torch.tensor(0.5))
        if cfg.use_pop_centering:
            self.register_buffer("pop_mean", torch.zeros(self.d_in))
        else:
            self.register_buffer("pop_mean", None)
        self._pop_steps_int: int = 0
        self._has_res_ema: bool = False
        self._bank_saturated: bool = False

        self.register_buffer("_cached_train_bias", torch.zeros(B))
        self.register_buffer("_cached_eval_bias", torch.zeros(B))
        self._refresh_routing_caches()

        self._last_x_norm: Optional[torch.Tensor] = None
        self._last_gate: Optional[torch.Tensor] = None
        self._last_sim: Optional[torch.Tensor] = None
        self._last_h_flat: Optional[torch.Tensor] = None
        self._last_routing = None

    @torch.no_grad()
    def _refresh_routing_caches(self) -> None:
        committed_mask = self.key_committed > 0.05
        if committed_mask.any():
            self._cached_eval_bias.copy_(
                torch.where(
                    committed_mask,
                    torch.zeros_like(self.key_committed),
                    torch.full_like(self.key_committed, -10.0),
                )
            )
        else:
            self._cached_eval_bias.zero_()

        active_open_committed = committed_mask & (~self.frozen)
        uncommitted = ~committed_mask
        n_open_t = active_open_committed.sum()
        need_t = (self.top_k - n_open_t).clamp(min=0)
        uncomm_rank = uncommitted.long().cumsum(dim=0)
        allowed = committed_mask | (uncommitted & (uncomm_rank <= need_t))

        self._bank_saturated = bool((~uncommitted.any() & (n_open_t < self.top_k)).item())
        divert = torch.where(self.frozen, torch.full_like(self.key_committed, -1.2), torch.zeros_like(self.key_committed))
        disallowed = torch.where(allowed, torch.zeros_like(self.key_committed), torch.full_like(self.key_committed, -10.0))
        self._cached_train_bias.copy_(divert + disallowed)

    def forward(self, x: torch.Tensor, external_routing=None) -> torch.Tensor:
        N = x.shape[0]
        if external_routing is None:
            with torch.no_grad():
                x_det = x.detach()
                if self.cfg.use_pop_centering and self.pop_mean is not None:
                    if self.training and self._pop_steps_int < self.cfg.pop_warmup_steps:
                        batch_mean = x_det.mean(dim=0)
                        self._pop_steps_int += 1
                        self.pop_mean.add_((batch_mean - self.pop_mean) / float(self._pop_steps_int))
                    x_centered = x_det - self.pop_mean.unsqueeze(0)
                else:
                    x_centered = x_det - x_det.mean(dim=-1, keepdim=True)
                x_norm = F.normalize(x_centered, dim=-1, eps=1e-6)
                sim = F.linear(x_norm, self.keys)
                router_logits = sim + (self._cached_train_bias if self.training else self._cached_eval_bias).unsqueeze(0)
                topk_vals, topk_idx = torch.topk(router_logits, k=self.top_k, dim=-1)
                topk_weights = F.softmax(topk_vals * self.cfg.route_temp, dim=-1)
                self._last_routing = (topk_idx, topk_weights, sim, self.locked_res_ema, self._bank_saturated)
            locked_res_use = self.locked_res_ema
            bank_sat_use = self._bank_saturated
        else:
            topk_idx, topk_weights, sim, locked_res_use, bank_sat_use = external_routing
            x_norm = None
            self._last_routing = external_routing

        idx_scatter = topk_idx.unsqueeze(-1).expand(N, self.top_k, self.d_b)
        if self.basis_rank > 0 and self.V_basis is not None and self.U_branch is not None:
            p = F.linear(x, self.V_basis)
            z_all = F.linear(p, self.U_branch.reshape(self.B * self.d_b, self.basis_rank)).view(N, self.B, self.d_b)
            z_topk = torch.gather(z_all, 1, idx_scatter) + self.bias_b[topk_idx]
            h_topk = self._act_fn(z_topk)
        elif self.cfg.use_sparse_gemm and self.W_slow is not None:
            with torch.no_grad():
                active_b, inv_idx = torch.unique(topk_idx, return_inverse=True)
            b_act = active_b.shape[0]
            w_act = self.W_slow.view(self.B, self.d_b, self.d_in)[active_b]
            bias_act = self.bias_b[active_b]
            z_act = F.linear(x, w_act.reshape(b_act * self.d_b, self.d_in)).view(N, b_act, self.d_b) + bias_act.unsqueeze(0)
            idx_exp = inv_idx.unsqueeze(-1).expand(N, self.top_k, self.d_b)
            h_topk = self._act_fn(torch.gather(z_act, 1, idx_exp))
        else:
            assert self.W_slow is not None
            z_b = F.linear(x, self.W_slow).view(N, self.B, self.d_b) + self.bias_b.unsqueeze(0)
            h_topk = self._act_fn(torch.gather(z_b, 1, idx_scatter))

        h_scatter = torch.zeros(N, self.B, self.d_b, device=x.device, dtype=h_topk.dtype)
        h_scatter.scatter_(1, idx_scatter, h_topk)
        y_all = torch.bmm(h_scatter.transpose(0, 1), self.W_soma.transpose(1, 2)).transpose(0, 1)
        y_topk = torch.gather(y_all, 1, topk_idx.unsqueeze(-1).expand(N, self.top_k, self.d_out))
        if self.is_hidden_layer:
            y_moe = (y_topk * topk_weights.unsqueeze(-1)).sum(dim=1)
        elif self.cfg.use_bounded_readout:
            y_moe = (self.cfg.readout_scale * torch.sigmoid(y_topk) * topk_weights.unsqueeze(-1)).sum(dim=1)
        else:
            y_moe = (F.softplus(y_topk, beta=3.0) * topk_weights.unsqueeze(-1)).sum(dim=1)

        if self.plastic_fc1 is not None and self.plastic_fc2 is not None and bank_sat_use:
            with torch.no_grad():
                s_max = sim.max(dim=-1, keepdim=True).values
                nu = torch.sigmoid(
                    self.cfg.novelty_beta * (self.cfg.novelty_thresh * locked_res_use - s_max)
                )
            h_p = self._act_fn(self.plastic_fc1(x))
            y_p = self.plastic_fc2(h_p)
            if (not self.is_hidden_layer) and self.cfg.use_bounded_readout:
                y_p = self.cfg.readout_scale * torch.sigmoid(y_p)
            y = (1.0 - nu) * y_moe + nu * y_p
        else:
            h_p = None
            y = y_moe

        if self.training:
            with torch.no_grad():
                gate = torch.zeros(N, self.B, device=x.device, dtype=topk_weights.dtype)
                gate.scatter_(1, topk_idx, topk_weights)
                self._last_x_norm = x_norm
                self._last_gate = gate
                self._last_sim = sim
        else:
            with torch.no_grad():
                h_full = torch.zeros(N, self.B, self.d_b, device=x.device, dtype=h_topk.dtype)
                h_full.scatter_(1, idx_scatter, h_topk * topk_weights.unsqueeze(-1))
                if h_p is not None:
                    self._last_h_flat = torch.cat([h_full.reshape(N, self.B * self.d_b), h_p], dim=-1)
                else:
                    self._last_h_flat = h_full.reshape(N, self.B * self.d_b)
        return y

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        mask = (~self.frozen).float()
        if self.basis_rank > 0:
            if self.U_branch is not None and self.U_branch.grad is not None:
                self.U_branch.grad.mul_(mask.view(self.B, 1, 1))
            if self.V_basis is not None and self.V_basis.grad is not None:
                self.V_basis.grad.mul_(mask.mean())
        elif self.W_slow is not None and self.W_slow.grad is not None:
            self.W_slow.grad.view(self.B, self.d_b, self.d_in).mul_(mask.view(self.B, 1, 1))
        if self.bias_b.grad is not None:
            self.bias_b.grad.mul_(mask.unsqueeze(1))
        if self.W_soma.grad is not None:
            self.W_soma.grad.mul_(mask.view(self.B, 1, 1))

    @torch.no_grad()
    def post_step_update(self) -> None:
        if self._last_gate is None:
            return
        gate_sum = self._last_gate.sum(dim=0)
        active_mask = gate_sum > 1e-4
        if self._last_x_norm is not None:
            if active_mask.any():
                centroids = (self._last_gate.t() @ self._last_x_norm) / gate_sum.clamp(min=1e-6).unsqueeze(1)
                centroids = F.normalize(centroids, dim=-1, eps=1e-6)
                first_commit = active_mask & (self.key_committed < 0.05)
                if first_commit.any():
                    self.keys[first_commit] = centroids[first_commit]
                    self.key_committed[first_commit] = 1.0
                ema_mask = active_mask & (~first_commit) & (~self.frozen)
                if ema_mask.any():
                    lr_k = self.cfg.key_ema_lr
                    updated = (1.0 - lr_k) * self.keys[ema_mask] + lr_k * centroids[ema_mask]
                    self.keys[ema_mask] = F.normalize(updated, dim=-1, eps=1e-6)
        elif active_mask.any():
            self.key_committed[active_mask] = 1.0

        if (not self._bank_saturated) and (self._last_sim is not None) and (self.key_committed > 0.05).any():
            matched_res = (self._last_sim * self._last_gate).sum(dim=-1).mean()
            if not self._has_res_ema:
                self.locked_res_ema.copy_(matched_res)
                self._has_res_ema = True
            else:
                self.locked_res_ema.mul_(0.9).add_(0.1 * matched_res)

        win_rate = (self._last_gate > 0).float().mean(dim=0)
        self.branch_steps.add_((win_rate > 0.05).long())
        self.frozen.copy_(self.branch_steps >= self.freeze_steps)
        self._refresh_routing_caches()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h_flat

    def flops_per_sample(self) -> int:
        key_macs = self.B * self.d_in
        if self.basis_rank > 0:
            dend_macs = self.basis_rank * self.d_in + self.top_k * self.d_b * self.basis_rank
        else:
            dend_macs = self.B * self.d_b * self.d_in
        soma_macs = (self.top_k * self.d_b) * self.d_out
        plastic_macs = (self.d_in * self.d_plastic + self.d_plastic * self.d_out) if self.d_plastic > 0 else 0
        return 2 * (key_macs + dend_macs + soma_macs + plastic_macs)

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        key_ops = float(self.B * self.d_in)
        if self.basis_rank > 0:
            dend_ops = float(self.basis_rank * self.d_in + self.top_k * self.d_b * self.basis_rank)
        else:
            dend_ops = float(self.B * self.d_b * self.d_in) * (self.top_k / float(self.B))
        readout_ops = float(self.top_k * self.d_b * self.d_out)
        plastic_ops = float(self.d_in * self.d_plastic + self.d_plastic * self.d_out) if self._bank_saturated else 0.0
        return key_ops + dend_ops + readout_ops + plastic_ops


def match_deep_mlp_hidden(
    target_params: int, d_in: int, d_out: int, num_layers: int = 3, use_layernorm: bool = True
) -> int:
    """Exact closed-form hidden width matching a 3-layer Residual MLP to target_params."""
    assert num_layers == 3, "match_deep_mlp_hidden currently targets 3-layer residual MLPs"
    ln_coeff = 6 if use_layernorm else 2
    b = float(d_in + d_out + ln_coeff)
    disc = b * b + 4.0 * max(1.0, float(target_params - d_out))
    return max(32, int(round((-b + math.sqrt(disc)) / 2.0)))


class DeepDenseMLPBaseline(ContinualModelBase):
    """3-Layer Residual MLP Baseline (optional LayerNorm, parameter-matched to DeepMGDANNet)."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        activation: str = "silu",
        alpha_res: float = 0.5,
        use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.alpha_res = alpha_res
        self.use_layernorm = use_layernorm
        self._act_fn = F.relu if activation == "relu" else F.silu
        self.fc0 = nn.Linear(d_in, d_hidden)
        self.norm0 = nn.LayerNorm(d_hidden) if use_layernorm else nn.Identity()
        self.fc1 = nn.Linear(d_hidden, d_hidden)
        self.norm1 = nn.LayerNorm(d_hidden) if use_layernorm else nn.Identity()
        self.fc2 = nn.Linear(d_hidden, d_out)
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm0(self._act_fn(self.fc0(x)))
        if self.alpha_res != 0.0:
            h = self.norm1(h + self.alpha_res * self._act_fn(self.fc1(h)))
        else:
            h = self.norm1(self._act_fn(self.fc1(h)))
        self._last_h = h.detach()
        return self.fc2(h)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        return 2 * (self.d_in * self.d_hidden + self.d_hidden * self.d_hidden + self.d_hidden * self.d_out)

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        d = 1.0 - act_sparsity
        return float(self.d_in * self.d_hidden) + float(self.d_hidden * self.d_hidden + self.d_hidden * self.d_out) * d


class DeepCBPBaseline(DeepDenseMLPBaseline):
    """3-Layer Continual Backpropagation (Dohare et al., Nature 2024) on Residual+LayerNorm MLP."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        replacement_rate: float = 5e-3,
        maturity_threshold: int = 50,
        activation: str = "silu",
        alpha_res: float = 0.5,
        use_layernorm: bool = True,
    ) -> None:
        super().__init__(d_in, d_hidden, d_out, activation=activation, alpha_res=alpha_res, use_layernorm=use_layernorm)
        self.replacement_rate = replacement_rate
        self.maturity_threshold = maturity_threshold
        self.register_buffer("ages0", torch.zeros(d_hidden))
        self.register_buffer("util0", torch.zeros(d_hidden))
        self.register_buffer("ages1", torch.zeros(d_hidden))
        self.register_buffer("util1", torch.zeros(d_hidden))
        self._last_h0: Optional[torch.Tensor] = None
        self._last_h1: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.norm0(self._act_fn(self.fc0(x)))
        if self.alpha_res != 0.0:
            h1 = self.norm1(h0 + self.alpha_res * self._act_fn(self.fc1(h0)))
        else:
            h1 = self.norm1(self._act_fn(self.fc1(h0)))
        self._last_h0 = h0.detach()
        self._last_h1 = h1.detach()
        self._last_h = self._last_h1
        return self.fc2(h1)

    @torch.no_grad()
    def _replace_layer_units(
        self,
        h: Optional[torch.Tensor],
        ages: torch.Tensor,
        util: torch.Tensor,
        in_layer: nn.Linear,
        out_layer: nn.Linear,
    ) -> None:
        if h is None:
            return
        ages.add_(1.0)
        act_mag = h.abs().mean(dim=0)
        out_mag = out_layer.weight.abs().sum(dim=0)
        in_mag = in_layer.weight.abs().sum(dim=1).clamp(min=1e-6)
        inst_util = (act_mag * out_mag) / in_mag
        util.mul_(0.99).add_(0.01 * inst_util)

        eligible = ages >= self.maturity_threshold
        n_eligible = int(eligible.sum().item())
        n_replace = int(round(n_eligible * self.replacement_rate))
        if n_replace <= 0:
            return
        scores = util.clone()
        scores[~eligible] = float("inf")
        _, idx = torch.topk(scores, k=min(n_replace, n_eligible), largest=False)
        bound = 1.0 / math.sqrt(in_layer.in_features)
        in_layer.weight[idx].uniform_(-bound, bound)
        if in_layer.bias is not None:
            in_layer.bias[idx].zero_()
        out_layer.weight[:, idx].zero_()
        ages[idx] = 0.0
        util[idx] = 0.0

    @torch.no_grad()
    def post_step_update(self) -> None:
        self._replace_layer_units(self._last_h0, self.ages0, self.util0, self.fc0, self.fc1)
        self._replace_layer_units(self._last_h1, self.ages1, self.util1, self.fc1, self.fc2)


class DeepOnlineEWCBaseline(DeepDenseMLPBaseline):
    """3-Layer Online EWC (Schwarz et al., 2018) with Task-Boundary Oracle across all layers."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        ewc_lambda: float = 400.0,
        gamma: float = 0.9,
        activation: str = "silu",
        alpha_res: float = 0.5,
        use_layernorm: bool = True,
    ) -> None:
        super().__init__(d_in, d_hidden, d_out, activation=activation, alpha_res=alpha_res, use_layernorm=use_layernorm)
        self.ewc_lambda = ewc_lambda
        self.gamma = gamma
        self._has_fisher = False
        self._fisher: Dict[str, torch.Tensor] = {}
        self._anchor: Dict[str, torch.Tensor] = {}

    def compute_extra_loss(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if not self._has_fisher:
            return logits.new_zeros(())
        penalty = logits.new_zeros(())
        for name, p in self.named_parameters():
            if name in self._fisher:
                penalty = penalty + (self._fisher[name] * (p - self._anchor[name]).pow(2)).sum()
        return 0.5 * self.ewc_lambda * penalty

    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        was_training = self.training
        self.eval()
        self.zero_grad(set_to_none=True)
        logits = self.forward(x_task)
        loss = F.cross_entropy(logits, y_task)
        loss.backward()
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.grad is None:
                    continue
                f_cur = p.grad.detach().pow(2)
                if name in self._fisher:
                    self._fisher[name] = self.gamma * self._fisher[name] + f_cur
                else:
                    self._fisher[name] = f_cur.clone()
                self._anchor[name] = p.detach().clone()
            self._has_fisher = True
        self.zero_grad(set_to_none=True)
        self.train(was_training)

    def memory_audit(self) -> Dict[str, int]:
        base = super().memory_audit()
        extra = 2 * base["total_trainable"]
        base["aux_buffers"] += extra
        base["total_footprint_elements"] += extra
        return base


class DeepFrozenSlotMoEBaseline(ContinualModelBase):
    """3-Layer Step-Counter Hard-Frozen MoE (100% architecture-matched Anti-Metaphor for DeepMGDANNet)."""

    def __init__(
        self,
        d_in: int,
        d_model: int,
        d_out: int,
        num_layers: int = 3,
        num_branches: int = 48,
        d_branch: int = 16,
        basis_rank: int = 64,
        top_k_branches: int = 4,
        freeze_steps: int = 40,
        alpha_res: float = 0.5,
        activation: str = "silu",
        d_plastic: int = 0,
        use_sparse_gemm: bool = False,
        context_anchored_routing: bool = False,
        use_bio_divnorm: bool = False,
        use_pop_centering: bool = False,
        pop_warmup_steps: int = 20,
        use_bounded_readout: bool = False,
        readout_scale: float = 8.0,
    ) -> None:
        super().__init__()
        from .config import MGDANConfig
        from .mgdan_layer import BioDivisiveNorm

        assert num_layers >= 2
        self.num_layers = num_layers
        self.alpha_res = alpha_res
        self.context_anchored_routing = context_anchored_routing
        self.use_bio_divnorm = use_bio_divnorm
        self.use_pop_centering = use_pop_centering
        self.pop_warmup_steps = pop_warmup_steps
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        for l in range(num_layers):
            is_last = l == num_layers - 1
            in_dim = d_in if l == 0 else d_model
            out_dim = d_out if is_last else d_model
            cfg_l = MGDANConfig(
                d_in=in_dim,
                d_hidden=num_branches * d_branch + d_plastic,
                d_out=out_dim,
                num_branches=num_branches,
                d_plastic=d_plastic,
                use_plastic_residual=(d_plastic > 0),
                top_k_branches=top_k_branches,
                basis_rank=basis_rank,
                use_sparse_gemm=use_sparse_gemm,
                is_hidden_layer=not is_last,
                activation=activation,
                use_pop_centering=(use_pop_centering and (l == 0 or not context_anchored_routing)),
                pop_warmup_steps=pop_warmup_steps,
                use_bounded_readout=(use_bounded_readout and is_last),
                readout_scale=readout_scale,
            )
            self.layers.append(FrozenSlotMoEBaseline(cfg_l, freeze_steps=freeze_steps))
            if not is_last:
                self.norms.append(BioDivisiveNorm(d_model) if use_bio_divnorm else nn.LayerNorm(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norms[0](self.layers[0](x))
        ext_route = self.layers[0]._last_routing if self.context_anchored_routing else None
        for l in range(1, self.num_layers - 1):
            out_l = self.layers[l](h, external_routing=ext_route)
            if self.alpha_res != 0.0:
                h = self.norms[l](h + self.alpha_res * out_l)
            else:
                h = self.norms[l](out_l)
        return self.layers[-1](h, external_routing=ext_route)

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        for layer in self.layers:
            layer.post_backward_gate()

    @torch.no_grad()
    def post_step_update(self) -> None:
        for layer in self.layers:
            layer.post_step_update()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self.layers[-1].get_last_hidden()

    def flops_per_sample(self) -> int:
        return sum(layer.flops_per_sample() for layer in self.layers)

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        return sum(layer.effective_synops_per_sample(act_sparsity) for layer in self.layers)


class RanPACBaseline(ContinualModelBase):
    """RanPAC (McDonnell et al., NeurIPS 2023): SOTA Replay-Free Analytic Ridge CL Baseline.

    Frozen random projection W_rand + ReLU followed by incremental Gram matrix G = H^T H
    and class prototype matrix C = H^T Y, solved analytically via W_out = (G + lambda*I)^{-1} C.
    """

    def __init__(self, d_in: int, d_out: int, d_proj: int = 2048, ridge_lambda: float = 10.0) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.d_proj = d_proj
        self.ridge_lambda = ridge_lambda
        # Dummy parameter so standard torch.optim.AdamW(model.parameters()) works seamlessly
        self._dummy = nn.Parameter(torch.zeros(1))
        w_rand = torch.randn(d_proj, d_in) / math.sqrt(d_in)
        self.register_buffer("W_rand", w_rand)
        self.register_buffer("G", torch.zeros(d_proj, d_proj))
        self.register_buffer("C", torch.zeros(d_proj, d_out))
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
        h = self._project(x_task)
        y_oh = F.one_hot(y_task.long(), num_classes=self.d_out).float()
        self.G.add_(h.t() @ h)
        self.C.add_(h.t() @ y_oh)
        reg = self.G + self.ridge_lambda * torch.eye(self.d_proj, device=self.G.device, dtype=self.G.dtype)
        self.W_out.copy_(torch.linalg.solve(reg, self.C))

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        return 2 * (self.d_in * self.d_proj + self.d_proj * self.d_out)

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        return float(self.d_in * self.d_proj) + float(self.d_proj * self.d_out) * (1.0 - act_sparsity)

