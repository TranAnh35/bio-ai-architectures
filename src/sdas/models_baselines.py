"""Baseline Architectures & Base Interface for SDAS Benchmarks (Zero Legacy MGDAN)."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContinualModelBase(nn.Module):
    """Unified interface for SDAS, baselines, and continual learning wrappers."""

    uses_endogenous_clock: bool = False

    def build_optimizer(
        self, lr: float, weight_decay: float = 0.0, optimizer_type: str = "adamw"
    ) -> torch.optim.Optimizer:
        if optimizer_type == "sgd":
            return torch.optim.SGD(self.parameters(), lr=lr, momentum=0.0, weight_decay=0.0)
        if optimizer_type == "adam":
            return torch.optim.Adam(self.parameters(), lr=lr, betas=(0.9, 0.999))
        return torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

    def compute_task_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, targets)

    def compute_extra_loss(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        return logits.new_zeros(())

    def post_backward_gate(self) -> None:
        pass

    def post_step_update(self) -> None:
        pass

    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        pass

    def online_capture_step(self, xb: torch.Tensor, yb: torch.Tensor) -> None:
        pass

    def set_active_classes(self, c_lo: int, c_hi: int) -> None:
        pass

    def set_task_id(self, task_id: int) -> None:
        pass

    def set_last_loss(self, loss_val: float | torch.Tensor) -> None:
        pass

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return None

    def memory_audit(self) -> Dict[str, int]:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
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
        return 0.5 * float(self.flops_per_sample()) * (1.0 - 0.5 * act_sparsity)


def match_mlp_hidden(
    target_params: int, d_in: int, d_out: int, num_layers: int = 2, use_layernorm: bool = False
) -> int:
    """Closed-form hidden width so an MLP/XdG with (num_layers-1) square hidden layers matches target_params."""
    assert num_layers >= 2
    a = float(num_layers - 1)
    ln_coeff = 2 * num_layers if use_layernorm else 0
    b = float(d_in + d_out + num_layers + ln_coeff)
    c = float(d_out - target_params)
    disc = max(0.0, b * b - 4.0 * a * c)
    h = (-b + math.sqrt(disc)) / (2.0 * a)
    return max(16, int(round(h)))


def match_active_dendrites_hidden(
    target_params: int, d_in: int, d_out: int, num_segments: int = 8
) -> int:
    """Closed-form hidden width so 2-layer ActiveDendrites matches target_params."""
    d_ctx = min(64, d_in)
    b = float(d_in + d_out + 2 + 2 * num_segments * d_ctx)
    c = float(d_out - target_params)
    disc = max(0.0, b * b - 4.0 * c)
    h = (-b + math.sqrt(disc)) / 2.0
    return max(16, int(round(h)))


class _InputAdapterWrapper(ContinualModelBase):
    """Zero-parameter input adapter delegating all ContinualModelBase hooks to `self.base`."""

    def __init__(self, base: ContinualModelBase) -> None:
        super().__init__()
        self.base = base
        self.uses_endogenous_clock = getattr(base, "uses_endogenous_clock", False)

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        xp = self._prep(x)
        if targets is not None:
            return self.base(xp, targets=targets)
        return self.base(xp)

    def build_optimizer(
        self, lr: float, weight_decay: float = 0.0, optimizer_type: str = "adamw"
    ) -> torch.optim.Optimizer:
        return self.base.build_optimizer(lr=lr, weight_decay=weight_decay, optimizer_type=optimizer_type)

    def compute_task_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.base.compute_task_loss(logits, targets)

    def compute_extra_loss(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        return self.base.compute_extra_loss(self._prep(x), logits)

    def post_backward_gate(self) -> None:
        self.base.post_backward_gate()

    def post_step_update(self) -> None:
        self.base.post_step_update()

    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        self.base.on_task_end(self._prep(x_task), y_task)

    def online_capture_step(self, xb: torch.Tensor, yb: torch.Tensor) -> None:
        self.base.online_capture_step(self._prep(xb), yb)

    def set_active_classes(self, c_lo: int, c_hi: int) -> None:
        self.base.set_active_classes(c_lo, c_hi)

    def set_task_id(self, task_id: int) -> None:
        self.base.set_task_id(task_id)

    def set_last_loss(self, loss_val: float | torch.Tensor) -> None:
        self.base.set_last_loss(loss_val)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self.base.get_last_hidden()

    def flops_per_sample(self) -> int:
        return self.base.flops_per_sample()


class MeanPoolWrapper(_InputAdapterWrapper):
    """Mean-pools 3D sequence tensors [N, L, D] -> [N, D] for 2D models."""

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=1) if x.ndim == 3 else x


class FlattenWrapper(_InputAdapterWrapper):
    """Flattens multi-dimensional tensors [N, ...] -> [N, -1] for 2D models."""

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], -1) if x.ndim > 2 else x


class DenseMLP(ContinualModelBase):
    """Static Dense Residual MLP baseline."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        num_layers: int = 2,
        activation: str = "silu",
        alpha_res: float = 0.5,
        use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        assert num_layers >= 2
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.num_layers = num_layers
        self.alpha_res = alpha_res
        self._act_fn = F.relu if activation == "relu" else F.silu

        self.in_proj = nn.Linear(d_in, d_hidden)
        self.in_norm = nn.LayerNorm(d_hidden) if use_layernorm else nn.Identity()
        self.hidden_layers = nn.ModuleList([nn.Linear(d_hidden, d_hidden) for _ in range(num_layers - 1)])
        self.hidden_norms = nn.ModuleList(
            [nn.LayerNorm(d_hidden) if use_layernorm else nn.Identity() for _ in range(num_layers - 1)]
        )
        self.head = nn.Linear(d_hidden, d_out)
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_norm(self._act_fn(self.in_proj(x)))
        for fc, norm in zip(self.hidden_layers, self.hidden_norms):
            if self.alpha_res != 0.0:
                h = norm(h + self.alpha_res * self._act_fn(fc(h)))
            else:
                h = norm(self._act_fn(fc(h)))
        self._last_h = h.detach()
        return self.head(h)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        return 2 * (
            self.d_in * self.d_hidden
            + (self.num_layers - 1) * self.d_hidden * self.d_hidden
            + self.d_hidden * self.d_out
        )


class DenseMLPWithTP(ContinualModelBase):
    """Fair control: exact ADR #5 coverage-adaptive WP+TP fusion + Batch-Active CE on top of DenseMLP."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, num_layers: int = 2, tau: float = 50.0) -> None:
        super().__init__()
        self.base = DenseMLP(d_in, d_hidden, d_out, num_layers=num_layers)
        self.d_out = d_out
        self.tau = float(tau)
        self.register_buffer("proto", torch.zeros(d_out, d_hidden))
        self.register_buffer("proto_count", torch.zeros(d_out))
        self.register_buffer("cov_ema", torch.tensor(1.0))
        self._has_proto: bool = False

    def compute_task_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        oh = F.one_hot(targets, self.d_out).to(logits.dtype)
        with torch.no_grad():
            cnt = oh.sum(dim=0)
            cov = (cnt > 0.5).to(logits.dtype).mean()
            inv_tau = 1.0 / self.tau
            self.cov_ema.mul_(1.0 - inv_tau).add_(inv_tau * cov)
            h = self.base.get_last_hidden()
            if h is not None:
                h_n = F.normalize(h, dim=-1, eps=1e-6)
                has = (cnt > 0.5).to(h_n.dtype)
                mean_h = (oh.t() @ h_n) / cnt.clamp(min=1.0).unsqueeze(-1)
                first = ((self.proto_count < 0.5) & (cnt > 0.5)).unsqueeze(-1)
                ema_w = (has * inv_tau).unsqueeze(-1)
                updated = self.proto * (1.0 - ema_w) + mean_h * ema_w
                self.proto.copy_(torch.where(first, mean_h, updated))
                self.proto_count.add_(cnt)
                self._has_proto = True
        present = cnt.unsqueeze(0) > 0.5
        return F.cross_entropy(logits.masked_fill(~present, -1e9), targets)

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        del targets
        logits = self.base(x)
        if (not self.training) and self._has_proto:
            h = self.base.get_last_hidden()
            if h is not None:
                h_n = F.normalize(h, dim=-1, eps=1e-6)
                p_n = F.normalize(self.proto, dim=-1, eps=1e-6)
                tp = h_n @ p_n.t()
                wp_z = (logits - logits.mean(dim=-1, keepdim=True)) / (
                    logits.std(dim=-1, keepdim=True, unbiased=False) + 1e-6
                )
                tp_z = (tp - tp.mean(dim=-1, keepdim=True)) / (tp.std(dim=-1, keepdim=True, unbiased=False) + 1e-6)
                w_wp = self.cov_ema.clamp(0.0, 1.0)
                return w_wp * wp_z + (1.0 - w_wp) * tp_z
        return logits

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self.base.get_last_hidden()

    def flops_per_sample(self) -> int:
        return self.base.flops_per_sample()


class StandardTransformer(ContinualModelBase):
    """Multi-Layer Transformer Encoder using real nn.MultiheadAttention (trainable Q/K/V/O)."""

    def __init__(
        self,
        d_model: int = 128,
        d_ffn: int = 256,
        d_out: int = 20,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.d_out = d_out
        self.num_layers = num_layers
        self.num_heads = num_heads

        self.attns = nn.ModuleList(
            [nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True) for _ in range(num_layers)]
        )
        self.norms1 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.ffns = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d_model, d_ffn), nn.SiLU(), nn.Linear(d_ffn, d_model))
                for _ in range(num_layers)
            ]
        )
        self.norms2 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.head = nn.Linear(d_model, d_out)
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for attn, n1, ffn, n2 in zip(self.attns, self.norms1, self.ffns, self.norms2):
            attn_out, _ = attn(h, h, h, need_weights=False)
            h = n1(h + attn_out)
            h = n2(h + ffn(h))
        pooled = h.mean(dim=1)
        if not self.training:
            self._last_h = pooled.detach()
        return self.head(pooled)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self, seq_len: int = 64) -> int:
        qkv = self.num_layers * seq_len * (4 * self.d_model * self.d_model)
        attn = self.num_layers * (2 * seq_len * seq_len * self.d_model)
        ffn = self.num_layers * seq_len * (2 * self.d_model * self.d_ffn)
        return 2 * (qkv + attn + ffn + self.d_model * self.d_out)


class _ResNet1DBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=5, stride=stride, padding=2, bias=False)
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=5, stride=1, padding=2, bias=False)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.skip = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(min(8, out_ch), out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class ResNet1D(ContinualModelBase):
    """End-to-End 3-Stage 1D-ResNet for raw wearable/physiological time-series [N, C, T]."""

    def __init__(self, in_ch: int = 9, d_model: int = 128, d_out: int = 6) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.d_model = d_model
        self.d_out = d_out
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )
        self.stage1 = _ResNet1DBlock(32, 64, stride=2)
        self.stage2 = _ResNet1DBlock(64, d_model, stride=2)
        self.stage3 = _ResNet1DBlock(d_model, d_model, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(d_model, d_out)
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stage3(self.stage2(self.stage1(self.stem(x))))
        pooled = self.pool(h).squeeze(-1)
        if not self.training:
            self._last_h = pooled.detach()
        return self.head(pooled)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        return 2 * (
            self.in_ch * 32 * 7 * 64
            + 32 * 64 * 5 * 32
            + 64 * self.d_model * 5 * 16
            + self.d_model * self.d_model * 5 * 8
            + self.d_model * self.d_out
        )
