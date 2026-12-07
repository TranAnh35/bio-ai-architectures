"""Track 1 Native Architectures: TripartiteMGDANNet, DenseMLP, StandardTransformer, ResNet1D (Spec 01 & 02)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .syncytium import BioDivisiveNorm, HomeostaticBioAct, TripartiteAstrocyteSyncytium


class ContinualModelBase(nn.Module):
    """Unified interface for native architectures, drop-in wrappers, and CL baselines."""

    def compute_extra_loss(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        return logits.new_zeros(())

    def post_backward_gate(self) -> None:
        pass

    def post_step_update(self) -> None:
        pass

    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        pass

    def set_active_classes(self, c_lo: int, c_hi: int) -> None:
        pass

    def set_task_id(self, task_id: int) -> None:
        pass

    def set_last_loss(self, loss_val: float) -> None:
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


class TripartiteMGDANNet(ContinualModelBase):
    """Unified Native Tripartite-MGDAN across all vector/flat-image/feature domains."""

    def __init__(
        self,
        d_in: int,
        d_model: int,
        d_out: int,
        num_layers: int = 2,
        num_territories: int = 32,
        top_k: int = 4,
        alpha_res: float = 0.5,
        alpha_tri: float = 1.0,
        activation: str = "silu",
        use_astrocyte: bool = True,
        use_forward_gain: bool = True,
        use_metabolic_gate: bool = True,
        use_lateral_whitening: bool = True,
        use_neuromod_keys: bool = True,
        lock_trunk: bool = True,
        min_trunk_gamma: float = 0.0,
        use_shared_readout: bool = False,
        d_plastic: int = 0,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_model = d_model
        self.d_out = d_out
        self.num_layers = num_layers
        self.alpha_res = alpha_res
        self.alpha_tri = alpha_tri
        self.lock_trunk = lock_trunk
        self.min_trunk_gamma = min_trunk_gamma
        self.use_shared_readout = use_shared_readout or (not use_astrocyte)
        self.use_neuromod_keys = use_neuromod_keys
        self.d_plastic = d_plastic
        if activation == "bio":
            self._act_fn = HomeostaticBioAct(eps_homeo=0.1)
        elif activation == "relu":
            self._act_fn = F.relu
        else:
            self._act_fn = F.silu

        self.in_proj = nn.Linear(d_in, d_model)
        self.trunk = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_layers)])
        self.norms = nn.ModuleList([BioDivisiveNorm(d_model) for _ in range(num_layers)])
        self.shared_head = nn.Linear(d_model, d_out) if self.use_shared_readout else None

        # Optional 2-layer HomeostaticBioAct plastic overflow pathway (Lean 4 D4 & D6)
        if d_plastic > 0:
            self.plastic_net = nn.Sequential(
                nn.Linear(d_in, d_plastic),
                HomeostaticBioAct(eps_homeo=0.1),
                nn.Linear(d_plastic, d_plastic),
                HomeostaticBioAct(eps_homeo=0.1),
                nn.Linear(d_plastic, d_out),
            )
        else:
            self.plastic_net = None

        self.syncytium = TripartiteAstrocyteSyncytium(
            d_in=d_in,
            d_model=d_model,
            d_out=d_out,
            num_layers=num_layers,
            num_territories=num_territories,
            top_k=top_k,
            alpha_tri=alpha_tri,
            use_astrocyte=use_astrocyte,
            use_forward_gain=use_forward_gain,
            use_metabolic_gate=use_metabolic_gate,
            use_lateral_whitening=use_lateral_whitening,
            use_neuromod_keys=use_neuromod_keys,
            num_classes=d_out,
        )
        self.layers = [self.syncytium]
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        if (not self.training) and self.syncytium._w_lat_dirty:
            self.syncytium._refresh_whitening()
        t_use = targets if self.training else None
        pi, idx = self.syncytium.route(x, targets=t_use)
        h = self._act_fn(self.in_proj(x))
        for l, (fc, norm) in enumerate(zip(self.trunk, self.norms)):
            z = fc(h)
            g_l, d_l = self.syncytium.layer_modulation(l, pi, idx)
            gate = self.syncytium.compute_multiplicative_gate(g_l)
            mod = z * gate + d_l
            if self.alpha_res != 0.0:
                h = norm(h + self.alpha_res * self._act_fn(mod))
            else:
                h = norm(self._act_fn(mod))
        if not self.training:
            self._last_h = h.detach()
        y_astro = self.syncytium.associative_readout(h, pi, idx)
        logits = (self.shared_head(h) + y_astro) if self.shared_head is not None else y_astro
        if self.plastic_net is not None and self.syncytium.is_saturated():
            nu = self.syncytium.novelty_gate(x)
            logits = (1.0 - nu) * logits + nu * self.plastic_net(x)
        return logits

    def set_last_loss(self, loss_val: float) -> None:
        self.syncytium.set_last_loss(loss_val)

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        self.syncytium.post_backward_gate()
        if self.lock_trunk:
            gt = self.syncytium.trunk_gamma(self.min_trunk_gamma)
            if gt < 0.999:
                for p in list(self.in_proj.parameters()) + list(self.trunk.parameters()):
                    if p.grad is not None:
                        p.grad.mul_(gt)

    @torch.no_grad()
    def post_step_update(self) -> None:
        self.syncytium.post_step_update()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def get_layer_budgets(self) -> List[float]:
        e = self.syncytium.metabolic_budget
        return [float(e.mean().item()), float(e.min().item()), float(e.max().item())]

    def flops_per_sample(self) -> int:
        trunk = self.d_in * self.d_model + self.num_layers * self.d_model * self.d_model
        route = self.syncytium.M * self.d_in
        mod = self.num_layers * self.syncytium.top_k * self.d_model * 2
        readout = self.syncytium.top_k * self.d_model * self.d_out
        return 2 * (trunk + route + mod + readout)


class DenseMLP(ContinualModelBase):
    """Native Static Dense Residual MLP (param-matched to TripartiteMGDANNet)."""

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
        return 2 * (self.d_in * self.d_hidden + (self.num_layers - 1) * self.d_hidden * self.d_hidden + self.d_hidden * self.d_out)


class StandardTransformer(ContinualModelBase):
    """Authentic Multi-Layer Transformer Encoder using real nn.MultiheadAttention (trainable Q/K/V/O)."""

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
        # x: [N, L, d_model]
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

    def flops_per_sample(self, seq_len: int = 32) -> int:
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
            nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False), nn.GroupNorm(min(8, out_ch), out_ch))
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
        return 2 * (self.in_ch * 32 * 7 * 64 + 32 * 64 * 5 * 32 + 64 * self.d_model * 5 * 16 + self.d_model * self.d_model * 5 * 8 + self.d_model * self.d_out)
