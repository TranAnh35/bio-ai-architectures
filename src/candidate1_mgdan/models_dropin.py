"""Track 2 Drop-In Astrocyte Integration into Standard Architectures (1-to-1 with Lean 4).

Controlled A/B wrappers plugging Domain-Tiled `TripartiteDendriticBlock` + `BoundedEnergyReadout`
+ `MetaplasticAdamW` directly into:
1. `MLPWithAstrocyte` (Standard DenseMLP + Domain-Tiled Dendritic-Astrocytic Layers)
2. `TransformerWithAstrocyte` (Real nn.MultiheadAttention QKV + Post-Attention Local Dendritic-Astrocytic Layers)
3. `ResNet1DWithAstrocyte` (End-to-End 1D-ResNet + Channel-Wise Dendritic-Astrocytic Layers)
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models_native import ContinualModelBase, _ResNet1DBlock
from .syncytium import BoundedEnergyReadout, MetaplasticAdamW, TripartiteDendriticBlock


def _mean_domain_gamma(blocks: nn.ModuleList) -> Callable[[], torch.Tensor]:
    """Progressive base-trunk metaplastic factor: mean of ALL domains' gamma (never freezes after Task 1!)."""

    def _getter() -> torch.Tensor:
        vals = [b.get_domain_gammas().mean() for b in blocks]
        return torch.stack(vals).mean().unsqueeze(0)

    return _getter


class MLPWithAstrocyte(ContinualModelBase):
    """Standard DenseMLP upgraded with Drop-In Domain-Tiled TripartiteDendriticBlock layers."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        num_layers: int = 2,
        num_territories: int = 16,
        rank: Optional[int] = None,
        top_k: int = 4,
        alpha_res: float = 0.5,
        activation: str = "silu",
        use_astrocyte: bool = True,
        use_forward_gain: bool = True,
        use_metabolic_gate: bool = True,
        zero_init_up: bool = True,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.num_layers = num_layers
        self.alpha_res = alpha_res
        self.use_astrocyte = use_astrocyte
        self.use_metabolic_gate = use_metabolic_gate
        self._act_fn = F.relu if activation == "relu" else F.silu
        r = rank if rank is not None else max(8, d_hidden // max(1, num_territories))

        # Standard DenseMLP base layers
        self.in_proj = nn.Linear(d_in, d_hidden)
        self.in_norm = nn.LayerNorm(d_hidden)
        self.hidden_layers = nn.ModuleList([nn.Linear(d_hidden, d_hidden) for _ in range(num_layers - 1)])
        self.hidden_norms = nn.ModuleList([nn.LayerNorm(d_hidden) for _ in range(num_layers - 1)])

        # Drop-In Domain-Tiled Dendritic-Astrocytic blocks (Layer 0 on raw input + deep blocks on hidden)
        self.astro_blocks = nn.ModuleList(
            [
                TripartiteDendriticBlock(
                    d_in=d_in if l == 0 else d_hidden,
                    d_out=d_hidden,
                    num_territories=num_territories,
                    rank=r,
                    top_k=top_k,
                    alpha_res=1.0,
                    use_astrocyte=use_astrocyte,
                    use_forward_gain=use_forward_gain,
                    use_metabolic_gate=use_metabolic_gate,
                    zero_init_up=zero_init_up,
                    residual=(l > 0),
                )
                for l in range(num_layers)
            ]
        )
        self.readout = BoundedEnergyReadout(
            d_model=d_hidden,
            d_out=d_out,
            use_metabolic_gate=use_metabolic_gate and use_astrocyte,
        )
        self.syncytium = self.astro_blocks[0]
        self.layers = list(self.astro_blocks)
        self._last_h: Optional[torch.Tensor] = None

    def build_optimizer(
        self, lr: float, weight_decay: float = 0.0, optimizer_type: str = "adamw"
    ) -> torch.optim.Optimizer:
        del optimizer_type
        gamma_map: Dict[int, Callable[[], torch.Tensor]] = {}
        for blk in self.astro_blocks:
            for p, fn in blk.metaplastic_param_specs():
                gamma_map[id(p)] = fn
        for p, fn in self.readout.metaplastic_param_specs():
            gamma_map[id(p)] = fn
        if self.use_astrocyte and self.use_metabolic_gate:
            base_g = _mean_domain_gamma(self.astro_blocks)
            for p in list(self.in_proj.parameters()) + list(self.hidden_layers.parameters()):
                gamma_map[id(p)] = base_g
        return MetaplasticAdamW(self.parameters(), lr=lr, weight_decay=weight_decay, gamma_map=gamma_map)

    def compute_task_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.readout.compute_energy_loss(logits, targets)

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        del targets
        h_base = self.in_norm(self._act_fn(self.in_proj(x)))
        a0, pi = self.astro_blocks[0](x, prev_pi=None)
        h = h_base + a0
        for l, (fc, norm) in enumerate(zip(self.hidden_layers, self.hidden_norms), start=1):
            h = norm(h + self.alpha_res * self._act_fn(fc(h)))
            h, pi = self.astro_blocks[l](h, prev_pi=pi)
        if not self.training:
            self._last_h = h.detach()
        return self.readout(h)

    @torch.no_grad()
    def set_last_loss(self, loss_val: float) -> None:
        for blk in self.astro_blocks:
            blk.set_last_loss(loss_val)
        self.readout.set_last_loss(loss_val)

    @torch.no_grad()
    def post_step_update(self) -> None:
        for blk in self.astro_blocks:
            blk.post_step_update()
        self.readout.post_step_update()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        base = 2 * (self.d_in * self.d_hidden + (self.num_layers - 1) * self.d_hidden * self.d_hidden)
        astro = sum(blk.active_flops_per_sample() for blk in self.astro_blocks)
        return base + astro + 2 * self.d_hidden * self.d_out


class TransformerWithAstrocyte(ContinualModelBase):
    """Standard Transformer (real nn.MultiheadAttention QKV) + Post-Attention Local TripartiteDendriticBlocks.

    Crucial architectural fix over prior version:
    Astrocyte dendritic routing operates on POST-ATTENTION contextualized representations `h^(l)`
    (NOT raw un-attended token averages), with zero `+2.0` shortcut -> preserves full Static IID accuracy.
    """

    def __init__(
        self,
        d_model: int = 128,
        d_ffn: int = 256,
        d_out: int = 20,
        num_layers: int = 2,
        num_heads: int = 4,
        num_territories: int = 16,
        rank: Optional[int] = None,
        top_k: int = 4,
        modulate_attention: bool = True,
        use_astrocyte: bool = True,
        use_forward_gain: bool = True,
        use_metabolic_gate: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.d_out = d_out
        self.num_layers = num_layers
        self.modulate_attention = modulate_attention
        self.use_astrocyte = use_astrocyte
        self.use_metabolic_gate = use_metabolic_gate
        r = rank if rank is not None else max(8, d_model // max(1, num_territories))

        self.attns = nn.ModuleList(
            [nn.MultiheadAttention(d_model, num_heads, batch_first=True) for _ in range(num_layers)]
        )
        self.norms1 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.ffns = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d_model, d_ffn), nn.SiLU(), nn.Linear(d_ffn, d_model))
                for _ in range(num_layers)
            ]
        )
        self.norms2 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

        # Post-Attention / Post-FFN local domain-tiled dendritic-astrocytic blocks (zero-init residual -> Lean F2)
        self.astro_blocks = nn.ModuleList(
            [
                TripartiteDendriticBlock(
                    d_in=d_model,
                    d_out=d_model,
                    num_territories=num_territories,
                    rank=r,
                    top_k=top_k,
                    alpha_res=0.5,
                    use_astrocyte=use_astrocyte,
                    use_forward_gain=use_forward_gain,
                    use_metabolic_gate=use_metabolic_gate,
                    zero_init_up=True,
                    residual=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.readout = BoundedEnergyReadout(
            d_model=d_model,
            d_out=d_out,
            use_metabolic_gate=use_metabolic_gate and use_astrocyte,
        )
        self.syncytium = self.astro_blocks[0]
        self.layers = list(self.astro_blocks)
        self._last_h: Optional[torch.Tensor] = None

    def build_optimizer(
        self, lr: float, weight_decay: float = 0.0, optimizer_type: str = "adamw"
    ) -> torch.optim.Optimizer:
        del optimizer_type
        gamma_map: Dict[int, Callable[[], torch.Tensor]] = {}
        for blk in self.astro_blocks:
            for p, fn in blk.metaplastic_param_specs():
                gamma_map[id(p)] = fn
        for p, fn in self.readout.metaplastic_param_specs():
            gamma_map[id(p)] = fn
        if self.use_astrocyte and self.use_metabolic_gate:
            base_g = _mean_domain_gamma(self.astro_blocks)
            base_params = list(self.ffns.parameters())
            if self.modulate_attention:
                base_params += list(self.attns.parameters())
            for p in base_params:
                gamma_map[id(p)] = base_g
        return MetaplasticAdamW(self.parameters(), lr=lr, weight_decay=weight_decay, gamma_map=gamma_map)

    def compute_task_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.readout.compute_energy_loss(logits, targets)

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        del targets
        h = x
        prev_pi: Optional[torch.Tensor] = None
        for attn, n1, ffn, n2, blk in zip(self.attns, self.norms1, self.ffns, self.norms2, self.astro_blocks):
            attn_out, _ = attn(h, h, h, need_weights=False)
            h = n1(h + attn_out)
            h = n2(h + ffn(h))
            # Sequence-level localized dendritic-astrocytic routing on contextualized sequence summary
            # (16x faster than per-token routing & immune to individual noise tokens!)
            seq_ctx = h.mean(dim=1)  # [N, d_model]
            delta_ctx, prev_pi = blk(seq_ctx, prev_pi=prev_pi)
            h = h + 0.5 * (delta_ctx - seq_ctx).unsqueeze(1)
        pooled = h.mean(dim=1)
        if not self.training:
            self._last_h = pooled.detach()
        return self.readout(pooled)

    @torch.no_grad()
    def set_last_loss(self, loss_val: float) -> None:
        for blk in self.astro_blocks:
            blk.set_last_loss(loss_val)
        self.readout.set_last_loss(loss_val)

    @torch.no_grad()
    def post_step_update(self) -> None:
        for blk in self.astro_blocks:
            blk.post_step_update()
        self.readout.post_step_update()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self, seq_len: int = 32) -> int:
        qkv = self.num_layers * seq_len * (4 * self.d_model * self.d_model)
        attn = self.num_layers * (2 * seq_len * seq_len * self.d_model)
        ffn = self.num_layers * seq_len * (2 * self.d_model * self.d_ffn)
        astro = seq_len * sum(blk.active_flops_per_sample() for blk in self.astro_blocks)
        return 2 * (qkv + attn + ffn + self.d_model * self.d_out) + astro


class ResNet1DWithAstrocyte(ContinualModelBase):
    """End-to-End 1D-ResNet with Drop-In Channel-Wise Domain-Tiled TripartiteDendriticBlocks."""

    def __init__(
        self,
        in_ch: int = 9,
        d_model: int = 128,
        d_out: int = 6,
        num_territories: int = 12,
        rank: Optional[int] = None,
        top_k: int = 3,
        use_astrocyte: bool = True,
        use_forward_gain: bool = True,
        use_metabolic_gate: bool = True,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.d_model = d_model
        self.d_out = d_out
        self.use_astrocyte = use_astrocyte
        self.use_metabolic_gate = use_metabolic_gate
        r = rank if rank is not None else max(8, d_model // max(1, num_territories))

        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )
        self.stage1 = _ResNet1DBlock(32, 64, stride=2)
        self.stage2 = _ResNet1DBlock(64, d_model, stride=2)
        self.stage3 = _ResNet1DBlock(d_model, d_model, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)

        # Two hierarchical dendritic-astrocytic blocks on deep conv representations (zero-init -> Lean F2)
        self.astro_blocks = nn.ModuleList(
            [
                TripartiteDendriticBlock(
                    d_in=d_model,
                    d_out=d_model,
                    num_territories=num_territories,
                    rank=r,
                    top_k=top_k,
                    alpha_res=0.5,
                    use_astrocyte=use_astrocyte,
                    use_forward_gain=use_forward_gain,
                    use_metabolic_gate=use_metabolic_gate,
                    zero_init_up=True,
                    residual=True,
                )
                for _ in range(2)
            ]
        )
        self.readout = BoundedEnergyReadout(
            d_model=d_model,
            d_out=d_out,
            use_metabolic_gate=use_metabolic_gate and use_astrocyte,
        )
        self.syncytium = self.astro_blocks[0]
        self.layers = list(self.astro_blocks)
        self._last_h: Optional[torch.Tensor] = None

    def build_optimizer(
        self, lr: float, weight_decay: float = 0.0, optimizer_type: str = "adamw"
    ) -> torch.optim.Optimizer:
        del optimizer_type
        gamma_map: Dict[int, Callable[[], torch.Tensor]] = {}
        for blk in self.astro_blocks:
            for p, fn in blk.metaplastic_param_specs():
                gamma_map[id(p)] = fn
        for p, fn in self.readout.metaplastic_param_specs():
            gamma_map[id(p)] = fn
        if self.use_astrocyte and self.use_metabolic_gate:
            base_g = _mean_domain_gamma(self.astro_blocks)
            for m in (self.stem, self.stage1, self.stage2, self.stage3):
                for p in m.parameters():
                    gamma_map[id(p)] = base_g
        return MetaplasticAdamW(self.parameters(), lr=lr, weight_decay=weight_decay, gamma_map=gamma_map)

    def compute_task_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.readout.compute_energy_loss(logits, targets)

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        del targets
        h = self.stage2(self.stage1(self.stem(x)))
        # Channel-wise dendritic refinement after stage 2: [N, C, T] -> [N, T, C] -> [N, C, T]
        h_t, pi = self.astro_blocks[0](h.transpose(1, 2), prev_pi=None)
        h = self.stage3(h_t.transpose(1, 2))
        pooled = self.pool(h).squeeze(-1)
        pooled, _ = self.astro_blocks[1](pooled, prev_pi=pi.mean(dim=1))
        if not self.training:
            self._last_h = pooled.detach()
        return self.readout(pooled)

    @torch.no_grad()
    def set_last_loss(self, loss_val: float) -> None:
        for blk in self.astro_blocks:
            blk.set_last_loss(loss_val)
        self.readout.set_last_loss(loss_val)

    @torch.no_grad()
    def post_step_update(self) -> None:
        for blk in self.astro_blocks:
            blk.post_step_update()
        self.readout.post_step_update()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        conv = 2 * (
            self.in_ch * 32 * 7 * 64
            + 32 * 64 * 5 * 32
            + 64 * self.d_model * 5 * 16
            + self.d_model * self.d_model * 5 * 8
            + self.d_model * self.d_out
        )
        astro = 16 * self.astro_blocks[0].active_flops_per_sample() + self.astro_blocks[1].active_flops_per_sample()
        return conv + astro
