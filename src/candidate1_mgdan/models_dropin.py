"""Track 2 Drop-In Astrocyte Integration into Existing Standard Architectures (Spec 01 & 03).

Controlled A/B wrappers plugging `TripartiteAstrocyteSyncytium` into:
1. `MLPWithAstrocyte` (Standard DenseMLP + Cross-Layer Astrocyte Syncytium)
2. `TransformerWithAstrocyte` (Real nn.MultiheadAttention QKV + FFN + Cross-Layer Astrocyte Syncytium)
3. `ResNet1DWithAstrocyte` (End-to-End 1D-ResNet + Channel-Wise FiLM Astrocyte Syncytium)
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models_native import ContinualModelBase, _ResNet1DBlock
from .syncytium import BioDivisiveNorm, TripartiteAstrocyteSyncytium


class MLPWithAstrocyte(ContinualModelBase):
    """Standard DenseMLP with Drop-In TripartiteAstrocyteSyncytium modulating all hidden layers."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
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
        lock_trunk: bool = True,
        use_shared_readout: bool = False,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.num_layers = num_layers
        self.alpha_res = alpha_res
        self.lock_trunk = lock_trunk
        self.use_neuromod_keys = True
        self.use_shared_readout = use_shared_readout or (not use_astrocyte)
        self._act_fn = F.relu if activation == "relu" else F.silu

        self.in_proj = nn.Linear(d_in, d_hidden)
        self.in_norm = nn.LayerNorm(d_hidden)
        self.hidden_layers = nn.ModuleList([nn.Linear(d_hidden, d_hidden) for _ in range(num_layers - 1)])
        self.hidden_norms = nn.ModuleList([nn.LayerNorm(d_hidden) for _ in range(num_layers - 1)])
        self.shared_head = nn.Linear(d_hidden, d_out) if self.use_shared_readout else None

        self.syncytium = TripartiteAstrocyteSyncytium(
            d_in=d_in,
            d_model=d_hidden,
            d_out=d_out,
            num_layers=num_layers,
            num_territories=num_territories,
            top_k=top_k,
            alpha_tri=alpha_tri,
            use_astrocyte=use_astrocyte,
            use_forward_gain=use_forward_gain,
            use_metabolic_gate=use_metabolic_gate,
            use_lateral_whitening=use_lateral_whitening,
            num_classes=d_out,
        )
        self.layers = [self.syncytium]
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        if (not self.training) and self.syncytium._w_lat_dirty:
            self.syncytium._refresh_whitening()
        pi, idx = self.syncytium.route(x, targets=targets if self.training else None)
        g0, d0 = self.syncytium.layer_modulation(0, pi, idx)
        h = self.in_norm(self._act_fn(self.in_proj(x) * self.syncytium.compute_multiplicative_gate(g0) + d0))
        for l, (fc, norm) in enumerate(zip(self.hidden_layers, self.hidden_norms), start=1):
            gl, dl = self.syncytium.layer_modulation(l, pi, idx)
            z = fc(h) * self.syncytium.compute_multiplicative_gate(gl) + dl
            h = norm(h + self.alpha_res * self._act_fn(z))
        if not self.training:
            self._last_h = h.detach()
        y_astro = self.syncytium.associative_readout(h, pi, idx)
        return (self.shared_head(h) + y_astro) if self.shared_head is not None else y_astro

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        self.syncytium.post_backward_gate()
        if self.lock_trunk:
            gt = self.syncytium.trunk_gamma()
            if gt < 0.999:
                for p in list(self.in_proj.parameters()) + list(self.hidden_layers.parameters()):
                    if p.grad is not None:
                        p.grad.mul_(gt)

    def set_last_loss(self, loss_val: float) -> None:
        self.syncytium.set_last_loss(loss_val)

    @torch.no_grad()
    def post_step_update(self) -> None:
        self.syncytium.post_step_update()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        return 2 * (self.d_in * self.d_hidden + (self.num_layers - 1) * self.d_hidden * self.d_hidden + self.syncytium.top_k * self.d_hidden * self.d_out)


class TransformerWithAstrocyte(ContinualModelBase):
    """Standard Transformer (real nn.MultiheadAttention Q/K/V/O) + Drop-In TripartiteAstrocyteSyncytium.

    When `modulate_attention=True`, the syncytium modulates BOTH Multi-Head Attention outputs
    (protecting Q/K/V/O with slow syncytium brake) AND FFN sublayers.
    """

    def __init__(
        self,
        d_model: int = 128,
        d_ffn: int = 256,
        d_out: int = 20,
        num_layers: int = 2,
        num_heads: int = 4,
        num_territories: int = 20,
        top_k: int = 4,
        alpha_tri: float = 1.0,
        modulate_attention: bool = True,
        use_astrocyte: bool = True,
        use_forward_gain: bool = True,
        use_metabolic_gate: bool = True,
        use_lateral_whitening: bool = True,
        lock_trunk: bool = True,
        use_shared_readout: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.d_out = d_out
        self.num_layers = num_layers
        self.modulate_attention = modulate_attention
        self.lock_trunk = lock_trunk
        self.use_neuromod_keys = True
        self.use_shared_readout = use_shared_readout or (not use_astrocyte)

        self.attns = nn.ModuleList(
            [nn.MultiheadAttention(d_model, num_heads, batch_first=True) for _ in range(num_layers)]
        )
        self.norms1 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.ffn_up = nn.ModuleList([nn.Linear(d_model, d_ffn) for _ in range(num_layers)])
        self.ffn_down = nn.ModuleList([nn.Linear(d_ffn, d_model) for _ in range(num_layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.shared_head = nn.Linear(d_model, d_out) if self.use_shared_readout else None

        # 2*num_layers modulation slots: [0..L-1] for attention output (d_model), [L..2L-1] for FFN output (d_model)
        self.syncytium = TripartiteAstrocyteSyncytium(
            d_in=2 * d_model,
            d_model=d_model,
            d_out=d_out,
            num_layers=2 * num_layers,
            num_territories=num_territories,
            top_k=top_k,
            alpha_tri=alpha_tri,
            use_astrocyte=use_astrocyte,
            use_forward_gain=use_forward_gain,
            use_metabolic_gate=use_metabolic_gate,
            use_lateral_whitening=use_lateral_whitening,
            num_classes=d_out,
        )
        self.layers = [self.syncytium]
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        if (not self.training) and self.syncytium._w_lat_dirty:
            self.syncytium._refresh_whitening()
        pooled_in = torch.cat([x.mean(dim=1), x.max(dim=1).values], dim=-1)
        pi, idx = self.syncytium.route(pooled_in, targets=targets if self.training else None)

        h = x
        for l, (attn, n1, up, down, n2) in enumerate(
            zip(self.attns, self.norms1, self.ffn_up, self.ffn_down, self.norms2)
        ):
            attn_out, _ = attn(h, h, h, need_weights=False)
            if self.modulate_attention:
                ga, da = self.syncytium.layer_modulation(l, pi, idx)
                attn_out = attn_out * self.syncytium.compute_multiplicative_gate(ga).unsqueeze(1) + da.unsqueeze(1)
            h = n1(h + attn_out)

            ffn_out = down(F.silu(up(h)))
            gf, df = self.syncytium.layer_modulation(self.num_layers + l, pi, idx)
            ffn_out = ffn_out * self.syncytium.compute_multiplicative_gate(gf).unsqueeze(1) + df.unsqueeze(1)
            h = n2(h + ffn_out)

        pooled = h.mean(dim=1)
        if not self.training:
            self._last_h = pooled.detach()
        y_astro = self.syncytium.associative_readout(pooled, pi, idx)
        return (self.shared_head(pooled) + y_astro) if self.shared_head is not None else y_astro

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        self.syncytium.post_backward_gate()
        if self.lock_trunk:
            gt = self.syncytium.trunk_gamma()
            if gt < 0.999:
                params = list(self.attns.parameters()) + list(self.ffn_up.parameters()) + list(self.ffn_down.parameters())
                for p in params:
                    if p.grad is not None:
                        p.grad.mul_(gt)

    def set_last_loss(self, loss_val: float) -> None:
        self.syncytium.set_last_loss(loss_val)

    @torch.no_grad()
    def post_step_update(self) -> None:
        self.syncytium.post_step_update()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self, seq_len: int = 32) -> int:
        qkv = self.num_layers * seq_len * (4 * self.d_model * self.d_model)
        attn = self.num_layers * (2 * seq_len * seq_len * self.d_model)
        ffn = self.num_layers * seq_len * (2 * self.d_model * self.d_ffn)
        return 2 * (qkv + attn + ffn + self.syncytium.top_k * self.d_model * self.d_out)


class ResNet1DWithAstrocyte(ContinualModelBase):
    """End-to-End 1D-ResNet with Drop-In Channel-Wise FiLM TripartiteAstrocyteSyncytium."""

    def __init__(
        self,
        in_ch: int = 9,
        d_model: int = 128,
        d_out: int = 6,
        num_territories: int = 18,
        top_k: int = 3,
        alpha_tri: float = 1.0,
        use_astrocyte: bool = True,
        use_forward_gain: bool = True,
        use_metabolic_gate: bool = True,
        use_lateral_whitening: bool = True,
        lock_trunk: bool = True,
        use_shared_readout: bool = False,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.d_model = d_model
        self.d_out = d_out
        self.lock_trunk = lock_trunk
        self.use_neuromod_keys = True
        self.use_shared_readout = use_shared_readout or (not use_astrocyte)

        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )
        self.stage1 = _ResNet1DBlock(32, 64, stride=2)
        self.stage2 = _ResNet1DBlock(64, d_model, stride=2)
        self.stage3 = _ResNet1DBlock(d_model, d_model, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.shared_head = nn.Linear(d_model, d_out) if self.use_shared_readout else None

        # Route using learned stem convolutional features pooled across time -> 32-D
        self.syncytium = TripartiteAstrocyteSyncytium(
            d_in=32,
            d_model=d_model,
            d_out=d_out,
            num_layers=2,
            num_territories=num_territories,
            top_k=top_k,
            alpha_tri=alpha_tri,
            use_astrocyte=use_astrocyte,
            use_forward_gain=use_forward_gain,
            use_metabolic_gate=use_metabolic_gate,
            use_lateral_whitening=use_lateral_whitening,
            num_classes=d_out,
        )
        self.layers = [self.syncytium]
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        if (not self.training) and self.syncytium._w_lat_dirty:
            self.syncytium._refresh_whitening()
        h_stem = self.stem(x)
        ctx = h_stem.mean(dim=-1).detach()  # [N, 32] learned conv stem features
        pi, idx = self.syncytium.route(ctx, targets=targets if self.training else None)

        h = self.stage1(h_stem)
        h = self.stage2(h)
        g0, d0 = self.syncytium.layer_modulation(0, pi, idx)
        h = h * self.syncytium.compute_multiplicative_gate(g0).unsqueeze(-1) + d0.unsqueeze(-1)

        h = self.stage3(h)
        g1, d1 = self.syncytium.layer_modulation(1, pi, idx)
        h = h * self.syncytium.compute_multiplicative_gate(g1).unsqueeze(-1) + d1.unsqueeze(-1)

        pooled = self.pool(h).squeeze(-1)
        if not self.training:
            self._last_h = pooled.detach()
        y_astro = self.syncytium.associative_readout(pooled, pi, idx)
        return (self.shared_head(pooled) + y_astro) if self.shared_head is not None else y_astro

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        self.syncytium.post_backward_gate()
        if self.lock_trunk:
            gt = self.syncytium.trunk_gamma()
            if gt < 0.999:
                for m in (self.stem, self.stage1, self.stage2, self.stage3):
                    for p in m.parameters():
                        if p.grad is not None:
                            p.grad.mul_(gt)

    def set_last_loss(self, loss_val: float) -> None:
        self.syncytium.set_last_loss(loss_val)

    @torch.no_grad()
    def post_step_update(self) -> None:
        self.syncytium.post_step_update()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        return 2 * (self.in_ch * 32 * 7 * 64 + 32 * 64 * 5 * 32 + 64 * self.d_model * 5 * 16 + self.d_model * self.d_model * 5 * 8 + self.syncytium.top_k * self.d_model * self.d_out)
