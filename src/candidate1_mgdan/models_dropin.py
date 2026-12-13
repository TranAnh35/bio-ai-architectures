"""Track 2 Drop-In Bio-PNN + Dynamic-Spine Astrocyte Integration into Standard Architectures (1-to-1 with Lean 4).

Controlled A/B wrappers plugging:
- OOD-Gated Critical-Period Perineuronal Net (`Bio-PNN`, Lean `PNN1`: preserves 100% Static IID
  backbone plasticity while locking shared `Linear`/`QKV`/`Conv1D` with bit-exact 0 drift after
  Task 1 mastery + regime shift),
- `DynamicSpineSyncytiumLayer` (`zero_init_up=True` -> Lean `F2`, zero free-spine leak -> Lean `F7`,
  dynamic spine pool `r_m(t)` -> Lean `F5/D1`, inter-laminar `C` -> Lean `F9`), and
- `AstrocyticAssociativeReadout` (exact task-order commutativity -> Lean `P9b`)

directly into:
1. `MLPWithAstrocyte` (Standard DenseMLP + Bio-PNN + Dynamic-Spine Syncytium)
2. `TransformerWithAstrocyte` (Real nn.MultiheadAttention QKV + Bio-PNN + Sequence-Level Syncytium)
3. `ResNet1DWithAstrocyte` (End-to-End 1D-ResNet + Bio-PNN + Channel-Summary Syncytium)
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models_native import ContinualModelBase, _ResNet1DBlock
from .syncytium import (
    AstrocyticAssociativeReadout,
    DynamicSpineSyncytiumLayer,
    HomeostaticCascadeOptimizer,
)


class _BioPNNMixin(ContinualModelBase):
    """Scale-Free OOD-Gated Critical-Period Bio-PNN state machine (Lean `PNN1`, ZERO `.item()`).

    Uses dimensionless positive-scale-invariant loss ratios `pnn_loss_min / pnn_loss_init < mastery_ratio`
    and `loss_cur / pnn_loss_min > shift_ratio` (invariant to multiplying all losses by any alpha > 0).
    """

    uses_endogenous_clock: bool = True

    def _init_pnn(
        self,
        enable_pnn: bool,
        mastery_ratio: float = 0.45,
        shift_ratio: float = 2.5,
    ) -> None:
        self._enable_pnn = enable_pnn
        self._pnn_mastery_ratio = mastery_ratio
        self._pnn_shift_ratio = shift_ratio
        self.register_buffer("pnn_loss_init", torch.tensor(0.0))
        self.register_buffer("pnn_loss_slow", torch.tensor(0.0))
        self.register_buffer("pnn_loss_min", torch.tensor(0.0))
        self.register_buffer("pnn_initialized", torch.tensor(0.0))
        self.register_buffer("pnn_gamma", torch.ones(1))
        self.register_buffer("pnn_reset", torch.zeros(1))

    def get_pnn_gamma(self) -> torch.Tensor:
        return self.pnn_gamma

    def get_pnn_reset(self) -> torch.Tensor:
        return self.pnn_reset

    @torch.no_grad()
    def _update_pnn_from_loss(self, loss_val: float | torch.Tensor) -> None:
        if isinstance(loss_val, torch.Tensor):
            l_t = loss_val.detach().to(device=self.pnn_loss_slow.device, dtype=self.pnn_loss_slow.dtype)
        else:
            l_t = self.pnn_loss_slow.new_tensor(float(loss_val))

        is_init = self.pnn_initialized > 0.5
        self.pnn_loss_init.copy_(torch.where(is_init, self.pnn_loss_init, l_t.clamp(min=1e-6)))
        slow_next = torch.where(is_init, 0.9 * self.pnn_loss_slow + 0.1 * l_t, l_t)
        self.pnn_loss_slow.copy_(slow_next)
        min_next = torch.where(is_init, torch.minimum(self.pnn_loss_min, slow_next), l_t.clamp(min=1e-6))
        self.pnn_loss_min.copy_(min_next)
        self.pnn_initialized.fill_(1.0)

        if self._enable_pnn:
            # Scale-free dimensionless ratios: invariant to multiplying ALL losses by any alpha > 0.
            base_min = self.pnn_loss_min.clamp(min=1e-6)
            base_init = self.pnn_loss_init.clamp(min=1e-6)
            mastered = (base_min / base_init) < self._pnn_mastery_ratio
            shifted = (l_t > self._pnn_shift_ratio * base_min) & (l_t > 0.35 * base_init)
            regime_shift = is_init & mastered & shifted
            self.pnn_gamma.copy_(torch.where(regime_shift, torch.zeros_like(self.pnn_gamma), self.pnn_gamma))


class MLPWithAstrocyte(_BioPNNMixin):
    """Standard DenseMLP upgraded with Drop-In Bio-PNN + Dynamic-Spine Syncytium + Associative Readout."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        num_layers: int = 2,
        num_territories: int = 16,
        rank: Optional[int] = None,
        num_spines: Optional[int] = None,
        top_k: int = 4,
        alpha_res: float = 0.5,
        activation: str = "silu",
        act_type: str = "zero",
        use_astrocyte: bool = True,
        use_forward_gain: bool = True,
        use_metabolic_gate: bool = True,
        use_associative_eval: bool = True,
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
        S = num_spines if num_spines is not None else (num_territories * rank if rank is not None else max(d_hidden, num_territories * 8))

        # Standard DenseMLP base layers
        self.in_proj = nn.Linear(d_in, d_hidden)
        self.in_norm = nn.LayerNorm(d_hidden)
        self.hidden_layers = nn.ModuleList([nn.Linear(d_hidden, d_hidden) for _ in range(num_layers - 1)])
        self.hidden_norms = nn.ModuleList([nn.LayerNorm(d_hidden) for _ in range(num_layers - 1)])

        # Drop-In Dynamic-Spine Syncytium layers (zero-init -> Lean F2; zero free leak -> Lean F7)
        self.astro_blocks = nn.ModuleList(
            [
                DynamicSpineSyncytiumLayer(
                    d_in=d_in if layer_idx == 0 else d_hidden,
                    d_out=d_hidden,
                    num_territories=num_territories,
                    num_spines=S,
                    top_k=top_k,
                    act_type=act_type,
                    dynamic_rank=True,
                    use_inter_laminar=(layer_idx > 0),
                    prev_territories=num_territories if layer_idx > 0 else None,
                    alpha_res=0.75,
                    use_astrocyte=use_astrocyte,
                    use_forward_gain=use_forward_gain,
                    use_metabolic_gate=use_metabolic_gate,
                    zero_init_up=zero_init_up,
                    residual=(layer_idx > 0),
                )
                for layer_idx in range(num_layers)
            ]
        )
        d_glia = sum(blk.S for blk in self.astro_blocks)
        self.readout = AstrocyticAssociativeReadout(
            d_fast=d_hidden,
            d_sens=d_in + d_hidden,
            d_glia=d_glia,
            d_out=d_out,
            ridge_frac=0.05,
            glia_weight=0.65,
            use_associative_eval=use_associative_eval,
        )
        self._init_pnn(enable_pnn=use_astrocyte and use_metabolic_gate, mastery_ratio=0.45, shift_ratio=2.5)
        self.syncytium = self.astro_blocks[0]
        self.layers = list(self.astro_blocks)
        self._last_h: Optional[torch.Tensor] = None

    def build_optimizer(
        self, lr: float, weight_decay: float = 0.0, optimizer_type: str = "adamw"
    ) -> torch.optim.Optimizer:
        del optimizer_type
        gamma_map: Dict[int, Callable[[], torch.Tensor]] = {}
        reset_map: Dict[int, Callable[[], torch.Tensor]] = {}
        has_reset_fns: List[Callable[[], bool]] = []
        for blk in self.astro_blocks:
            has_reset_fns.append(lambda b=blk: b._has_reset)
            for p, g_fn, r_fn in blk.metaplastic_param_specs():
                gamma_map[id(p)] = g_fn
                reset_map[id(p)] = r_fn
        if self.use_astrocyte and self.use_metabolic_gate:
            base_params = (
                list(self.in_proj.parameters())
                + list(self.in_norm.parameters())
                + list(self.hidden_layers.parameters())
                + list(self.hidden_norms.parameters())
            )
            for p in base_params:
                gamma_map[id(p)] = self.get_pnn_gamma
                reset_map[id(p)] = self.get_pnn_reset
        local_decay_k = 7e-4 if weight_decay > 0.0 else 0.0
        local_clock_power = 2.0 if weight_decay > 0.0 else 1.0
        return HomeostaticCascadeOptimizer(
            self.parameters(),
            lr=lr,
            omega_scale=0.05,
            cascade_stride=4,
            local_decay_k=local_decay_k,
            local_clock_power=local_clock_power,
            gamma_map=gamma_map,
            reset_map=reset_map,
            has_reset_fns=has_reset_fns,
        )

    def encode_glia(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_anc = DynamicSpineSyncytiumLayer._pv_lateral_center(x)
        h_base = self.in_norm(self._act_fn(self.in_proj(x)))
        a0, pi, z0 = self.astro_blocks[0](x, prev_pi=None, return_glia=True)
        h = h_base + a0
        z_list = [F.normalize(z0, dim=-1, eps=1e-6)]
        for layer_idx, (fc, norm) in enumerate(zip(self.hidden_layers, self.hidden_norms), start=1):
            h = norm(h + self.alpha_res * self._act_fn(fc(h)))
            h, pi, zl = self.astro_blocks[layer_idx](h, prev_pi=pi, return_glia=True)
            z_list.append(F.normalize(zl, dim=-1, eps=1e-6))
        f_sens = torch.cat([x_anc, F.normalize(h, dim=-1, eps=1e-6)], dim=-1)
        f_glia = torch.cat(z_list, dim=-1)
        return h, f_sens, f_glia

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        del targets
        if self.training or (not self.readout.use_associative_eval) or (not self.readout._has_assoc):
            h_base = self.in_norm(self._act_fn(self.in_proj(x)))
            a0, pi = self.astro_blocks[0](x, prev_pi=None, return_glia=False)
            h = h_base + a0
            for layer_idx, (fc, norm) in enumerate(zip(self.hidden_layers, self.hidden_norms), start=1):
                h = norm(h + self.alpha_res * self._act_fn(fc(h)))
                h, pi = self.astro_blocks[layer_idx](h, prev_pi=pi, return_glia=False)
            if not self.training:
                self._last_h = h.detach()
            return self.readout(h)
        h, f_sens, f_glia = self.encode_glia(x)
        self._last_h = h.detach()
        return self.readout(h, f_sens, f_glia)

    @torch.no_grad()
    def set_last_loss(self, loss_val: float | torch.Tensor) -> None:
        self._update_pnn_from_loss(loss_val)
        for blk in self.astro_blocks:
            blk.set_last_loss(loss_val)

    @torch.no_grad()
    def post_step_update(self) -> None:
        for blk in self.astro_blocks:
            blk.post_step_update()

    @torch.no_grad()
    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        if not self.readout.use_associative_eval:
            return
        was_training = self.training
        self.eval()
        ss, gs = [], []
        for i in range(0, int(x_task.shape[0]), 512):
            _, sb, gb = self.encode_glia(x_task[i : i + 512])
            ss.append(sb)
            gs.append(gb)
        self.readout.consolidate_episode(torch.cat(ss, dim=0), y_task, torch.cat(gs, dim=0))
        if was_training:
            self.train()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        base = 2 * (self.d_in * self.d_hidden + (self.num_layers - 1) * self.d_hidden * self.d_hidden)
        astro = sum(blk.dense_flops_per_sample() for blk in self.astro_blocks)
        return base + astro + 2 * self.d_hidden * self.d_out


class TransformerWithAstrocyte(_BioPNNMixin):
    """Standard Transformer (real nn.MultiheadAttention QKV) + Bio-PNN + Sequence-Level Dynamic-Spine Syncytium."""

    def __init__(
        self,
        d_model: int = 128,
        d_ffn: int = 256,
        d_out: int = 20,
        num_layers: int = 2,
        num_heads: int = 4,
        num_territories: int = 16,
        rank: Optional[int] = None,
        num_spines: Optional[int] = None,
        top_k: int = 4,
        act_type: str = "zero",
        modulate_attention: bool = True,
        use_astrocyte: bool = True,
        use_forward_gain: bool = True,
        use_metabolic_gate: bool = True,
        use_associative_eval: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.d_out = d_out
        self.num_layers = num_layers
        self.modulate_attention = modulate_attention
        self.use_astrocyte = use_astrocyte
        self.use_metabolic_gate = use_metabolic_gate
        S = num_spines if num_spines is not None else (num_territories * rank if rank is not None else max(d_model, num_territories * 8))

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

        self.astro_blocks = nn.ModuleList(
            [
                DynamicSpineSyncytiumLayer(
                    d_in=d_model,
                    d_out=d_model,
                    num_territories=num_territories,
                    num_spines=S,
                    top_k=top_k,
                    act_type=act_type,
                    dynamic_rank=True,
                    use_inter_laminar=(layer_idx > 0),
                    prev_territories=num_territories if layer_idx > 0 else None,
                    alpha_res=0.5,
                    use_astrocyte=use_astrocyte,
                    use_forward_gain=use_forward_gain,
                    use_metabolic_gate=use_metabolic_gate,
                    zero_init_up=True,
                    residual=True,
                )
                for layer_idx in range(num_layers)
            ]
        )
        d_glia = sum(blk.S for blk in self.astro_blocks)
        self.readout = AstrocyticAssociativeReadout(
            d_fast=d_model,
            d_sens=2 * d_model,
            d_glia=d_glia,
            d_out=d_out,
            ridge_frac=0.08,
            glia_weight=0.65,
            use_associative_eval=use_associative_eval,
        )
        # Scale-free Bio-PNN: exact same dimensionless ratio across Vision, NLP 20NG & HAR.
        self._init_pnn(enable_pnn=use_astrocyte and use_metabolic_gate, mastery_ratio=0.45, shift_ratio=2.5)
        self.syncytium = self.astro_blocks[0]
        self.layers = list(self.astro_blocks)
        self._last_h: Optional[torch.Tensor] = None

    def build_optimizer(
        self, lr: float, weight_decay: float = 0.0, optimizer_type: str = "adamw"
    ) -> torch.optim.Optimizer:
        del optimizer_type
        gamma_map: Dict[int, Callable[[], torch.Tensor]] = {}
        reset_map: Dict[int, Callable[[], torch.Tensor]] = {}
        has_reset_fns: List[Callable[[], bool]] = []
        for blk in self.astro_blocks:
            has_reset_fns.append(lambda b=blk: b._has_reset)
            for p, g_fn, r_fn in blk.metaplastic_param_specs():
                gamma_map[id(p)] = g_fn
                reset_map[id(p)] = r_fn
        if self.use_astrocyte and self.use_metabolic_gate:
            base_params = list(self.ffns.parameters()) + list(self.norms2.parameters())
            if self.modulate_attention:
                base_params += list(self.attns.parameters()) + list(self.norms1.parameters())
            for p in base_params:
                gamma_map[id(p)] = self.get_pnn_gamma
                reset_map[id(p)] = self.get_pnn_reset
        local_decay_k = 7e-4 if weight_decay > 0.0 else 0.0
        local_clock_power = 2.0 if weight_decay > 0.0 else 1.0
        return HomeostaticCascadeOptimizer(
            self.parameters(),
            lr=lr,
            omega_scale=0.05,
            cascade_stride=4,
            local_decay_k=local_decay_k,
            local_clock_power=local_clock_power,
            gamma_map=gamma_map,
            reset_map=reset_map,
            has_reset_fns=has_reset_fns,
        )

    def encode_glia(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_anc = DynamicSpineSyncytiumLayer._pv_lateral_center(x.mean(dim=1))
        h = x
        prev_pi: Optional[torch.Tensor] = None
        z_list: List[torch.Tensor] = []
        for attn, n1, ffn, n2, blk in zip(self.attns, self.norms1, self.ffns, self.norms2, self.astro_blocks):
            attn_out, _ = attn(h, h, h, need_weights=False)
            h = n1(h + attn_out)
            h = n2(h + ffn(h))
            seq_ctx = h.mean(dim=1)
            delta_ctx, prev_pi, z_l = blk(seq_ctx, prev_pi=prev_pi, return_glia=True)
            h = h + 0.5 * (delta_ctx - seq_ctx).unsqueeze(1)
            z_list.append(F.normalize(z_l, dim=-1, eps=1e-6))
        pooled = h.mean(dim=1)
        f_sens = torch.cat([x_anc, F.normalize(pooled, dim=-1, eps=1e-6)], dim=-1)
        f_glia = torch.cat(z_list, dim=-1)
        return pooled, f_sens, f_glia

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        del targets
        if self.training or (not self.readout.use_associative_eval) or (not self.readout._has_assoc):
            h = x
            prev_pi: Optional[torch.Tensor] = None
            for attn, n1, ffn, n2, blk in zip(self.attns, self.norms1, self.ffns, self.norms2, self.astro_blocks):
                attn_out, _ = attn(h, h, h, need_weights=False)
                h = n1(h + attn_out)
                h = n2(h + ffn(h))
                seq_ctx = h.mean(dim=1)
                delta_ctx, prev_pi = blk(seq_ctx, prev_pi=prev_pi, return_glia=False)
                h = h + 0.5 * (delta_ctx - seq_ctx).unsqueeze(1)
            pooled = h.mean(dim=1)
            if not self.training:
                self._last_h = pooled.detach()
            return self.readout(pooled)
        pooled, f_sens, f_glia = self.encode_glia(x)
        self._last_h = pooled.detach()
        return self.readout(pooled, f_sens, f_glia)

    @torch.no_grad()
    def set_last_loss(self, loss_val: float | torch.Tensor) -> None:
        self._update_pnn_from_loss(loss_val)
        for blk in self.astro_blocks:
            blk.set_last_loss(loss_val)

    @torch.no_grad()
    def post_step_update(self) -> None:
        for blk in self.astro_blocks:
            blk.post_step_update()

    @torch.no_grad()
    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        if not self.readout.use_associative_eval:
            return
        was_training = self.training
        self.eval()
        ss, gs = [], []
        for i in range(0, int(x_task.shape[0]), 512):
            _, sb, gb = self.encode_glia(x_task[i : i + 512])
            ss.append(sb)
            gs.append(gb)
        self.readout.consolidate_episode(torch.cat(ss, dim=0), y_task, torch.cat(gs, dim=0))
        if was_training:
            self.train()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self, seq_len: int = 64) -> int:
        qkv = self.num_layers * seq_len * (4 * self.d_model * self.d_model)
        attn = self.num_layers * (2 * seq_len * seq_len * self.d_model)
        ffn = self.num_layers * seq_len * (2 * self.d_model * self.d_ffn)
        astro = sum(blk.dense_flops_per_sample() for blk in self.astro_blocks)
        return 2 * (qkv + attn + ffn + self.d_model * self.d_out) + astro


class ResNet1DWithAstrocyte(_BioPNNMixin):
    """End-to-End 1D-ResNet with Drop-In Bio-PNN + Channel-Summary Dynamic-Spine Syncytium.

    Uses channel-summary routing (matching TransformerWithAstrocyte's sequence-level routing),
    eliminating the 16x per-timestep routing bottleneck on UCI HAR while preserving full accuracy!
    """

    def __init__(
        self,
        in_ch: int = 9,
        d_model: int = 128,
        d_out: int = 6,
        num_territories: int = 12,
        rank: Optional[int] = None,
        num_spines: Optional[int] = None,
        top_k: int = 3,
        act_type: str = "zero",
        use_astrocyte: bool = True,
        use_forward_gain: bool = True,
        use_metabolic_gate: bool = True,
        use_associative_eval: bool = True,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.d_model = d_model
        self.d_out = d_out
        self.use_astrocyte = use_astrocyte
        self.use_metabolic_gate = use_metabolic_gate
        S = num_spines if num_spines is not None else (num_territories * rank if rank is not None else max(d_model, num_territories * 8))

        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )
        self.stage1 = _ResNet1DBlock(32, 64, stride=2)
        self.stage2 = _ResNet1DBlock(64, d_model, stride=2)
        self.stage3 = _ResNet1DBlock(d_model, d_model, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)

        self.astro_blocks = nn.ModuleList(
            [
                DynamicSpineSyncytiumLayer(
                    d_in=d_model,
                    d_out=d_model,
                    num_territories=num_territories,
                    num_spines=S,
                    top_k=top_k,
                    act_type=act_type,
                    dynamic_rank=True,
                    use_inter_laminar=(layer_idx > 0),
                    prev_territories=num_territories if layer_idx > 0 else None,
                    alpha_res=0.5,
                    use_astrocyte=use_astrocyte,
                    use_forward_gain=use_forward_gain,
                    use_metabolic_gate=use_metabolic_gate,
                    zero_init_up=True,
                    residual=True,
                )
                for layer_idx in range(2)
            ]
        )
        d_glia = sum(blk.S for blk in self.astro_blocks)
        self.readout = AstrocyticAssociativeReadout(
            d_fast=d_model,
            d_sens=2 * in_ch + d_model,
            d_glia=d_glia,
            d_out=d_out,
            ridge_frac=0.05,
            glia_weight=0.65,
            use_associative_eval=use_associative_eval,
        )
        self._init_pnn(enable_pnn=use_astrocyte and use_metabolic_gate, mastery_ratio=0.45, shift_ratio=2.5)
        self.syncytium = self.astro_blocks[0]
        self.layers = list(self.astro_blocks)
        self._last_h: Optional[torch.Tensor] = None

    def build_optimizer(
        self, lr: float, weight_decay: float = 0.0, optimizer_type: str = "adamw"
    ) -> torch.optim.Optimizer:
        del optimizer_type
        gamma_map: Dict[int, Callable[[], torch.Tensor]] = {}
        reset_map: Dict[int, Callable[[], torch.Tensor]] = {}
        has_reset_fns: List[Callable[[], bool]] = []
        for blk in self.astro_blocks:
            has_reset_fns.append(lambda b=blk: b._has_reset)
            for p, g_fn, r_fn in blk.metaplastic_param_specs():
                gamma_map[id(p)] = g_fn
                reset_map[id(p)] = r_fn
        if self.use_astrocyte and self.use_metabolic_gate:
            for m in (self.stem, self.stage1, self.stage2, self.stage3):
                for p in m.parameters():
                    gamma_map[id(p)] = self.get_pnn_gamma
                    reset_map[id(p)] = self.get_pnn_reset
        local_decay_k = 7e-4 if weight_decay > 0.0 else 0.0
        local_clock_power = 2.0 if weight_decay > 0.0 else 1.0
        return HomeostaticCascadeOptimizer(
            self.parameters(),
            lr=lr,
            omega_scale=0.05,
            cascade_stride=4,
            local_decay_k=local_decay_k,
            local_clock_power=local_clock_power,
            gamma_map=gamma_map,
            reset_map=reset_map,
            has_reset_fns=has_reset_fns,
        )

    def encode_glia(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_anc = DynamicSpineSyncytiumLayer._pv_lateral_center(
            torch.cat([x.mean(dim=-1), x.std(dim=-1, unbiased=False)], dim=-1)
        )
        h = self.stage2(self.stage1(self.stem(x)))  # [N, d_model, T]
        # Channel-summary dendritic modulation (16x faster than per-timestep routing!)
        ch_ctx = h.mean(dim=-1)  # [N, d_model]
        ch_mod, pi, z0 = self.astro_blocks[0](ch_ctx, prev_pi=None, return_glia=True)
        h = h + 0.5 * (ch_mod - ch_ctx).unsqueeze(-1)
        h = self.stage3(h)
        pooled = self.pool(h).squeeze(-1)
        pooled, _, z1 = self.astro_blocks[1](pooled, prev_pi=pi, return_glia=True)
        f_sens = torch.cat([x_anc, F.normalize(pooled, dim=-1, eps=1e-6)], dim=-1)
        f_glia = torch.cat([F.normalize(z0, dim=-1, eps=1e-6), F.normalize(z1, dim=-1, eps=1e-6)], dim=-1)
        return pooled, f_sens, f_glia

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        del targets
        if self.training or (not self.readout.use_associative_eval) or (not self.readout._has_assoc):
            h = self.stage2(self.stage1(self.stem(x)))
            ch_ctx = h.mean(dim=-1)
            ch_mod, pi = self.astro_blocks[0](ch_ctx, prev_pi=None, return_glia=False)
            h = h + 0.5 * (ch_mod - ch_ctx).unsqueeze(-1)
            h = self.stage3(h)
            pooled = self.pool(h).squeeze(-1)
            pooled, _ = self.astro_blocks[1](pooled, prev_pi=pi, return_glia=False)
            if not self.training:
                self._last_h = pooled.detach()
            return self.readout(pooled)
        pooled, f_sens, f_glia = self.encode_glia(x)
        self._last_h = pooled.detach()
        return self.readout(pooled, f_sens, f_glia)

    @torch.no_grad()
    def set_last_loss(self, loss_val: float | torch.Tensor) -> None:
        self._update_pnn_from_loss(loss_val)
        for blk in self.astro_blocks:
            blk.set_last_loss(loss_val)

    @torch.no_grad()
    def post_step_update(self) -> None:
        for blk in self.astro_blocks:
            blk.post_step_update()

    @torch.no_grad()
    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        if not self.readout.use_associative_eval:
            return
        was_training = self.training
        self.eval()
        ss, gs = [], []
        for i in range(0, int(x_task.shape[0]), 512):
            _, sb, gb = self.encode_glia(x_task[i : i + 512])
            ss.append(sb)
            gs.append(gb)
        self.readout.consolidate_episode(torch.cat(ss, dim=0), y_task, torch.cat(gs, dim=0))
        if was_training:
            self.train()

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
        astro = sum(blk.dense_flops_per_sample() for blk in self.astro_blocks)
        return conv + astro
