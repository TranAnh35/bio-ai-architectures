"""Track 1 Native Architectures: Unified Domain-Tiled TripartiteMGDANNet, DenseMLP, StandardTransformer, ResNet1D."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .syncytium import (
    AstrocyticAssociativeReadout,
    BioDivisiveNorm,
    DynamicSpineSyncytiumLayer,
    HomeostaticCascadeOptimizer,
    MetaplasticAdamW,
    TerritoryLocalAssociativeReadout,
)


class ContinualModelBase(nn.Module):
    """Unified interface for native architectures, drop-in wrappers, and CL baselines."""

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
        """Optional task-boundary-free online capture hook (no-op by default)."""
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


class TripartiteMGDANNet(ContinualModelBase):
    """Unified First-Principles Dynamic-Spine Dendritic-Astrocytic Network (1-to-1 with 13-Module Mathlib4).

    Core biological mechanisms (verified in `formal/mgdan/MGDAN/`):
    - PV+ Lateral Centering (Lean P0a/P0b/P0c) + Error-Guided BCM Sliding Receptive Radius (Lean P1c/E3/R1)
    - Dynamic Astrocyte-Owned Spine Pool `r_m(t) = sum_s A[m, s]` with Synaptogenesis & MEGF10 Pruning (Lean F5/F6/F7/D1)
    - Inter-Laminar Hebbian Gap-Junction Coupling `C^(l-1 -> l)` (Lean F9) + ZeroAct (`phi(z) = z`, Lean E1b/E2)
    - Decoupled Two-Stream Equiangular Zero-Mean Associative Memory (Lean MG1c/MG3a/MG3b/OS1a/P9b)
    - Local-Clock Homeostatic Benna–Fusi Cascade Optimizer (Lean VD1a–VD1d/MC1–MC4/LoP2–LoP3/OS2a–OS2b)
    """

    uses_endogenous_clock: bool = True

    def __init__(
        self,
        d_in: int,
        d_model: int,
        d_out: int,
        num_layers: int = 2,
        num_territories: int = 16,
        rank: Optional[int] = None,
        num_spines: Optional[int] = None,
        top_k: int = 4,
        act_type: str = "zero",
        dynamic_rank: bool = True,
        alpha_res: float = 0.75,
        use_astrocyte: bool = True,
        use_forward_gain: bool = True,
        use_metabolic_gate: bool = True,
        use_associative_eval: bool = True,
        use_structural_plasticity: bool = True,
        use_cascade_optimizer: bool = True,
        ridge_frac: float = 0.05,
        readout_mode: Literal["dual", "territory_local"] = "dual",
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_model = d_model
        self.d_out = d_out
        self.num_layers = num_layers
        self.num_territories = num_territories
        self.top_k = min(top_k, num_territories)
        if num_spines is not None:
            self.num_spines = num_spines
        elif rank is not None:
            self.num_spines = num_territories * rank
        else:
            self.num_spines = max(d_model, num_territories * 8)
        self.rank = max(1, self.num_spines // max(1, num_territories))
        self.act_type = act_type
        self.use_astrocyte = use_astrocyte
        self.use_forward_gain = use_forward_gain
        self.use_metabolic_gate = use_metabolic_gate
        self.use_associative_eval = use_associative_eval
        self.use_structural_plasticity = use_structural_plasticity
        self.use_cascade_optimizer = use_cascade_optimizer
        self.readout_mode = readout_mode

        # Minimal fixed orthonormal sensory bridge preserving full input geometry into d_model (no random expansion)
        W_bridge = torch.empty(d_in, d_model)
        nn.init.orthogonal_(W_bridge)
        self.register_buffer("W_bridge", W_bridge)
        self.norm0 = BioDivisiveNorm(d_model)

        blocks: List[DynamicSpineSyncytiumLayer] = []
        for layer_idx in range(num_layers):
            in_dim = d_in if layer_idx == 0 else d_model
            blocks.append(
                DynamicSpineSyncytiumLayer(
                    d_in=in_dim,
                    d_out=d_model,
                    num_territories=num_territories,
                    num_spines=self.num_spines,
                    top_k=self.top_k,
                    act_type=act_type,
                    dynamic_rank=dynamic_rank,
                    use_inter_laminar=(layer_idx > 0),
                    prev_territories=num_territories if layer_idx > 0 else None,
                    tau_a=3.0,
                    astro_stride=8,
                    alpha_res=alpha_res,
                    use_astrocyte=use_astrocyte,
                    use_forward_gain=use_forward_gain,
                    use_metabolic_gate=use_metabolic_gate,
                    use_structural_updates=use_structural_plasticity,
                    zero_init_up=False,
                    residual=(layer_idx > 0),
                )
            )
        self.blocks = nn.ModuleList(blocks)

        if readout_mode == "territory_local":
            # Block-Diagonal Territory-Local Astrocytic Memory (Lean DC3: ZERO raw x_hat bypass, M-fold less RAM!)
            r_loc = max(1, self.blocks[0].S // max(1, num_territories))
            self._r_loc = r_loc
            W_basal = torch.randn(num_territories, r_loc, d_in) / math.sqrt(float(max(1, d_in)))
            self.register_buffer("W_basal_local", W_basal)
            self.readout: nn.Module = TerritoryLocalAssociativeReadout(
                num_territories=num_territories,
                r_feat=r_loc,
                d_fast=d_model,
                d_out=d_out,
                ridge_frac=ridge_frac,
                use_associative_eval=use_associative_eval,
            )
        else:
            self._r_loc = 0
            self.W_basal_local = None
            d_glia = d_model + sum(blk.S for blk in self.blocks)
            self.readout = AstrocyticAssociativeReadout(
                d_fast=d_model,
                d_sens=d_in,
                d_glia=d_glia,
                d_out=d_out,
                ridge_frac=ridge_frac,
                glia_weight=0.35,
                use_associative_eval=use_associative_eval,
            )
        self.register_buffer("_loss_acc", torch.tensor(0.0))
        self._loss_step_cnt: int = 0
        # Canonical handle for guardrail & knockout inspection (Layer 0 primary syncytium)
        self.syncytium = self.blocks[0]
        self.layers = list(self.blocks)
        self._last_h: Optional[torch.Tensor] = None

    def build_optimizer(
        self, lr: float, weight_decay: float = 0.0, optimizer_type: str = "adamw"
    ) -> torch.optim.Optimizer:
        del optimizer_type  # Co-designed Local-Clock Homeostatic Cascade Optimizer (Lean VD1 + MC + LoP + OS2 + SF4)
        gamma_map: Dict[int, Callable[[], torch.Tensor]] = {}
        reset_map: Dict[int, Callable[[], torch.Tensor]] = {}
        has_reset_fns: List[Callable[[], bool]] = []
        for blk in self.blocks:
            has_reset_fns.append(lambda b=blk: b._has_reset)
            for p, g_fn, r_fn in blk.metaplastic_param_specs():
                gamma_map[id(p)] = g_fn
                reset_map[id(p)] = r_fn
        if not self.use_cascade_optimizer:
            # E4 lifecycle ablation: cascade OFF -> MetaplasticAdamW (preserves gamma_map/reset_map cleanly!).
            return MetaplasticAdamW(
                self.parameters(),
                lr=lr,
                weight_decay=0.0,
                gamma_map=gamma_map,
                reset_map=reset_map,
            )
        # Static weight decay toward 0 ELIMINATED (Lean VD1c); Hill-2 critical-period local clock (Lean SF4b)!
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

    def encode_glia(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute deep representation `h`, anchored PV+ sensory stream `x_hat`, and sparse glial code `f_glia`."""
        x_hat = DynamicSpineSyncytiumLayer._pv_lateral_center(x)
        h_bridge = self.norm0(torch.matmul(x, self.W_bridge))
        z_list: List[torch.Tensor] = []
        pi: Optional[torch.Tensor] = None
        h = x
        for layer_idx, blk in enumerate(self.blocks):
            h_out, pi, z_l = blk(h, prev_pi=pi if layer_idx > 0 else None, return_glia=True)
            h = self.norm0(h_bridge + h_out) if layer_idx == 0 else h_out
            z_list.append(F.normalize(z_l, dim=-1, eps=1e-6))
        z_list.append(F.normalize(h, dim=-1, eps=1e-6))
        f_glia = torch.cat(z_list, dim=-1)
        return h, x_hat, f_glia

    def _forward_backbone_fast(self, x: torch.Tensor) -> torch.Tensor:
        """Fast training backbone skipping unused `x_hat`/`f_glia` normalization & concatenation."""
        h_bridge = self.norm0(torch.matmul(x, self.W_bridge))
        pi: Optional[torch.Tensor] = None
        h = x
        for layer_idx, blk in enumerate(self.blocks):
            h_out, pi = blk(h, prev_pi=pi if layer_idx > 0 else None, return_glia=False)
            h = self.norm0(h_bridge + h_out) if layer_idx == 0 else h_out
        return h

    def _encode_territory_local(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(h, pi_0, u_local)` for block-diagonal territory-local associative memory (Lean DC3)."""
        h = self._forward_backbone_fast(x)
        b0 = self.blocks[0]
        pi0, _, _ = b0.route(x, prev_pi=None)
        u_basal = torch.einsum("bd,mrd->bmr", x, self.W_basal_local)  # type: ignore[arg-type]
        u_apical_all = F.linear(x, b0.W_down, b0.b_down)
        u_apical = u_apical_all[:, : b0.M * self._r_loc].reshape(x.shape[0], b0.M, self._r_loc)
        u_local = F.relu(u_basal + 0.5 * u_apical)
        return h, pi0, u_local

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Pure forward pass (Lean F1: `targets` strictly ignored in BOTH train() and eval()!)."""
        del targets
        if self.training or (not self.readout.use_associative_eval) or (not self.readout._has_assoc):
            h = self._forward_backbone_fast(x)
            if not self.training:
                self._last_h = h.detach()
            return self.readout(h)
        if self.readout_mode == "territory_local":
            h, pi0, u_local = self._encode_territory_local(x)
            self._last_h = h.detach()
            return self.readout(h, pi0, u_local)
        h, x_hat, f_glia = self.encode_glia(x)
        self._last_h = h.detach()
        return self.readout(h, x_hat, f_glia)

    @torch.no_grad()
    def set_last_loss(self, loss_val: float | torch.Tensor) -> None:
        for blk in self.blocks:
            blk.set_last_loss(loss_val)

    @torch.no_grad()
    def post_step_update(self) -> None:
        for blk in self.blocks:
            blk.post_step_update()

    @torch.no_grad()
    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        """Exact replay-free commutative sleep-phase Hebbian consolidation (Lean P9b/DC3)."""
        if not self.readout.use_associative_eval:
            return
        was_training = self.training
        self.eval()
        n = int(x_task.shape[0])
        if self.readout_mode == "territory_local":
            pis: List[torch.Tensor] = []
            us: List[torch.Tensor] = []
            for i in range(0, n, 512):
                _, pi_b, u_b = self._encode_territory_local(x_task[i : i + 512])
                pis.append(pi_b)
                us.append(u_b)
            self.readout.consolidate_episode(torch.cat(pis, dim=0), torch.cat(us, dim=0), y_task)
        else:
            s_feats: List[torch.Tensor] = []
            g_feats: List[torch.Tensor] = []
            for i in range(0, n, 512):
                _, fs_b, fg_b = self.encode_glia(x_task[i : i + 512])
                s_feats.append(fs_b)
                g_feats.append(fg_b)
            self.readout.consolidate_episode(torch.cat(s_feats, dim=0), y_task, torch.cat(g_feats, dim=0))
        if was_training:
            self.train()

    @torch.no_grad()
    def online_capture_step(self, xb: torch.Tensor, yb: torch.Tensor) -> None:
        """Task-boundary-free streaming Hebbian capture (Lean MG3b/DC3)."""
        if not self.readout.use_associative_eval:
            return
        was_training = self.training
        self.eval()
        if self.readout_mode == "territory_local":
            _, pi_b, u_b = self._encode_territory_local(xb)
            self.readout.online_hebbian_capture(pi_b, u_b, yb)
        else:
            _, fs_b, fg_b = self.encode_glia(xb)
            self.readout.online_hebbian_capture(fs_b, yb, fg_b)
        if was_training:
            self.train()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def get_layer_budgets(self) -> List[float]:
        e = torch.cat([blk.metabolic_budget for blk in self.blocks], dim=0)
        return [float(e.mean().item()), float(e.min().item()), float(e.max().item())]

    def flops_per_sample(self) -> int:
        bridge = 2 * self.d_in * self.d_model
        blocks = sum(blk.dense_flops_per_sample() for blk in self.blocks)
        head = 2 * self.d_model * self.d_out
        return bridge + blocks + head

    def active_flops_per_sample(self) -> int:
        """Theoretical sparse active FLOPs per sample if block-sparse gather is used (Lean F4b)."""
        return sum(blk.active_flops_per_sample() for blk in self.blocks) + 2 * self.d_model * self.d_out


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
        return 2 * (
            self.d_in * self.d_hidden
            + (self.num_layers - 1) * self.d_hidden * self.d_hidden
            + self.d_hidden * self.d_out
        )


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
