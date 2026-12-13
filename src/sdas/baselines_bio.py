"""Authentic Bio-AI & Top-Journal Prompt/Gating Baselines (Spec 02).

- XdG (Masse, Grant & Freedman, PNAS 2018 — Task-ID Oracle, param-matched)
- ActiveDendrites (Iyer et al., Frontiers in Neurorobotics 2022 — k-WTA + duty-cycle boosting)
- L2P (Wang et al., CVPR 2022 — ONLY on real frozen torchvision VisionTransformer)
- NeuronAstrocyteTransformer (Kozachkov, Kastanenka & Krotov, PNAS 2023 — ONLY on 3D sequences)
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.vision_transformer import VisionTransformer

from .models_baselines import ContinualModelBase


class XdG(ContinualModelBase):
    """Context-Dependent Gating — XdG (Masse et al., PNAS 2018, Task-ID Oracle)."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        max_tasks: int = 20,
        sparsity: float = 0.8,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.max_tasks = max_tasks
        self.sparsity = sparsity
        self._act_fn = F.relu if activation == "relu" else F.silu
        self._task_id: int = 0

        self.in_proj = nn.Linear(d_in, d_hidden)
        self.fc1 = nn.Linear(d_hidden, d_hidden)
        self.head = nn.Linear(d_hidden, d_out)

        g = torch.Generator(device="cpu").manual_seed(2018)
        self.register_buffer("masks0", (torch.rand(max_tasks, d_hidden, generator=g) >= sparsity).float())
        self.register_buffer("masks1", (torch.rand(max_tasks, d_hidden, generator=g) >= sparsity).float())
        self._last_h: Optional[torch.Tensor] = None

    def set_task_id(self, task_id: int) -> None:
        self._task_id = int(task_id) % self.max_tasks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m0 = self.masks0[self._task_id].unsqueeze(0)
        m1 = self.masks1[self._task_id].unsqueeze(0)
        h = self._act_fn(self.in_proj(x)) * m0
        h = self._act_fn(self.fc1(h)) * m1
        if not self.training:
            self._last_h = h.detach()
        return self.head(h)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        return 2 * (self.d_in * self.d_hidden + self.d_hidden * self.d_hidden + self.d_hidden * self.d_out)


class _ActiveDendriteLayer(nn.Module):
    """Numenta Active Dendrites layer: context-modulated segments + k-WTA + duty-cycle boosting."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_ctx: int,
        num_segments: int = 8,
        kwta_frac: float = 0.25,
        boost_strength: float = 1.5,
        duty_decay: float = 0.99,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_ctx = d_ctx
        self.num_segments = num_segments
        self.kwta_frac = kwta_frac
        self.k_wta = max(1, int(round(d_hidden * kwta_frac)))
        self.boost_strength = boost_strength
        self.duty_decay = duty_decay

        self.fc = nn.Linear(d_in, d_hidden)
        self.U_dend = nn.Parameter(torch.randn(d_hidden, num_segments, d_ctx) / math.sqrt(d_ctx))
        self.register_buffer("duty_cycle", torch.full((d_hidden,), kwta_frac))

    def compute_boost(self, duty: torch.Tensor) -> torch.Tensor:
        """Homeostatic duty-cycle boost factor: exp(beta * (target_sparsity - duty))."""
        return torch.exp(self.boost_strength * (self.kwta_frac - duty))

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        z = self.fc(x)
        c_norm = F.normalize(ctx, dim=-1, eps=1e-6)
        u_norm = F.normalize(self.U_dend, dim=-1, eps=1e-6)
        seg_sim = torch.einsum("nd,hsd->nhs", c_norm, u_norm)
        # Canonical Iyer et al. (Frontiers in Neurorobotics 2022): sigmoid gating in (0, 1)
        # applied to non-negative ReLU feedforward response so duty-cycle boosting NEVER
        # amplifies negative pre-activations into deeper suppression.
        d_mod = torch.sigmoid(seg_sim.max(dim=-1).values * 4.0)
        h = F.relu(z) * d_mod

        if self.k_wta < self.d_hidden:
            boost = self.compute_boost(self.duty_cycle).unsqueeze(0)
            _, topk_idx = torch.topk(h * boost + 1e-6 * boost, k=self.k_wta, dim=-1)
            mask = torch.zeros_like(h)
            mask.scatter_(1, topk_idx, 1.0)
            out = h * mask
            if self.training:
                with torch.no_grad():
                    self.duty_cycle.mul_(self.duty_decay).add_((1.0 - self.duty_decay) * mask.mean(dim=0))
            return out
        return h


class ActiveDendrites(ContinualModelBase):
    """Numenta Active Dendrites (Iyer et al., Frontiers in Neurorobotics 2022)."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        num_segments: int = 8,
        kwta_frac: float = 0.25,
        boost_strength: float = 1.5,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.d_ctx = min(64, d_in)
        self.register_buffer("ctx_proj", torch.randn(d_in, self.d_ctx) / math.sqrt(d_in))

        self.layer0 = _ActiveDendriteLayer(d_in, d_hidden, self.d_ctx, num_segments, kwta_frac, boost_strength)
        self.layer1 = _ActiveDendriteLayer(d_hidden, d_hidden, self.d_ctx, num_segments, kwta_frac, boost_strength)
        self.head = nn.Linear(d_hidden, d_out)
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = x @ self.ctx_proj
        h = self.layer1(self.layer0(x, ctx), ctx)
        self._last_h = h.detach()
        return self.head(h)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        ff = self.d_in * self.d_hidden + self.d_hidden * self.d_hidden + self.d_hidden * self.d_out
        dend = 2 * self.d_hidden * self.layer0.num_segments * self.d_ctx
        return 2 * (ff + dend)


class L2P(ContinualModelBase):
    """Learning to Prompt (Wang et al., CVPR 2022) on a REAL frozen VisionTransformer backbone."""

    def __init__(
        self,
        backbone: VisionTransformer,
        d_out: int,
        pool_size: int = 20,
        prompt_len: int = 4,
        top_n: int = 4,
        pull_lambda: float = 0.5,
        use_class_mask: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(backbone, VisionTransformer):
            raise TypeError("L2P (CVPR 2022) requires a real torchvision VisionTransformer backbone")
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        self.d_model = int(backbone.hidden_dim)
        self.d_out = d_out
        self.pool_size = pool_size
        self.prompt_len = prompt_len
        self.top_n = top_n
        self.pull_lambda = pull_lambda
        self.use_class_mask = use_class_mask
        self._active_classes: Optional[Tuple[int, int]] = None

        self.prompt_keys = nn.Parameter(torch.randn(pool_size, self.d_model) / math.sqrt(self.d_model))
        self.prompts = nn.Parameter(torch.randn(pool_size, prompt_len, self.d_model) * 0.02)
        self.head = nn.Linear(self.d_model, d_out)
        self._last_h: Optional[torch.Tensor] = None
        self._last_pull_sim: Optional[torch.Tensor] = None

    def set_active_classes(self, c_lo: int, c_hi: int) -> None:
        self._active_classes = (c_lo, c_hi)

    def _encode_patches(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        tokens = self.backbone._process_input(x)
        cls_tok = self.backbone.class_token.expand(n, -1, -1)
        seq = torch.cat([cls_tok, tokens], dim=1)
        return seq + self.backbone.encoder.pos_embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.backbone.eval()
        n = x.shape[0]
        with torch.no_grad():
            seq_with_pos = self._encode_patches(x)
            q_feat = self.backbone.encoder.ln(self.backbone.encoder.layers(seq_with_pos))[:, 0]

        q_norm = F.normalize(q_feat, dim=-1, eps=1e-6)
        k_norm = F.normalize(self.prompt_keys, dim=-1, eps=1e-6)
        sim = torch.matmul(q_norm, k_norm.t())
        topk_sim, topk_idx = torch.topk(sim, k=self.top_n, dim=-1)
        self._last_pull_sim = topk_sim

        sel_prompts = self.prompts[topk_idx].reshape(n, self.top_n * self.prompt_len, self.d_model)
        # Prepend selected prompts right after [CLS] token and pass through frozen ViT encoder layers
        prompted_seq = torch.cat([seq_with_pos[:, :1, :], sel_prompts, seq_with_pos[:, 1:, :]], dim=1)
        encoded = self.backbone.encoder.ln(self.backbone.encoder.layers(prompted_seq))
        pooled = encoded[:, 1 : 1 + self.top_n * self.prompt_len, :].mean(dim=1)
        if not self.training:
            self._last_h = pooled.detach()
        logits = self.head(pooled)
        if self.training and self.use_class_mask and self._active_classes is not None:
            c_lo, c_hi = self._active_classes
            mask = torch.ones_like(logits, dtype=torch.bool)
            mask[:, c_lo:c_hi] = False
            logits = logits.masked_fill(mask, -1e9)
        return logits

    def compute_extra_loss(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if self._last_pull_sim is None:
            return logits.new_zeros(())
        return -self.pull_lambda * self._last_pull_sim.mean()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        # Include 2 frozen VisionTransformer encoder passes (query pass + prompted pass) + prompt matching + head
        n_layers = len(self.backbone.encoder.layers)
        seq_len = int(self.backbone.encoder.pos_embedding.shape[1])
        d = self.d_model
        mlp_dim = int(self.backbone.mlp_dim)
        vit_pass = 2 * n_layers * (seq_len * (4 * d * d + 2 * d * mlp_dim) + 2 * seq_len * seq_len * d)
        prompt_head = 2 * (self.pool_size * d + d * self.d_out)
        return 2 * vit_pass + prompt_head


class _TripartiteAstrocyteAttentionBlock(nn.Module):
    """Causal Tripartite Astrocyte State Accumulation Block (Kozachkov, Kastanenka & Krotov, PNAS 2023)."""

    def __init__(self, d_model: int, num_heads: int = 4, d_ffn: Optional[int] = None, decay: float = 0.95) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.decay = decay
        ffn_dim = d_ffn if d_ffn is not None else 2 * d_model

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.SiLU(), nn.Linear(ffn_dim, d_model))
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, L, D]
        N, L, D = x.shape
        H, dh = self.num_heads, self.d_head
        q = F.elu(self.q_proj(x).view(N, L, H, dh)) + 1.0  # positive kernel phi(q)
        k = F.elu(self.k_proj(x).view(N, L, H, dh)) + 1.0  # positive kernel phi(k)
        v = self.v_proj(x).view(N, L, H, dh)

        # Causal astrocyte process state G_t = decay * G_{t-1} + phi(k_t) v_t^T
        G = x.new_zeros((N, H, dh, dh))
        z = x.new_zeros((N, H, dh))
        outs = []
        for t in range(L):
            kt = k[:, t]  # [N, H, dh]
            vt = v[:, t]  # [N, H, dh]
            qt = q[:, t]  # [N, H, dh]
            G = self.decay * G + torch.einsum("nhd,nhe->nhde", kt, vt)
            z = self.decay * z + kt
            num = torch.einsum("nhd,nhde->nhe", qt, G)
            den = torch.einsum("nhd,nhd->nh", qt, z).unsqueeze(-1).clamp(min=1e-6)
            outs.append(num / den)

        attn_out = self.out_proj(torch.stack(outs, dim=1).reshape(N, L, D))
        h = self.norm1(x + attn_out)
        return self.norm2(h + self.ffn(h))


class NeuronAstrocyteTransformer(ContinualModelBase):
    """Neuron-Astrocyte Transformer (Kozachkov et al., PNAS 2023) — Strictly 3D Sequence-Only."""

    def __init__(
        self,
        d_model: int = 128,
        d_out: int = 20,
        num_layers: int = 2,
        num_heads: int = 4,
        d_ffn: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_out = d_out
        self.num_layers = num_layers
        self.blocks = nn.ModuleList(
            [_TripartiteAstrocyteAttentionBlock(d_model, num_heads, d_ffn=d_ffn) for _ in range(num_layers)]
        )
        self.head = nn.Linear(d_model, d_out)
        self._last_h: Optional[torch.Tensor] = None

    def encode_sequence(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"NeuronAstrocyteTransformer (PNAS 2023) requires 3D sequence [N, L, D], got shape {tuple(x.shape)}"
            )
        h = x
        for blk in self.blocks:
            h = blk(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encode_sequence(x)
        pooled = h.mean(dim=1)
        if not self.training:
            self._last_h = pooled.detach()
        return self.head(pooled)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self, seq_len: int = 64) -> int:
        return 2 * self.num_layers * seq_len * (4 * self.d_model * self.d_model + 4 * self.d_model * self.d_model)
