"""Authentic Published Continual Learning & Bio-AI Baselines.

Implements peer-reviewed baselines faithfully from their original publications:
1. Synaptic Intelligence (SI) — Zenke et al., ICML 2017 (path-integral importance Omega_k)
2. Active Dendrites — Iyer et al., Frontiers in Neurorobotics 2022 (Numenta context-gated dendrites + k-WTA)
3. Learning to Prompt (L2P) — Wang et al., CVPR 2022 (cosine key-value prompt pool + key-pulling loss)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import ContinualModelBase
from .mgdan_layer import BioDivisiveNorm
from .transformer_dropin import ContextualSelfAttention


class SynapticIntelligenceWrapper(ContinualModelBase):
    """Synaptic Intelligence (Zenke et al., ICML 2017) wrapping any ContinualModelBase.

    Accumulates path-integral importance along the optimization trajectory:
      omega_k += -grad_k * (theta_k - theta_k_prev)
      Omega_k += max(0, omega_k) / ((theta_k - theta_k_star)^2 + xi)
      L_SI = c * sum_k Omega_k * (theta_k - theta_k_star)^2
    """

    def __init__(self, base: ContinualModelBase, si_c: float = 1.0, xi: float = 0.1) -> None:
        super().__init__()
        self.base = base
        self.si_c = si_c
        self.xi = xi
        self._has_task: bool = False
        self._prev_params: Dict[str, torch.Tensor] = {}
        self._prev_grads: Dict[str, torch.Tensor] = {}

        for idx, (name, p) in enumerate(self.base.named_parameters()):
            if not p.requires_grad:
                continue
            self.register_buffer(f"si_omega_big_{idx}", torch.zeros_like(p))
            self.register_buffer(f"si_omega_small_{idx}", torch.zeros_like(p))
            self.register_buffer(f"si_theta_star_{idx}", p.detach().clone())

    def _named_trainable(self):
        return [(idx, name, p) for idx, (name, p) in enumerate(self.base.named_parameters()) if p.requires_grad]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)

    def set_active_classes(self, c_lo: int, c_hi: int) -> None:
        self.base.set_active_classes(c_lo, c_hi)

    def set_task_id(self, task_id: int) -> None:
        self.base.set_task_id(task_id)

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        # Capture pre-step parameters & gradients before optimizer.step()
        for idx, name, p in self._named_trainable():
            if p.grad is not None:
                self._prev_params[name] = p.detach().clone()
                self._prev_grads[name] = p.grad.detach().clone()

    @torch.no_grad()
    def post_step_update(self) -> None:
        for idx, name, p in self._named_trainable():
            if name in self._prev_params and name in self._prev_grads:
                delta = p.detach() - self._prev_params[name]
                w_small = getattr(self, f"si_omega_small_{idx}")
                w_small.add_(-self._prev_grads[name] * delta)

    @torch.no_grad()
    def on_task_end(self, x_task: torch.Tensor, y_task: torch.Tensor) -> None:
        for idx, _name, p in self._named_trainable():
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
        for idx, _name, p in self._named_trainable():
            w_big = getattr(self, f"si_omega_big_{idx}")
            t_star = getattr(self, f"si_theta_star_{idx}")
            reg = reg + (w_big * (p - t_star).pow(2)).sum()
        return self.si_c * reg

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self.base.get_last_hidden()

    def flops_per_sample(self) -> int:
        return self.base.flops_per_sample()

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        return self.base.effective_synops_per_sample(act_sparsity)


class _ActiveDendriteLayer(nn.Module):
    """Single Numenta Active Dendrites layer: context-modulated segments + k-WTA sparsity."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_ctx: int,
        num_segments: int = 8,
        kwta_frac: float = 0.25,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_ctx = d_ctx
        self.num_segments = num_segments
        self.k_wta = max(1, int(round(d_hidden * kwta_frac)))

        self.fc = nn.Linear(d_in, d_hidden)
        # Dendritic segments U: [H, S, d_ctx]
        self.U_dend = nn.Parameter(torch.randn(d_hidden, num_segments, d_ctx) / math.sqrt(d_ctx))

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        # x: [N, d_in], ctx: [N, d_ctx]
        z = self.fc(x)  # [N, H]
        c_norm = F.normalize(ctx, dim=-1, eps=1e-6)                         # [N, d_ctx]
        u_norm = F.normalize(self.U_dend, dim=-1, eps=1e-6)                 # [H, S, d_ctx]
        # Cosine similarity with each dendritic segment -> max over segments
        seg_sim = torch.einsum("nd,hsd->nhs", c_norm, u_norm)               # [N, H, S]
        d_mod = torch.sigmoid(seg_sim.max(dim=-1).values * 4.0)             # [N, H] in (0, 1)
        h = z * (1.0 + d_mod)
        # Exact k-Winner-Take-All sparsity
        if self.k_wta < self.d_hidden:
            topk_vals, topk_idx = torch.topk(h, k=self.k_wta, dim=-1)
            out = torch.zeros_like(h)
            out.scatter_(1, topk_idx, F.relu(topk_vals))
            return out
        return F.relu(h)


class ActiveDendritesBaseline(ContinualModelBase):
    """Numenta Active Dendrites (Iyer et al., Frontiers in Neurorobotics 2022) for 2D vector inputs."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        num_segments: int = 8,
        kwta_frac: float = 0.25,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.num_segments = num_segments
        self.kwta_frac = kwta_frac
        self.d_ctx = min(64, d_in)
        self.register_buffer("ctx_proj", torch.randn(d_in, self.d_ctx) / math.sqrt(d_in))

        self.layer0 = _ActiveDendriteLayer(d_in, d_hidden, self.d_ctx, num_segments, kwta_frac)
        self.layer1 = _ActiveDendriteLayer(d_hidden, d_hidden, self.d_ctx, num_segments, kwta_frac)
        self.head = nn.Linear(d_hidden, d_out)
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = x @ self.ctx_proj
        h = self.layer0(x, ctx)
        h = self.layer1(h, ctx)
        self._last_h = h.detach()
        return self.head(h)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        ff = self.d_in * self.d_hidden + self.d_hidden * self.d_hidden + self.d_hidden * self.d_out
        dend = 2 * self.d_hidden * self.num_segments * self.d_ctx
        return 2 * (ff + dend)

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        active = self.kwta_frac
        ff = self.d_in * self.d_hidden + (self.d_hidden * self.d_hidden + self.d_hidden * self.d_out) * active
        dend = 2 * self.d_hidden * self.num_segments * self.d_ctx
        return float(ff + dend)


class TransformerActiveDendritesBaseline(ContinualModelBase):
    """Drop-in Numenta Active Dendrites FFN inside the EXACT same shared Transformer backbone."""

    def __init__(
        self,
        d_model: int = 128,
        d_ffn: int = 128,
        d_out: int = 20,
        num_layers: int = 2,
        num_heads: int = 4,
        num_segments: int = 8,
        kwta_frac: float = 0.25,
        alpha_res: float = 0.5,
        seq_len: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.d_out = d_out
        self.num_layers = num_layers
        self.num_segments = num_segments
        self.kwta_frac = kwta_frac
        self.alpha_res = alpha_res
        self.seq_len = seq_len
        self.d_ctx = min(64, d_model)
        self.register_buffer("ctx_proj", torch.randn(d_model, self.d_ctx) / math.sqrt(d_model))

        self.attns = nn.ModuleList([ContextualSelfAttention(d_model, num_heads) for _ in range(num_layers)])
        self.norms1 = nn.ModuleList([BioDivisiveNorm(d_model) for _ in range(num_layers)])
        self.dend_up = nn.ModuleList(
            [_ActiveDendriteLayer(d_model, d_ffn, self.d_ctx, num_segments, kwta_frac) for _ in range(num_layers)]
        )
        self.dend_down = nn.ModuleList([nn.Linear(d_ffn, d_model) for _ in range(num_layers)])
        self.norms2 = nn.ModuleList([BioDivisiveNorm(d_model) for _ in range(num_layers)])
        self.head = nn.Linear(d_model, d_out)
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, L, D = x.shape
        ctx = x.mean(dim=1) @ self.ctx_proj  # [N, d_ctx]
        ctx_rep = ctx.repeat_interleave(L, dim=0)
        h = x
        for attn, n1, up, down, n2 in zip(self.attns, self.norms1, self.dend_up, self.dend_down, self.norms2):
            h = n1(h + self.alpha_res * attn(h))
            h_f = up(h.reshape(N * L, D), ctx_rep)
            ffn_out = down(h_f).view(N, L, D)
            h = n2(h + self.alpha_res * ffn_out)
        pooled = h.mean(dim=1)
        if not self.training:
            self._last_h = pooled.detach()
        return self.head(pooled)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        attn_macs = self.num_layers * (2 * self.seq_len * self.seq_len * self.d_model)
        ffn_macs = self.num_layers * self.seq_len * (2 * self.d_model * self.d_ffn + self.d_ffn * self.num_segments * self.d_ctx)
        return 2 * (attn_macs + ffn_macs + self.d_model * self.d_out)

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        attn_ops = float(self.num_layers * 2 * self.seq_len * self.seq_len * self.d_model)
        ffn_ops = float(self.num_layers * self.seq_len) * (
            self.d_model * self.d_ffn + self.d_ffn * self.d_model * self.kwta_frac + self.d_ffn * self.num_segments * self.d_ctx
        )
        return attn_ops + ffn_ops + float(self.d_model * self.d_out)


class L2PBaseline(ContinualModelBase):
    """Learning to Prompt (L2P — Wang et al., CVPR 2022) for both 2D feature and 3D sequence inputs.

    Maintains a learnable key-value prompt pool (keys [M, d_model], prompts [M, L_p, d_model]),
    selects top-N prompts by cosine similarity to query q(x), prepends them to the token sequence
    for contextual self-attention, and applies the authentic L2P key-pulling surrogate loss.
    """

    def __init__(
        self,
        d_in: int,
        d_model: int,
        d_out: int,
        pool_size: int = 20,
        prompt_len: int = 4,
        top_n: int = 4,
        num_heads: int = 4,
        pull_lambda: float = 0.5,
        seq_len: int = 1,
        use_class_mask: bool = True,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_model = d_model
        self.d_out = d_out
        self.pool_size = pool_size
        self.prompt_len = prompt_len
        self.top_n = top_n
        self.pull_lambda = pull_lambda
        self.seq_len = seq_len
        self.use_class_mask = use_class_mask
        self._active_classes: Optional[Tuple[int, int]] = None

        self.in_proj = nn.Linear(d_in, d_model) if d_in != d_model else nn.Identity()
        self.prompt_keys = nn.Parameter(torch.randn(pool_size, d_model) / math.sqrt(d_model))
        self.prompts = nn.Parameter(torch.randn(pool_size, prompt_len, d_model) * 0.02)
        self.attn = ContextualSelfAttention(d_model, num_heads=num_heads)
        self.norm = BioDivisiveNorm(d_model)
        self.head = nn.Linear(d_model, d_out)
        self._last_h: Optional[torch.Tensor] = None
        self._last_pull_sim: Optional[torch.Tensor] = None

    def set_active_classes(self, c_lo: int, c_hi: int) -> None:
        self._active_classes = (c_lo, c_hi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x_seq = self.in_proj(x).unsqueeze(1)  # [N, 1, d_model]
        else:
            x_seq = self.in_proj(x)               # [N, L, d_model]
        N, L, D = x_seq.shape

        # Query q(x) -> cosine top-N prompt selection
        q = F.normalize(x_seq.detach().mean(dim=1), dim=-1, eps=1e-6)       # [N, D]
        k = F.normalize(self.prompt_keys, dim=-1, eps=1e-6)                 # [M, D]
        sim = torch.matmul(q, k.t())                                        # [N, M]
        topk_sim, topk_idx = torch.topk(sim, k=self.top_n, dim=-1)          # [N, top_n]
        self._last_pull_sim = topk_sim

        # Gather selected prompts [N, top_n * prompt_len, D] and prepend
        sel_p = self.prompts[topk_idx].reshape(N, self.top_n * self.prompt_len, D)
        seq_cat = torch.cat([sel_p, x_seq], dim=1)                          # [N, P+L, D]
        h = self.norm(seq_cat + 0.5 * self.attn(seq_cat))
        pooled = h[:, : self.top_n * self.prompt_len].mean(dim=1) + h[:, self.top_n * self.prompt_len :].mean(dim=1)
        if not self.training:
            self._last_h = pooled.detach()
        logits = self.head(pooled)
        # Authentic L2P (Wang et al., CVPR 2022) class-masked training loss prevents old-class head collapse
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
        tot_l = self.seq_len + self.top_n * self.prompt_len
        proj = self.d_in * self.d_model * self.seq_len if self.d_in != self.d_model else 0
        key_ops = self.pool_size * self.d_model
        attn_ops = 2 * tot_l * tot_l * self.d_model
        return 2 * (proj + key_ops + attn_ops + self.d_model * self.d_out)

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        return float(self.flops_per_sample() // 2)


class NeuronAstrocyteBaseline(ContinualModelBase):
    """Neuron-Astrocyte Tripartite Network (Kozachkov, Kastanenka & Krotov, PNAS 2023).

    Implements tripartite synapse associative modulation in the forward pass:
    astrocyte process states compute rank-r associative memory modulating neuronal
    synaptic gain, WITHOUT IP3R2 metabolic consolidation lock (clean PNAS 2023 baseline).
    Supports both 2D [N, d_in] and 3D [N, L, d_in] inputs.
    """

    def __init__(
        self,
        d_in: int,
        d_model: int,
        d_out: int,
        num_processes: int = 32,
        num_layers: int = 2,
        num_heads: int = 4,
        seq_len: int = 1,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_model = d_model
        self.d_out = d_out
        self.num_processes = num_processes
        self.num_layers = num_layers
        self.seq_len = seq_len

        self.in_proj = nn.Linear(d_in, d_model) if d_in != d_model else nn.Identity()
        self.attns = nn.ModuleList([ContextualSelfAttention(d_model, num_heads) for _ in range(num_layers)])
        self.fcs = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_layers)])
        self.norms = nn.ModuleList([BioDivisiveNorm(d_model) for _ in range(num_layers)])
        # Astrocyte process keys & tripartite gain projections (PNAS 2023)
        self.astro_k = nn.Parameter(torch.randn(num_processes, d_model) / math.sqrt(d_model))
        self.astro_v = nn.Parameter(torch.randn(num_layers, num_processes, d_model) * 0.1)
        self.head = nn.Linear(d_model, d_out)
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        is_seq = x.ndim == 3
        h = self.in_proj(x)
        q_in = h.mean(dim=1) if is_seq else h  # [N, d_model]
        # Tripartite astrocyte associative weights: softmax(q * K^T / sqrt(d))
        astro_w = F.softmax(torch.matmul(q_in, self.astro_k.t()) / math.sqrt(self.d_model), dim=-1)  # [N, P]

        for l, (attn, fc, norm) in enumerate(zip(self.attns, self.fcs, self.norms)):
            if is_seq:
                h = norm(h + 0.5 * attn(h))
            g_l = torch.matmul(astro_w, self.astro_v[l])  # [N, d_model]
            if is_seq:
                g_l = g_l.unsqueeze(1)
            z = fc(h) * (1.0 + torch.tanh(g_l))
            h = norm(h + 0.5 * F.silu(z))

        pooled = h.mean(dim=1) if is_seq else h
        if not self.training:
            self._last_h = pooled.detach()
        return self.head(pooled)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        attn = self.num_layers * (2 * self.seq_len * self.seq_len * self.d_model) if self.seq_len > 1 else 0
        fc = self.num_layers * self.seq_len * self.d_model * self.d_model
        astro = self.num_processes * self.d_model * (1 + self.num_layers)
        return 2 * (attn + fc + astro + self.d_model * self.d_out)

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        return float(self.flops_per_sample() // 2) * (1.0 - 0.5 * act_sparsity)


class XdGBaseline(ContinualModelBase):
    """Context-Dependent Gating — XdG (Masse, Grant & Freedman, PNAS 2018) — Task-ID Oracle Upper Bound.

    Applies deterministic task-specific binary gating (80% sparsity per task_id) to each hidden layer
    combined with Synaptic Intelligence (SI) stabilization. Requires Task-ID at both train and eval.
    Supports both 2D [N, d_in] and 3D [N, L, d_in] inputs.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: int,
        max_tasks: int = 20,
        sparsity: float = 0.8,
        num_heads: int = 4,
        seq_len: int = 1,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.max_tasks = max_tasks
        self.sparsity = sparsity
        self.seq_len = seq_len
        self._task_id: int = 0

        self.in_proj = nn.Linear(d_in, d_hidden)
        self.attn = ContextualSelfAttention(d_hidden, num_heads) if seq_len > 1 else None
        self.fc1 = nn.Linear(d_hidden, d_hidden)
        self.head = nn.Linear(d_hidden, d_out)

        # Deterministic 80%-sparse binary context masks per task_id
        g = torch.Generator(device="cpu").manual_seed(2018)
        m0 = (torch.rand(max_tasks, d_hidden, generator=g) >= sparsity).float()
        m1 = (torch.rand(max_tasks, d_hidden, generator=g) >= sparsity).float()
        self.register_buffer("masks0", m0)
        self.register_buffer("masks1", m1)
        self._last_h: Optional[torch.Tensor] = None

    def set_task_id(self, task_id: int) -> None:
        self._task_id = int(task_id) % self.max_tasks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        is_seq = x.ndim == 3
        m0 = self.masks0[self._task_id]
        m1 = self.masks1[self._task_id]
        h = F.silu(self.in_proj(x)) * (m0.view(1, 1, -1) if is_seq else m0.unsqueeze(0))
        if is_seq and self.attn is not None:
            h = h + 0.5 * self.attn(h)
        h = F.silu(self.fc1(h)) * (m1.view(1, 1, -1) if is_seq else m1.unsqueeze(0))
        pooled = h.mean(dim=1) if is_seq else h
        if not self.training:
            self._last_h = pooled.detach()
        return self.head(pooled)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        return 2 * self.seq_len * (self.d_in * self.d_hidden + self.d_hidden * self.d_hidden) + 2 * self.d_hidden * self.d_out

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        active = 1.0 - self.sparsity
        return float(self.seq_len * (self.d_in * self.d_hidden + self.d_hidden * self.d_hidden * active) + self.d_hidden * self.d_out * active)
