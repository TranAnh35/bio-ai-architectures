"""Drop-in MGDAN Transformer Encoder for Non-Image Sequence / Text Continual Learning.

Demonstrates that MGDANLayer is a universal drop-in replacement for position-wise
MLP/FFN sublayers inside modern Transformer architectures, generalizing beyond
standalone MLPs and beyond vision benchmarks (e.g., 20 Newsgroups Text Class-IL).
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import ContinualModelBase
from .config import MGDANConfig
from .mgdan_layer import BioDivisiveNorm, MGDANLayer


class ContextualSelfAttention(nn.Module):
    """Parameter-free Multi-Head Scaled-Dot-Product Contextual Token Mixer (Hopfield Attention).

    Performs full O(L^2) token-to-token contextual mixing across a sequence of length L
    with zero trainable projection matrices that could catastrophically drift across tasks.
    """

    def __init__(self, d_model: int, num_heads: int = 4) -> None:
        super().__init__()
        assert d_model % num_heads == 0, f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, L, d_model]
        N, L, D = x.shape
        q = x.view(N, L, self.num_heads, self.d_head).transpose(1, 2)  # [N, H, L, d_h]
        scores = torch.matmul(q, q.transpose(-2, -1)) * self.scale      # [N, H, L, L]
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, q)                                     # [N, H, L, d_h]
        return out.transpose(1, 2).contiguous().view(N, L, D)


class TransformerMGDANBlock(nn.Module):
    """Transformer Encoder Block with drop-in MGDANLayer replacing the position-wise FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        mgdan_cfg: MGDANConfig,
        alpha_res: float = 0.5,
        use_bio_divnorm: bool = True,
    ) -> None:
        super().__init__()
        self.attn = ContextualSelfAttention(d_model, num_heads=num_heads)
        self.norm1 = BioDivisiveNorm(d_model) if use_bio_divnorm else nn.LayerNorm(d_model)
        self.ffn = MGDANLayer(mgdan_cfg)
        self.norm2 = BioDivisiveNorm(d_model) if use_bio_divnorm else nn.LayerNorm(d_model)
        self.alpha_res = alpha_res

    def forward(
        self,
        x: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        external_routing=None,
    ) -> torch.Tensor:
        N, L, D = x.shape
        h = self.norm1(x + self.alpha_res * self.attn(x))
        h_flat = h.reshape(N * L, D)
        t_flat = targets.repeat_interleave(L) if (targets is not None and self.training) else None
        ffn_out = self.ffn(h_flat, external_routing=external_routing, targets=t_flat).view(N, L, D)
        return self.norm2(h + self.alpha_res * ffn_out)


class TransformerMGDANClassifier(ContinualModelBase):
    """Multi-Layer Transformer Encoder with Drop-In MGDANLayer FFNs + MGDAN Readout."""

    def __init__(
        self,
        d_model: int = 128,
        d_out: int = 20,
        num_layers: int = 2,
        num_heads: int = 4,
        num_branches: int = 20,
        d_branch: int = 8,
        top_k_branches: int = 4,
        tau_a_base: float = 8.0,
        alpha_res: float = 0.5,
        use_metabolic_gate: bool = True,
        use_lateral_whitening: bool = True,
        whitening_lambda: float = 1.0,
        use_neuromod_keys: bool = True,
        use_pop_centering: bool = True,
        use_bounded_readout: bool = True,
        readout_scale: float = 8.0,
        alpha_spend: float = 0.08,
        seq_len: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_out = d_out
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.seq_len = seq_len
        self.use_neuromod_keys = use_neuromod_keys

        self.blocks = nn.ModuleList()
        for l in range(num_layers):
            cfg = MGDANConfig(
                d_in=d_model,
                d_out=d_model,
                d_hidden=num_branches * d_branch,
                num_branches=num_branches,
                basis_rank=0,
                top_k_branches=top_k_branches,
                tau_a=tau_a_base,
                activation="silu",
                use_metabolic_gate=use_metabolic_gate,
                is_hidden_layer=True,
                d_plastic=0,
                use_sparse_gemm=False,
                use_pop_centering=use_pop_centering,
                use_neuromod_keys=use_neuromod_keys,
                use_bounded_readout=False,
                alpha_spend=alpha_spend,
                use_lateral_whitening=(use_lateral_whitening and l == 0),
                whitening_lambda=whitening_lambda,
            )
            self.blocks.append(
                TransformerMGDANBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mgdan_cfg=cfg,
                    alpha_res=alpha_res,
                    use_bio_divnorm=True,
                )
            )

        readout_cfg = MGDANConfig(
            d_in=d_model,
            d_out=d_out,
            d_hidden=num_branches * d_branch,
            num_branches=num_branches,
            basis_rank=0,
            top_k_branches=top_k_branches,
            tau_a=tau_a_base,
            activation="silu",
            use_metabolic_gate=use_metabolic_gate,
            is_hidden_layer=False,
            d_plastic=0,
            use_sparse_gemm=False,
            use_pop_centering=use_pop_centering,
            use_neuromod_keys=use_neuromod_keys,
            use_bounded_readout=use_bounded_readout,
            readout_scale=readout_scale,
            alpha_spend=alpha_spend,
            use_lateral_whitening=use_lateral_whitening,
            whitening_lambda=whitening_lambda,
        )
        self.readout = MGDANLayer(readout_cfg)
        # Expose all MGDANLayers uniformly for diagnostics (_layer_budget_metrics)
        self.layers: List[MGDANLayer] = [blk.ffn for blk in self.blocks] + [self.readout]

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [N, L, d_model]
        h = x
        t_use = targets if self.training else None
        for blk in self.blocks:
            h = blk(h, targets=t_use)
        pooled = h.mean(dim=1)  # [N, d_model]
        return self.readout(pooled, targets=t_use)

    @torch.no_grad()
    def post_backward_gate(self) -> None:
        for layer in self.layers:
            layer.post_backward_gate()

    @torch.no_grad()
    def post_step_update(self) -> None:
        for layer in self.layers:
            layer.post_step_update()

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self.readout.get_last_hidden()

    def get_layer_budgets(self) -> List[float]:
        return [float(layer.metabolic_budget.mean().item()) for layer in self.layers]

    def flops_per_sample(self) -> int:
        attn_flops = 2 * self.num_layers * (2 * self.seq_len * self.seq_len * self.d_model)
        ffn_flops = sum(blk.ffn.flops_per_sample() * self.seq_len for blk in self.blocks)
        return attn_flops + ffn_flops + self.readout.flops_per_sample()

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        attn_ops = float(self.num_layers * 2 * self.seq_len * self.seq_len * self.d_model)
        ffn_ops = sum(blk.ffn.effective_synops_per_sample(act_sparsity) * self.seq_len for blk in self.blocks)
        return attn_ops + ffn_ops + self.readout.effective_synops_per_sample(act_sparsity)


class TransformerDenseFFNBaseline(ContinualModelBase):
    """Parameter-matched Apples-to-Apples Transformer Encoder sharing ContextualSelfAttention + BioDivisiveNorm.

    Uses the EXACT same attention & normalization sublayers as TransformerMGDANClassifier;
    the ONLY difference is swapping MGDANLayer FFN <-> standard Dense FFN (Linear -> SiLU -> Linear).
    """

    def __init__(
        self,
        d_model: int = 128,
        d_ffn: int = 256,
        d_out: int = 20,
        num_layers: int = 2,
        num_heads: int = 4,
        seq_len: int = 16,
        alpha_res: float = 0.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.d_out = d_out
        self.num_layers = num_layers
        self.seq_len = seq_len
        self.alpha_res = alpha_res
        self.attns = nn.ModuleList(
            [ContextualSelfAttention(d_model, num_heads=num_heads) for _ in range(num_layers)]
        )
        self.norms1 = nn.ModuleList([BioDivisiveNorm(d_model) for _ in range(num_layers)])
        self.ffns = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d_model, d_ffn), nn.SiLU(), nn.Linear(d_ffn, d_model))
                for _ in range(num_layers)
            ]
        )
        self.norms2 = nn.ModuleList([BioDivisiveNorm(d_model) for _ in range(num_layers)])
        self.head = nn.Linear(d_model, d_out)
        self._last_h: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for attn, n1, ffn, n2 in zip(self.attns, self.norms1, self.ffns, self.norms2):
            h = n1(h + self.alpha_res * attn(h))
            h = n2(h + self.alpha_res * ffn(h))
        pooled = h.mean(dim=1)
        if not self.training:
            self._last_h = pooled.detach()
        return self.head(pooled)

    def get_last_hidden(self) -> Optional[torch.Tensor]:
        return self._last_h

    def flops_per_sample(self) -> int:
        attn_macs = self.num_layers * (2 * self.seq_len * self.seq_len * self.d_model)
        ffn_macs = self.num_layers * self.seq_len * (2 * self.d_model * self.d_ffn)
        head_macs = self.d_model * self.d_out
        return 2 * (attn_macs + ffn_macs + head_macs)

    def effective_synops_per_sample(self, act_sparsity: float) -> float:
        return float(self.flops_per_sample() // 2) * (1.0 - 0.5 * act_sparsity)


class TransformerOnlineEWCBaseline(TransformerDenseFFNBaseline):
    """Standard Transformer Encoder with Online EWC diagonal Fisher regularization."""

    def __init__(
        self,
        d_model: int = 128,
        d_ffn: int = 256,
        d_out: int = 20,
        num_layers: int = 2,
        num_heads: int = 4,
        seq_len: int = 16,
        ewc_lambda: float = 200.0,
        fisher_decay: float = 0.9,
    ) -> None:
        super().__init__(d_model, d_ffn, d_out, num_layers, num_heads, seq_len)
        self.ewc_lambda = ewc_lambda
        self.fisher_decay = fisher_decay
        self._fisher: Dict[str, torch.Tensor] = {}
        self._star: Dict[str, torch.Tensor] = {}

    def on_task_end(self, x_sample: torch.Tensor, y_sample: torch.Tensor) -> None:
        was_training = self.training
        self.eval()
        self.zero_grad(set_to_none=True)
        logits = self.forward(x_sample)
        loss = F.cross_entropy(logits, y_sample)
        loss.backward()
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.grad is None:
                    continue
                f_new = p.grad.detach().pow(2)
                if name in self._fisher:
                    self._fisher[name] = self.fisher_decay * self._fisher[name] + f_new
                else:
                    self._fisher[name] = f_new.clone()
                self._star[name] = p.detach().clone()
        self.zero_grad(set_to_none=True)
        if was_training:
            self.train()

    def compute_extra_loss(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if not self._fisher:
            return logits.new_zeros(())
        reg = logits.new_zeros(())
        for name, p in self.named_parameters():
            if name in self._fisher:
                reg = reg + (self._fisher[name] * (p - self._star[name]).pow(2)).sum()
        return 0.5 * self.ewc_lambda * reg


def match_transformer_ffn_dim(
    target_params: int, d_model: int, d_out: int, num_layers: int = 2
) -> int:
    """Choose d_ffn so TransformerDenseFFNBaseline matches target_params within ~1%."""
    # Parameter-free ContextualSelfAttention + BioDivisiveNorm -> only FFN + head have trainable params
    fixed = num_layers * d_model + d_model * d_out + d_out
    per_ffn_unit = num_layers * (2 * d_model + 1)
    d_ffn = max(32, int(round((target_params - fixed) / max(1, per_ffn_unit))))
    return d_ffn


def load_20newsgroups_sequences(
    datasets_dir: str,
    seq_len: int = 16,
    d_model: int = 128,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load and cache 20 Newsgroups as [N, seq_len, d_model] unsupervised token-chunk sequences."""
    os.makedirs(datasets_dir, exist_ok=True)
    cache_path = os.path.join(datasets_dir, f"20newsgroups_seq{seq_len}_d{d_model}.pt")
    if os.path.exists(cache_path):
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        return (
            blob["X_tr"].to(device),
            blob["y_tr"].to(device),
            blob["X_te"].to(device),
            blob["y_te"].to(device),
        )

    from sklearn.datasets import fetch_20newsgroups
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import HashingVectorizer

    tr = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
    te = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes"))

    def _split_chunks(docs: List[str]) -> List[str]:
        chunks: List[str] = []
        for doc in docs:
            words = doc.split()
            if not words:
                chunks.extend([""] * seq_len)
                continue
            step = max(1, math.ceil(len(words) / seq_len))
            for i in range(seq_len):
                part = words[i * step : (i + 1) * step]
                chunks.append(" ".join(part) if part else "")
        return chunks

    vec = HashingVectorizer(n_features=2048, alternate_sign=False, norm="l2")
    tr_chunks = _split_chunks(tr.data)
    te_chunks = _split_chunks(te.data)
    X_tr_sp = vec.transform(tr_chunks)
    X_te_sp = vec.transform(te_chunks)

    # Unsupervised SVD projection fit ONLY on training document-level text (16x faster, zero label leakage)
    svd = TruncatedSVD(n_components=d_model, n_iter=3, random_state=42)
    svd.fit(vec.transform(tr.data))
    X_tr_np = svd.transform(X_tr_sp).astype("float32").reshape(len(tr.data), seq_len, d_model)
    X_te_np = svd.transform(X_te_sp).astype("float32").reshape(len(te.data), seq_len, d_model)

    X_tr = torch.from_numpy(X_tr_np)
    y_tr = torch.tensor(tr.target, dtype=torch.long)
    X_te = torch.from_numpy(X_te_np)
    y_te = torch.tensor(te.target, dtype=torch.long)

    torch.save({"X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "y_te": y_te}, cache_path)
    return X_tr.to(device), y_tr.to(device), X_te.to(device), y_te.to(device)
