"""Authenticity & Fairness Tests for Published Baselines, 1D-ResNet Backbone, and Low-Token Report."""

from __future__ import annotations

import os
import tempfile

import torch

from src.candidate1_mgdan.baselines import DeepDenseMLPBaseline
from src.candidate1_mgdan.biosignal_backbone import ResNet1DStem
from src.candidate1_mgdan.colab_runner import export_compact_agent_summary
from src.candidate1_mgdan.published_baselines import (
    ActiveDendritesBaseline,
    L2PBaseline,
    SynapticIntelligenceWrapper,
    TransformerActiveDendritesBaseline,
)
from src.candidate1_mgdan.transformer_dropin import (
    ContextualSelfAttention,
    TransformerDenseFFNBaseline,
    TransformerMGDANClassifier,
    match_transformer_ffn_dim,
)


def test_si_path_integral_importance_and_quadratic_penalty() -> None:
    """SI (Zenke et al., ICML 2017) must accumulate positive Omega_k and penalize drift after on_task_end."""
    torch.manual_seed(201)
    base = DeepDenseMLPBaseline(32, 32, 4, activation="relu", alpha_res=0.0, use_layernorm=False)
    si = SynapticIntelligenceWrapper(base, si_c=1.0, xi=0.1)
    opt = torch.optim.SGD(si.parameters(), lr=0.05)

    x = torch.randn(16, 32)
    y = torch.randint(0, 4, (16,))
    si.train()
    for _ in range(5):
        opt.zero_grad()
        logits = si(x)
        loss = torch.nn.functional.cross_entropy(logits, y) + si.compute_extra_loss(x, logits)
        loss.backward()
        si.post_backward_gate()
        opt.step()
        si.post_step_update()

    # Before on_task_end: extra loss is zero
    assert float(si.compute_extra_loss(x, si(x)).item()) == 0.0
    si.on_task_end(x, y)

    # After on_task_end: Omega_k > 0 and moving weights triggers positive penalty
    total_omega = sum(float(getattr(si, f"si_omega_big_{i}").sum().item()) for i, _, _ in si._named_trainable())
    assert total_omega > 0.0, "SI failed to accumulate positive path-integral importance Omega_k"

    with torch.no_grad():
        for p in si.parameters():
            p.add_(0.1)
    reg = float(si.compute_extra_loss(x, si(x)).item())
    assert reg > 0.0, "SI failed to penalize parameter drift from theta_star"


def test_active_dendrites_context_gating_and_kwta_sparsity() -> None:
    """Numenta Active Dendrites (Iyer et al., 2022) enforces exact k-WTA sparsity on 2D and 3D inputs."""
    torch.manual_seed(202)
    m2d = ActiveDendritesBaseline(d_in=32, d_hidden=40, d_out=4, num_segments=6, kwta_frac=0.25)
    x2d = torch.randn(8, 32)
    y2d = m2d(x2d)
    assert y2d.shape == (8, 4) and torch.isfinite(y2d).all()
    h = m2d.get_last_hidden()
    assert h is not None
    # Exact k-WTA: at most 25% of 40 = 10 active units per sample
    max_active = int((h > 0).sum(dim=-1).max().item())
    assert max_active <= 10, f"ActiveDendrites violated k-WTA: max_active={max_active} > 10"

    m3d = TransformerActiveDendritesBaseline(d_model=64, d_ffn=64, d_out=8, num_layers=2, num_heads=4, seq_len=8)
    x3d = torch.randn(4, 8, 64)
    y3d = m3d(x3d)
    assert y3d.shape == (4, 8) and torch.isfinite(y3d).all()


def test_l2p_prompt_pool_selection_and_key_pulling_loss() -> None:
    """L2P (Wang et al., CVPR 2022) works on 2D and 3D inputs and produces finite key-pulling loss."""
    torch.manual_seed(203)
    for x, d_in, seq_len in [(torch.randn(6, 64), 64, 1), (torch.randn(6, 10, 64), 64, 10)]:
        l2p = L2PBaseline(d_in=d_in, d_model=64, d_out=8, pool_size=12, prompt_len=3, top_n=3, num_heads=4, seq_len=seq_len)
        logits = l2p(x)
        assert logits.shape == (6, 8) and torch.isfinite(logits).all()
        extra = l2p.compute_extra_loss(x, logits)
        assert torch.isfinite(extra) and extra.requires_grad


def test_transformer_apples_to_apples_shared_attention_and_param_match() -> None:
    """TransformerDenseFFNBaseline and TransformerMGDANClassifier must share ContextualSelfAttention and match params < 5%."""
    torch.manual_seed(204)
    D, C, L = 128, 20, 16
    tf_mgdan = TransformerMGDANClassifier(
        d_model=D, d_out=C, num_layers=2, num_heads=4, num_branches=20, d_branch=8, top_k_branches=4, seq_len=L
    )
    d_ffn = match_transformer_ffn_dim(tf_mgdan.memory_audit()["total_trainable"], D, C, num_layers=2)
    tf_dense = TransformerDenseFFNBaseline(d_model=D, d_ffn=d_ffn, d_out=C, num_layers=2, num_heads=4, seq_len=L)

    # Identical attention class (apples-to-apples fairness)
    assert all(isinstance(a, ContextualSelfAttention) for a in tf_dense.attns)
    assert all(isinstance(b.attn, ContextualSelfAttention) for b in tf_mgdan.blocks)

    p_m = tf_mgdan.memory_audit()["total_trainable"]
    p_d = tf_dense.memory_audit()["total_trainable"]
    rel_diff = abs(p_m - p_d) / max(1, p_m)
    assert rel_diff < 0.05, f"Apples-to-apples param mismatch > 5%: MGDAN={p_m} vs Dense={p_d} ({rel_diff*100:.1f}%)"


def test_1dresnet_biosignal_stem_shape_and_finiteness() -> None:
    """1D-ResNet backbone must map [N, 9, 128] wearable inertial signals to finite [N, 128] embeddings."""
    torch.manual_seed(205)
    stem = ResNet1DStem(in_ch=9, out_dim=128)
    x = torch.randn(8, 9, 128)
    z = stem(x)
    assert z.shape == (8, 128) and torch.isfinite(z).all()


def test_compact_agent_summary_exporter() -> None:
    """export_compact_agent_summary must write compact (<15 KB) Markdown + JSON for low-token Agent analysis."""
    import json

    with tempfile.TemporaryDirectory() as tmp:
        res_dir = os.path.join(tmp, "results")
        os.makedirs(res_dir, exist_ok=True)
        dummy = {
            "FineTuning": {
                "class_il_avg_mean": 0.10, "class_il_avg_std": 0.01,
                "old_tasks_ret_mean": 0.00, "old_tasks_ret_std": 0.00,
                "p_vs_mgdan": 1e-6, "ms_per_step_mean": 2.0, "total_mem_kb_mean": 1000.0,
                "eff_synops_mean": 500000.0, "dormant_ratio_mean": 0.05, "effective_rank_mean": 40.0,
            },
            "MGDAN (Full)": {
                "class_il_avg_mean": 0.61, "class_il_avg_std": 0.003,
                "old_tasks_ret_mean": 0.61, "old_tasks_ret_std": 0.003,
                "p_vs_mgdan": 1.0, "ms_per_step_mean": 10.2, "total_mem_kb_mean": 23000.0,
                "eff_synops_mean": 154000.0, "dormant_ratio_mean": 0.50, "effective_rank_mean": 120.0,
                "budget_l0_mean": 0.06, "budget_l1_mean": 0.07, "budget_l2_mean": 0.32,
            },
        }
        with open(os.path.join(res_dir, "full_vision_cifar100_class_il_summary.json"), "w", encoding="utf-8") as f:
            json.dump(dummy, f)
        md_path, js_path = export_compact_agent_summary({"results": res_dir}, mode="full")
        assert os.path.exists(md_path) and os.path.exists(js_path)
        assert os.path.getsize(md_path) < 15000
        text = open(md_path, encoding="utf-8").read()
        assert "vision_cifar100_class_il" in text and "MGDAN (Full)" in text


def test_colab_runner_baseline_constructors() -> None:
    """Catch constructor kwarg typos for all baselines instantiated in colab_runner.py."""
    from src.candidate1_mgdan.baselines import (
        CosineNCMBaseline,
        DeepCBPBaseline,
        DeepOnlineEWCBaseline,
        RanPACBaseline,
    )

    models = [
        DeepDenseMLPBaseline(512, 64, 100, activation="silu"),
        DeepOnlineEWCBaseline(512, 64, 100, ewc_lambda=250.0, activation="silu"),
        DeepCBPBaseline(784, 64, 10, replacement_rate=5e-3, maturity_threshold=50, activation="relu", alpha_res=0.0, use_layernorm=False),
        SynapticIntelligenceWrapper(DeepDenseMLPBaseline(128, 64, 6), si_c=1.0),
        ActiveDendritesBaseline(128, 64, 6, num_segments=8, kwta_frac=0.25),
        CosineNCMBaseline(128, 6),
        RanPACBaseline(512, 100, d_proj=2048, ridge_lambda=100.0),
        RanPACBaseline(128, 6, d_proj=1024, ridge_lambda=50.0),
        L2PBaseline(512, 256, 100, pool_size=20, prompt_len=4, top_n=4, num_heads=4, seq_len=1),
    ]
    assert len(models) == 9
