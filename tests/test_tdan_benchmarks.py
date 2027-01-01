"""Tests for Zero-Magic-Number `TripartiteRecurrentNet`, 5-Variant Factorial Parity,
Fair Real-Data Benchmark Suite, Deep Temporal Convergence, and Exact Crash-and-Resume."""

from __future__ import annotations

from pathlib import Path
import tempfile

import torch
import torch.nn.functional as F

from src.tdan.baselines.resumable_runner import (
    ALL_ARENAS,
    CheckpointManager,
    _train_eval_seq_cls_resumable,
    build_five_variant_tdan_factorial,
    make_synthetic_seq_dataset,
    run_benchmark_suite,
)
from src.tdan.baselines.scaled_models import ScaledDenseMLP, ScaledEPropRSNN, ScaledGRU, match_scaled_width
from src.tdan.core import CanonicalAstrocyte, TripartiteRecurrentNet


def test_canonical_astrocyte_silent_at_rest_and_active_above_threshold() -> None:
    ast = CanonicalAstrocyte(num_astrocytes=6)
    ast.reset_state(batch_size=4)
    assert torch.equal(ast.ca, torch.zeros((4, 6)))
    assert torch.equal(ast.ref, torch.zeros((4, 6)))

    drive = torch.full((4, 6), 2.5)
    for _ in range(12):
        ast.step(drive, track_traces=False)
    assert float(ast.ca.max()) > 0.15
    assert float(ast.ref.max()) > 0.05


def test_multilayer_tripartite_recurrent_local_learning_updates_all_layers_and_astrocyte() -> None:
    net = TripartiteRecurrentNet(
        d_in=16,
        hidden_dims=(24, 18),
        d_out=4,
        num_branches=4,
        branch_fan_in=12,
        num_astrocytes=6,
        use_astro=True,
        seed=7,
    )
    assert len(net.layers) == 2
    assert not net.layers[0].has_input_feedback
    assert net.layers[1].has_input_feedback

    w0_before = net.layers[0].W_in.detach().clone()
    w1_before = net.layers[1].W_in.detach().clone()
    wrec0_before = net.layers[0].W_rec.detach().clone()
    theta0_before = net.layers[0].theta_alpha.detach().clone()
    assert net.layers[0].astrocyte is not None
    th_astro_before = net.layers[0].astrocyte.theta_th.detach().clone()

    g = torch.Generator().manual_seed(0)
    x = torch.randn((8, 16), generator=g)
    y = F.one_hot(torch.randint(0, 4, (8,), generator=g), num_classes=4).float()
    net.train()
    net.reset_state(8)
    for _ in range(8):
        probs = net.learn_step(x, y)
        assert probs.shape == (8, 4)
        assert torch.all(torch.isfinite(probs))
        assert torch.allclose(probs.sum(dim=-1), torch.ones(8), atol=1e-4)

    assert not torch.equal(w0_before, net.layers[0].W_in)
    assert not torch.equal(w1_before, net.layers[1].W_in)
    assert not torch.equal(wrec0_before, net.layers[0].W_rec)
    assert not torch.equal(theta0_before, net.layers[0].theta_alpha)
    assert not torch.equal(th_astro_before, net.layers[0].astrocyte.theta_th)
    for p in net.parameters():
        assert p.grad is None


def test_five_variant_factorial_parameter_parity() -> None:
    """Verify all 5 TDAN factorial variants AND all 3 ML baselines match target params within <= 5%."""
    for d_in, hidden_dim, d_out, fan_in in ((48, 96, 5, 48), (48, 384, 5, 48), (48, 512, 2, 48)):
        specs = build_five_variant_tdan_factorial(d_in=d_in, hidden_dim=hidden_dim, d_out=d_out, branch_fan_in=fan_in, seed=0)
        assert len(specs) == 5
        target_p = specs[0][2].count_learnable_params()  # type: ignore[operator]
        for name, _, model in specs:
            p = model.count_learnable_params()  # type: ignore[operator]
            rel = abs(p - target_p) / float(target_p)
            assert rel <= 0.05, f"Factorial variant {name} (H={hidden_dim}) param mismatch: {p} vs {target_p} ({rel:.4f})"

        for b_name, builder in (
            ("ScaledDenseMLP", lambda w, di=d_in, do=d_out: ScaledDenseMLP(di, w, do, seed=0)),
            ("ScaledGRU", lambda w, di=d_in, do=d_out: ScaledGRU(di, w, do, seed=0)),
            ("ScaledEPropRSNN", lambda w, di=d_in, do=d_out: ScaledEPropRSNN(di, w, do, seed=0)),
        ):
            w_m = match_scaled_width(target_p, builder)
            p_b = sum(p.numel() for p in builder(w_m).parameters())
            rel_b = abs(p_b - target_p) / float(target_p)
            assert rel_b <= 0.05, f"Baseline {b_name} (H={hidden_dim}, w={w_m}) param mismatch: {p_b} vs {target_p} ({rel_b:.4f})"


def test_multilayer_deep_temporal_convergence_micro_lab() -> None:
    """Confirm 2-layer zero-magic-number TripartiteRecurrentNet solves temporal classification >= 0.85."""
    g = torch.Generator().manual_seed(42)
    n_tot, t_len, d_in, n_cls = 256, 16, 16, 4
    protos = torch.randn((n_cls, d_in), generator=g) * 1.1
    y = torch.randint(0, n_cls, (n_tot,), generator=g)
    x = 0.35 * torch.randn((n_tot, t_len, d_in), generator=g)
    for t in range(2, 8):
        x[:, t, :] += protos[y]

    net = TripartiteRecurrentNet(d_in=d_in, hidden_dims=(48, 32), d_out=n_cls, branch_fan_in=16, seed=0)
    for _ in range(6):
        net.train()
        for s in range(0, 192, 32):
            y_oh = F.one_hot(y[s : s + 32], num_classes=n_cls).float()
            net.reset_state(32)
            for t in range(t_len):
                if t < 8:
                    net.forward_step(x[s : s + 32, t, :])
                else:
                    net.learn_step(x[s : s + 32, t, :], y_oh)

    net.eval()
    net.reset_state(64)
    acc_p = torch.zeros((64, n_cls))
    for t in range(t_len):
        p, _ = net.forward_step(x[192:, t, :])
        if t >= 8:
            acc_p.add_(p)
    acc = float((acc_p.argmax(dim=-1) == y[192:]).float().mean().item())
    assert acc >= 0.85, f"Expected 2-layer temporal convergence >= 0.85, got {acc:.4f}"


def test_exact_crash_and_resume_determinism_and_eval_only() -> None:
    """Simulate a mid-training Colab disconnect after epoch 1, resume to epoch 3, and verify exact match."""
    ds = make_synthetic_seq_dataset(n_train=64, n_val=16, n_test=24, t_len=10, d_in=12, n_classes=4, seed=11)
    dev = torch.device("cpu")
    cache_root = Path(__file__).resolve().parent.parent / ".pytest_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_root) as tmp_str:
        tmp_path = Path(tmp_str)

        ref_mgr = CheckpointManager(tmp_path / "uninterrupted", resume=False)
        ref_model = TripartiteRecurrentNet(d_in=12, hidden_dims=(20, 16), d_out=4, branch_fan_in=12, seed=3)
        ref_res = _train_eval_seq_cls_resumable(
            "pmnist", "TripartiteRec_Full", "tdan", ref_model, ds, 4, seed=3, epochs=3, batch_size=16, dev=dev, ckpt_mgr=ref_mgr
        )
        assert ref_res is not None

        res_dir = tmp_path / "resumed"
        mgr_part1 = CheckpointManager(res_dir, resume=True)
        m_part1 = TripartiteRecurrentNet(d_in=12, hidden_dims=(20, 16), d_out=4, branch_fan_in=12, seed=3)
        part1_out = _train_eval_seq_cls_resumable(
            "pmnist", "TripartiteRec_Full", "tdan", m_part1, ds, 4, seed=3, epochs=3, batch_size=16, dev=dev,
            ckpt_mgr=mgr_part1, stop_after_epoch=1,
        )
        assert part1_out is None
        assert mgr_part1.ckpt_path("pmnist", "TripartiteRec_Full", 3).is_file()

        mgr_part2 = CheckpointManager(res_dir, resume=True)
        m_part2 = TripartiteRecurrentNet(d_in=12, hidden_dims=(20, 16), d_out=4, branch_fan_in=12, seed=3)
        resumed_res = _train_eval_seq_cls_resumable(
            "pmnist", "TripartiteRec_Full", "tdan", m_part2, ds, 4, seed=3, epochs=3, batch_size=16, dev=dev, ckpt_mgr=mgr_part2
        )
        assert resumed_res is not None
        assert resumed_res["test_acc"] == ref_res["test_acc"]
        assert resumed_res["test_f1"] == ref_res["test_f1"]
        assert mgr_part2.is_completed("pmnist", "TripartiteRec_Full", 3)

        m_eval = TripartiteRecurrentNet(d_in=12, hidden_dims=(20, 16), d_out=4, branch_fan_in=12, seed=3)
        eval_res = _train_eval_seq_cls_resumable(
            "pmnist", "TripartiteRec_Full", "tdan", m_eval, ds, 4, seed=3, epochs=3, batch_size=16, dev=dev,
            ckpt_mgr=mgr_part2, eval_only=True,
        )
        assert eval_res is not None
        assert eval_res["test_acc"] == ref_res["test_acc"]


def test_all_tiered_arenas_synthetic_end_to_end_and_resume_skip() -> None:
    cache_root = Path(__file__).resolve().parent.parent / ".pytest_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_root) as tmp_str:
        out_dir = Path(tmp_str) / "suite_run"
        results = run_benchmark_suite(
            arenas=ALL_ARENAS,
            seeds=[0],
            out_dir=out_dir,
            resume=True,
            synthetic=True,
        )
        for arena in ALL_ARENAS:
            assert arena in results, f"Missing arena {arena} in suite results"
        assert results["bio_duss2026"]["LiRinzel_Astrocyte6"]["0"]["anti_tautology_pass"] is True
        assert "TDAN_Point_LocalOnly" in results["sleep_continual"]
        assert "TDAN_wo_Astro" in results["chbmit"]
        assert (out_dir / "summary.md").is_file()
        assert (out_dir / "manifest.json").is_file()

        results_2 = run_benchmark_suite(
            arenas=ALL_ARENAS,
            seeds=[0],
            out_dir=out_dir,
            resume=True,
            synthetic=True,
        )
        assert results_2 == results
