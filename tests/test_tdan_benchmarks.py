"""Tests for Multi-Layer `TripartiteRecurrentNet`, Diverse 6-Arena Suite, and Exact Crash-and-Resume."""

from __future__ import annotations

from pathlib import Path
import tempfile

import torch
import torch.nn.functional as F

from src.tdan.baselines.resumable_runner import (
    ALL_ARENAS,
    CheckpointManager,
    _train_eval_seq_cls_resumable,
    make_synthetic_seq_dataset,
    run_benchmark_suite,
)
from src.tdan.core import SelfCalibratingAstrocyte, TripartiteRecurrentNet


def test_zero_baseline_astrocyte_silent_at_rest_and_active_above_threshold() -> None:
    ast = SelfCalibratingAstrocyte(num_astrocytes=6, zero_baseline=True)
    ast.reset_state(batch_size=4)
    # Strictly 0.0 when ca == 0 <= c_base
    assert torch.equal(ast.current_psi(), torch.zeros((4, 6)))

    # Strong suprathreshold drive must trigger positive Ca2+ and strictly positive psi
    drive = torch.full((4, 6), 2.5)
    for _ in range(12):
        ast.step(drive, update_homeo=False)
    assert float(ast.ca.max()) > 0.10
    assert float(ast.current_psi().max()) > 0.0


def test_multilayer_tripartite_recurrent_local_learning_updates_all_layers() -> None:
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

    # Verify heterogeneous membrane time constants span fast-to-slow (no scalar 0.85 hardcode)
    alpha0_init = torch.sigmoid(net.layers[0].theta_alpha).detach().clone()
    assert float(alpha0_init.min()) < 0.25 and float(alpha0_init.max()) > 0.90

    w0_before = net.layers[0].W_in.detach().clone()
    w1_before = net.layers[1].W_in.detach().clone()
    wrec0_before = net.layers[0].W_rec.detach().clone()
    theta0_before = net.layers[0].theta_alpha.detach().clone()

    g = torch.Generator().manual_seed(0)
    x = torch.randn((8, 16), generator=g)
    y = F.one_hot(torch.randint(0, 4, (8,), generator=g), num_classes=4).float()
    net.reset_state(8)
    for _ in range(6):
        probs = net.learn_step(x, y)
        assert probs.shape == (8, 4)
        assert torch.all(torch.isfinite(probs))
        assert torch.allclose(probs.sum(dim=-1), torch.ones(8), atol=1e-4)

    # All deep weights, fast recurrent weights, AND membrane time constants adapt purely locally
    assert not torch.equal(w0_before, net.layers[0].W_in)
    assert not torch.equal(w1_before, net.layers[1].W_in)
    assert not torch.equal(wrec0_before, net.layers[0].W_rec)
    assert not torch.equal(theta0_before, net.layers[0].theta_alpha)
    for p in net.parameters():
        assert p.grad is None


def test_exact_crash_and_resume_determinism_and_eval_only() -> None:
    """Simulate a mid-training Colab disconnect after epoch 1, resume to epoch 3, and verify exact match."""
    ds = make_synthetic_seq_dataset(n_train=64, n_val=16, n_test=24, t_len=10, d_in=12, n_classes=4, seed=11)
    dev = torch.device("cpu")
    cache_root = Path(__file__).resolve().parent.parent / ".pytest_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_root) as tmp_str:
        tmp_path = Path(tmp_str)

        # 1. Uninterrupted 3-epoch reference run
        ref_dir = tmp_path / "uninterrupted"
        ref_mgr = CheckpointManager(ref_dir, resume=False)
        ref_model = TripartiteRecurrentNet(d_in=12, hidden_dims=(20, 16), d_out=4, branch_fan_in=12, seed=3)
        ref_res = _train_eval_seq_cls_resumable(
            "pmnist", "TripartiteRec_Full", "tdan", ref_model, ds, 4, seed=3, epochs=3, batch_size=16, dev=dev, ckpt_mgr=ref_mgr
        )
        assert ref_res is not None

        # 2. Interrupted run: crash after epoch 1
        res_dir = tmp_path / "resumed"
        mgr_part1 = CheckpointManager(res_dir, resume=True)
        m_part1 = TripartiteRecurrentNet(d_in=12, hidden_dims=(20, 16), d_out=4, branch_fan_in=12, seed=3)
        part1_out = _train_eval_seq_cls_resumable(
            "pmnist",
            "TripartiteRec_Full",
            "tdan",
            m_part1,
            ds,
            4,
            seed=3,
            epochs=3,
            batch_size=16,
            dev=dev,
            ckpt_mgr=mgr_part1,
            stop_after_epoch=1,
        )
        assert part1_out is None
        assert mgr_part1.ckpt_path("pmnist", "TripartiteRec_Full", 3).is_file()
        assert not mgr_part1.is_completed("pmnist", "TripartiteRec_Full", 3)

        # 3. Resume from epoch 1 -> 3 with a brand-new model & fresh CheckpointManager
        mgr_part2 = CheckpointManager(res_dir, resume=True)
        m_part2 = TripartiteRecurrentNet(d_in=12, hidden_dims=(20, 16), d_out=4, branch_fan_in=12, seed=3)
        resumed_res = _train_eval_seq_cls_resumable(
            "pmnist", "TripartiteRec_Full", "tdan", m_part2, ds, 4, seed=3, epochs=3, batch_size=16, dev=dev, ckpt_mgr=mgr_part2
        )
        assert resumed_res is not None
        assert resumed_res["test_acc"] == ref_res["test_acc"]
        assert resumed_res["test_f1"] == ref_res["test_f1"]
        assert resumed_res["val_acc"] == ref_res["val_acc"]
        assert mgr_part2.is_completed("pmnist", "TripartiteRec_Full", 3)
        assert not mgr_part2.ckpt_path("pmnist", "TripartiteRec_Full", 3).is_file()

        # 4. --eval_only directly from saved best_weights/*.pt must reproduce exact test accuracy
        m_eval = TripartiteRecurrentNet(d_in=12, hidden_dims=(20, 16), d_out=4, branch_fan_in=12, seed=3)
        eval_res = _train_eval_seq_cls_resumable(
            "pmnist",
            "TripartiteRec_Full",
            "tdan",
            m_eval,
            ds,
            4,
            seed=3,
            epochs=3,
            batch_size=16,
            dev=dev,
            ckpt_mgr=mgr_part2,
            eval_only=True,
        )
        assert eval_res is not None
        assert eval_res["test_acc"] == ref_res["test_acc"]
        assert eval_res["test_f1"] == ref_res["test_f1"]


def test_all_six_arenas_synthetic_end_to_end_and_resume_skip() -> None:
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
        assert results["bio_duss2026"]["ZeroBase_Astrocyte6"]["0"]["anti_tautology_pass"] is True
        assert (out_dir / "summary.md").is_file()
        assert (out_dir / "manifest.json").is_file()

        # Re-running with --resume must skip every single completed run cleanly
        results_2 = run_benchmark_suite(
            arenas=ALL_ARENAS,
            seeds=[0],
            out_dir=out_dir,
            resume=True,
            synthetic=True,
        )
        assert results_2 == results
