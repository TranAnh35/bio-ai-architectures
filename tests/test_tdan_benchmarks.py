"""Tests for Unified Bio-Purified `TripartiteRecurrentNet`, Tiered 6-Variant Factorial Suite,
Real Duss 2026 Anti-Tautology, Local Per-Territory Ensheathment, and Exact Crash-and-Resume."""

from __future__ import annotations

from pathlib import Path
import tempfile

import torch
import torch.nn.functional as F

from src.tdan.baselines.resumable_runner import (
    ALL_ARENAS,
    CheckpointManager,
    _train_eval_seq_cls_resumable,
    build_six_variant_tdan_factorial,
    make_synthetic_seq_dataset,
    run_benchmark_suite,
)
from src.tdan.core import SelfCalibratingAstrocyte, TripartiteRecurrentNet


def test_zero_baseline_astrocyte_silent_at_rest_and_active_above_threshold() -> None:
    ast = SelfCalibratingAstrocyte(num_astrocytes=6, zero_baseline=True)
    ast.reset_state(batch_size=4)
    assert torch.equal(ast.current_psi(), torch.zeros((4, 6)))

    drive = torch.full((4, 6), 2.5)
    for _ in range(12):
        ast.step(drive, update_homeo=False)
    assert float(ast.ca.max()) > 0.10
    assert float(ast.ref.max()) > 0.01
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
    assert not hasattr(net, "B_direct_0")
    assert not hasattr(net, "class_prior")
    assert not hasattr(net, "class_cert")

    alpha0_init = torch.sigmoid(net.layers[0].theta_alpha).detach().clone()
    assert float(alpha0_init.min()) < 0.25 and float(alpha0_init.max()) <= 0.87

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

    assert not torch.equal(w0_before, net.layers[0].W_in)
    assert not torch.equal(w1_before, net.layers[1].W_in)
    assert not torch.equal(wrec0_before, net.layers[0].W_rec)
    assert not torch.equal(theta0_before, net.layers[0].theta_alpha)
    for p in net.parameters():
        assert p.grad is None


def test_six_variant_factorial_parameter_parity() -> None:
    """Verify all 6 factorial ablation variants match learnable parameter count within <= 5%."""
    specs = build_six_variant_tdan_factorial(d_in=48, hidden_dim=96, d_out=5, branch_fan_in=48, seed=0)
    assert len(specs) == 6
    target_p = specs[0][2].count_learnable_params()  # type: ignore[operator]
    for name, _, model in specs:
        p = model.count_learnable_params()  # type: ignore[operator]
        rel = abs(p - target_p) / float(target_p)
        assert rel <= 0.05, f"Factorial variant {name} param mismatch: {p} vs {target_p} ({rel:.4f})"


def test_local_per_territory_ensheathment_hysteresis_and_readout_kp_contraction() -> None:
    """Verify strictly local per-territory s_ensheath grows upon local apical error drop, persists across
    reset_state, retracts 10x slower at rest, and enforces exact 0.3x readout KP column attenuation."""
    net = TripartiteRecurrentNet(
        d_in=12,
        hidden_dims=(24, 18),
        d_out=5,
        num_branches=4,
        branch_fan_in=12,
        num_astrocytes=6,
        lr=0.02,
        use_astro=True,
        use_struct_protect=True,
        seed=7,
    ).double()
    net.train()
    net.reset_state(8, dtype=torch.float64)
    assert torch.equal(net.layers[0].s_ensheath, torch.zeros(6, dtype=torch.float64))

    g = torch.Generator().manual_seed(3)
    x = torch.randn((8, 12), generator=g, dtype=torch.float64)
    y = F.one_hot(torch.randint(0, 5, (8,), generator=g), num_classes=5).double()

    # 1. Bootstrap high peak error then simulate low-error local mastery with active Ca2+
    net.learn_step(x, y)
    with torch.no_grad():
        net.layers[0].err_peak.fill_(1.0)
        net.layers[0].err_ema.fill_(0.1)
        net.layers[1].err_peak.fill_(1.0)
        net.layers[1].err_ema.fill_(0.1)
    for _ in range(15):
        net.layers[0].astrocyte.ca.fill_(0.85)
        net.layers[1].astrocyte.ca.fill_(0.85)
        net.learn_step(x, y)
    s_grown = net.layers[0].s_ensheath.clone()
    assert float(s_grown.min()) > 0.05

    # Persists across reset_state() and retracts 10x slower at rest
    net.reset_state(8, dtype=torch.float64)
    assert torch.equal(net.layers[0].s_ensheath, s_grown)
    s_before = net.layers[0].s_ensheath.clone()
    net.learn_step(torch.zeros_like(x), y)
    retract_delta = float((s_before - net.layers[0].s_ensheath).mean())
    assert 0.0 < retract_delta < float(s_grown.mean()) * 0.02

    # 2. Exact external sample_weight scaling & KP readout contraction under p_struct_out
    last_lyr = net.layers[-1]
    with torch.no_grad():
        net.layers[0].s_ensheath.fill_(1.0)
        last_lyr.s_ensheath.zero_()
        last_lyr.s_ensheath[0] = 1.0
        p_expected = 1.0 - 0.70 * last_lyr.s_ensheath[last_lyr.soma_territory_idx]
        diff_before = (net.W_out - net.B_out).clone()
        w_before = net.W_out.clone()
        net.W_out.zero_()
        net.B_out.copy_(-diff_before)
    net.learn_step(x, y, sample_weight=torch.full((8,), 2.0, dtype=torch.float64))
    with torch.no_grad():
        diff_after = net.W_out - net.B_out
        expected_diff_after = diff_before * (1.0 - net.lr * 0.005 * p_expected.unsqueeze(0))
        assert torch.allclose(diff_after, expected_diff_after, atol=1e-12)
        net.W_out.copy_(w_before)

    # Direct 0.3x attenuation check against identical clone with s_ensheath=0
    net_naive = TripartiteRecurrentNet(
        d_in=12, hidden_dims=(24, 18), d_out=5, num_branches=4, branch_fan_in=12,
        num_astrocytes=6, lr=0.02, use_astro=True, use_struct_protect=True, seed=7,
    ).double()
    net_naive.load_state_dict(net.state_dict())
    net.reset_state(8, dtype=torch.float64)
    net_naive.reset_state(8, dtype=torch.float64)
    with torch.no_grad():
        net.layers[-1].s_ensheath.zero_()
        net.layers[-1].s_ensheath[0] = 1.0
        net_naive.layers[-1].s_ensheath.zero_()
        w0 = net.W_out.clone()
    net.learn_step(x, y)
    net_naive.learn_step(x, y)
    with torch.no_grad():
        dw_prot = (net.W_out - w0)[:, last_lyr.soma_territory_idx == 0]
        dw_unprot = (net_naive.W_out - w0)[:, last_lyr.soma_territory_idx == 0]
        assert float(dw_unprot.abs().max().item()) > 1e-6
        assert torch.allclose(dw_prot, 0.30 * dw_unprot, atol=1e-12)
        dw_naive_prot = (net.W_out - w0)[:, last_lyr.soma_territory_idx == 1]
        dw_naive_ref = (net_naive.W_out - w0)[:, last_lyr.soma_territory_idx == 1]
        assert torch.allclose(dw_naive_prot, dw_naive_ref, atol=1e-12)


def test_multilayer_deep_temporal_convergence_micro_lab() -> None:
    """Confirm 2-layer bio-purified TripartiteRecurrentNet (ZERO B_direct!) solves temporal classification >= 0.85."""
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
        assert "TDAN_wo_EvalMod" in results["chbmit"]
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
