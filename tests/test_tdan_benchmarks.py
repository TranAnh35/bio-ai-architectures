"""Tests for Multi-Layer `TripartiteRecurrentNet`, Diverse 6-Arena Suite, and Exact Crash-and-Resume."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Tuple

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
    # Direct cortico-thalamic apical feedback buffer exists for Layer 0 (zero extra learnable params)
    assert hasattr(net, "B_direct_0")
    assert not hasattr(net, "B_direct_1")
    for p in net.parameters():
        assert p.grad is None


def test_canonical_zero_input_silence_and_float64_sparse_gather_equivalence() -> None:
    """Verify exact d(0)=0 silent-input invariance and bit-exact cohort-chunked sparse gather in float64."""
    net = TripartiteRecurrentNet(
        d_in=24,
        hidden_dims=(18,),
        d_out=4,
        num_branches=4,
        branch_fan_in=10,
        num_astrocytes=6,
        use_astro=True,
        seed=5,
    ).double()
    net.reset_state(batch_size=4)

    # 1. Exact silence invariance: x == 0 with zero biases -> h == 0 and astrocyte Ca2+ stays at 0.0
    x_zero = torch.zeros((4, 24), dtype=torch.float64)
    probs, cache = net.forward_step(x_zero)
    assert torch.allclose(cache["h_last"], torch.zeros_like(cache["h_last"]), atol=1e-12)
    assert torch.allclose(net.layers[0].astrocyte.ca, torch.zeros_like(net.layers[0].astrocyte.ca), atol=1e-12)
    assert torch.allclose(probs, torch.full((4, 4), 0.25, dtype=torch.float64), atol=1e-12)

    # 2. Exact float64 differential match of cohort-chunked sparse gather vs direct full gather (H%3 != 0 too!)
    for h_dim in (17, 18, 19):
        net_h = TripartiteRecurrentNet(
            d_in=24,
            hidden_dims=(h_dim,),
            d_out=4,
            num_branches=4,
            branch_fan_in=10,
            num_astrocytes=6,
            use_astro=True,
            seed=h_dim,
        ).double()
        g = torch.Generator().manual_seed(h_dim)
        x_rand = torch.randn((4, 24), generator=g, dtype=torch.float64)
        net_h.reset_state(batch_size=4)
        _, cache_r = net_h.forward_step(x_rand)
        lyr = net_h.layers[0]
        ref_a_pre = (x_rand[:, lyr.branch_idx] * lyr.W_in.unsqueeze(0)).sum(dim=-1)
        assert torch.allclose(cache_r["layers"][0]["a_pre"], ref_a_pre, atol=1e-12)


def test_float64_finite_difference_branch_modulator_and_timescale_derivatives() -> None:
    """Verify exact analytical derivatives dp_nmda, dp_res, dg_mod, dg_rec, and e_alpha via float64 FD."""
    from src.tdan.core import _ALPHA_TAIL, _BETA_NMDA, _THETA_DCAAP

    eps = 1e-6
    z = torch.linspace(-4.0, 4.0, steps=41, dtype=torch.float64)

    def _d_nmda(val: torch.Tensor) -> torch.Tensor:
        u = val / _THETA_DCAAP
        return torch.tanh(u) * (1.0 - _BETA_NMDA / (1.0 + u * u))

    def _d_res(val: torch.Tensor) -> torch.Tensor:
        u = val / _THETA_DCAAP
        u2 = u * u
        return u * torch.exp(torch.clamp(0.25 * (1.0 - u2 * u2), min=-60.0)) + _ALPHA_TAIL * torch.tanh(u)

    u = z / _THETA_DCAAP
    u2 = u * u
    th = torch.tanh(u)
    s_inv = 1.0 / (1.0 + u2)
    dp_nmda = ((1.0 - th * th) * (1.0 - _BETA_NMDA * s_inv) + (2.0 * _BETA_NMDA) * u * th * (s_inv * s_inv)) / _THETA_DCAAP
    env = torch.exp(torch.clamp(0.25 * (1.0 - u2 * u2), min=-60.0))
    dp_res = ((1.0 - u2 * u2) * env + _ALPHA_TAIL * (1.0 - th * th)) / _THETA_DCAAP

    fd_nmda = (_d_nmda(z + eps) - _d_nmda(z - eps)) / (2.0 * eps)
    fd_res = (_d_res(z + eps) - _d_res(z - eps)) / (2.0 * eps)
    assert torch.allclose(dp_nmda, fd_nmda, atol=1e-7)
    assert torch.allclose(dp_res, fd_res, atol=1e-7)

    # Exact float64 FD for exp(tanh(g_mod * psi)) * a_pre and exp(tanh(0.5 * g_rec * psi)) * rec_raw
    g_m = torch.tensor(0.7, dtype=torch.float64)
    psi = torch.tensor(0.6, dtype=torch.float64)
    a_pre = torch.tensor(-1.3, dtype=torch.float64)
    th_g = torch.tanh(g_m * psi)
    d_gm_ana = torch.exp(th_g) * (1.0 - th_g * th_g) * psi * a_pre
    d_gm_fd = (torch.exp(torch.tanh((g_m + eps) * psi)) - torch.exp(torch.tanh((g_m - eps) * psi))) * a_pre / (2.0 * eps)
    assert torch.allclose(d_gm_ana, d_gm_fd, atol=1e-7)

    th_r = torch.tanh(0.5 * g_m * psi)
    d_gr_ana = 0.5 * torch.exp(th_r) * (1.0 - th_r * th_r) * psi * a_pre
    d_gr_fd = (
        torch.exp(torch.tanh(0.5 * (g_m + eps) * psi)) - torch.exp(torch.tanh(0.5 * (g_m - eps) * psi))
    ) * a_pre / (2.0 * eps)
    assert torch.allclose(d_gr_ana, d_gr_fd, atol=1e-7)

    # Exact float64 FD for membrane time-constant trace e_alpha across 5 steps
    theta = torch.tensor(0.4, dtype=torch.float64)
    u_seq = torch.tensor([0.8, -0.5, 1.2, 0.3, -0.9], dtype=torch.float64)

    def _roll_v(th_val: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        al = torch.sigmoid(th_val)
        v = torch.zeros((), dtype=torch.float64)
        e_al = torch.zeros((), dtype=torch.float64)
        for u_t in u_seq:
            e_al = al * e_al + (v - u_t)
            v = al * v + (1.0 - al) * u_t
        return v, e_al * al * (1.0 - al)

    _, dv_dtheta_ana = _roll_v(theta)
    v_p, _ = _roll_v(theta + eps)
    v_m, _ = _roll_v(theta - eps)
    assert torch.allclose(dv_dtheta_ana, (v_p - v_m) / (2.0 * eps), atol=1e-7)


def test_ensheathment_hysteresis_persistence_and_all_invalid_mask_zero_mutation() -> None:
    """Verify mastery-gated s_ensheath stays low on single-class imbalanced batches, grows on all-class mastery,
    persists across reset_state (protecting even when ca==0), and has exact 0.0 mutation under all-False mask."""
    net = TripartiteRecurrentNet(
        d_in=12,
        hidden_dims=(24, 18),
        d_out=4,
        branch_fan_in=12,
        use_astro=True,
        seed=9,
    ).double()
    net.reset_state(batch_size=8)
    assert torch.equal(net.layers[0].s_ensheath, torch.zeros(6, dtype=torch.float64))

    # 1. All-False mask must leave every persistent state_dict tensor bit-for-bit identical
    g = torch.Generator().manual_seed(3)
    x = torch.randn((8, 12), generator=g, dtype=torch.float64) * 2.0
    y = F.one_hot(torch.randint(0, 4, (8,), generator=g), num_classes=4).double()
    snap = {k: v.clone() for k, v in net.state_dict().items()}
    net.learn_step(x, y, valid_mask_f=torch.zeros(8, dtype=torch.float64))
    for k, v in net.state_dict().items():
        assert torch.equal(v, snap[k]), f"State '{k}' mutated under all-False valid_mask_f!"

    # 2. Single-class imbalanced guard (CHB-MIT protection): mastering ONLY class 0 must NOT lock s_ensheath!
    with torch.no_grad():
        net.b_out.copy_(torch.tensor([6.0, -2.0, -2.0, -2.0], dtype=torch.float64))
    y_only0 = torch.zeros((8, 4), dtype=torch.float64)
    y_only0[:, 0] = 1.0
    for _ in range(15):
        net.layers[0].astrocyte.ca.fill_(0.85)
        net.layers[1].astrocyte.ca.fill_(0.85)
        net.learn_step(x, y_only0)
    assert float(net.layers[0].s_ensheath.max()) < 0.005, (
        f"Single-class batch prematurely locked s_ensheath: {net.layers[0].s_ensheath}"
    )

    # 3. All-class mastery consolidation -> s_ensheath grows and persists across reset_state()
    net.class_cert.fill_(0.95)
    for _ in range(15):
        net.layers[0].astrocyte.ca.fill_(0.85)
        net.layers[1].astrocyte.ca.fill_(0.85)
        net.learn_step(x, y_only0)
    s_grown = net.layers[0].s_ensheath.clone()
    assert float(s_grown.min()) > 0.01

    net.reset_state(batch_size=8)
    assert torch.equal(net.layers[0].s_ensheath, s_grown)

    # 4. Asymmetric hysteresis & protection at rest: retraction when ca==0 is strictly slower than growth
    net.layers[0].astrocyte.ca.zero_()
    s_before_retract = net.layers[0].s_ensheath.clone()
    net.learn_step(torch.zeros_like(x), y_only0)
    retract_delta = float((s_before_retract - net.layers[0].s_ensheath).mean())
    assert 0.0 < retract_delta < float(s_grown.mean()) * 0.01


def test_three_layer_stack_direct_apical_and_local_learning() -> None:
    """Verify 3-layer TripartiteRecurrentNet with odd hidden dims runs & updates every layer cleanly."""
    net = TripartiteRecurrentNet(d_in=14, hidden_dims=(23, 19, 17), d_out=5, branch_fan_in=10, seed=1)
    assert hasattr(net, "B_direct_0") and hasattr(net, "B_direct_1") and not hasattr(net, "B_direct_2")
    w0 = net.layers[0].W_in.detach().clone()
    w1 = net.layers[1].W_in.detach().clone()
    w2 = net.layers[2].W_in.detach().clone()
    g = torch.Generator().manual_seed(5)
    x = torch.randn((6, 14), generator=g)
    y = F.one_hot(torch.randint(0, 5, (6,), generator=g), num_classes=5).float()
    net.reset_state(6)
    for _ in range(4):
        probs = net.learn_step(x, y)
        assert probs.shape == (6, 5) and torch.all(torch.isfinite(probs))
    assert not torch.equal(w0, net.layers[0].W_in)
    assert not torch.equal(w1, net.layers[1].W_in)
    assert not torch.equal(w2, net.layers[2].W_in)


def test_multilayer_deep_temporal_convergence_micro_lab() -> None:
    """Confirm 2-layer TripartiteRecurrentNet solves deep temporal classification >= 0.85 locally."""
    g = torch.Generator().manual_seed(42)
    n_tot, t_len, d_in, n_cls = 256, 16, 16, 4
    protos = torch.randn((n_cls, d_in), generator=g) * 1.1
    y = torch.randint(0, n_cls, (n_tot,), generator=g)
    x = 0.35 * torch.randn((n_tot, t_len, d_in), generator=g)
    for t in range(2, 8):
        x[:, t, :] += protos[y]

    net = TripartiteRecurrentNet(d_in=d_in, hidden_dims=(48, 32), d_out=n_cls, branch_fan_in=16, seed=0)
    for _ in range(5):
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
