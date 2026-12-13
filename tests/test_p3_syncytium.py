"""5-Layer Verification Suite for Unified Superposed Dendrite-Astrocyte Syncytium (P3).

Layers:
1. Exact Equation Differential Test (float64, explicit dense matrix inverse vs Woodbury).
2. Gradient & Deep Flow Check (torch.autograd.gradcheck in float64 + 4-layer gradient norms).
3. Dynamical Stability, Positive Scale Invariance & Orthogonal Subspace Protection.
4. Unconfounded Ablation Contract & End-to-End Benchmark Protocol Compatibility.
5. Micro-Regression (2-Task Orthogonal Class-IL) & Bio-Trace Response (AR(1) + Rupprecht 2024).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pytest
import torch
import torch.nn.functional as F

from src.candidate1_mgdan import protocols
from src.candidate1_mgdan.bio_validation import load_tiff_stack
from src.candidate1_mgdan.p3_syncytium import P3Layer, P3Net, _rms_norm


def _ref_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)


def _ref_p3_layer_forward(
    x: torch.Tensor,
    prev_q: Optional[torch.Tensor],
    W: torch.Tensor,
    B: torch.Tensor,
    U: torch.Tensor,
    is_output: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_hat = _ref_rms_norm(x)
    r = x_hat @ U.t()
    q_raw = r if prev_q is None else (r + prev_q)
    q = _ref_rms_norm(q_raw)
    lin = x_hat @ W.t()
    u = lin if is_output else F.silu(lin)
    g = 1.0 + torch.tanh(q @ B.t())
    return g * u, q, x_hat.detach()


def _ref_p3_dense_inverse_step(
    dw: torch.Tensor,
    db: torch.Tensor,
    U: torch.Tensor,
    a: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent reference using EXPLICIT dense `(I_d + U_tilde^T U_tilde)^{-1}` (NOT Woodbury)."""
    a_tilde = (a - a.min()).clamp(min=0.0)
    gamma = torch.exp(-alpha * a_tilde)
    lam = torch.expm1((alpha * a_tilde).clamp(max=16.0))
    u_tilde = torch.sqrt(lam).unsqueeze(-1) * U
    d_in = U.shape[1]
    dense_mat = torch.eye(d_in, dtype=U.dtype) + u_tilde.t() @ u_tilde
    dense_inv = torch.linalg.inv(dense_mat)
    return dw @ dense_inv, db * gamma.unsqueeze(0)


def _ref_p3_sanger_update(
    x_hat: torch.Tensor,
    U: torch.Tensor,
    a: torch.Tensor,
    tau: float,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    a_tilde = (a - a.min()).clamp(min=0.0)
    gamma = torch.exp(-alpha * a_tilde)
    bsz = x_hat.shape[0]
    r = x_hat @ U.t()
    e = (r * r).mean(dim=0)
    rtx = (r.t() @ x_hat) / float(bsz)
    rtr_tril = torch.tril((r.t() @ r) / float(bsz))
    delta_u = rtx - rtr_tril @ U
    u_new = U + (gamma / tau).unsqueeze(-1) * delta_u
    u_new = u_new / (torch.linalg.norm(u_new, dim=-1, keepdim=True).clamp(min=1e-8))
    a_new = a + (1.0 / tau) * gamma * (e / (e.sum() + 1e-8))
    return u_new, a_new


def test_layer1_exact_equation_differential_float64() -> None:
    """Layer 1: P3Net (Woodbury) matches pure-math float64 dense-inverse reference across 5 steps."""
    torch.manual_seed(101)
    net = P3Net(d_in=12, d_model=10, d_out=4, num_layers=2, num_astrocytes=4, tau=20.0, alpha=8.0).double()
    # Non-zero B so modulation gradients and gamma scaling are exercised from step 0
    with torch.no_grad():
        for layer in net.layers:
            layer.B.copy_(torch.randn_like(layer.B) * 0.2)

    ref_W = [layer.W.detach().clone().requires_grad_(True) for layer in net.layers]
    ref_B = [layer.B.detach().clone().requires_grad_(True) for layer in net.layers]
    ref_U = [layer.U.detach().clone() for layer in net.layers]
    ref_a = [layer.a.detach().clone() for layer in net.layers]

    opt = torch.optim.SGD(net.parameters(), lr=0.05)
    for _ in range(5):
        x = torch.randn(6, 12, dtype=torch.float64)
        y = torch.randint(0, 4, (6,))

        # Model step
        opt.zero_grad(set_to_none=True)
        out = net(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        net.post_backward_gate()

        # Reference forward + backward + dense inverse gate
        for p in ref_W + ref_B:
            p.grad = None
        h1, q1, xhat1 = _ref_p3_layer_forward(x, None, ref_W[0], ref_B[0], ref_U[0], is_output=False)
        out_ref, _, xhat2 = _ref_p3_layer_forward(h1, q1, ref_W[1], ref_B[1], ref_U[1], is_output=True)
        assert torch.allclose(out, out_ref, atol=1e-9, rtol=1e-7)

        loss_ref = F.cross_entropy(out_ref, y)
        loss_ref.backward()
        ref_xhats = [xhat1, xhat2]
        for i in range(len(net.layers)):
            dw_raw = -0.05 * ref_W[i].grad
            db_raw = -0.05 * ref_B[i].grad
            dw_ref, db_ref = _ref_p3_dense_inverse_step(dw_raw, db_raw, ref_U[i], ref_a[i], alpha=8.0)
            with torch.no_grad():
                ref_W[i].add_(dw_ref)
                ref_B[i].add_(db_ref)
                ref_U[i], ref_a[i] = _ref_p3_sanger_update(ref_xhats[i], ref_U[i], ref_a[i], tau=20.0, alpha=8.0)

        opt.step()
        net.post_step_update()
        for i, layer in enumerate(net.layers):
            assert torch.allclose(layer.W, ref_W[i], atol=1e-9, rtol=1e-7)
            assert torch.allclose(layer.B, ref_B[i], atol=1e-9, rtol=1e-7)
            assert torch.allclose(layer.U, ref_U[i], atol=1e-9, rtol=1e-7)
            assert torch.allclose(layer.a, ref_a[i], atol=1e-9, rtol=1e-7)


def test_layer2_gradcheck_and_deep_gradient_flow() -> None:
    """Layer 2: Exact float64 gradcheck on P3Layer.forward + non-vanishing 4-layer gradient flow."""
    torch.manual_seed(202)
    layer = P3Layer(d_in=6, d_out=5, num_astrocytes=3, is_output=False, tau=20.0, alpha=5.0).double()
    with torch.no_grad():
        layer.B.copy_(torch.randn_like(layer.B) * 0.3)

    x = (torch.randn(3, 6, dtype=torch.float64) + 0.5).requires_grad_(True)
    prev_q = (torch.randn(3, 3, dtype=torch.float64) + 0.5).requires_grad_(True)
    W = layer.W.detach().clone().requires_grad_(True)
    B = layer.B.detach().clone().requires_grad_(True)
    U = layer.U.detach().clone()

    def fn(x_in: torch.Tensor, pq_in: torch.Tensor, w_in: torch.Tensor, b_in: torch.Tensor) -> torch.Tensor:
        x_hat = _rms_norm(x_in)
        q = _rms_norm(F.linear(x_hat, U) + pq_in)
        u = F.silu(F.linear(x_hat, w_in))
        return (1.0 + torch.tanh(F.linear(q, b_in))) * u

    assert torch.autograd.gradcheck(fn, (x, prev_q, W, B), eps=1e-6, atol=1e-4)

    # 4-layer deep gradient flow
    deep = P3Net(d_in=16, d_model=16, d_out=4, num_layers=4, num_astrocytes=4, tau=30.0, alpha=5.0)
    xd = torch.randn(8, 16)
    yd = torch.randint(0, 4, (8,))
    loss = F.cross_entropy(deep(xd), yd)
    loss.backward()
    for i, lyr in enumerate(deep.layers):
        assert lyr.W.grad is not None and torch.isfinite(lyr.W.grad).all()
        assert float(lyr.W.grad.norm().item()) > 1e-6, f"Vanishing W.grad at layer {i}"
        assert lyr.B.grad is not None and torch.isfinite(lyr.B.grad).all()


def test_layer3_dynamical_stability_scale_invariance_and_subspace_protection() -> None:
    """Layer 3: 200-step stability, edge scales, positive scale invariance, and orthogonal subspace protection."""
    # Constructor validation
    with pytest.raises(ValueError):
        P3Layer(d_in=8, d_out=4, tau=1.0)
    with pytest.raises(ValueError):
        P3Layer(d_in=8, d_out=4, alpha=-0.1)
    with pytest.raises(ValueError):
        P3Layer(d_in=8, d_out=4, num_astrocytes=0)

    # 200 random steps + extreme scales across M in (4, 16, 32)
    for m_val in (4, 16, 32):
        torch.manual_seed(300 + m_val)
        lyr = P3Layer(d_in=16, d_out=12, num_astrocytes=m_val, tau=15.0, alpha=10.0)
        for step in range(200):
            if step == 0:
                xb = torch.zeros(4, 16)
            elif step == 1:
                xb = torch.randn(4, 16) * 1e3
            elif step == 2:
                xb = torch.randn(4, 16) * 1e-3
            else:
                xb = torch.randn(8, 16)
            y, q = lyr(xb)
            assert torch.isfinite(y).all() and torch.isfinite(q).all()
            lyr.post_step_update()
        row_norms = torch.linalg.norm(lyr.U, dim=-1)
        assert torch.allclose(row_norms, torch.ones_like(row_norms), atol=1e-5)
        assert bool((lyr.a >= 0.0).all())
        _, gamma = lyr.compute_homeostatic_gamma()
        assert abs(float(gamma.max().item()) - 1.0) < 1e-6

    # Positive input-scale invariance: x -> 100 * x
    torch.manual_seed(303)
    l1 = P3Layer(d_in=12, d_out=8, num_astrocytes=4, tau=20.0, alpha=10.0)
    l2 = P3Layer(d_in=12, d_out=8, num_astrocytes=4, tau=20.0, alpha=10.0)
    l2.load_state_dict(l1.state_dict())
    xb = torch.randn(8, 12) + 0.2
    _, q1 = l1(xb)
    _, q2 = l2(xb * 100.0)
    assert torch.allclose(q1, q2, atol=1e-5)
    l1.post_step_update()
    l2.post_step_update()
    assert torch.allclose(l1.U, l2.U, atol=1e-5)
    assert torch.allclose(l1.a, l2.a, atol=1e-5)

    # Orthogonal 2-task subspace protection: gradient on S2 preserves W @ x1 when alpha > 0
    torch.manual_seed(304)
    lyr_p = P3Layer(d_in=16, d_out=8, num_astrocytes=4, is_output=True, tau=5.0, alpha=50.0, use_modulation=False)
    lyr_0 = P3Layer(d_in=16, d_out=8, num_astrocytes=4, is_output=True, tau=5.0, alpha=0.0, use_modulation=False)
    lyr_0.load_state_dict(lyr_p.state_dict())

    # Consolidate 2D subspace S1 (dims 0..1, strictly < M=4 so a_tilde = a - min(a) protects all of S1)
    for _ in range(80):
        x1 = torch.zeros(16, 16)
        x1[:, :2] = torch.randn(16, 2)
        lyr_p(x1)
        lyr_p.post_step_update()
        lyr_0(x1)
        lyr_0.post_step_update()

    x1_probe = torch.zeros(10, 16)
    x1_probe[:, :2] = torch.randn(10, 2)
    out1_before_p = lyr_p(x1_probe)[0].detach().clone()
    out1_before_0 = lyr_0(x1_probe)[0].detach().clone()

    # Apply adversarial parameter step (simulating opt.step()) and project via post_step_update
    dw_adv = -0.1 * torch.randn_like(lyr_p.W)
    lyr_p.post_backward_gate()
    lyr_0.post_backward_gate()
    with torch.no_grad():
        lyr_p.W.add_(dw_adv)
        lyr_0.W.add_(dw_adv)
    lyr_p._last_x_hat = None
    lyr_0._last_x_hat = None
    lyr_p.post_step_update()
    lyr_0.post_step_update()

    drift_p = float((lyr_p(x1_probe)[0] - out1_before_p).abs().mean().item())
    drift_0 = float((lyr_0(x1_probe)[0] - out1_before_0).abs().mean().item())
    assert drift_p < 0.20 * drift_0, f"Expected >5x subspace protection: drift_p={drift_p} vs drift_0={drift_0}"


def test_layer4_unconfounded_ablation_and_protocol_contracts() -> None:
    """Layer 4: Exact ablation isolation + end-to-end compatibility with protocols.py."""
    torch.manual_seed(404)
    x = torch.randn(6, 12)
    lyr_dense = P3Layer(d_in=12, d_out=8, num_astrocytes=4, tau=20.0, alpha=0.0, use_modulation=False)
    y_p3, _ = lyr_dense(x)
    y_ref = F.silu(F.linear(_rms_norm(x), lyr_dense.W))
    assert torch.equal(y_p3, y_ref)

    # use_modulation=False keeps B.grad None while still applying step-level Woodbury projection
    lyr_nomod = P3Layer(d_in=12, d_out=8, num_astrocytes=4, tau=10.0, alpha=20.0, use_modulation=False)
    lyr_nomod.a.copy_(torch.tensor([5.0, 0.0, 0.0, 0.0]))
    opt_nm = torch.optim.SGD(lyr_nomod.parameters(), lr=0.1)
    y_nm, _ = lyr_nomod(x)
    y_nm.pow(2).mean().backward()
    lyr_nomod.post_backward_gate()
    opt_nm.step()
    w_unprojected = lyr_nomod.W.detach().clone()
    lyr_nomod.post_step_update()
    assert lyr_nomod.B.grad is None
    assert not torch.allclose(lyr_nomod.W, w_unprojected)

    # alpha=0.0 leaves W and B steps untouched while modulation is active
    lyr_a0 = P3Layer(d_in=12, d_out=8, num_astrocytes=4, tau=10.0, alpha=0.0, use_modulation=True)
    lyr_a0.a.copy_(torch.tensor([5.0, 0.0, 0.0, 0.0]))
    opt_a0 = torch.optim.SGD(lyr_a0.parameters(), lr=0.1)
    y_a0, _ = lyr_a0(x)
    y_a0.pow(2).mean().backward()
    lyr_a0.post_backward_gate()
    opt_a0.step()
    w_a0_pre, b_a0_pre = lyr_a0.W.detach().clone(), lyr_a0.B.detach().clone()
    lyr_a0.post_step_update()
    assert torch.equal(lyr_a0.W, w_a0_pre)
    assert torch.equal(lyr_a0.B, b_a0_pre)

    # use_interlaminar=False ignores prev_q bit-exact
    lyr_noil = P3Layer(d_in=12, d_out=8, num_astrocytes=4, use_interlaminar=False)
    lyr_noil.eval()
    with torch.no_grad():
        y1, q1 = lyr_noil(x, prev_q=None)
        y2, q2 = lyr_noil(x, prev_q=torch.randn(6, 4))
    assert torch.equal(y1, y2) and torch.equal(q1, q2)

    # End-to-end smoke check in protocols.py
    torch.manual_seed(405)
    X_tr = torch.randn(40, 12)
    y_tr = torch.randint(0, 4, (40,))
    X_te = torch.randn(20, 12)
    y_te = torch.randint(0, 4, (20,))
    m_iid = P3Net(d_in=12, d_model=16, d_out=4, num_layers=2, num_astrocytes=4)
    res_iid = protocols.eval_static_iid(m_iid, X_tr, y_tr, X_te, y_te, epochs=2, batch_size=16, lr=5e-3)
    assert res_iid["audit_stamp"].data_coverage_ok is True
    assert res_iid["audit_stamp"].finite_ok is True

    m_cl = P3Net(d_in=12, d_model=16, d_out=4, num_layers=2, num_astrocytes=4)
    res_cl = protocols.eval_split_class_il(
        m_cl, X_tr, y_tr, X_te, y_te, num_tasks=2, classes_per_task=2, epochs_per_task=2, batch_size=16, lr=5e-3
    )
    assert res_cl["audit_stamp"].data_coverage_ok is True
    assert res_cl["audit_stamp"].finite_ok is True

    m_st = P3Net(d_in=12, d_model=16, d_out=4, num_layers=2, num_astrocytes=4)
    res_st = protocols.eval_boundary_free_stream(
        m_st, X_tr, y_tr, X_te, y_te, num_segments=2, classes_per_segment=2, epochs_per_segment=2, batch_size=16, lr=5e-3
    )
    assert res_st["audit_stamp"].data_coverage_ok is True
    assert res_st["audit_stamp"].finite_ok is True


def test_layer4b_p3_wp_tp_fusion_zero_sync_and_batch_active_ce() -> None:
    """Layer 4b (ADR #4): Vectorized Batch-Active CE matches torch.unique & zero-grad on absent classes."""
    torch.manual_seed(406)
    net = P3Net(d_in=12, d_model=16, d_out=6, num_layers=2, num_astrocytes=4, tau=20.0, alpha=10.0, use_tp_readout=True)
    x = torch.randn(8, 12)
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)  # classes 2..5 absent

    logits = net(x)
    loss_vec = net.compute_task_loss(logits, y)
    # Reference via torch.unique + index_select
    present = torch.unique(y)
    sub = logits.index_select(dim=1, index=present)
    local_y = (y.unsqueeze(1) == present.unsqueeze(0)).long().argmax(dim=1)
    loss_ref = F.cross_entropy(sub, local_y)
    assert torch.allclose(loss_vec, loss_ref, atol=1e-6)

    loss_vec.backward()
    w_out_grad = net.layers[-1].W.grad
    assert w_out_grad is not None
    # Absent class rows 2..5 must receive exact zero gradient
    assert torch.allclose(w_out_grad[2:], torch.zeros_like(w_out_grad[2:]), atol=1e-7)
    assert float(w_out_grad[:2].abs().sum().item()) > 0.0

    # Verify online 1/tau prototype update on second batch
    p_before = net.proto.clone()
    x2 = torch.randn(6, 12)
    y2 = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    logits2 = net(x2)
    h2 = F.normalize(net.get_last_hidden(), dim=-1, eps=1e-6)
    _ = net.compute_task_loss(logits2, y2)
    expected_p0 = (1.0 - 1.0 / 20.0) * p_before[0] + (1.0 / 20.0) * h2[:3].mean(dim=0)
    assert torch.allclose(net.proto[0], expected_p0, atol=1e-6)
    assert torch.equal(net.proto[2:], torch.zeros_like(net.proto[2:]))

    # Verify use_tp_readout=False uses standard global CE cleanly
    net_notp = P3Net(d_in=12, d_model=16, d_out=6, num_layers=2, num_astrocytes=4, use_tp_readout=False)
    l_nt = net_notp(x)
    assert torch.allclose(net_notp.compute_task_loss(l_nt, y), F.cross_entropy(l_nt, y), atol=1e-7)


def test_layer5_micro_regression_and_bio_trace_response() -> None:
    """Layer 5: Realistic shared-background 2-task Class-IL (AdamW) + AR(1)/Rupprecht2024 bio-trace check."""
    torch.manual_seed(505)
    d_in = 32
    n_per_class = 80

    def _make_shared_bg_task(dim_offset: int, c0: int, c1: int) -> tuple[torch.Tensor, torch.Tensor]:
        bg = torch.ones(n_per_class * 2, d_in) * 0.8
        x = bg + torch.randn(n_per_class * 2, d_in) * 0.3
        x[:n_per_class, dim_offset : dim_offset + 8] += 1.2
        x[n_per_class:, dim_offset : dim_offset + 8] -= 1.2
        y = torch.cat(
            [torch.full((n_per_class,), c0, dtype=torch.long), torch.full((n_per_class,), c1, dtype=torch.long)]
        )
        return x, y

    X1_tr, y1_tr = _make_shared_bg_task(0, 0, 1)
    X2_tr, y2_tr = _make_shared_bg_task(8, 2, 3)
    X1_te, y1_te = _make_shared_bg_task(0, 0, 1)
    X2_te, y2_te = _make_shared_bg_task(8, 2, 3)

    X_tr = torch.cat([X1_tr, X2_tr], dim=0)
    y_tr = torch.cat([y1_tr, y2_tr], dim=0)
    X_te = torch.cat([X1_te, X2_te], dim=0)
    y_te = torch.cat([y1_te, y2_te], dim=0)

    torch.manual_seed(7)
    p3_full = P3Net(d_in=d_in, d_model=32, d_out=4, num_layers=2, num_astrocytes=8, tau=10.0, alpha=25.0)
    res_full = protocols.eval_split_class_il(
        p3_full, X_tr, y_tr, X_te, y_te, num_tasks=2, classes_per_task=2, epochs_per_task=15, batch_size=32, lr=1e-2
    )

    torch.manual_seed(7)
    p3_base = P3Net(
        d_in=d_in, d_model=32, d_out=4, num_layers=2, num_astrocytes=8, tau=10.0, alpha=0.0, use_modulation=False
    )
    res_base = protocols.eval_split_class_il(
        p3_base, X_tr, y_tr, X_te, y_te, num_tasks=2, classes_per_task=2, epochs_per_task=15, batch_size=32, lr=1e-2
    )

    assert res_base["old_tasks_ret"] < 0.25, f"Baseline should genuinely forget: {res_base['old_tasks_ret']:.3f}"
    assert res_full["last_task_acc"] >= 0.85, f"P3 failed to learn Task 2: {res_full['last_task_acc']:.3f}"
    assert res_full["old_tasks_ret"] >= 0.75, f"P3 Task-1 retention too low: {res_full['old_tasks_ret']:.3f}"
    assert res_full["class_il_avg"] > res_base["class_il_avg"] + 0.25

    # Bio-trace check: AR(1) 16-territory astrocyte Ca2+ frames
    torch.manual_seed(506)
    bio_lyr = P3Layer(d_in=16, d_out=8, num_astrocytes=4, tau=20.0, alpha=10.0)
    trace = torch.zeros(60, 16)
    for t in range(1, 60):
        trace[t] = 0.85 * trace[t - 1] + 0.15 * torch.randn(16)
    for t in range(0, 60, 6):
        _, q = bio_lyr(trace[t : t + 6])
        assert torch.isfinite(q).all()
        bio_lyr.post_step_update()
    assert torch.isfinite(bio_lyr.a).all() and float(bio_lyr.a.max().item()) > 0.0

    # Optional real 2-photon recording check if data/rupprecht2024 exists locally
    tif_path = Path(__file__).resolve().parent.parent / "data" / "rupprecht2024" / "FOV_excerpt_recording_01.tif"
    if tif_path.is_file():
        movie = load_tiff_stack(str(tif_path))[:32]  # [32, H, W]
        h_grid, w_grid = movie.shape[1] // 4, movie.shape[2] // 4
        tiles = movie[:, : 4 * h_grid, : 4 * w_grid].reshape(32, 4, h_grid, 4, w_grid).mean(dim=(2, 4)).reshape(32, 16)
        real_lyr = P3Layer(d_in=16, d_out=8, num_astrocytes=4, tau=20.0, alpha=10.0)
        for t in range(0, 32, 8):
            _, q_real = real_lyr(tiles[t : t + 8])
            assert torch.isfinite(q_real).all()
            real_lyr.post_step_update()
        assert torch.isfinite(real_lyr.a).all() and float(real_lyr.a.max().item()) > 0.0
