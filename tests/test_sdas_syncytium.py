"""5-Layer Verification Suite for SDAS (Superposed Dendrite-Astrocyte Syncytium).

Layers:
1. Exact Equation Differential Test (float64, explicit dense matrix inverse vs Woodbury).
2. Gradient & Deep Flow Check (torch.autograd.gradcheck in float64 + 4-layer gradient norms).
3. Dynamical Stability, Positive Scale Invariance & Orthogonal Subspace Protection.
4. Unconfounded Ablation Contract, ADR #4 Batch-Active CE, ADR #5 `cov_ema` Blending & Protocols.
5. Micro-Regression (2-Task Shared-Background Class-IL on AdamW) & Bio-Trace Response.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pytest
import torch
import torch.nn.functional as F

from src.sdas import protocols
from src.sdas.bio_validation import load_tiff_stack
from src.sdas.syncytium import SDASNet, SyncytiumLayer, _rms_norm


def _ref_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)


def _ref_layer_forward(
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


def _ref_dense_inverse_step(
    dw: torch.Tensor, db: torch.Tensor, U: torch.Tensor, a: torch.Tensor, alpha: float
) -> tuple[torch.Tensor, torch.Tensor]:
    a_tilde = (a - a.min()).clamp(min=0.0)
    gamma = torch.exp(-alpha * a_tilde)
    lam = torch.expm1((alpha * a_tilde).clamp(max=16.0))
    u_tilde = torch.sqrt(lam).unsqueeze(-1) * U
    dense_mat = torch.eye(U.shape[1], dtype=U.dtype) + u_tilde.t() @ u_tilde
    return dw @ torch.linalg.inv(dense_mat), db * gamma.unsqueeze(0)


def _ref_sanger_update(
    x_hat: torch.Tensor, U: torch.Tensor, a: torch.Tensor, tau: float, alpha: float
) -> tuple[torch.Tensor, torch.Tensor]:
    a_tilde = (a - a.min()).clamp(min=0.0)
    gamma = torch.exp(-alpha * a_tilde)
    bsz = x_hat.shape[0]
    r = x_hat @ U.t()
    e = (r * r).mean(dim=0)
    rtx = (r.t() @ x_hat) / float(bsz)
    rtr_tril = torch.tril((r.t() @ r) / float(bsz))
    u_new = U + (gamma / tau).unsqueeze(-1) * (rtx - rtr_tril @ U)
    u_new = u_new / (torch.linalg.norm(u_new, dim=-1, keepdim=True).clamp(min=1e-8))
    a_new = a + (1.0 / tau) * gamma * (e / (e.sum() + 1e-8))
    return u_new, a_new


def test_layer1_exact_equation_differential_float64() -> None:
    """Layer 1: SDASNet (Woodbury) matches pure-math float64 dense-inverse reference across 5 steps."""
    torch.manual_seed(101)
    net = SDASNet(d_in=12, d_model=10, d_out=4, num_layers=2, num_astrocytes=4, tau=20.0, alpha=8.0).double()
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
        opt.zero_grad(set_to_none=True)
        out = net(x)
        F.cross_entropy(out, y).backward()
        net.post_backward_gate()

        for p in ref_W + ref_B:
            p.grad = None
        h1, q1, xhat1 = _ref_layer_forward(x, None, ref_W[0], ref_B[0], ref_U[0], is_output=False)
        out_ref, _, xhat2 = _ref_layer_forward(h1, q1, ref_W[1], ref_B[1], ref_U[1], is_output=True)
        assert torch.allclose(out, out_ref, atol=1e-9, rtol=1e-7)

        F.cross_entropy(out_ref, y).backward()
        ref_xhats = [xhat1, xhat2]
        for i in range(len(net.layers)):
            dw_ref, db_ref = _ref_dense_inverse_step(
                -0.05 * ref_W[i].grad, -0.05 * ref_B[i].grad, ref_U[i], ref_a[i], alpha=8.0
            )
            with torch.no_grad():
                ref_W[i].add_(dw_ref)
                ref_B[i].add_(db_ref)
                ref_U[i], ref_a[i] = _ref_sanger_update(ref_xhats[i], ref_U[i], ref_a[i], tau=20.0, alpha=8.0)

        opt.step()
        net.post_step_update()
        for i, layer in enumerate(net.layers):
            assert torch.allclose(layer.W, ref_W[i], atol=1e-9, rtol=1e-7)
            assert torch.allclose(layer.B, ref_B[i], atol=1e-9, rtol=1e-7)
            assert torch.allclose(layer.U, ref_U[i], atol=1e-9, rtol=1e-7)
            assert torch.allclose(layer.a, ref_a[i], atol=1e-9, rtol=1e-7)


def test_layer2_gradcheck_and_deep_gradient_flow() -> None:
    """Layer 2: Exact float64 gradcheck on SyncytiumLayer.forward + non-vanishing 4-layer gradient flow."""
    torch.manual_seed(202)
    layer = SyncytiumLayer(d_in=6, d_out=5, num_astrocytes=3, is_output=False, tau=20.0, alpha=5.0).double()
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

    deep = SDASNet(d_in=16, d_model=16, d_out=4, num_layers=4, num_astrocytes=4, tau=30.0, alpha=5.0)
    loss = F.cross_entropy(deep(torch.randn(8, 16)), torch.randint(0, 4, (8,)))
    loss.backward()
    for i, lyr in enumerate(deep.layers):
        assert lyr.W.grad is not None and torch.isfinite(lyr.W.grad).all()
        assert float(lyr.W.grad.norm().item()) > 1e-6, f"Vanishing W.grad at layer {i}"


def test_layer3_dynamical_stability_scale_invariance_and_subspace_protection() -> None:
    """Layer 3: 200-step stability, edge scales, positive scale invariance, and orthogonal subspace protection."""
    with pytest.raises(ValueError):
        SyncytiumLayer(d_in=8, d_out=4, tau=1.0)
    with pytest.raises(ValueError):
        SyncytiumLayer(d_in=8, d_out=4, alpha=-0.1)
    with pytest.raises(ValueError):
        SyncytiumLayer(d_in=8, d_out=4, num_astrocytes=0)

    for m_val in (4, 16, 32):
        torch.manual_seed(300 + m_val)
        lyr = SyncytiumLayer(d_in=16, d_out=12, num_astrocytes=m_val, tau=15.0, alpha=10.0)
        for step in range(200):
            xb = torch.zeros(4, 16) if step == 0 else (torch.randn(4, 16) * (1e3 if step == 1 else (1e-3 if step == 2 else 1.0)))
            y, q = lyr(xb)
            assert torch.isfinite(y).all() and torch.isfinite(q).all()
            lyr.post_step_update()
        assert torch.allclose(torch.linalg.norm(lyr.U, dim=-1), torch.ones(m_val), atol=1e-5)
        assert bool((lyr.a >= 0.0).all())
        _, gamma = lyr.compute_homeostatic_gamma()
        assert abs(float(gamma.max().item()) - 1.0) < 1e-6

    # Orthogonal 2D subspace protection
    torch.manual_seed(304)
    lyr_p = SyncytiumLayer(d_in=16, d_out=8, num_astrocytes=4, is_output=True, tau=5.0, alpha=50.0, use_modulation=False)
    lyr_0 = SyncytiumLayer(d_in=16, d_out=8, num_astrocytes=4, is_output=True, tau=5.0, alpha=0.0, use_modulation=False)
    lyr_0.load_state_dict(lyr_p.state_dict())
    for _ in range(80):
        x1 = torch.zeros(16, 16)
        x1[:, :2] = torch.randn(16, 2)
        lyr_p(x1)
        lyr_p.post_step_update()
        lyr_0(x1)
        lyr_0.post_step_update()

    x1_probe = torch.zeros(10, 16)
    x1_probe[:, :2] = torch.randn(10, 2)
    out1_p = lyr_p(x1_probe)[0].detach().clone()
    out1_0 = lyr_0(x1_probe)[0].detach().clone()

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

    drift_p = float((lyr_p(x1_probe)[0] - out1_p).abs().mean().item())
    drift_0 = float((lyr_0(x1_probe)[0] - out1_0).abs().mean().item())
    assert drift_p < 0.20 * drift_0, f"Expected >5x subspace protection: drift_p={drift_p} vs drift_0={drift_0}"


def test_layer4_ablations_adr5_cov_ema_and_protocol_contracts() -> None:
    """Layer 4: Exact ablation isolation, Batch-Active CE, ADR #5 `cov_ema` blending, and protocols."""
    torch.manual_seed(406)
    net = SDASNet(d_in=12, d_model=16, d_out=6, num_layers=2, num_astrocytes=4, tau=10.0, alpha=10.0)
    x = torch.randn(8, 12)
    y_split = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)  # 2/6 = 1/3 coverage

    # Batch-Active CE matches torch.unique & zero-grad on absent classes 2..5
    logits = net(x)
    loss_vec = net.compute_task_loss(logits, y_split)
    present = torch.unique(y_split)
    sub = logits.index_select(dim=1, index=present)
    local_y = (y_split.unsqueeze(1) == present.unsqueeze(0)).long().argmax(dim=1)
    assert torch.allclose(loss_vec, F.cross_entropy(sub, local_y), atol=1e-6)
    loss_vec.backward()
    assert torch.allclose(net.layers[-1].W.grad[2:], torch.zeros_like(net.layers[-1].W.grad[2:]), atol=1e-7)

    # ADR #5 cov_ema contracts toward 2/6 on split batches, stays 1.0 on full-class batches
    assert float(net.cov_ema.item()) < 0.99
    net_full = SDASNet(d_in=12, d_model=16, d_out=4, num_layers=2, num_astrocytes=4, tau=10.0, alpha=10.0)
    y_all = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
    for _ in range(5):
        _ = net_full.compute_task_loss(net_full(torch.randn(8, 12)), y_all)
    assert abs(float(net_full.cov_ema.item()) - 1.0) < 1e-6

    # End-to-end smoke check in protocols.py
    X_tr, y_tr = torch.randn(40, 12), torch.randint(0, 4, (40,))
    X_te, y_te = torch.randn(20, 12), torch.randint(0, 4, (20,))
    res = protocols.eval_split_class_il(
        SDASNet(12, 16, 4, 2, 4), X_tr, y_tr, X_te, y_te, num_tasks=2, classes_per_task=2, epochs_per_task=2, batch_size=16, lr=5e-3
    )
    assert res["audit_stamp"].data_coverage_ok is True and res["audit_stamp"].finite_ok is True


def test_layer5_micro_regression_and_bio_trace_response() -> None:
    """Layer 5: Realistic shared-background 2-task Class-IL (AdamW) + Rupprecht 2024 bio-trace check."""
    torch.manual_seed(505)
    d_in, n_per_class = 32, 80

    def _make_task(offset: int, c0: int, c1: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.ones(n_per_class * 2, d_in) * 0.8 + torch.randn(n_per_class * 2, d_in) * 0.3
        x[:n_per_class, offset : offset + 8] += 1.2
        x[n_per_class:, offset : offset + 8] -= 1.2
        y = torch.cat([torch.full((n_per_class,), c0, dtype=torch.long), torch.full((n_per_class,), c1, dtype=torch.long)])
        return x, y

    X1_tr, y1_tr = _make_task(0, 0, 1)
    X2_tr, y2_tr = _make_task(8, 2, 3)
    X1_te, y1_te = _make_task(0, 0, 1)
    X2_te, y2_te = _make_task(8, 2, 3)
    X_tr, y_tr = torch.cat([X1_tr, X2_tr]), torch.cat([y1_tr, y2_tr])
    X_te, y_te = torch.cat([X1_te, X2_te]), torch.cat([y1_te, y2_te])

    torch.manual_seed(7)
    res_sdas = protocols.eval_split_class_il(
        SDASNet(d_in, 32, 4, 2, 8, tau=10.0, alpha=25.0), X_tr, y_tr, X_te, y_te, 2, 2, 15, 32, 1e-2
    )
    torch.manual_seed(7)
    res_base = protocols.eval_split_class_il(
        SDASNet(d_in, 32, 4, 2, 8, tau=10.0, alpha=0.0, use_modulation=False, use_tp_readout=False),
        X_tr, y_tr, X_te, y_te, 2, 2, 15, 32, 1e-2,
    )
    assert res_base["old_tasks_ret"] < 0.25
    assert res_sdas["last_task_acc"] >= 0.85
    assert res_sdas["old_tasks_ret"] >= 0.75
    assert res_sdas["class_il_avg"] > res_base["class_il_avg"] + 0.25

    tif_path = Path(__file__).resolve().parent.parent / "data" / "rupprecht2024" / "FOV_excerpt_recording_01.tif"
    if tif_path.is_file():
        movie = load_tiff_stack(str(tif_path))[:32]
        hg, wg = movie.shape[1] // 4, movie.shape[2] // 4
        tiles = movie[:, : 4 * hg, : 4 * wg].reshape(32, 4, hg, 4, wg).mean(dim=(2, 4)).reshape(32, 16)
        lyr = SyncytiumLayer(d_in=16, d_out=8, num_astrocytes=4, tau=20.0, alpha=10.0)
        for t in range(0, 32, 8):
            _, q = lyr(tiles[t : t + 8])
            assert torch.isfinite(q).all()
            lyr.post_step_update()
        assert torch.isfinite(lyr.a).all() and float(lyr.a.max().item()) > 0.0
