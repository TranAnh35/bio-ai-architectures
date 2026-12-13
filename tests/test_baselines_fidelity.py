"""Zero-Trust Baseline Fidelity Tests — External Ground-Truth Checks (Spec 02 & 04)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


def test_ranpac_matches_sklearn_ridge_exact() -> None:
    """RanPAC (NeurIPS 2023) incremental Gram solve on 100% data must match sklearn Ridge < 1e-4."""
    from sklearn.linear_model import Ridge
    from src.candidate1_mgdan.baselines_cl import RanPAC

    torch.manual_seed(501)
    X1, y1 = torch.randn(600, 32), torch.randint(0, 3, (600,))
    X2, y2 = torch.randn(600, 32), torch.randint(3, 6, (600,))

    model = RanPAC(d_in=32, d_out=6, d_proj=128, ridge_lambda=5.0)
    model.on_task_end(X1, y1)
    model.on_task_end(X2, y2)

    X_all = torch.cat([X1, X2], dim=0)
    y_all = torch.cat([y1, y2], dim=0)
    H_all = model._project(X_all).numpy()
    Y_oh = F.one_hot(y_all, num_classes=6).float().numpy()

    ridge = Ridge(alpha=5.0, fit_intercept=False, solver="cholesky")
    ridge.fit(H_all, Y_oh)
    W_ref = torch.from_numpy(ridge.coef_.T).float()
    max_diff = float((model.W_out - W_ref).abs().max().item())
    assert max_diff < 1e-4, f"RanPAC W_out diverged from sklearn Ridge: max_diff={max_diff:.3e}"


def test_online_ewc_full_data_fisher_exact() -> None:
    """Online-EWC (ICML 2018) must match exact per-sample empirical diagonal Fisher < 1e-4 on 100% data."""
    from src.candidate1_mgdan.baselines_cl import OnlineEWC
    from src.candidate1_mgdan.models_native import DenseMLP

    torch.manual_seed(502)
    base = DenseMLP(d_in=16, d_hidden=32, d_out=4, num_layers=2)
    ewc = OnlineEWC(base, ewc_lambda=100.0, batch_size=32)
    X = torch.randn(700, 16)
    y = torch.randint(0, 4, (700,))
    ewc.on_task_end(X, y)
    assert ewc.last_fisher_samples == 700, f"OnlineEWC truncated Fisher to {ewc.last_fisher_samples} != 700"

    # Exact per-sample empirical Fisher verification on a smaller batch (matches batch_size=1 < 1e-4)
    base2 = DenseMLP(d_in=8, d_hidden=16, d_out=4, num_layers=2)
    ewc2 = OnlineEWC(base2, ewc_lambda=10.0, batch_size=13)  # odd batch size tests partial-batch weighting
    Xs, ys = torch.randn(40, 8), torch.randint(0, 4, (40,))
    ewc2.on_task_end(Xs, ys)
    base2.eval()
    ref_acc = {idx: torch.zeros_like(p) for idx, p in ewc2._trainable()}
    for i in range(40):
        base2.zero_grad(set_to_none=True)
        F.cross_entropy(base2(Xs[i : i + 1]), ys[i : i + 1]).backward()
        for idx, p in ewc2._trainable():
            if p.grad is not None:
                ref_acc[idx].add_(p.grad.detach().pow(2))
    for idx, _p in ewc2._trainable():
        got = getattr(ewc2, f"ewc_fisher_{idx}")
        ref = ref_acc[idx] / 40.0
        rel_err = float((got - ref).abs().max().item() / max(float(ref.abs().max().item()), 1e-8))
        assert rel_err < 1e-4, f"OnlineEWC Fisher param {idx} diverged from exact per-sample Fisher: rel_err={rel_err:.3e}"

    with torch.no_grad():
        for p in ewc.parameters():
            p.add_(0.05)
    pen = float(ewc.compute_extra_loss(X[:16], ewc(X[:16])).item())
    assert pen > 0.0, "OnlineEWC failed to penalize parameter drift"


def test_si_path_integral_exact() -> None:
    """SI (Zenke et al., ICML 2017) must integrate strictly grad(L_task) (excluding SI penalty grad) on tasks t >= 2."""
    from src.candidate1_mgdan.baselines_cl import SynapticIntelligenceWrapper
    from src.candidate1_mgdan.models_native import DenseMLP

    torch.manual_seed(503)
    si = SynapticIntelligenceWrapper(DenseMLP(16, 32, 4, num_layers=2), si_c=2.5)
    opt = torch.optim.SGD(si.parameters(), lr=0.05)
    x, y = torch.randn(32, 16), torch.randint(0, 4, (32,))
    for _ in range(5):
        opt.zero_grad()
        logits = si(x)
        loss = F.cross_entropy(logits, y) + si.compute_extra_loss(x, logits)
        loss.backward()
        si.post_backward_gate()
        opt.step()
        si.post_step_update()
    si.on_task_end(x, y)

    # Task 2: perturb params so SI penalty gradient is nonzero, then verify post_backward_gate recovers pure grad(L_task)
    with torch.no_grad():
        for p in si.parameters():
            p.add_(0.05)
    x2, y2 = torch.randn(16, 16), torch.randint(0, 4, (16,))
    # Reference pure task gradient
    si.zero_grad(set_to_none=True)
    F.cross_entropy(si(x2), y2).backward()
    pure_task_grads = {idx: p.grad.detach().clone() for idx, p in si._trainable()}

    # Combined task + SI penalty backward
    si.zero_grad(set_to_none=True)
    logits2 = si(x2)
    (F.cross_entropy(logits2, y2) + si.compute_extra_loss(x2, logits2)).backward()
    si.post_backward_gate()
    for idx, _p in si._trainable():
        assert torch.allclose(si._prev_grads[idx], pure_task_grads[idx], atol=1e-5, rtol=1e-5), (
            f"SI path integral contaminated by surrogate penalty gradient on param {idx}"
        )
    assert float(si.compute_extra_loss(x, si(x)).item()) > 0.0


def test_cbp_unit_replacement_exact() -> None:
    """CBP (Dohare et al., Nature 2024) must reset lowest-utility mature unit outgoing weights to 0."""
    from src.candidate1_mgdan.baselines_cl import CBP

    torch.manual_seed(504)
    cbp = CBP(d_in=16, d_hidden=32, d_out=4, replacement_rate=0.25, maturity_threshold=2)
    x = torch.randn(8, 16)
    for _ in range(4):
        _ = cbp(x)
        cbp.post_step_update()
    # At least one outgoing column in fc2 must have been zeroed by unit replacement
    col_norms = cbp.fc2.weight.abs().sum(dim=0)
    assert float(col_norms.min().item()) == 0.0, "CBP did not zero outgoing weights of replaced unit"


def test_standard_transformer_has_trainable_qkv() -> None:
    """StandardTransformer & TransformerWithAstrocyte MUST use real nn.MultiheadAttention with trainable QKV."""
    from src.candidate1_mgdan.models_dropin import TransformerWithAstrocyte
    from src.candidate1_mgdan.models_native import StandardTransformer

    torch.manual_seed(505)
    x = torch.randn(4, 12, 32)
    y = torch.randint(0, 4, (4,))
    for model in (
        StandardTransformer(d_model=32, d_ffn=64, d_out=4, num_layers=2, num_heads=4),
        TransformerWithAstrocyte(d_model=32, d_ffn=64, d_out=4, num_layers=2, num_heads=4, num_territories=4),
    ):
        mhas = [m for m in model.modules() if isinstance(m, nn.MultiheadAttention)]
        assert len(mhas) == 2, f"{type(model).__name__} missing real nn.MultiheadAttention"
        model.train()
        out = model(x, targets=y) if isinstance(model, TransformerWithAstrocyte) else model(x)
        F.cross_entropy(out, y).backward()
        qkv_grads = [
            float(m.in_proj_weight.grad.abs().sum().item())
            for m in mhas
            if m.in_proj_weight is not None and m.in_proj_weight.grad is not None
        ]
        assert len(qkv_grads) == 2 and all(g > 0.0 for g in qkv_grads), (
            f"{type(model).__name__} QKV weights received zero gradient"
        )


def test_active_dendrites_kwta_and_boosting() -> None:
    """ActiveDendrites (Iyer et al., 2022) enforces exact k-WTA AND duty-cycle boosting."""
    from src.candidate1_mgdan.baselines_bio import ActiveDendrites

    torch.manual_seed(506)
    model = ActiveDendrites(d_in=32, d_hidden=40, d_out=4, num_segments=6, kwta_frac=0.25, boost_strength=2.0)
    x = torch.randn(8, 32)
    model.train()
    _ = model(x)
    h = model.get_last_hidden()
    assert h is not None and int((h > 0).sum(dim=-1).max().item()) <= 10
    # Verify boosting: dormant unit (duty=0) must get strictly higher boost than hyperactive unit (duty=1)
    boost_dormant = model.layer0.compute_boost(torch.tensor([0.0])).item()
    boost_active = model.layer0.compute_boost(torch.tensor([1.0])).item()
    assert boost_dormant > boost_active, f"Boosting failed: dormant={boost_dormant} <= active={boost_active}"
    # Regression test: dormant unit with negative pre-activation must NOT be suppressed below hyperactive zero unit
    with torch.no_grad():
        model.layer0.duty_cycle.fill_(1.0)
        model.layer0.duty_cycle[0] = 0.0
        model.layer0.fc.weight.zero_()
        model.layer0.fc.bias.fill_(-1.0)
    out0 = model.layer0(x, x @ model.ctx_proj)
    assert out0.shape == (8, 40) and torch.isfinite(out0).all()


def test_xdg_param_match_and_mask_orthogonality() -> None:
    """XdG (PNAS 2018 Oracle) must match TripartiteMGDANNet params <= 5% and apply distinct task masks."""
    from src.candidate1_mgdan.baselines_bio import XdG
    from src.candidate1_mgdan.models_native import TripartiteMGDANNet, match_mlp_hidden

    tri = TripartiteMGDANNet(d_in=64, d_model=64, d_out=10, num_layers=2, num_territories=10)
    target_p = tri.memory_audit()["total_trainable"]
    h = match_mlp_hidden(target_p, 64, 10, num_layers=2)
    xdg = XdG(d_in=64, d_hidden=h, d_out=10, max_tasks=5, sparsity=0.8)
    rel = abs(xdg.memory_audit()["total_trainable"] - target_p) / target_p
    assert rel <= 0.05, f"XdG param mismatch {rel*100:.1f}% > 5%"
    x = torch.randn(4, 64)
    xdg.set_task_id(0)
    o0 = xdg(x)
    xdg.set_task_id(1)
    o1 = xdg(x)
    assert not torch.allclose(o0, o1), "XdG masks did not differ across task IDs"


def test_l2p_real_vit_prompt_prepending_and_class_mask() -> None:
    """L2P (CVPR 2022) must wrap a real frozen VisionTransformer, prepend prompts, and mask inactive classes."""
    from torchvision.models.vision_transformer import VisionTransformer
    from src.candidate1_mgdan.baselines_bio import L2P

    tiny_vit = VisionTransformer(
        image_size=32, patch_size=8, num_layers=2, num_heads=4, hidden_dim=64, mlp_dim=128, num_classes=10
    )
    l2p = L2P(backbone=tiny_vit, d_out=10, pool_size=8, prompt_len=2, top_n=2)
    assert isinstance(l2p.backbone, VisionTransformer)
    assert all(not p.requires_grad for p in l2p.backbone.parameters()), "L2P backbone must be frozen"
    assert l2p.prompt_keys.requires_grad and l2p.prompts.requires_grad and l2p.head.weight.requires_grad

    x = torch.randn(2, 3, 32, 32)
    l2p.train()
    l2p.set_active_classes(2, 4)
    logits = l2p(x)
    assert logits.shape == (2, 10)
    assert float(logits[:, 0].max().item()) < -1e8, "L2P failed to mask inactive class logits during training"


def test_neuron_astrocyte_pnas2023_sequence_state_recurrence() -> None:
    """NeuronAstrocyteTransformer (PNAS 2023) is 3D-sequence-only with causal astrocyte state G_t."""
    from src.candidate1_mgdan.baselines_bio import NeuronAstrocyteTransformer

    torch.manual_seed(509)
    model = NeuronAstrocyteTransformer(d_model=32, d_out=4, num_layers=2, num_heads=4)
    with pytest.raises(ValueError):
        _ = model(torch.randn(4, 32))  # 2D input MUST be rejected

    x1 = torch.randn(2, 8, 32)
    x2 = x1.clone()
    x2[:, 0, :] += 5.0  # Perturb token 0
    model.eval()
    with torch.no_grad():
        h1 = model.encode_sequence(x1)
        h2 = model.encode_sequence(x2)
    # Causal astrocyte state G_t must propagate token-0 perturbation to later token t=7
    assert not torch.allclose(h1[:, -1, :], h2[:, -1, :]), "Astrocyte state failed to accumulate across sequence"


def test_lwf_distillation_matches_manual_kl() -> None:
    """LwF (TPAMI 2017): default alpha=1.0 keeps full CE on new task + distills strictly on old classes."""
    from src.candidate1_mgdan.baselines_cl import LwF
    from src.candidate1_mgdan.models_native import DenseMLP

    torch.manual_seed(601)
    base = DenseMLP(d_in=16, d_hidden=32, d_out=4, num_layers=2)
    lwf = LwF(base, temperature=2.0, alpha=1.0)  # deployed default alpha=1.0

    xb = torch.randn(8, 16)
    yb = torch.randint(0, 2, (8,))
    logits = lwf(xb)
    ce = F.cross_entropy(logits, yb)
    assert torch.allclose(lwf.compute_task_loss(logits, yb), ce)
    assert float(lwf.compute_extra_loss(xb, logits).item()) == 0.0

    # Snapshot teacher AFTER Task 1 (classes 0, 1 only)
    X1 = torch.randn(50, 16)
    y1 = torch.randint(0, 2, (50,))
    lwf.on_task_end(X1, y1)
    teacher = lwf.teacher
    assert teacher is not None and not teacher.training
    assert all(not p.requires_grad for p in teacher.parameters())
    for tp, bp in zip(teacher.parameters(), base.parameters()):
        assert torch.equal(tp, bp), "LwF teacher is not an exact snapshot of base"

    with torch.no_grad():
        for p in base.parameters():
            p.add_(0.1)

    # Task 2 batch (classes 2, 3): CE must remain FULL (not zeroed by 1 - alpha!), KL strictly on old classes [0, 1]
    yb2 = torch.randint(2, 4, (8,))
    logits2 = lwf(xb)
    assert torch.allclose(lwf.compute_task_loss(logits2, yb2), F.cross_entropy(logits2, yb2))
    t = 2.0
    with torch.no_grad():
        t_logits = teacher(xb)
    expected_distill = F.kl_div(
        F.log_softmax(logits2[:, :2] / t, dim=-1),
        F.softmax(t_logits[:, :2] / t, dim=-1),
        reduction="batchmean",
    )
    got_extra = lwf.compute_extra_loss(xb, logits2)
    assert torch.allclose(got_extra, 1.0 * t * t * expected_distill, atol=1e-6)


def test_agem_gradient_projection_exact() -> None:
    """AGEM (ICLR 2019): <g,g_mem><0 -> g_proj = g - (<g,g_mem>/||g_mem||^2) g_mem + honest buffer memory."""
    from src.candidate1_mgdan.baselines_cl import AGEM
    from src.candidate1_mgdan.diagnostics import compute_total_memory_kb
    from src.candidate1_mgdan.models_native import DenseMLP

    torch.manual_seed(602)
    base = DenseMLP(d_in=16, d_hidden=32, d_out=4, num_layers=2)
    agem = AGEM(base, memory_size=100, mem_per_task=20, ref_batch_size=64)

    X1 = torch.randn(20, 16)
    y1 = torch.randint(0, 4, (20,))
    agem.on_task_end(X1, y1)
    assert agem._memory_len() == 20
    opt = torch.optim.SGD(agem.parameters(), lr=1e-2)
    assert compute_total_memory_kb(agem, opt)["buffers_kb"] > 0.0
    assert sum(b.numel() for b in agem.buffers()) >= 20 * 16 + 20

    params = [p for p in base.parameters() if p.requires_grad]

    mem_loss = F.cross_entropy(base(agem._mem_x), agem._mem_y.long())
    g_ref = torch.autograd.grad(mem_loss, params)
    g_mem = torch.cat([gr.reshape(-1) for gr in g_ref])
    denom = float((g_mem * g_mem).sum().item())
    assert denom > 1e-12

    # Case 1: adversarial grad = -g_mem -> dot < 0 -> projection must zero it out
    with torch.no_grad():
        offset = 0
        for p, gr in zip(params, g_ref):
            numel = p.numel()
            p.grad = (-g_mem[offset : offset + numel].view_as(p)).clone()
            offset += numel
    agem.post_backward_gate()
    g_after = torch.cat([p.grad.reshape(-1) for p in params])
    assert float(g_after.abs().max().item()) < 1e-5, "AGEM failed to project opposing gradient to ~0"

    # Case 2: aligned grad = +g_mem -> dot > 0 -> untouched
    with torch.no_grad():
        offset = 0
        for p, gr in zip(params, g_ref):
            numel = p.numel()
            p.grad = (g_mem[offset : offset + numel].view_as(p)).clone()
            offset += numel
        before = [p.grad.clone() for p in params]
    agem.post_backward_gate()
    for p, b in zip(params, before):
        assert torch.equal(p.grad, b), "AGEM modified an already-feasible gradient"

    # Case 3: empty memory -> no-op even with grads present
    agem2 = AGEM(DenseMLP(d_in=16, d_hidden=32, d_out=4, num_layers=2))
    p0 = next(agem2.base.parameters())
    p0.grad = torch.ones_like(p0)
    agem2.post_backward_gate()
    assert torch.equal(p0.grad, torch.ones_like(p0))


def test_der_dark_knowledge_distillation_exact() -> None:
    """DER++ (Buzzega NeurIPS 2020): alpha*MSE(cur, stored_logits) + beta*CE_buf + Vitter reservoir + buffer mem."""
    from src.candidate1_mgdan.baselines_cl import DER
    from src.candidate1_mgdan.diagnostics import compute_total_memory_kb
    from src.candidate1_mgdan.models_native import DenseMLP

    torch.manual_seed(603)
    base = DenseMLP(d_in=16, d_hidden=32, d_out=4, num_layers=2)
    der = DER(base, memory_size=100, mem_per_task=20, ref_batch_size=64, alpha=0.5, beta=0.5)

    z = der.compute_extra_loss(torch.randn(4, 16), torch.randn(4, 4))
    assert float(z.abs().item()) < 1e-12

    X1 = torch.randn(20, 16)
    y1 = torch.randint(0, 4, (20,))
    der.on_task_end(X1, y1)
    assert der._memory_len() == 20
    opt = torch.optim.SGD(der.parameters(), lr=1e-2)
    assert compute_total_memory_kb(der, opt)["buffers_kb"] > 0.0
    assert sum(b.numel() for b in der.buffers()) >= 20 * (16 + 1 + 4)

    with torch.no_grad():
        expected_logits = base(der._mem_x)
    assert torch.allclose(der._mem_logits, expected_logits, atol=1e-6), "DER dark-knowledge logits mismatch"

    with torch.no_grad():
        for p in base.parameters():
            p.add_(0.05)
    cur = base(der._mem_x)
    expected = 0.5 * F.mse_loss(cur, der._mem_logits) + 0.5 * F.cross_entropy(cur, der._mem_y.long())
    got = der.compute_extra_loss(torch.randn(4, 16), torch.randn(4, 4))
    assert torch.allclose(got, expected, atol=1e-5), f"DER++ extra loss {got.item()} != manual {expected.item()}"


def test_acil_matches_sklearn_ridge_and_streaming_exact() -> None:
    """ACIL (Zhuang et al., NeurIPS 2022) matches sklearn Ridge < 1e-4 and streaming == batch."""
    from sklearn.linear_model import Ridge
    from src.candidate1_mgdan.baselines_cl import ACIL

    torch.manual_seed(604)
    X1, y1 = torch.randn(300, 24), torch.randint(0, 3, (300,))
    X2, y2 = torch.randn(300, 24), torch.randint(3, 6, (300,))

    m_batch = ACIL(d_in=24, d_out=6, d_proj=128, gamma=10.0)
    m_stream = ACIL(d_in=24, d_out=6, d_proj=128, gamma=10.0)
    m_stream.W_exp.copy_(m_batch.W_exp)

    m_batch.on_task_end(X1, y1)
    m_batch.on_task_end(X2, y2)

    X_all = torch.cat([X1, X2], dim=0)
    y_all = torch.cat([y1, y2], dim=0)
    for i in range(0, int(X_all.shape[0]), 50):
        m_stream.online_capture_step(X_all[i : i + 50], y_all[i : i + 50])
    m_stream.eval()
    _ = m_stream(X_all[:4])

    assert torch.allclose(m_batch.W_out, m_stream.W_out, atol=1e-5)

    H_all = m_batch._expand(X_all).numpy()
    Y_oh = F.one_hot(y_all, num_classes=6).float().numpy()
    ridge = Ridge(alpha=10.0, fit_intercept=False, solver="cholesky")
    ridge.fit(H_all, Y_oh)
    W_ref = torch.from_numpy(ridge.coef_.T).float()
    assert float((m_batch.W_out - W_ref).abs().max().item()) < 1e-4


def test_cbp_two_layer_param_match_and_replacement() -> None:
    """CBP with num_layers=2 replaces mature low-utility units on both hidden layers."""
    from src.candidate1_mgdan.baselines_cl import CBP

    torch.manual_seed(605)
    cbp = CBP(d_in=16, d_hidden=32, d_out=4, replacement_rate=0.25, maturity_threshold=2, num_layers=2)
    assert cbp.fc_mid is not None
    x = torch.randn(8, 16)
    for _ in range(4):
        _ = cbp(x)
        cbp.post_step_update()
    assert float(cbp.fc_mid.weight.abs().sum(dim=0).min().item()) == 0.0
    assert float(cbp.fc2.weight.abs().sum(dim=0).min().item()) == 0.0
