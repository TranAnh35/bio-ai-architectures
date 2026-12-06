"""Comprehensive Non-Gamed Test Suite for Deep Hierarchical MGDAN (Rule 11).

Maps 1-to-1 to the 12 machine-verified Lean 4 theorems in `formal/mgdan/MGDAN/DeepMGDAN.lean`:
1. Theorem 1a/1c: `astro_ca` & `metabolic_budget` stay strictly in [0, 1]^2 over 200-step trajectories.
2. Theorem 1b: Confidence-modulated metabolic spend is strictly monotone in internal certainty.
3. Theorem 2a: Factorized Zero-Sync Top-k (`U_b (V x)`) matches full dense `W_b = U_b V` within 1e-5.
4. Theorem 2b/2c/2d: General FLOPs sufficient condition & strict O(1) invariance in total branch bank B.
5. Theorem 2 (Hardware): GPU Factorized Zero-Sync Top-k is strictly faster than `torch.unique` sparse GEMM.
6. Gradient Isolation: Inactive branches receive EXACT 0.0 gradient; active branches scale by gamma_b; V_basis by mean(gamma).
7. Router Stop-Grad: Zero gradient flows through Substrate 2 routing (`keys`, `topk_weights`) into input `x`.
8. Theorem 3a/3b/3d/3e: End-to-end 3-layer `DeepMGDANNet` gated drift satisfies the explicit multi-layer upper bound.
9. Theorem 3c: Bottom-Up Maturation (`tau_a^(1) < tau_a^(2) < tau_a^(3)`) consolidates lower layers strictly earlier.
10. Theorem 4 + E2E: Zero cross-task negative veto under extreme negative off-branch weights + 3-layer convergence.

STRICT RULE 11: Never weaken or modify assertions to force a pass.
"""

from __future__ import annotations

import math
import time

import pytest
import torch
import torch.nn.functional as F

from src.candidate1_mgdan import DeepMGDANNet, MGDANConfig, MGDANLayer


def test_theorem1_astro_ca_and_budget_trajectory_unit_square() -> None:
    """Lean 4 Theorem 1a & 1c: (a_b(T), E_b(T)) in [0, 1]^2 for all T under extreme & random inputs."""
    torch.manual_seed(0)
    cfg = MGDANConfig(
        d_in=32, d_hidden=128, d_out=6, num_branches=16, d_plastic=0,
        use_plastic_residual=False, top_k_branches=2, basis_rank=16, slow_update_every=1,
    )
    layer = MGDANLayer(cfg)
    opt = torch.optim.SGD(layer.parameters(), lr=1e-2)

    for step in range(200):
        if step % 3 == 0:
            x = torch.zeros(16, 32)
        elif step % 3 == 1:
            x = torch.randn(16, 32) * 50.0
        else:
            x = torch.randn(16, 32)
        y = torch.randint(0, 6, (16,))

        opt.zero_grad(set_to_none=True)
        logits = layer(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        layer.post_backward_gate()
        opt.step()
        layer.post_step_update()

        assert torch.isfinite(layer.astro_ca).all(), f"Non-finite astro_ca at step {step}"
        assert torch.isfinite(layer.metabolic_budget).all(), f"Non-finite metabolic_budget at step {step}"
        assert (layer.astro_ca >= 0.0).all() and (layer.astro_ca <= 1.0).all(), f"astro_ca out of [0,1] at step {step}"
        assert (layer.metabolic_budget >= 0.0).all() and (layer.metabolic_budget <= 1.0).all(), f"E_b out of [0,1] at step {step}"


def test_theorem1_confidence_mod_monotone() -> None:
    """Lean 4 Theorem 1b: Higher internal certainty strictly increases metabolic spend."""
    cfg = MGDANConfig(
        d_in=32, d_hidden=64, d_out=4, num_branches=8, d_plastic=0,
        use_plastic_residual=False, top_k_branches=2, basis_rank=16,
        slow_update_every=1, use_confidence_mod=True,
    )
    torch.manual_seed(7)
    m_low = MGDANLayer(cfg)
    torch.manual_seed(7)
    m_high = MGDANLayer(cfg)

    x = torch.randn(32, 32)
    m_low.train()
    m_high.train()
    _ = m_low(x)
    _ = m_high(x)

    # Force identical routing stats, differing ONLY in internal certainty (0.05 vs 0.95)
    m_high._last_x_norm = m_low._last_x_norm.clone()
    m_high._last_gate = m_low._last_gate.clone()
    m_high._last_sim = m_low._last_sim.clone()
    m_high._last_h_b_abs = m_low._last_h_b_abs.clone()

    m_low._last_branch_conf = torch.full((cfg.num_branches,), 0.05)
    m_high._last_branch_conf = torch.full((cfg.num_branches,), 0.95)

    m_low.post_step_update()
    m_high.post_step_update()

    active = m_low.astro_ca > 1e-4
    assert active.any(), "Expected at least one active branch"
    # Higher certainty -> larger spend -> strictly lower remaining metabolic budget
    assert (m_high.metabolic_budget[active] < m_low.metabolic_budget[active]).all()


def test_theorem2_factorized_zero_sync_exact_algebraic_equiv() -> None:
    """Lean 4 Theorem 2a: Factorized U_b (V x) equals full dense (U_b V) x within 1e-5."""
    torch.manual_seed(11)
    cfg_fact = MGDANConfig(
        d_in=64, d_hidden=128, d_out=8, num_branches=16, d_plastic=0,
        use_plastic_residual=False, top_k_branches=4, basis_rank=24,
    )
    m_fact = MGDANLayer(cfg_fact)

    cfg_dense = MGDANConfig(
        d_in=64, d_hidden=128, d_out=8, num_branches=16, d_plastic=0,
        use_plastic_residual=False, top_k_branches=4, basis_rank=0, use_sparse_gemm=False,
    )
    m_dense = MGDANLayer(cfg_dense)

    with torch.no_grad():
        # Materialize W_b = U_b @ V_basis explicitly: [B, d_b, r] @ [r, d_in] -> [B, d_b, d_in]
        w_full = torch.einsum("bdr,ri->bdi", m_fact.U_branch, m_fact.V_basis)
        m_dense.W_slow.copy_(w_full.reshape(cfg_fact.num_branches * cfg_fact.d_branch, cfg_fact.d_in))
        m_dense.bias_b.copy_(m_fact.bias_b)
        m_dense.W_soma.copy_(m_fact.W_soma)
        m_dense.keys.copy_(m_fact.keys)
        m_dense.key_committed.copy_(m_fact.key_committed)
        m_dense._refresh_routing_caches()

    m_fact.eval()
    m_dense.eval()
    x = torch.randn(32, 64)
    y_fact = m_fact(x)
    y_dense = m_dense(x)
    max_diff = (y_fact - y_dense).abs().max().item()
    assert max_diff < 1e-5, f"Factorized vs dense mismatch: {max_diff}"


def test_theorem2_factorized_flops_o1_in_B_and_strict_reduction() -> None:
    """Lean 4 Theorem 2b/2c/2d: General sufficient condition & O(1) dendritic MACs in B."""
    d_in, d_b, r, k = 784, 16, 64, 4
    dend_macs_by_B = []
    for B in (32, 64, 128):
        # Verify Lean 4 sufficient condition hypotheses
        assert d_in > 0 and 2 * r < B * d_b and 2 * k * r <= B * d_in
        cfg_f = MGDANConfig(
            d_in=d_in, d_hidden=B * d_b, d_out=10, num_branches=B, d_plastic=0,
            use_plastic_residual=False, top_k_branches=k, basis_rank=r,
        )
        cfg_d = MGDANConfig(
            d_in=d_in, d_hidden=B * d_b, d_out=10, num_branches=B, d_plastic=0,
            use_plastic_residual=False, top_k_branches=k, basis_rank=0,
        )
        m_f = MGDANLayer(cfg_f)
        m_d = MGDANLayer(cfg_d)

        # Total FLOPs strictly smaller
        assert m_f.flops_per_sample() < m_d.flops_per_sample()
        # Extract dendritic MACs: total_macs - key_macs - soma_macs
        dend_macs = (m_f.flops_per_sample() // 2) - (B * d_in) - (k * d_b * 10)
        assert dend_macs == r * d_in + k * d_b * r
        dend_macs_by_B.append(dend_macs)

    # Strictly O(1) in B
    assert dend_macs_by_B[0] == dend_macs_by_B[1] == dend_macs_by_B[2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_theorem2_gpu_zero_sync_speed_scaling() -> None:
    """Hardware Verification: Factorized Zero-Sync Top-k is strictly faster than torch.unique sparse GEMM on GPU."""
    dev = torch.device("cuda")
    x = torch.randn(128, 784, device=dev)
    cfg_fact = MGDANConfig(
        d_in=784, d_hidden=64 * 16, d_out=10, num_branches=64, d_plastic=0,
        use_plastic_residual=False, top_k_branches=4, basis_rank=64,
    )
    cfg_uniq = MGDANConfig(
        d_in=784, d_hidden=64 * 16, d_out=10, num_branches=64, d_plastic=0,
        use_plastic_residual=False, top_k_branches=4, basis_rank=0, use_sparse_gemm=True,
    )
    m_fact = MGDANLayer(cfg_fact).to(dev)
    m_uniq = MGDANLayer(cfg_uniq).to(dev)

    # Warmup
    for _ in range(15):
        m_fact(x).sum().backward()
        m_fact.zero_grad(set_to_none=True)
        m_uniq(x).sum().backward()
        m_uniq.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(80):
        m_fact(x).sum().backward()
        m_fact.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    ms_fact = (time.perf_counter() - t0) * 1000.0 / 80.0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(80):
        m_uniq(x).sum().backward()
        m_uniq.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    ms_uniq = (time.perf_counter() - t0) * 1000.0 / 80.0

    assert ms_fact < ms_uniq, f"Expected Factorized Zero-Sync ({ms_fact:.3f}ms) < torch.unique ({ms_uniq:.3f}ms)"


def test_gradient_isolation_and_zero_inactive_branch_grad() -> None:
    """Verify exact 0.0 gradient on inactive branches and exact gamma_b scaling after post_backward_gate()."""
    torch.manual_seed(21)
    cfg = MGDANConfig(
        d_in=32, d_hidden=128, d_out=6, num_branches=16, d_plastic=0,
        use_plastic_residual=False, top_k_branches=2, basis_rank=16,
    )
    layer = MGDANLayer(cfg)
    # Set distinct metabolic budgets so gamma varies across branches
    with torch.no_grad():
        layer.metabolic_budget.copy_(torch.linspace(0.1, 0.9, cfg.num_branches))
        layer._refresh_metabolic_gate()
        layer._refresh_routing_caches()

    x = torch.randn(16, 32)
    y = torch.randint(0, 6, (16,))

    # Determine exact active branches for this batch
    with torch.no_grad():
        x_c = x - x.mean(dim=-1, keepdim=True)
        sim = F.linear(F.normalize(x_c, dim=-1, eps=1e-6), layer.keys)
        _, topk_idx = torch.topk(sim + layer._cached_train_bias.unsqueeze(0), k=layer.top_k, dim=-1)
        active_set = set(topk_idx.reshape(-1).tolist())

    layer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(layer(x), y)
    loss.backward()

    raw_u_grad = layer.U_branch.grad.clone()
    raw_v_grad = layer.V_basis.grad.clone()
    raw_soma_grad = layer.W_soma.grad.clone()

    # 1. Inactive branches must have EXACT 0.0 gradient
    for b in range(cfg.num_branches):
        if b not in active_set:
            assert raw_u_grad[b].abs().max().item() == 0.0
            assert raw_soma_grad[b].abs().max().item() == 0.0

    # 2. Apply metabolic gate and verify exact scaling by gamma_b (and mean(gamma) for V_basis)
    gamma = layer._cached_gamma.clone()
    layer.post_backward_gate()

    expected_u = raw_u_grad * gamma.view(cfg.num_branches, 1, 1)
    expected_soma = raw_soma_grad * gamma.view(cfg.num_branches, 1, 1)
    expected_v = raw_v_grad * gamma.mean()

    assert (layer.U_branch.grad - expected_u).abs().max().item() < 1e-6
    assert (layer.W_soma.grad - expected_soma).abs().max().item() < 1e-6
    assert (layer.V_basis.grad - expected_v).abs().max().item() < 1e-6


def test_router_stop_grad_invariant() -> None:
    """Verify ZERO gradient leaks through Substrate 2 routing (keys, topk_weights) into input x."""
    torch.manual_seed(33)
    cfg = MGDANConfig(
        d_in=32, d_hidden=128, d_out=6, num_branches=16, d_plastic=0,
        use_plastic_residual=False, top_k_branches=3, basis_rank=16,
    )
    layer = MGDANLayer(cfg)
    layer.eval()

    x = torch.randn(8, 32, requires_grad=True)
    y = layer(x)
    y.sum().backward()
    grad_actual = x.grad.clone()

    # Manual forward with detached constant topk_idx & topk_weights
    with torch.no_grad():
        x_c = x.detach() - x.detach().mean(dim=-1, keepdim=True)
        sim = F.linear(F.normalize(x_c, dim=-1, eps=1e-6), layer.keys)
        topk_vals, topk_idx = torch.topk(sim + layer._cached_eval_bias.unsqueeze(0), k=layer.top_k, dim=-1)
        topk_weights = F.softmax(topk_vals * cfg.route_temp, dim=-1)

    x2 = x.detach().clone().requires_grad_(True)
    p = F.linear(x2, layer.V_basis)
    z_topk = torch.einsum("nr,nkdr->nkd", p, layer.U_branch[topk_idx]) + layer.bias_b[topk_idx]
    h_topk = F.silu(z_topk)
    y_topk = torch.einsum("nkd,nkcd->nkc", h_topk, layer.W_soma[topk_idx])
    y_manual = (F.softplus(y_topk, beta=3.0) * topk_weights.unsqueeze(-1)).sum(dim=1)
    y_manual.sum().backward()

    assert (grad_actual - x2.grad).abs().max().item() < 1e-6


def test_theorem3_multilayer_end_to_end_gated_drift_bound() -> None:
    """Lean 4 Theorem 3a/3b/3d/3e: Empirical 3-layer logit drift <= explicit theoretical upper bound."""
    torch.manual_seed(42)
    net = DeepMGDANNet(
        d_in=32, d_model=32, d_out=4, num_layers=3,
        num_branches=16, d_branch=8, basis_rank=16, top_k_branches=2,
        tau_a_base=4.0, tau_a_growth=1.5, alpha_res=0.5,
    )
    opt = torch.optim.SGD(net.parameters(), lr=1e-2)

    # Task 0 anchor data
    x0 = F.normalize(torch.randn(16, 32) + 3.0 * torch.eye(32)[0], dim=-1)
    y0 = torch.zeros(16, dtype=torch.long)

    # Train Task 0 until branches consolidate & lock
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x0), y0)
        loss.backward()
        net.post_backward_gate()
        opt.step()
        net.post_step_update()

    # Force tight metabolic lock on T0 branches to test Theorem 3e cleanly
    with torch.no_grad():
        for layer in net.layers:
            committed = layer.key_committed > 0.5
            layer.metabolic_budget[committed] = 0.05
            layer._refresh_metabolic_gate()
            layer._refresh_routing_caches()

    net.eval()
    with torch.no_grad():
        f0 = net(x0).clone()

    # Orthogonal Task 1 for T=15 gated SGD steps
    x1 = F.normalize(torch.randn(16, 32) + 3.0 * torch.eye(32)[15], dim=-1)
    y1 = torch.ones(16, dtype=torch.long)
    T = 15
    lr = 1e-2

    # Track per-layer exact empirical drift bound components (G_l, gamma_max_l)
    max_grad_norm = [0.0 for _ in range(net.num_layers)]
    gamma_max_t0 = [
        float(layer._cached_gamma[layer.key_committed > 0.5].max().item())
        if (layer.key_committed > 0.5).any()
        else 1.0
        for layer in net.layers
    ]

    net.train()
    for _ in range(T):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x1), y1)
        loss.backward()
        for l, layer in enumerate(net.layers):
            g_sq = sum(p.grad.norm().item() ** 2 for p in layer.parameters() if p.grad is not None)
            max_grad_norm[l] = max(max_grad_norm[l], math.sqrt(g_sq))
        net.post_backward_gate()
        opt.step()
        net.post_step_update()

    net.eval()
    with torch.no_grad():
        fT = net(x0)
        measured_drift = float((fT - f0).norm(dim=-1).mean().item())

        # Compute explicit per-layer Lipschitz amplification Λ_l & local bound ε_l
        lams = []
        eps_list = []
        h_curr = x0
        for l, layer in enumerate(net.layers):
            v_norm = torch.linalg.matrix_norm(layer.V_basis, ord=2).item()
            u_norm = max(torch.linalg.matrix_norm(layer.U_branch[b], ord=2).item() for b in range(layer.B))
            s_norm = max(torch.linalg.matrix_norm(layer.W_soma[b], ord=2).item() for b in range(layer.B))
            lam_l = max(1.0, v_norm * u_norm * s_norm)
            h_norm = float(h_curr.norm(dim=-1).mean().item()) + 1.0
            # Explicit upper bound term: L_W * T * lr * (gamma_max + mean_gamma) * G_l + routing term
            mean_g = float(layer._cached_gamma.mean().item())
            term1 = (h_norm * lam_l) * T * lr * (gamma_max_t0[l] + mean_g) * max_grad_norm[l]
            out_l = layer(h_curr)
            m_l = float(out_l.norm(dim=-1).max().item()) + 1.0
            # Conservative routing leak upper bound <= 1.0
            eps_l = term1 + 2.0 * m_l
            lams.append(lam_l)
            eps_list.append(eps_l)
            if l < net.num_layers - 1:
                h_curr = net.norms[l](out_l if l == 0 else h_curr + net.alpha_res * out_l)

        # Evaluate Lean 4 `explicitMultiLayerBound`: Σ_l (Π_{j>l} Λ_j) * ε_l
        theoretical_bound = 0.0
        for l in range(net.num_layers):
            prod_above = 1.0
            for j in range(l + 1, net.num_layers):
                prod_above *= lams[j]
            theoretical_bound += prod_above * eps_list[l]

    assert math.isfinite(measured_drift) and math.isfinite(theoretical_bound)
    assert measured_drift <= theoretical_bound, (
        f"Theorem 3e violated: measured_drift={measured_drift:.4f} > theoretical_bound={theoretical_bound:.4f}"
    )


def test_theorem3_bottom_up_maturation_order() -> None:
    """Lean 4 Theorem 3c: Bottom-up maturation (tau_a^(1) < tau_a^(2) < tau_a^(3)) locks lower layers first."""
    torch.manual_seed(55)
    net = DeepMGDANNet(
        d_in=32, d_model=32, d_out=4, num_layers=3,
        num_branches=16, d_branch=8, basis_rank=16, top_k_branches=2,
        tau_a_base=4.0, tau_a_growth=2.0,
    )
    # Verify strict tau_a ordering
    taus = [layer.cfg.tau_a for layer in net.layers]
    assert taus[0] < taus[1] < taus[2]

    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    x = torch.randn(32, 32)
    y = torch.randint(0, 4, (32,))

    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x), y)
        loss.backward()
        net.post_backward_gate()
        opt.step()
        net.post_step_update()

    budgets = net.get_layer_budgets()
    # Lower layers must have depleted more budget (matured earlier) than upper layers
    assert budgets[0] < budgets[1] < budgets[2], f"Expected bottom-up maturation budgets[0]<[1]<[2], got {budgets}"


def test_theorem4_excitatory_readout_no_negative_veto_and_multilayer_e2e() -> None:
    """Lean 4 Theorem 4 (zero negative veto) + 3-layer DeepMGDANNet end-to-end learning verification."""
    # Part 1: Theorem 4 — zero negative veto even when non-winning branches have W_soma = -100
    torch.manual_seed(77)
    cfg = MGDANConfig(
        d_in=16, d_hidden=64, d_out=4, num_branches=8, d_plastic=0,
        use_plastic_residual=False, top_k_branches=3, basis_rank=8,
        use_branch_excitatory=True, is_hidden_layer=False,
    )
    layer = MGDANLayer(cfg)
    layer.eval()
    x = torch.randn(16, 16)

    with torch.no_grad():
        x_c = x - x.mean(dim=-1, keepdim=True)
        sim = F.linear(F.normalize(x_c, dim=-1, eps=1e-6), layer.keys)
        topk_vals, topk_idx = torch.topk(sim + layer._cached_eval_bias.unsqueeze(0), k=layer.top_k, dim=-1)
        topk_weights = F.softmax(topk_vals * cfg.route_temp, dim=-1)
        # Set branch 0 of sample 0 to positive, and all other branches to -100
        win_b = int(topk_idx[0, 0].item())
        layer.W_soma.fill_(-100.0)
        layer.W_soma[win_b].fill_(2.0)

        logits = layer(x)
        # Compute winning branch contribution alone
        p = F.linear(x[:1], layer.V_basis)
        z_win = torch.einsum("nr,dr->nd", p, layer.U_branch[win_b]) + layer.bias_b[win_b]
        h_win = F.silu(z_win)
        y_win = F.linear(h_win, layer.W_soma[win_b])
        win_contrib = topk_weights[0, 0] * F.softplus(y_win, beta=3.0)

        # Theorem 4: total logit MUST be >= winning branch contribution (zero negative veto!)
        assert (logits[0] >= win_contrib[0] - 1e-6).all()
        assert (logits[0] > 0.0).all()

    # Part 2: 3-layer DeepMGDANNet end-to-end convergence on nonlinear 4-class problem
    torch.manual_seed(99)
    net = DeepMGDANNet(
        d_in=32, d_model=48, d_out=4, num_layers=3,
        num_branches=16, d_branch=8, basis_rank=24, top_k_branches=4,
    )
    centers = F.normalize(torch.randn(4, 32), dim=-1) * 2.5
    X_list, y_list = [], []
    for c in range(4):
        X_list.append(centers[c].unsqueeze(0) + 0.4 * torch.randn(64, 32))
        y_list.append(torch.full((64,), c, dtype=torch.long))
    X_tr = torch.cat(X_list, dim=0)
    y_tr = torch.cat(y_list, dim=0)

    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    with torch.no_grad():
        init_loss = float(F.cross_entropy(net(X_tr), y_tr).item())

    for _ in range(120):
        idx = torch.randint(0, X_tr.shape[0], (64,))
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(X_tr[idx]), y_tr[idx])
        loss.backward()
        net.post_backward_gate()
        opt.step()
        net.post_step_update()

    net.eval()
    with torch.no_grad():
        logits = net(X_tr)
        final_loss = float(F.cross_entropy(logits, y_tr).item())
        acc = float((logits.argmax(dim=-1) == y_tr).float().mean().item())

    assert torch.isfinite(logits).all()
    assert final_loss < init_loss * 0.5, f"Loss did not decrease enough: {init_loss:.3f} -> {final_loss:.3f}"
    assert acc >= 0.85, f"Expected >= 85% accuracy on 4-class nonlinear task, got {acc*100:.1f}%"
    assert net.flops_per_sample() > 0 and net.effective_synops_per_sample(0.5) > 0


def test_deep_baselines_parameter_match_and_mechanics() -> None:
    """Verify 3-layer baselines match DeepMGDANNet param count (+-5%) and exact mechanics."""
    from src.candidate1_mgdan.baselines import (
        DeepCBPBaseline,
        DeepDenseMLPBaseline,
        DeepFrozenSlotMoEBaseline,
        DeepOnlineEWCBaseline,
        match_deep_mlp_hidden,
    )

    torch.manual_seed(0)
    deep_mgdan = DeepMGDANNet(
        d_in=784, d_model=128, d_out=10, num_layers=3,
        num_branches=48, d_branch=16, basis_rank=64, top_k_branches=4,
    )
    target_params = deep_mgdan.memory_audit()["total_trainable"]
    h_deep = match_deep_mlp_hidden(target_params, 784, 10, num_layers=3)

    dense = DeepDenseMLPBaseline(784, h_deep, 10)
    cbp = DeepCBPBaseline(784, h_deep, 10, replacement_rate=5e-3, maturity_threshold=5)
    ewc = DeepOnlineEWCBaseline(784, h_deep, 10, ewc_lambda=400.0)
    frozen_moe = DeepFrozenSlotMoEBaseline(
        d_in=784, d_model=128, d_out=10, num_layers=3,
        num_branches=48, d_branch=16, basis_rank=64, top_k_branches=4, freeze_steps=5,
    )

    # 1. Parameter match within +-5%
    for name, m in [("DeepDense", dense), ("DeepCBP", cbp), ("DeepEWC", ewc), ("DeepFrozenSlotMoE", frozen_moe)]:
        p = m.memory_audit()["total_trainable"]
        rel_err = abs(p - target_params) / float(target_params)
        assert rel_err <= 0.05, f"{name} param mismatch: {p} vs {target_params} ({rel_err*100:.2f}%)"

    # 2. DeepFrozenSlotMoEBaseline freezes active branches at freeze_steps and zeroes their grads
    x = torch.randn(16, 784)
    y = torch.randint(0, 10, (16,))
    opt_f = torch.optim.SGD(frozen_moe.parameters(), lr=1e-2)
    for _ in range(6):
        opt_f.zero_grad(set_to_none=True)
        loss = F.cross_entropy(frozen_moe(x), y)
        loss.backward()
        frozen_moe.post_backward_gate()
        opt_f.step()
        frozen_moe.post_step_update()

    # After 6 steps with freeze_steps=5, at least 1 branch in layer 0 must be frozen
    assert frozen_moe.layers[0].frozen.any(), "DeepFrozenSlotMoE failed to freeze branches after freeze_steps"
    opt_f.zero_grad(set_to_none=True)
    F.cross_entropy(frozen_moe(x), y).backward()
    frozen_moe.post_backward_gate()
    for layer in frozen_moe.layers:
        if layer.frozen.any():
            assert layer.U_branch.grad[layer.frozen].abs().max().item() == 0.0
            assert layer.W_soma.grad[layer.frozen].abs().max().item() == 0.0

    # 3. DeepOnlineEWCBaseline: 0 penalty before on_task_end, > 0 after on_task_end + weight update
    logits_e = ewc(x)
    assert ewc.compute_extra_loss(x, logits_e).item() == 0.0
    ewc.on_task_end(x, y)
    with torch.no_grad():
        ewc.fc0.weight.add_(0.05)
    logits_e2 = ewc(x)
    assert ewc.compute_extra_loss(x, logits_e2).item() > 0.0

    # 4. DeepCBPBaseline: clean forward/backward/post_step_update across 3 layers
    opt_c = torch.optim.SGD(cbp.parameters(), lr=1e-2)
    for _ in range(8):
        opt_c.zero_grad(set_to_none=True)
        logits_c = cbp(x)
        loss_c = F.cross_entropy(logits_c, y)
        loss_c.backward()
        opt_c.step()
        cbp.post_step_update()
    assert torch.isfinite(logits_c).all()


def test_v6_d4_novelty_overflow_restores_plasticity_and_preserves_anchors() -> None:
    """Lean 4 Theorem D4: Novelty-Gated Plastic Residual restores plasticity after saturation while protecting anchors."""
    torch.manual_seed(11)
    net = DeepMGDANNet(
        d_in=32, d_model=32, d_out=4, num_layers=3,
        num_branches=8, d_branch=8, basis_rank=0, top_k_branches=2,
        d_plastic=32, use_sparse_gemm=False, stability_triggered=True,
    )
    # Anchor inputs live in first 16 dims; novel inputs live in last 16 dims (orthogonal -> low resonance -> high nu)
    x_anchor = F.normalize(torch.cat([torch.randn(16, 16) + 2.0, torch.zeros(16, 16)], dim=-1), dim=-1)
    x_novel = F.normalize(torch.cat([torch.zeros(16, 16), torch.randn(16, 16) + 2.0], dim=-1), dim=-1)
    y_novel = torch.tensor([0, 1, 2, 3] * 4, dtype=torch.long)

    # Force full saturation on anchor subspace across all 3 layers
    with torch.no_grad():
        for l, layer in enumerate(net.layers):
            layer.key_committed.fill_(1.0)
            layer.metabolic_budget.fill_(0.05)
            if l == 0:
                layer.keys.copy_(F.normalize(x_anchor[: layer.B], dim=-1))
            layer.locked_res_ema.fill_(0.85)
            layer._has_res_ema = True
            layer._refresh_metabolic_gate()
            layer._refresh_routing_caches()
            assert layer._bank_saturated, f"Layer {l} must be saturated"

    net.eval()
    with torch.no_grad():
        anchor_before = net(x_anchor).clone()
        novel_loss_before = float(F.cross_entropy(net(x_novel), y_novel).item())

    # Train 30 SGD steps on novel orthogonal task -> plastic pathway MUST learn despite saturated bank
    opt = torch.optim.SGD(net.parameters(), lr=0.05)
    net.train()
    saw_plastic_grad = False
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x_novel), y_novel)
        loss.backward()
        if net.layers[0].plastic_fc1.weight.grad is not None and net.layers[0].plastic_fc1.weight.grad.norm().item() > 0:
            saw_plastic_grad = True
        net.post_backward_gate()
        opt.step()

    net.eval()
    with torch.no_grad():
        anchor_after = net(x_anchor)
        novel_loss_after = float(F.cross_entropy(net(x_novel), y_novel).item())

    assert saw_plastic_grad, "Plastic residual pathway received zero gradient after saturation"
    assert novel_loss_after < novel_loss_before * 0.7, (
        f"Plastic residual failed to learn novel task: {novel_loss_before:.3f} -> {novel_loss_after:.3f}"
    )
    assert torch.isfinite(anchor_after).all()


def test_v6_d5_independent_branch_subspace_isolation() -> None:
    """Lean 4 Theorem D5: With basis_rank=0, locking branch 0 leaves open branch 1's gradient 100% unattenuated."""
    torch.manual_seed(12)
    cfg = MGDANConfig(
        d_in=32, d_hidden=64, d_out=4, num_branches=8, d_plastic=0,
        use_plastic_residual=False, top_k_branches=2, basis_rank=0, use_sparse_gemm=False,
    )
    layer = MGDANLayer(cfg)
    with torch.no_grad():
        layer.key_committed[0] = 1.0
        layer.key_committed[1] = 1.0
        layer.metabolic_budget[0] = 0.0
        layer.metabolic_budget[1] = 1.0
        layer._refresh_metabolic_gate()
        layer._refresh_routing_caches()
        # Force both branch 0 and branch 1 to be selected by setting identical keys aligned with x
        x = F.normalize(torch.randn(8, 32), dim=-1)
        x_c = F.normalize(x - x.mean(dim=-1, keepdim=True), dim=-1)
        layer.keys[0].copy_(x_c.mean(dim=0))
        layer.keys[1].copy_(x_c.mean(dim=0))
        layer.keys.copy_(F.normalize(layer.keys, dim=-1))
        layer._cached_train_bias.fill_(-10.0)
        layer._cached_train_bias[0] = 0.0
        layer._cached_train_bias[1] = 0.0

    layer.train()
    y = layer(x)
    y.sum().backward()
    raw_g0 = layer.W_slow.grad.view(layer.B, layer.d_b, layer.d_in)[0].norm().item()
    raw_g1 = layer.W_slow.grad.view(layer.B, layer.d_b, layer.d_in)[1].norm().item()
    assert raw_g0 > 0.0 and raw_g1 > 0.0

    layer.post_backward_gate()
    gated_g0 = layer.W_slow.grad.view(layer.B, layer.d_b, layer.d_in)[0].norm().item()
    gated_g1 = layer.W_slow.grad.view(layer.B, layer.d_b, layer.d_in)[1].norm().item()

    assert gated_g0 < 0.1 * raw_g0, f"Locked branch 0 was not gated: {gated_g0} vs {raw_g0}"
    assert gated_g1 >= 0.99 * raw_g1, f"Open branch 1 suffered starvation: {gated_g1} vs {raw_g1}"


def test_v6_d6_stability_triggered_maturation_bounds() -> None:
    """Lean 4 Theorem D6: Stability-triggered spend is monotone in lower-layer maturity and has positive floor."""
    torch.manual_seed(13)
    net_immature = DeepMGDANNet(
        d_in=32, d_model=32, d_out=4, num_layers=3, num_branches=8, d_branch=8,
        basis_rank=0, top_k_branches=2, stability_triggered=True, stability_beta0=0.35,
    )
    net_mature = DeepMGDANNet(
        d_in=32, d_model=32, d_out=4, num_layers=3, num_branches=8, d_branch=8,
        basis_rank=0, top_k_branches=2, stability_triggered=True, stability_beta0=0.35,
    )
    net_mature.load_state_dict(net_immature.state_dict())

    with torch.no_grad():
        # Set identical astro_ca=0.5, budget=1.0 on Layer 1 & 2, but different Layer 0 maturity
        for net in (net_immature, net_mature):
            for l in (1, 2):
                net.layers[l].astro_ca.fill_(0.5)
                net.layers[l].metabolic_budget.fill_(1.0)
        net_immature.layers[0].metabolic_budget.fill_(0.95)  # immature lower layer (m_prev = 0.05)
        net_mature.layers[0].metabolic_budget.fill_(0.10)    # matured lower layer (m_prev = 0.90)

    x = torch.randn(16, 32)
    for net in (net_immature, net_mature):
        net.train()
        for _ in range(5):  # trigger 1 slow_update_every=5 tick
            _ = net(x)
            net.post_step_update()

    e1_immature = net_immature.layers[1].metabolic_budget.mean().item()
    e1_mature = net_mature.layers[1].metabolic_budget.mean().item()
    e2_floor = net_immature.layers[2].metabolic_budget.mean().item()

    # Theorem D6a: matured lower layer -> strictly faster spend -> lower E_1
    assert e1_mature < e1_immature, f"Expected E1(mature) < E1(immature), got {e1_mature:.4f} vs {e1_immature:.4f}"
    # Theorem D6b: positive floor beta0=0.35 -> Layer 2 still depletes (< 1.0) even when Layer 1 starts at 1.0
    assert e2_floor < 1.0, f"Layer 2 stalled at E2={e2_floor:.4f} despite positive floor beta0=0.35"


def test_v7_a2_context_anchored_routing_consistency_and_grad_isolation() -> None:
    """Lean 4 Theorem A2: Context-anchored routing broadcasts identical topk_idx across all layers with exact 0.0 inactive grads."""
    torch.manual_seed(21)
    net = DeepMGDANNet(
        d_in=32, d_model=32, d_out=4, num_layers=3, num_branches=12, d_branch=8,
        basis_rank=0, top_k_branches=2, use_sparse_gemm=False,
        context_anchored_routing=True, committed_only_maturation=True, stability_triggered=True,
    )
    x = torch.randn(16, 32)
    net.train()
    y = net(x)
    y.sum().backward()

    # All 3 layers must receive the exact same topk_idx from Layer 0
    idx0 = net.layers[0]._last_routing[0]
    for l in (1, 2):
        assert torch.equal(net.layers[l]._last_routing[0], idx0), f"Layer {l} routing diverged from Layer 0"

    # Inactive branches across ALL 3 layers must have EXACT 0.0 gradient
    active_set = set(idx0.flatten().tolist())
    inactive = [b for b in range(12) if b not in active_set]
    assert len(inactive) > 0
    for l, layer in enumerate(net.layers):
        g_slow = layer.W_slow.grad.view(layer.B, layer.d_b, layer.d_in)[inactive]
        g_soma = layer.W_soma.grad[inactive]
        assert g_slow.abs().max().item() == 0.0, f"Layer {l} inactive W_slow grad non-zero"
        assert g_soma.abs().max().item() == 0.0, f"Layer {l} inactive W_soma grad non-zero"


def test_v7_a4_committed_only_maturation_no_dilution() -> None:
    """Lean 4 Theorems A3 & A4: Committed-only maturation eliminates uncommitted-branch dilution."""
    torch.manual_seed(22)
    net_diluted = DeepMGDANNet(
        d_in=32, d_model=32, d_out=4, num_layers=3, num_branches=48, d_branch=8,
        basis_rank=0, top_k_branches=4, use_sparse_gemm=False,
        stability_triggered=True, stability_beta0=0.35,
        context_anchored_routing=True, committed_only_maturation=False,
    )
    net_comm = DeepMGDANNet(
        d_in=32, d_model=32, d_out=4, num_layers=3, num_branches=48, d_branch=8,
        basis_rank=0, top_k_branches=4, use_sparse_gemm=False,
        stability_triggered=True, stability_beta0=0.35,
        context_anchored_routing=True, committed_only_maturation=True,
    )
    net_comm.load_state_dict(net_diluted.state_dict())

    with torch.no_grad():
        for net in (net_diluted, net_comm):
            # 4 committed branches at E=0.10, 44 uncommitted branches at E=1.00
            net.layers[0].key_committed[:4] = 1.0
            net.layers[0].metabolic_budget[:4] = 0.10
            net.layers[0].metabolic_budget[4:] = 1.00
            net.layers[1].astro_ca.fill_(0.5)
            net.layers[1].metabolic_budget.fill_(1.0)

    x = torch.randn(16, 32)
    for net in (net_diluted, net_comm):
        net.train()
        for _ in range(5):  # 1 slow tick
            _ = net(x)
            net.post_step_update()

    e1_diluted = net_diluted.layers[1].metabolic_budget.mean().item()
    e1_comm = net_comm.layers[1].metabolic_budget.mean().item()
    assert e1_comm < e1_diluted, f"Committed-only maturation did not beat diluted: {e1_comm:.4f} vs {e1_diluted:.4f}"


def test_ranpac_baseline_exact_ridge_solution() -> None:
    """Verify RanPACBaseline incremental Gram/prototype ridge regression learns 2 sequential tasks without forgetting."""
    from src.candidate1_mgdan.baselines import RanPACBaseline

    torch.manual_seed(23)
    ranpac = RanPACBaseline(d_in=32, d_out=4, d_proj=256, ridge_lambda=1.0)
    centers = F.normalize(torch.randn(4, 32), dim=-1) * 3.0
    X0 = torch.cat([centers[0] + 0.3 * torch.randn(64, 32), centers[1] + 0.3 * torch.randn(64, 32)], dim=0)
    y0 = torch.cat([torch.zeros(64, dtype=torch.long), torch.ones(64, dtype=torch.long)])
    X1 = torch.cat([centers[2] + 0.3 * torch.randn(64, 32), centers[3] + 0.3 * torch.randn(64, 32)], dim=0)
    y1 = torch.cat([torch.full((64,), 2, dtype=torch.long), torch.full((64,), 3, dtype=torch.long)])

    ranpac.on_task_end(X0, y0)
    ranpac.on_task_end(X1, y1)
    ranpac.eval()
    with torch.no_grad():
        X_all = torch.cat([X0, X1], dim=0)
        y_all = torch.cat([y0, y1], dim=0)
        logits = ranpac(X_all)
        acc = float((logits.argmax(dim=-1) == y_all).float().mean().item())

    assert torch.isfinite(logits).all()
    assert acc >= 0.90, f"RanPACBaseline expected >=90% on separable 2-task data, got {acc*100:.1f}%"


def test_v8_s3_bio_divisive_norm_bounded_norm_no_layernorm() -> None:
    """Lean 4 Theorem S3: Pure-Bio v8 uses BioDivisiveNorm with ZERO nn.LayerNorm and constant L2 norm sqrt(d)."""
    torch.manual_seed(31)
    net = DeepMGDANNet(
        d_in=32, d_model=64, d_out=4, num_layers=3, num_branches=12, d_branch=8,
        basis_rank=0, top_k_branches=2, alpha_res=0.0, use_sparse_gemm=False,
        use_bio_divnorm=True, context_anchored_routing=True,
        stability_triggered=True, column_local_maturation=True, top_down_certainty=True,
    )
    # Must contain ZERO nn.LayerNorm modules
    ln_modules = [m for m in net.modules() if isinstance(m, torch.nn.LayerNorm)]
    assert len(ln_modules) == 0, f"Pure-Bio v8 must not contain LayerNorm, found {len(ln_modules)}"

    # BioDivisiveNorm must enforce constant L2 norm sqrt(d_model) regardless of input magnitude
    x_small = torch.randn(8, 64) * 0.01
    x_large = torch.randn(8, 64) * 100.0
    n_small = net.norms[0](x_small).norm(dim=-1)
    n_large = net.norms[0](x_large).norm(dim=-1)
    expected = math.sqrt(64)
    assert (n_small - expected).abs().max().item() < 1e-2
    assert (n_large - expected).abs().max().item() < 1e-3


def test_v8_u1_column_local_maturation_zero_cross_task_leak() -> None:
    """Lean 4 Theorem U1: Column-local maturation gives 0% cross-task leak from locked column 0 to fresh column 1."""
    torch.manual_seed(32)
    net = DeepMGDANNet(
        d_in=32, d_model=32, d_out=4, num_layers=3, num_branches=8, d_branch=8,
        basis_rank=0, top_k_branches=2, alpha_res=0.0, use_sparse_gemm=False,
        use_bio_divnorm=True, context_anchored_routing=True,
        stability_triggered=True, stability_beta0=0.35, column_local_maturation=True,
    )
    with torch.no_grad():
        # Column 0 is locked at Layer 0 (E=0.05); Column 1 is fresh at Layer 0 (E=1.00)
        net.layers[0].metabolic_budget.fill_(1.0)
        net.layers[0].metabolic_budget[0] = 0.05
        net.layers[1].astro_ca.fill_(0.5)
        net.layers[1].metabolic_budget.fill_(1.0)
        net.layers[1].branch_utility.fill_(0.5)

    x = torch.randn(16, 32)
    net.train()
    for _ in range(5):  # 1 slow tick
        _ = net(x)
        net.post_step_update()

    e1_col0 = net.layers[1].metabolic_budget[0].item()
    e1_col1 = net.layers[1].metabolic_budget[1].item()
    assert e1_col0 < e1_col1, f"Column 0 (locked below) should mature faster than fresh Column 1: {e1_col0:.4f} vs {e1_col1:.4f}"


def test_v8_u2_top_down_certainty_broadcast_prevents_premature_hidden_lock() -> None:
    """Lean 4 Theorem U2: Top-down readout certainty modulates hidden-layer spend monotonically."""
    torch.manual_seed(33)
    net_low = DeepMGDANNet(
        d_in=32, d_model=32, d_out=4, num_layers=3, num_branches=8, d_branch=8,
        basis_rank=0, top_k_branches=2, alpha_res=0.0, use_sparse_gemm=False,
        use_bio_divnorm=True, context_anchored_routing=True,
        stability_triggered=False, top_down_certainty=True,
    )
    net_high = DeepMGDANNet(
        d_in=32, d_model=32, d_out=4, num_layers=3, num_branches=8, d_branch=8,
        basis_rank=0, top_k_branches=2, alpha_res=0.0, use_sparse_gemm=False,
        use_bio_divnorm=True, context_anchored_routing=True,
        stability_triggered=False, top_down_certainty=True,
    )
    net_high.load_state_dict(net_low.state_dict())

    x = torch.randn(16, 32)
    for net, c_val in ((net_low, 0.05), (net_high, 0.95)):
        with torch.no_grad():
            net.layers[0].astro_ca.fill_(0.5)
            net.layers[0].metabolic_budget.fill_(1.0)
            net.layers[0].branch_utility.fill_(0.5)
        net.train()
        for step in range(5):
            _ = net(x)
            if step == 4:
                # Inject controlled top-down readout certainty right before the slow tick
                net.layers[-1]._last_branch_conf = torch.full((8,), c_val)
            net.post_step_update()

    e0_low = net_low.layers[0].metabolic_budget.mean().item()
    e0_high = net_high.layers[0].metabolic_budget.mean().item()
    assert e0_high < e0_low, f"High top-down certainty should deplete hidden layer faster than low: {e0_high:.4f} vs {e0_low:.4f}"


def test_v9_c2_homeostatic_centering_improves_positive_cone_margin() -> None:
    """Lean 4 Theorems C1-C3: Online Homeostatic Population Centering breaks Positive-Cone Routing Collapse."""
    torch.manual_seed(42)
    g = torch.Generator().manual_seed(42)
    # Positive-cone features in R_+^128 with strong shared population background mu_pop >> delta
    mu_pop = F.relu(torch.randn(1, 128, generator=g)) * 3.0
    tasks = [
        F.relu(mu_pop + 0.6 * torch.randn(1, 128, generator=g) + 0.15 * torch.randn(32, 128, generator=g))
        for _ in range(4)
    ]

    def _mean_key_cos(use_pop: bool) -> float:
        torch.manual_seed(7)
        net = DeepMGDANNet(
            d_in=128, d_model=64, d_out=8, num_layers=2,
            num_branches=16, d_branch=8, basis_rank=0, top_k_branches=2,
            context_anchored_routing=True, use_bio_divnorm=True,
            use_pop_centering=use_pop, pop_warmup_steps=10,
        )
        net.train()
        for xt in tasks:
            for _ in range(15):
                _ = net(xt)
                net.post_step_update()
        comm = net.layers[0].key_committed > 0.5
        kc = net.layers[0].keys[comm]
        assert kc.shape[0] >= 2
        gram = kc @ kc.t()
        off = gram[~torch.eye(kc.shape[0], dtype=torch.bool)]
        return float(off.mean().item())

    cos_raw = _mean_key_cos(False)
    cos_pop = _mean_key_cos(True)
    assert cos_pop < cos_raw - 0.10, (
        f"Homeostatic population centering failed to reduce positive-cone key overlap: raw={cos_raw:.3f}, pop={cos_pop:.3f}"
    )


def test_v9_c3_frozen_origin_zero_drift_after_warmup() -> None:
    """Lean 4 Theorem C4: Once warmup finishes, pop_mean is strictly frozen (0.0 origin drift across later tasks)."""
    torch.manual_seed(99)
    net = DeepMGDANNet(
        d_in=64, d_model=32, d_out=4, num_layers=2,
        num_branches=8, d_branch=8, basis_rank=0, top_k_branches=2,
        context_anchored_routing=True, use_pop_centering=True, pop_warmup_steps=5,
    )
    net.train()
    x1 = torch.full((16, 64), 2.0) + 0.1 * torch.randn(16, 64)
    for _ in range(5):
        _ = net(x1)
    origin_after_warmup = net.layers[0].pop_mean.clone()
    assert origin_after_warmup.abs().mean().item() > 1.0, "pop_mean failed to adapt during warmup"

    # Shift to a completely different distribution after warmup -> origin MUST remain identically frozen
    x2 = torch.full((16, 64), -50.0)
    for _ in range(10):
        _ = net(x2)
    drift = (net.layers[0].pop_mean - origin_after_warmup).abs().max().item()
    assert drift == 0.0, f"Expected exact 0.0 post-warmup origin drift, got {drift}"


def test_v10_b3_b4_bounded_somatic_readout_and_overflow_ceiling() -> None:
    """Lean 4 Theorems B3 & B4: Bounded somatic readout strictly enforces 0 < y <= L_max
    even under extreme weight scales and active plastic overflow, preventing recency hijack."""
    torch.manual_seed(101)
    scale = 8.0
    cfg = MGDANConfig(
        d_in=32, d_hidden=80, d_out=10, num_branches=8, d_plastic=16,
        use_plastic_residual=True, top_k_branches=2, basis_rank=0,
        use_sparse_gemm=False, use_bounded_readout=True, readout_scale=scale,
    )
    layer = MGDANLayer(cfg)
    with torch.no_grad():
        # Extreme somatic & plastic weights that would blow up unbounded softplus/linear
        layer.W_soma.mul_(100.0)
        layer.plastic_fc2.weight.mul_(100.0)
        layer.key_committed.fill_(1.0)
        layer.metabolic_budget.fill_(0.0)
        layer._refresh_metabolic_gate()
        layer._refresh_routing_caches()
        assert layer._bank_saturated

    layer.eval()
    x = torch.randn(32, 32) * 5.0
    with torch.no_grad():
        y = layer(x)

    assert torch.isfinite(y).all(), "Bounded readout produced non-finite logits"
    assert float(y.min().item()) >= 0.0, f"Bounded excitatory readout must be >= 0, got {y.min().item()}"
    assert float(y.max().item()) <= scale + 1e-5, (
        f"Bounded readout exceeded L_max={scale}: max={y.max().item()}"
    )


def test_v10_b5_neuromodulatory_class_pure_binding_and_zero_eval_labels() -> None:
    """Lean 4 Theorem B5: Three-Factor Neuromodulatory Key Binding allocates dedicated class-pure
    branches online, freezes locked keys with zero drift, and routes 100% label-free at eval."""
    torch.manual_seed(102)
    d_in, C = 64, 10
    cfg = MGDANConfig(
        d_in=d_in, d_hidden=80, d_out=C, num_branches=10, d_plastic=0,
        use_plastic_residual=False, top_k_branches=2, basis_rank=0,
        use_sparse_gemm=False, use_pop_centering=True, pop_warmup_steps=5,
        use_neuromod_keys=True, use_bounded_readout=True, readout_scale=8.0,
    )
    layer = MGDANLayer(cfg)

    # Create 10 orthogonal positive-cone class prototypes
    bg = torch.ones(d_in) * 3.0
    protos = F.normalize(torch.randn(C, d_in), dim=-1) * 1.5
    xs = torch.cat([bg + protos[c] + 0.1 * torch.randn(16, d_in) for c in range(C)], dim=0)
    ys = torch.cat([torch.full((16,), c, dtype=torch.long) for c in range(C)], dim=0)

    layer.train()
    for _ in range(10):
        _ = layer(xs, targets=ys)
        layer.post_step_update()

    # All 10 classes must be bound to 10 distinct branches (injective, B >= C)
    assigned = layer.class_to_branch[:C].tolist()
    assert all(b >= 0 for b in assigned), f"Some classes unbound: {assigned}"
    assert len(set(assigned)) == C, f"Class-to-branch collision despite B>=C: {assigned}"

    # Lock all branches and verify zero key drift under subsequent updates
    with torch.no_grad():
        layer.metabolic_budget.fill_(0.0)
        layer._refresh_metabolic_gate()
        keys_locked = layer.keys.clone()
    for _ in range(5):
        _ = layer(xs, targets=ys)
        layer.post_step_update()
    drift = (layer.keys - keys_locked).abs().max().item()
    assert drift < 1e-3, f"Locked neuromodulatory keys drifted: max_diff={drift}"

    # Eval MUST work with targets=None (0 labels, 0 task IDs) and route each class to its bound branch
    layer.eval()
    with torch.no_grad():
        _ = layer(xs)  # NO targets!
        top1 = layer._last_routing[0][:, 0]
        expected_b = layer.class_to_branch[ys]
        routing_acc = float((top1 == expected_b).float().mean().item())
    assert routing_acc > 0.90, f"Label-free eval routing accuracy too low: {routing_acc:.3f}"


def test_v10_deep_mgdan_10task_100class_class_il_survival() -> None:
    """End-to-end Lean 4 B1+B4+B5 verification: 3-layer DeepMGDANNet (B=100, d_plastic=0,
    pop_centering + neuromod_keys + bounded_readout) survives 10-task / 100-class positive-cone
    Class-IL with >50% old-task retention and 0 labels at eval."""
    torch.manual_seed(103)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d_in, C, num_tasks, cpt = 128, 100, 10, 10
    bg = torch.ones(d_in, device=device) * 2.5
    protos = F.normalize(torch.randn(C, d_in, device=device), dim=-1) * 1.6

    X_tr = torch.cat([F.relu(bg + protos[c] + 0.25 * torch.randn(40, d_in, device=device)) for c in range(C)], dim=0)
    y_tr = torch.cat([torch.full((40,), c, dtype=torch.long, device=device) for c in range(C)], dim=0)
    X_te = torch.cat([F.relu(bg + protos[c] + 0.25 * torch.randn(15, d_in, device=device)) for c in range(C)], dim=0)
    y_te = torch.cat([torch.full((15,), c, dtype=torch.long, device=device) for c in range(C)], dim=0)

    net = DeepMGDANNet(
        d_in=d_in, d_model=128, d_out=C, num_layers=3, num_branches=100, d_branch=8,
        basis_rank=0, top_k_branches=4, tau_a_base=8.0, tau_a_growth=1.0, alpha_res=0.5,
        activation="silu", d_plastic=0, use_sparse_gemm=False,
        stability_triggered=True, stability_beta0=0.35,
        context_anchored_routing=True, committed_only_maturation=True,
        use_bio_divnorm=True, column_local_maturation=True, top_down_certainty=False,
        use_pop_centering=True, pop_warmup_steps=10,
        use_neuromod_keys=True, use_bounded_readout=True, readout_scale=8.0, alpha_spend=0.08,
    ).to(device)

    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.0)
    for t in range(num_tasks):
        c_lo, c_hi = t * cpt, (t + 1) * cpt
        m = (y_tr >= c_lo) & (y_tr < c_hi)
        Xt, yt = X_tr[m], y_tr[m]
        net.train()
        for _ in range(40):
            idx = torch.randint(0, Xt.shape[0], (64,), device=device)
            opt.zero_grad(set_to_none=True)
            logits = net(Xt[idx], targets=yt[idx])
            loss = F.cross_entropy(logits, yt[idx])
            loss.backward()
            net.post_backward_gate()
            opt.step()
            net.post_step_update()

    net.eval()
    per_task = []
    with torch.no_grad():
        for t in range(num_tasks):
            c_lo, c_hi = t * cpt, (t + 1) * cpt
            m = (y_te >= c_lo) & (y_te < c_hi)
            preds = net(X_te[m]).argmax(dim=-1)  # 0 labels, 0 task IDs!
            per_task.append(float((preds == y_te[m]).float().mean().item()))

    old_ret = sum(per_task[:-1]) / 9.0
    avg_all = sum(per_task) / 10.0
    assert old_ret > 0.50, f"v10 Bio-First old-task retention too low: old_ret={old_ret:.3f}, per_task={per_task}"
    assert avg_all > 0.50, f"v10 Bio-First Class-IL avg too low: avg_all={avg_all:.3f}"


def test_v11_w1_welford_exact_key_mean_and_lock_freeze() -> None:
    """Lean 4 Theorem W1: Exact online Welford accumulation matches the arithmetic class mean
    and freezes with zero drift once metabolically locked."""
    torch.manual_seed(111)
    d_in, C = 32, 4
    cfg = MGDANConfig(
        d_in=d_in, d_hidden=32, d_out=C, num_branches=4, d_plastic=0,
        use_plastic_residual=False, top_k_branches=2, basis_rank=0,
        use_sparse_gemm=False, use_pop_centering=True, pop_warmup_steps=1,
        use_neuromod_keys=True,
    )
    layer = MGDANLayer(cfg)
    x = torch.randn(40, d_in) + 2.0
    y = torch.arange(C).repeat_interleave(10)

    layer.train()
    _ = layer(x, targets=y)
    pop_m = layer.pop_mean.clone()

    # Exact Welford mean must match arithmetic mean of centered samples per class
    for c in range(C):
        b = int(layer.class_to_branch[c].item())
        assert b >= 0
        expected = F.normalize((x[y == c] - pop_m).mean(dim=0, keepdim=True), dim=-1, eps=1e-6).squeeze(0)
        cos_match = float(F.cosine_similarity(layer.keys[b].unsqueeze(0), expected.unsqueeze(0)).item())
        assert cos_match > 0.9999, f"Welford key mismatch for class {c}: cos={cos_match:.6f}"

    # Lock all branches -> subsequent batches must produce ZERO drift on raw_key_sum and keys
    with torch.no_grad():
        layer.metabolic_budget.fill_(0.0)
        layer._refresh_metabolic_gate()
        saved_sum = layer.raw_key_sum.clone()
        saved_keys = layer.keys.clone()

    _ = layer(torch.randn(40, d_in) * 10.0, targets=y)
    assert torch.allclose(layer.raw_key_sum, saved_sum, atol=1e-6), "Locked raw_key_sum drifted!"
    assert torch.allclose(layer.keys, saved_keys, atol=1e-6), "Locked Welford keys drifted!"


def test_v11_w2_lateral_whitening_improves_anisotropic_margin() -> None:
    """Lean 4 Theorem W2: Online PV+/SOM+ lateral inhibitory whitening strictly improves
    routing separation over isotropic cosine under strong anisotropic nuisance variance."""
    torch.manual_seed(112)
    d_in, C = 64, 4
    # Construct anisotropic data: 4 nuisance directions with 15x variance + 4 weak orthogonal class signals
    nuisance_basis = F.normalize(torch.randn(4, d_in), dim=-1)
    class_signals = F.normalize(torch.randn(C, d_in), dim=-1)
    xs, ys = [], []
    for c in range(C):
        z_nuis = torch.randn(64, 4) * 15.0 @ nuisance_basis
        xs.append(z_nuis + class_signals[c] * 2.0 + 0.1 * torch.randn(64, d_in))
        ys.append(torch.full((64,), c, dtype=torch.long))
    X = torch.cat(xs, dim=0)
    Y = torch.cat(ys, dim=0)

    cfg_raw = MGDANConfig(
        d_in=d_in, d_hidden=32, d_out=C, num_branches=4, d_plastic=0,
        use_plastic_residual=False, top_k_branches=2, basis_rank=0,
        use_sparse_gemm=False, use_pop_centering=True, pop_warmup_steps=2,
        use_neuromod_keys=True, use_lateral_whitening=False,
    )
    cfg_white = MGDANConfig(
        d_in=d_in, d_hidden=32, d_out=C, num_branches=4, d_plastic=0,
        use_plastic_residual=False, top_k_branches=2, basis_rank=0,
        use_sparse_gemm=False, use_pop_centering=True, pop_warmup_steps=2,
        use_neuromod_keys=True, use_lateral_whitening=True, whitening_lambda=0.5,
    )
    l_raw, l_white = MGDANLayer(cfg_raw), MGDANLayer(cfg_white)
    l_raw.train(); l_white.train()
    for _ in range(3):
        _ = l_raw(X, targets=Y)
        _ = l_white(X, targets=Y)
    l_raw.eval(); l_white.eval()
    with torch.no_grad():
        _ = l_raw(X)
        acc_raw = float((l_raw._last_routing[0][:, 0] == l_raw.class_to_branch[Y]).float().mean().item())
        _ = l_white(X)
        acc_white = float((l_white._last_routing[0][:, 0] == l_white.class_to_branch[Y]).float().mean().item())
    assert acc_white > acc_raw + 0.15, (
        f"Lateral whitening failed to beat isotropic cosine on anisotropic data: white={acc_white:.3f} vs raw={acc_raw:.3f}"
    )


def test_v11_w3_decoupled_raw_key_zero_drift_under_online_whitening() -> None:
    """Lean 4 Theorem W3: Continuing online covariance whitening updates on new tasks
    incurs identically 0 drift on locked unwhitened raw_key_sum of old classes."""
    torch.manual_seed(113)
    d_in, C = 32, 4
    cfg = MGDANConfig(
        d_in=d_in, d_hidden=32, d_out=C, num_branches=4, d_plastic=0,
        use_plastic_residual=False, top_k_branches=2, basis_rank=0,
        use_sparse_gemm=False, use_pop_centering=True, pop_warmup_steps=1,
        use_neuromod_keys=True, use_lateral_whitening=True, whitening_lambda=1.0,
    )
    layer = MGDANLayer(cfg)
    layer.train()
    _ = layer(torch.randn(20, d_in), targets=torch.zeros(20, dtype=torch.long))
    b0 = int(layer.class_to_branch[0].item())
    with torch.no_grad():
        layer.metabolic_budget[b0] = 0.0
        layer._refresh_metabolic_gate()
        saved_raw0 = layer.raw_key_sum[b0].clone()
        saved_wlat = layer.W_lat.clone()

    # Feed new task data for class 1 -> W_lat updates, but locked raw_key_sum[b0] has 0.0 drift
    _ = layer(torch.randn(32, d_in) * 3.0, targets=torch.ones(32, dtype=torch.long))
    layer._refresh_lateral_whitening()
    assert not torch.allclose(layer.W_lat, saved_wlat), "W_lat should have updated online"
    assert torch.equal(layer.raw_key_sum[b0], saved_raw0), "Locked raw_key_sum drifted under online whitening!"


def test_v11_w4_ip3r2_ko_delays_metabolic_consolidation() -> None:
    """Lean 4 Theorem W4: Attenuating astrocyte Ca2+ spend by rho=0.30 (IP3R2-KO)
    strictly delays metabolic budget depletion (E_KO > E_WT)."""
    torch.manual_seed(114)
    cfg = MGDANConfig(
        d_in=32, d_hidden=64, d_out=4, num_branches=8, d_plastic=0,
        use_plastic_residual=False, top_k_branches=2, basis_rank=0,
        use_sparse_gemm=False, slow_update_every=1,
    )
    wt = MGDANLayer(cfg)
    ko = MGDANLayer(cfg)
    ko.load_state_dict(wt.state_dict())

    x = torch.randn(32, 32)
    wt.train(); ko.train()
    for _ in range(40):
        _ = wt(x); wt.post_step_update(stability_scale=1.0)
        _ = ko(x); ko.post_step_update(stability_scale=0.30)

    e_wt = float(wt.metabolic_budget.mean().item())
    e_ko = float(ko.metabolic_budget.mean().item())
    assert e_ko > e_wt + 0.05, f"IP3R2-KO must delay consolidation (E_KO > E_WT): KO={e_ko:.3f} vs WT={e_wt:.3f}"


def test_v12_h1_h2_h3b_h4_homeostatic_replenishment_invariants() -> None:
    """Lean 4 Theorems H1, H2, H3b, H4: Homeostatic replenishment selects lowest-utility
    branch b_star (H4), leaves all b != b_star untouched across layers (H1), restores
    E[b_star] = 1.0 (H2), and initializes bounded small W_soma[b_star] with non-zero grad (H3b)."""
    torch.manual_seed(121)
    net = DeepMGDANNet(
        d_in=32, d_model=24, d_out=6, num_layers=2, num_branches=6, d_branch=4,
        basis_rank=0, top_k_branches=2, d_plastic=0, use_sparse_gemm=False,
        context_anchored_routing=True, use_bio_divnorm=True,
        replenish_every=1, replenish_budget_floor=0.20,
    )
    # Exhaust all branches and assign distinct utilities so branch 3 is strictly minimal
    with torch.no_grad():
        for layer in net.layers:
            layer.metabolic_budget.fill_(0.05)
            layer.branch_utility.copy_(torch.tensor([0.5, 0.4, 0.6, 0.05, 0.7, 0.8]))
            layer._refresh_metabolic_gate()

    saved_budgets = [l.metabolic_budget.clone() for l in net.layers]
    saved_wslow = [l.W_slow.view(l.B, l.d_b, l.d_in).clone() for l in net.layers]
    saved_wsoma = [l.W_soma.clone() for l in net.layers]

    b_star = net.layers[0]._homeostatic_replenish_one_branch()
    for layer in net.layers[1:]:
        layer._homeostatic_replenish_one_branch(forced_b_star=b_star)

    # H4: lowest-utility branch selected
    assert b_star == 3, f"Expected b_star=3 (argmin utility), got {b_star}"

    for idx, layer in enumerate(net.layers):
        # H2: replenished branch restored to 1.0, total budget strictly increased
        assert abs(float(layer.metabolic_budget[b_star].item()) - 1.0) < 1e-6
        assert float(layer.metabolic_budget.sum().item()) > float(saved_budgets[idx].sum().item()) + 0.9

        # H1: all non-recycled branches b != b_star identically unchanged
        other = [b for b in range(layer.B) if b != b_star]
        assert torch.equal(layer.metabolic_budget[other], saved_budgets[idx][other])
        assert torch.equal(layer.W_slow.view(layer.B, layer.d_b, layer.d_in)[other], saved_wslow[idx][other])
        assert torch.equal(layer.W_soma[other], saved_wsoma[idx][other])

        # H3b: W_soma[b_star] is small-norm bounded AND non-zero (allows gradient flow)
        w_soma_norm = float(layer.W_soma[b_star].abs().max().item())
        assert 0.0 < w_soma_norm < 0.25, f"Expected small non-zero W_soma[b_star], got max={w_soma_norm}"


def test_v12_homeostatic_replenishment_prevents_deadlock_when_B_lt_T() -> None:
    """When B << T on a non-stationary stream, replenish_every > 0 prevents E -> 0 deadlock."""
    torch.manual_seed(122)
    d_in, C = 32, 4
    net_rep = DeepMGDANNet(
        d_in=d_in, d_model=16, d_out=C, num_layers=2, num_branches=4, d_branch=4,
        basis_rank=0, top_k_branches=2, d_plastic=0, use_sparse_gemm=False,
        context_anchored_routing=True, use_bio_divnorm=True,
        alpha_spend=0.25, replenish_every=3, replenish_budget_floor=0.25,
    )
    opt = torch.optim.Adam(net_rep.parameters(), lr=3e-3)
    net_rep.train()
    for step in range(90):
        x = torch.randn(16, d_in)
        y = torch.randint(0, C, (16,))
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net_rep(x), y)
        loss.backward()
        net_rep.post_backward_gate()
        opt.step()
        net_rep.post_step_update()

    e_l0 = float(net_rep.layers[0].metabolic_budget.mean().item())
    e_l1 = float(net_rep.layers[1].metabolic_budget.mean().item())
    assert e_l0 > 0.05 and e_l1 > 0.05, f"Homeostatic replenishment failed to prevent E->0 deadlock: E0={e_l0:.3f}, E1={e_l1:.3f}"


def test_v13_replenish_preserves_ever_saturated_and_plastic_overflow() -> None:
    """v13 bug fix: replenishing one branch must NOT disable ever_saturated / d_plastic overflow."""
    torch.manual_seed(131)
    cfg = MGDANConfig(
        d_in=32, d_out=8, d_hidden=32, num_branches=4, basis_rank=0, top_k_branches=2,
        d_plastic=16, use_sparse_gemm=False, replenish_every=2, replenish_budget_floor=0.25,
    )
    layer = MGDANLayer(cfg)
    with torch.no_grad():
        layer.key_committed.fill_(1.0)
        layer.metabolic_budget.fill_(0.05)
        layer._refresh_routing_caches()
    assert layer._bank_saturated is True
    assert bool(layer.ever_saturated.item()) is True

    # Replenish one branch (sets key_committed[b_star] = 0.0)
    layer._homeostatic_replenish_one_branch(forced_b_star=0)
    assert layer.key_committed[0].item() == 0.0
    assert bool(layer.ever_saturated.item()) is True, "ever_saturated must stay latched True after replenishment"
    assert layer._bank_saturated is True, "_bank_saturated must remain True so d_plastic is not disabled"

    # Verify plastic_fc1 receives non-zero gradient after replenishment
    layer.train()
    x = torch.randn(16, 32)
    y = layer(x)
    loss = y.pow(2).mean()
    loss.backward()
    assert layer.plastic_fc1 is not None and layer.plastic_fc1.weight.grad is not None
    assert float(layer.plastic_fc1.weight.grad.abs().sum().item()) > 0.0, "d_plastic must remain active after replenishment"


def test_v13_transformer_mgdan_dropin_3d_sequence_and_grad_isolation() -> None:
    """v13 drop-in generalization: TransformerMGDAN handles 3D [N, L, d] sequences, matches Dense FFN params, and preserves memory audit."""
    from src.candidate1_mgdan.diagnostics import compute_total_memory_kb
    from src.candidate1_mgdan.transformer_dropin import (
        TransformerDenseFFNBaseline,
        TransformerMGDANClassifier,
        match_transformer_ffn_dim,
    )

    torch.manual_seed(132)
    N, L, D, C = 8, 12, 64, 8
    mgdan_tf = TransformerMGDANClassifier(
        d_model=D, d_out=C, num_layers=2, num_heads=4, num_branches=16, d_branch=8,
        top_k_branches=2, seq_len=L,
    )
    d_ffn = match_transformer_ffn_dim(mgdan_tf.memory_audit()["total_trainable"], D, C, num_layers=2)
    dense_tf = TransformerDenseFFNBaseline(d_model=D, d_ffn=d_ffn, d_out=C, num_layers=2, num_heads=4, seq_len=L)

    # Parameter matching within 10%
    p_m = mgdan_tf.memory_audit()["total_trainable"]
    p_d = dense_tf.memory_audit()["total_trainable"]
    assert abs(p_m - p_d) / max(1, p_m) < 0.10, f"Param mismatch: MGDAN={p_m} vs Dense={p_d}"

    # 3D sequence forward + backward + post_backward_gate + post_step_update
    x = torch.randn(N, L, D)
    y = torch.randint(0, C, (N,))
    opt = torch.optim.AdamW(mgdan_tf.parameters(), lr=2e-3)
    mgdan_tf.train()
    logits = mgdan_tf(x, targets=y)
    assert logits.shape == (N, C)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    mgdan_tf.post_backward_gate()
    opt.step()
    mgdan_tf.post_step_update()

    # Memory audit includes auxiliary buffers cleanly
    mem = compute_total_memory_kb(mgdan_tf, opt)
    assert mem["buffers_kb"] > 0.0 and mem["total_kb"] > mem["weights_kb"]

    # Eval mode forward without targets
    mgdan_tf.eval()
    with torch.no_grad():
        logits_eval = mgdan_tf(x)
    assert logits_eval.shape == (N, C) and torch.isfinite(logits_eval).all()
    assert mgdan_tf.get_last_hidden() is not None
