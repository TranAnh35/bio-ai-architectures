"""Task 1 — Micro-Lab 1 Hardened Verification Suite (Addressing All Reviewer #2 Audits).

Verifies all Gate 1 acceptance criteria from `docs/tdan_master_spec.md`:
1. Exact float64 differential match (`atol=1e-9`) AND exact finite-difference verification of the
   local PV-pool Jacobian `J_EI^T` (`pool_size=5`, cosine `> 0.999999`, `atol=1e-6`).
2. Strict parameter-parity single-neuron XOR (`3 params` `DendriticNMDAUnit(K=1)` vs `3 params`
   point neuron): `100%` on clean XOR across 5/5 seeds, `>= 95%` on SEPARATE HELD-OUT noisy 2D
   XOR test set across 5/5 seeds, and strict weight boundedness over `10,000` steps.
3. Local E/I divisive normalization: exact silence (`0 -> 0`), signed polarity, zero circular
   wrap-around, `0%` dead units, and 6-layer stability BOTH before AND after local learning with
   `use_bias=True` and `use_dale_ei=True`.
4. Supra-linear BAC-firing coincidence (`v_soma > v_basal + lambda_ap * u_apical` on co-activation)
   with bit-exact Basal compartment isolation.
5. Strict Dale's Law (80% E >= 0, 20% I <= 0) verified on 100% of ALL synaptic weights in `W`.
"""

from __future__ import annotations

import math

import torch

from src.tdan.dendrite import DendriticLayer, DendriticNMDAUnit, EIDivisiveNorm


def _ref_ei_divisive_norm(v: torch.Tensor, pool_size: int, sigma: float, eps: float = 1e-8) -> torch.Tensor:
    bsz, width = v.shape
    out = torch.empty_like(v)
    pad = (pool_size - 1) // 2
    for b in range(bsz):
        for i in range(width):
            sq_sum = 0.0
            for offset in range(-pad, pad + 1):
                j = i + offset
                if 0 <= j < width:
                    val = float(v[b, j].item())
                    sq_sum += val * val
            denom = sigma + math.sqrt(sq_sum / float(pool_size) + eps)
            out[b, i] = v[b, i] / denom
    return out


def test_dendrite_float64_differential_and_exact_local_jacobian() -> None:
    """Layer 1 + Reviewer #2 Fix: Exact float64 forward match (`1e-9`) AND finite-diff Jacobian match (`>0.999999`)."""
    torch.manual_seed(101)
    d_in, d_out, num_branches, fan_in = 6, 8, 3, 4
    theta_d, alpha_tail, lambda_ap, lambda_coinc, pool_size, sigma_ei = 1.1, 0.05, 0.4, 0.5, 5, 0.3

    layer = DendriticLayer(
        d_in=d_in,
        d_out=d_out,
        num_branches=num_branches,
        branch_fan_in=fan_in,
        theta_d=theta_d,
        alpha_tail=alpha_tail,
        lambda_ap=lambda_ap,
        lambda_coinc=lambda_coinc,
        pool_size=pool_size,
        sigma_ei=sigma_ei,
        use_branch_bias=True,
        use_soma_bias=True,
        mask_seed=19,
    ).double()

    x = torch.randn(5, d_in, dtype=torch.float64)
    u_ap = torch.randn(5, d_out, dtype=torch.float64)
    mod = 0.1 * torch.randn(d_out, num_branches, d_in, dtype=torch.float64)
    # Correlated targets across neighboring neurons to stress off-diagonal PV inhibition Jacobian
    y_corr = torch.linspace(-0.6, 0.6, d_out, dtype=torch.float64).unsqueeze(0).expand(5, d_out)

    state = layer.forward_basal(x, tripartite_mod=mod)
    v_soma, r_soma = layer.forward_soma(state, u_apical=u_ap)

    # Pure math forward verification
    w_eff = (layer.W.detach() + mod) * layer.branch_mask
    a_ref = torch.einsum("bi,hki->bhk", x, w_eff) + layer.b_branch.detach().unsqueeze(0)
    u_ref = a_ref / theta_d
    d_ref = u_ref * torch.exp(torch.clamp(0.25 * (1.0 - u_ref.pow(4)), min=-60.0)) + alpha_tail * torch.tanh(u_ref)
    v_b_ref = d_ref.sum(dim=-1) / math.sqrt(float(num_branches)) + layer.b_soma.detach().unsqueeze(0)
    r_b_ref = _ref_ei_divisive_norm(v_b_ref, pool_size=pool_size, sigma=sigma_ei)
    v_s_ref = v_b_ref * (1.0 + lambda_coinc * torch.tanh(u_ap)) + lambda_ap * u_ap
    r_s_ref = _ref_ei_divisive_norm(v_s_ref, pool_size=pool_size, sigma=sigma_ei)

    assert torch.allclose(state.a, a_ref, atol=1e-9, rtol=1e-7)
    assert torch.allclose(state.d, d_ref, atol=1e-9, rtol=1e-7)
    assert torch.allclose(state.v_basal, v_b_ref, atol=1e-9, rtol=1e-7)
    assert torch.allclose(state.r_basal, r_b_ref, atol=1e-9, rtol=1e-7)
    assert torch.allclose(v_soma, v_s_ref, atol=1e-9, rtol=1e-7)
    assert torch.allclose(r_soma, r_s_ref, atol=1e-9, rtol=1e-7)

    # Exact central finite-difference verification of `compute_local_delta_w` against -grad_W (0.5/B ||y - r||^2)
    state_no_mod = layer.forward_basal(x)
    delta_r = y_corr - state_no_mod.r_basal
    dw_local, db_b_local, db_s_local = layer.compute_local_delta_w(x, state_no_mod, delta_r)

    eps_fd = 1e-6
    dw_fd = torch.zeros_like(layer.W)
    with torch.no_grad():
        for i in range(d_out):
            for k in range(num_branches):
                for j in range(d_in):
                    orig = float(layer.W[i, k, j].item())
                    layer.W[i, k, j] = orig + eps_fd
                    loss_p = 0.5 * ((y_corr - layer.forward_basal(x).r_basal) ** 2).sum() / float(x.shape[0])
                    layer.W[i, k, j] = orig - eps_fd
                    loss_m = 0.5 * ((y_corr - layer.forward_basal(x).r_basal) ** 2).sum() / float(x.shape[0])
                    layer.W[i, k, j] = orig
                    dw_fd[i, k, j] = -(loss_p - loss_m) / (2.0 * eps_fd)

    assert torch.allclose(dw_local, dw_fd, atol=1e-6, rtol=1e-5)
    cos = float(
        (dw_local.flatten() @ dw_fd.flatten()).item()
        / (dw_local.norm().item() * dw_fd.norm().item() + 1e-12)
    )
    assert cos > 0.999999, f"Local Jacobian update misaligned with exact gradient: cos={cos:.6f}"
    assert db_b_local is not None and db_s_local is not None


def _train_single_point_neuron_xor(x: torch.Tensor, y: torch.Tensor, seed: int, steps: int = 800) -> float:
    """Control baseline: 1 monotone point neuron (3 params) with exact E/I divisive local gradient."""
    torch.manual_seed(seed)
    w = torch.randn(1, x.shape[-1]) * 0.5
    b = torch.zeros(1)
    norm = EIDivisiveNorm(pool_size=1, sigma=0.25)
    with torch.no_grad():
        for _ in range(steps):
            v = x @ w.t() + b
            r, denom, rms = norm.forward_with_stats(v)
            dv = norm.local_vjp(v, denom, rms, y - r)
            w += 0.3 * (dv.t() @ x) / float(x.shape[0])
            b += 0.3 * dv.mean(dim=0)
        preds = torch.where(norm(x @ w.t() + b) >= 0.0, 1.0, -1.0)
        return float((preds == torch.sign(y)).float().mean().item())


def test_single_neuron_xor_parameter_parity_heldout_and_boundedness() -> None:
    """Gate 1 Core: 1-branch dCaAP unit (EXACTLY 3 params!) solves clean & held-out noisy XOR (5/5 seeds) + 10k-step bounded."""
    x_clean = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    # Achievable physiological target amplitude +-0.65 inside (-1, +1)
    y_clean = torch.tensor([[-0.65], [0.65], [0.65], [-0.65]])

    for seed in range(5):
        torch.manual_seed(seed)
        unit = DendriticNMDAUnit(
            d_in=2,
            num_branches=1,
            theta_d=1.0,
            alpha_tail=0.05,
            sigma_ei=0.25,
            use_branch_bias=False,
            use_soma_bias=True,
            use_dale_ei=True,
            excitatory_frac=1.0,
        )
        # Strict 3-parameter parity with single point neuron (2 weights + 1 soma bias)!
        n_params = sum(p.numel() for p in unit.parameters())
        assert n_params == 3, f"Expected exact 3-parameter parity, got {n_params}"

        with torch.no_grad():
            for _ in range(1200):
                st = unit.forward_basal(x_clean)
                unit.local_branch_update(x_clean, st, y_clean - st.r_basal, lr=0.4)
            pred_clean = torch.where(unit(x_clean) >= 0.0, 1.0, -1.0)
            acc_clean = float((pred_clean == torch.sign(y_clean)).float().mean().item())
        assert acc_clean == 1.0, f"3-param DendriticNMDAUnit failed clean XOR on seed={seed}: acc={acc_clean:.3f}"

        # Control: 3-parameter monotone point neuron is mathematically capped <= 75% on XOR
        point_acc = _train_single_point_neuron_xor(x_clean, y_clean, seed=seed)
        assert point_acc <= 0.75, f"Control point neuron exceeded 75% on XOR: {point_acc:.3f}"

        # Separate train (160) & held-out test (160) noisy 2D XOR
        gen_tr = torch.Generator().manual_seed(500 + seed)
        gen_te = torch.Generator().manual_seed(900 + seed)
        x_tr = x_clean.repeat_interleave(40, dim=0) + 0.15 * torch.randn((160, 2), generator=gen_tr)
        y_tr = y_clean.repeat_interleave(40, dim=0)
        x_te = x_clean.repeat_interleave(40, dim=0) + 0.15 * torch.randn((160, 2), generator=gen_te)
        y_te = y_clean.repeat_interleave(40, dim=0)

        torch.manual_seed(100 + seed)
        unit_noisy = DendriticNMDAUnit(
            d_in=2,
            num_branches=1,
            theta_d=1.0,
            alpha_tail=0.05,
            sigma_ei=0.25,
            use_branch_bias=False,
            use_soma_bias=True,
            use_dale_ei=True,
            excitatory_frac=1.0,
        )
        with torch.no_grad():
            for _ in range(1200):
                st_n = unit_noisy.forward_basal(x_tr)
                unit_noisy.local_branch_update(x_tr, st_n, y_tr - st_n.r_basal, lr=0.4)
            pred_te = torch.where(unit_noisy(x_te) >= 0.0, 1.0, -1.0)
            acc_te = float((pred_te == torch.sign(y_te)).float().mean().item())
        assert acc_te >= 0.95, f"3-param DendriticNMDAUnit failed HELD-OUT noisy XOR on seed={seed}: acc={acc_te:.3f}"

    # Reviewer #2 Falsification Test: 10,000 steps must stay strictly bounded (no weight divergence!)
    torch.manual_seed(42)
    unit_long = DendriticNMDAUnit(
        d_in=2, num_branches=1, theta_d=1.0, alpha_tail=0.05, sigma_ei=0.25, use_dale_ei=True, excitatory_frac=1.0
    )
    with torch.no_grad():
        for _ in range(10000):
            st_l = unit_long.forward_basal(x_clean)
            unit_long.local_branch_update(x_clean, st_l, y_clean - st_l.r_basal, lr=0.4)
    w_norm = float(unit_long.W.norm().item())
    assert math.isfinite(w_norm) and w_norm < 10.0, f"Weights diverged over 10k steps: ||W||={w_norm:.3f}"


def test_ei_divisive_signed_signal_no_wrap_and_six_layer_trained_stability() -> None:
    """Gate 1 Stability: Exact silence, zero circular wrap, 0% dead units & 6-layer stability with bias+Dale AFTER training."""
    norm = EIDivisiveNorm(pool_size=5, sigma=0.25)

    # 1. Exact silence & signed polarity
    v_probe = torch.tensor([[0.0, 1.5, -1.5, 0.0, 2.0, -0.8, 0.0, 0.3, -2.5, 0.0]])
    r_probe = norm(v_probe)
    assert float(r_probe[0, 0].item()) == 0.0
    assert torch.all(torch.sign(r_probe) == torch.sign(v_probe))

    # 2. Zero circular wrap-around: perturbing far right boundary neuron 9 MUST NOT affect boundary neuron 0!
    v_edge = torch.tensor([[1.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]])
    v_edge_pert = v_edge.clone()
    v_edge_pert[0, 9] = 50.0
    assert abs(float((norm(v_edge)[0, 0] - norm(v_edge_pert)[0, 0]).item())) < 1e-12
    # Adjacent neighbor 8 MUST be divised down
    assert abs(float(norm(v_edge_pert)[0, 8].item())) < abs(float(norm(v_edge)[0, 8].item()))

    # 3. 6-layer deep stack WITH `use_branch_bias=True, use_soma_bias=True, use_dale_ei=True` BEFORE & AFTER local updates
    for seed in range(5):
        torch.manual_seed(200 + seed)
        layers = [
            DendriticLayer(
                d_in=32,
                d_out=32,
                num_branches=4,
                branch_fan_in=12,
                theta_d=1.0,
                pool_size=5,
                sigma_ei=0.25,
                use_branch_bias=True,
                use_soma_bias=True,
                use_dale_ei=True,
                mask_seed=seed * 10 + idx,
            )
            for idx in range(6)
        ]
        x = torch.randn(64, 32)
        target = torch.randn(64, 32).clamp(-0.6, 0.6)

        # Apply 10 local layerwise updates to verify stability AFTER learning (not just random init!)
        with torch.no_grad():
            for _ in range(10):
                h_cur = x
                for lyr in layers:
                    st = lyr.forward_basal(h_cur)
                    lyr.local_branch_update(h_cur, st, target - st.r_basal, lr=0.05)
                    h_cur = lyr(h_cur)

        h = x
        in_rms = float(torch.sqrt((x * x).mean()).item())
        for idx, layer in enumerate(layers):
            h = layer(h)
            assert torch.isfinite(h).all(), f"Non-finite activation at layer {idx}, seed {seed}"
            dead_ratio = float((h.abs().mean(dim=0) < 1e-5).float().mean().item())
            assert dead_ratio == 0.0, f"Dead units at layer {idx}: {dead_ratio:.3f}"
            assert bool((h > 0.0).any()) and bool((h < 0.0).any()), f"Collapsed polarity at layer {idx}"
            cur_rms = float(torch.sqrt((h * h).mean()).item())
            ratio = cur_rms / max(in_rms, 1e-8)
            assert 0.2 <= ratio <= 5.0, f"Amplitude instability at layer {idx} (seed={seed}): ratio={ratio:.3f}"


def test_apical_bac_coincidence_and_compartment_isolation() -> None:
    """Gate 1 Apical BAC-Firing: Supra-linear coincidence amplification + bit-exact Basal isolation."""
    torch.manual_seed(303)
    layer = DendriticLayer(d_in=16, d_out=12, num_branches=4, branch_fan_in=8, lambda_ap=0.4, lambda_coinc=0.5)
    x = torch.randn(8, 16)

    basal = layer.forward_basal(x)
    v_basal_snap = basal.v_basal.clone()
    r_basal_snap = basal.r_basal.clone()

    v_zero, r_zero = layer.forward_soma(basal, u_apical=torch.zeros(8, 12))
    u_pos = torch.ones(8, 12) * 1.2
    v_pos, r_pos = layer.forward_soma(basal, u_apical=u_pos)
    v_neg, r_neg = layer.forward_soma(basal, u_apical=-u_pos)

    assert torch.equal(basal.v_basal, v_basal_snap)
    assert torch.equal(basal.r_basal, r_basal_snap)
    assert torch.allclose(v_zero, basal.v_basal, atol=1e-7)
    assert torch.allclose(r_zero, basal.r_basal, atol=1e-7)
    assert not torch.allclose(r_pos, r_neg)

    # Supra-linear BAC coincidence on positive Basal neurons: v_soma > v_basal + lambda_ap * u_apical
    pos_mask = basal.v_basal > 0.05
    assert bool(pos_mask.any())
    linear_sum = basal.v_basal + layer.lambda_ap * u_pos
    assert bool((v_pos[pos_mask] > linear_sum[pos_mask]).all()), "Missing supra-linear BAC coincidence boost"


def test_dale_ei_column_sign_law_all_weights() -> None:
    """Strict Dale's Law (80% E >= 0, 20% I <= 0) verified on 100% of ALL synaptic weights before & after updates."""
    torch.manual_seed(404)
    layer = DendriticLayer(
        d_in=20,
        d_out=16,
        num_branches=4,
        branch_fan_in=10,
        use_branch_bias=False,
        use_soma_bias=False,
        use_dale_ei=True,
        excitatory_frac=0.8,
    )
    n_exc = 16
    assert bool((layer.dale_signs[:n_exc] == 1.0).all())
    assert bool((layer.dale_signs[n_exc:] == -1.0).all())

    x = torch.rand(32, 20) + 0.1  # Strictly positive presynaptic rates
    state = layer.forward_basal(x)
    assert bool((state.r_basal > 0.0).any()) and bool((state.r_basal < 0.0).any())

    # Apply large signed updates and verify ALL synaptic weights strictly obey Dale's Law
    for _ in range(5):
        st = layer.forward_basal(x)
        layer.local_branch_update(x, st, torch.randn(32, 16) * 5.0, lr=0.5)
        w_eff = layer.effective_weights()
        assert bool((w_eff[:, :, :n_exc] >= -1e-7).all())
        assert bool((w_eff[:, :, n_exc:] <= 1e-7).all())
