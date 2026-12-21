"""Task 1 & Pre-Task-3 Hardened Verification Suite — Compact Sparse dCaAP, Sign-Preserving BAC & D-Serine Synergy.

Verifies all Gate 1 + Pre-Task-3 Hardening criteria from `docs/tdan_master_spec.md`:
1. Exact float64 differential match (`atol=1e-9`) across compact sparse `[H, K, F]` weights,
   batched factorized `W_mod` + D-serine `theta_eff(c_a)`, sign-preserving BAC-firing, AND exact
   central finite-difference verification of BOTH `compute_local_delta_w` AND `compute_local_delta_w_mod`
   (`pool_size=5`, cosine `> 0.999999`, `atol=1e-6`).
2. Strict parameter-parity single-neuron XOR (`3 params` `DendriticNMDAUnit(K=1)` vs `3 params`
   point neuron): `100%` on clean XOR across 5/5 seeds, `>= 95%` on SEPARATE HELD-OUT noisy 2D
   XOR test set across 5/5 seeds, and strict weight boundedness over `10,000` steps.
3. Local E/I divisive normalization: exact silence (`0 -> 0`), signed polarity, zero circular
   wrap-around, `0%` dead units, and 6-layer stability AFTER local learning (Layer 1 Dale's Law on
   non-negative sensory rates; Layers 2-6 signed effective E-I couplings).
4. Sign-preserving supra-linear BAC-firing coincidence: `dv_soma / du_apical > 0` verified for
   positive, zero, AND strongly inhibited (`v_basal < -1.0`) neurons with bit-exact Basal isolation.
5. Strict Dale's Law (80% E >= 0, 20% I <= 0) verified on 100% of ALL anatomical synapses.
6. Compact sparse memory audit (`<= 0.5x DenseMLP` weights when `K*F = 0.5*d_in`) + Irreducible
   Pillar 1 x Pillar 2 Synergy: an excitable astrocyte Ca2+ wave dynamically flips a FIXED-weight
   3-parameter dCaAP branch from `100% XOR` -> `100% OR` -> `100% XOR` in `eval()` via D-serine!
"""

from __future__ import annotations

import math

import torch

from src.tdan.astrocyte_ca import ExcitableAstrocyteSyncytium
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
    """Exact float64 forward match (`1e-9`) AND finite-diff Jacobian match (`>0.999999`) for W & W_mod."""
    torch.manual_seed(101)
    d_in, d_out, num_branches, fan_in = 6, 8, 3, 4
    theta_d, beta_theta, alpha_tail, lambda_ap, lambda_coinc, pool_size, sigma_ei = 1.1, 0.35, 0.05, 0.4, 0.5, 5, 0.3

    layer = DendriticLayer(
        d_in=d_in,
        d_out=d_out,
        num_branches=num_branches,
        branch_fan_in=fan_in,
        theta_d=theta_d,
        beta_theta=beta_theta,
        alpha_tail=alpha_tail,
        lambda_ap=lambda_ap,
        lambda_coinc=lambda_coinc,
        pool_size=pool_size,
        sigma_ei=sigma_ei,
        use_branch_bias=True,
        use_soma_bias=True,
        use_tripartite_mod=True,
        mask_seed=19,
    ).double()
    with torch.no_grad():
        layer.W_mod.copy_(0.15 * torch.randn_like(layer.W_mod))

    x = torch.randn(5, d_in, dtype=torch.float64)
    u_ap = torch.randn(5, d_out, dtype=torch.float64)
    astro_psi = torch.rand(5, 4, dtype=torch.float64)  # Batched [B, A] astrocyte modulation!
    y_corr = torch.linspace(-0.6, 0.6, d_out, dtype=torch.float64).unsqueeze(0).expand(5, d_out)

    state = layer.forward_basal(x, astro_psi=astro_psi)
    v_soma, r_soma = layer.forward_soma(state, u_apical=u_ap)

    # Pure math reference verification
    x_b = x[:, layer.branch_idx]
    tile_idx = torch.arange(d_out * num_branches) % 4
    psi_ref = astro_psi[:, tile_idx].view(5, d_out, num_branches)
    a_ref = (
        (x_b * layer.W.detach().unsqueeze(0)).sum(dim=-1)
        + psi_ref * (x_b * layer.W_mod.detach().unsqueeze(0)).sum(dim=-1)
        + layer.b_branch.detach().unsqueeze(0)
    )
    th_ref = torch.clamp(theta_d * (1.0 + beta_theta * psi_ref), min=0.2 * theta_d)
    u_ref = a_ref / th_ref
    d_ref = u_ref * torch.exp(torch.clamp(0.25 * (1.0 - u_ref.pow(4)), min=-60.0)) + alpha_tail * torch.tanh(u_ref)
    v_b_ref = d_ref.sum(dim=-1) / math.sqrt(float(num_branches)) + layer.b_soma.detach().unsqueeze(0)
    r_b_ref = _ref_ei_divisive_norm(v_b_ref, pool_size=pool_size, sigma=sigma_ei)
    v_s_ref = v_b_ref + (lambda_ap + lambda_coinc * v_b_ref.abs()) * torch.tanh(u_ap)
    r_s_ref = _ref_ei_divisive_norm(v_s_ref, pool_size=pool_size, sigma=sigma_ei)

    assert torch.allclose(state.a, a_ref, atol=1e-9, rtol=1e-7)
    assert torch.allclose(state.d, d_ref, atol=1e-9, rtol=1e-7)
    assert torch.allclose(state.v_basal, v_b_ref, atol=1e-9, rtol=1e-7)
    assert torch.allclose(state.r_basal, r_b_ref, atol=1e-9, rtol=1e-7)
    assert torch.allclose(v_soma, v_s_ref, atol=1e-9, rtol=1e-7)
    assert torch.allclose(r_soma, r_s_ref, atol=1e-9, rtol=1e-7)

    # Exact central finite-difference verification of BOTH `compute_local_delta_w` AND `compute_local_delta_w_mod`
    delta_r = y_corr - state.r_basal
    dw_local, db_b_local, db_s_local = layer.compute_local_delta_w(x, state, delta_r)
    dw_mod_local = layer.compute_local_delta_w_mod(x, state, delta_r)
    assert dw_mod_local is not None

    eps_fd = 1e-6
    dw_fd = torch.zeros_like(layer.W)
    dw_mod_fd = torch.zeros_like(layer.W_mod)
    with torch.no_grad():
        for i in range(d_out):
            for k in range(num_branches):
                for f_idx in range(fan_in):
                    orig = float(layer.W[i, k, f_idx].item())
                    layer.W[i, k, f_idx] = orig + eps_fd
                    lp = 0.5 * ((y_corr - layer.forward_basal(x, astro_psi=astro_psi).r_basal) ** 2).sum() / float(x.shape[0])
                    layer.W[i, k, f_idx] = orig - eps_fd
                    lm = 0.5 * ((y_corr - layer.forward_basal(x, astro_psi=astro_psi).r_basal) ** 2).sum() / float(x.shape[0])
                    layer.W[i, k, f_idx] = orig
                    dw_fd[i, k, f_idx] = -(lp - lm) / (2.0 * eps_fd)

                    orig_m = float(layer.W_mod[i, k, f_idx].item())
                    layer.W_mod[i, k, f_idx] = orig_m + eps_fd
                    lp_m = 0.5 * ((y_corr - layer.forward_basal(x, astro_psi=astro_psi).r_basal) ** 2).sum() / float(x.shape[0])
                    layer.W_mod[i, k, f_idx] = orig_m - eps_fd
                    lm_m = 0.5 * ((y_corr - layer.forward_basal(x, astro_psi=astro_psi).r_basal) ** 2).sum() / float(x.shape[0])
                    layer.W_mod[i, k, f_idx] = orig_m
                    dw_mod_fd[i, k, f_idx] = -(lp_m - lm_m) / (2.0 * eps_fd)

    assert torch.allclose(dw_local, dw_fd, atol=1e-6, rtol=1e-5)
    assert torch.allclose(dw_mod_local, dw_mod_fd, atol=1e-6, rtol=1e-5)
    cos_w = float((dw_local.flatten() @ dw_fd.flatten()).item() / (dw_local.norm().item() * dw_fd.norm().item() + 1e-12))
    cos_m = float(
        (dw_mod_local.flatten() @ dw_mod_fd.flatten()).item()
        / (dw_mod_local.norm().item() * dw_mod_fd.norm().item() + 1e-12)
    )
    assert cos_w > 0.999999 and cos_m > 0.999999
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
        n_params = sum(p.numel() for p in unit.parameters())
        assert n_params == 3, f"Expected exact 3-parameter parity, got {n_params}"

        with torch.no_grad():
            for _ in range(1200):
                st = unit.forward_basal(x_clean)
                unit.local_branch_update(x_clean, st, y_clean - st.r_basal, lr=0.4)
            pred_clean = torch.where(unit(x_clean) >= 0.0, 1.0, -1.0)
            acc_clean = float((pred_clean == torch.sign(y_clean)).float().mean().item())
        assert acc_clean == 1.0, f"3-param DendriticNMDAUnit failed clean XOR on seed={seed}: acc={acc_clean:.3f}"

        point_acc = _train_single_point_neuron_xor(x_clean, y_clean, seed=seed)
        assert point_acc <= 0.75, f"Control point neuron exceeded 75% on XOR: {point_acc:.3f}"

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
    """Gate 1 Stability: Exact silence, zero wrap, 0% dead units & 6-layer stability AFTER training (clean Dale Layer 1)."""
    norm = EIDivisiveNorm(pool_size=5, sigma=0.25)

    v_probe = torch.tensor([[0.0, 1.5, -1.5, 0.0, 2.0, -0.8, 0.0, 0.3, -2.5, 0.0]])
    r_probe = norm(v_probe)
    assert float(r_probe[0, 0].item()) == 0.0
    assert torch.all(torch.sign(r_probe) == torch.sign(v_probe))

    v_edge = torch.tensor([[1.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]])
    v_edge_pert = v_edge.clone()
    v_edge_pert[0, 9] = 50.0
    assert abs(float((norm(v_edge)[0, 0] - norm(v_edge_pert)[0, 0]).item())) < 1e-12
    assert abs(float(norm(v_edge_pert)[0, 8].item())) < abs(float(norm(v_edge)[0, 8].item()))

    # Layer 1 uses strict Dale's Law on non-negative sensory firing rates; hidden layers 2-6 use signed E-I couplings
    for seed in range(5):
        torch.manual_seed(200 + seed)
        layers = [
            DendriticLayer(
                d_in=32,
                d_out=32,
                num_branches=4,
                branch_fan_in=8,
                theta_d=1.0,
                pool_size=5,
                sigma_ei=0.25,
                use_branch_bias=True,
                use_soma_bias=True,
                use_dale_ei=(idx == 0),
                mask_seed=seed * 10 + idx,
            )
            for idx in range(6)
        ]
        x = torch.rand(64, 32) + 0.05  # Non-negative Layer 1 sensory firing rates
        target = torch.randn(64, 32).clamp(-0.6, 0.6)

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


def test_apical_bac_coincidence_sign_preserving_and_compartment_isolation() -> None:
    """Sign-preserving supra-linear BAC-firing across ALL `v_basal` (including strongly inhibited `v_basal < -1.0`)."""
    torch.manual_seed(303)
    layer = DendriticLayer(d_in=16, d_out=12, num_branches=4, branch_fan_in=8, lambda_ap=0.4, lambda_coinc=0.5)
    x = torch.randn(8, 16)

    basal = layer.forward_basal(x)
    v_basal_snap = basal.v_basal.clone()
    r_basal_snap = basal.r_basal.clone()

    v_zero, r_zero = layer.forward_soma(basal, u_apical=torch.zeros(8, 12))
    u_pos = torch.ones(8, 12) * 0.8
    v_pos, r_pos = layer.forward_soma(basal, u_apical=u_pos)
    v_neg, r_neg = layer.forward_soma(basal, u_apical=-u_pos)

    # Bit-exact Basal isolation
    assert torch.equal(basal.v_basal, v_basal_snap)
    assert torch.equal(basal.r_basal, r_basal_snap)
    assert torch.allclose(v_zero, basal.v_basal, atol=1e-7)
    assert torch.allclose(r_zero, basal.r_basal, atol=1e-7)
    assert not torch.allclose(r_pos, r_neg)

    # Sign-preserving monotonicity EVERYWHERE (positive, zero, AND strongly negative v_basal < -1.0!)
    assert bool((v_pos > basal.v_basal).all()), "Positive u_apical MUST increase v_soma for ALL neurons"
    assert bool((v_neg < basal.v_basal).all()), "Negative u_apical MUST decrease v_soma for ALL neurons"

    # Explicit strongly inhibited counterexample test (previously caused gradient ascent when v_basal = -1.5!)
    from src.tdan.dendrite import BasalState

    v_inhib = torch.tensor([[-2.0, -1.5, -0.8, 0.0, 0.8, 1.5, 2.0]])
    r_in, d_in_, rms_in = layer.ei_norm.forward_with_stats(v_inhib)
    fake_state = BasalState(
        a=torch.zeros(1, 7, 4),
        a_mod=None,
        psi=None,
        theta_eff=torch.ones(1, 1, 1),
        d=torch.zeros(1, 7, 4),
        d_prime=torch.zeros(1, 7, 4),
        v_basal=v_inhib,
        r_basal=r_in,
        ei_denom=d_in_,
        ei_rms=rms_in,
    )
    u_teach = torch.full((1, 7), 0.5)
    v_s_in, _ = layer.forward_soma(fake_state, u_apical=u_teach)
    assert bool((v_s_in > v_inhib).all()), "BAC-firing flipped error sign on strongly inhibited neuron!"
    # Supra-linear coincidence boost on both strong positive AND strong negative active neurons
    linear_delta = layer.lambda_ap * torch.tanh(u_teach)
    active = v_inhib.abs() > 0.5
    assert bool(((v_s_in - v_inhib)[active] > linear_delta[active]).all())


def test_dale_ei_column_sign_law_all_weights() -> None:
    """Strict Dale's Law (80% E >= 0, 20% I <= 0) verified on 100% of ALL anatomical synapses."""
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

    for _ in range(5):
        st = layer.forward_basal(x)
        layer.local_branch_update(x, st, torch.randn(32, 16) * 5.0, lr=0.5)
        w_dense = layer.dense_effective_weights()
        assert bool((w_dense[:, :, :n_exc] >= -1e-7).all())
        assert bool((w_dense[:, :, n_exc:] <= 1e-7).all())

    # Also verify Dale sign consistency when use_tripartite_mod=True & psi >= 0
    layer_mod = DendriticLayer(
        d_in=10, d_out=6, num_branches=2, branch_fan_in=6, use_dale_ei=True, use_tripartite_mod=True
    )
    with torch.no_grad():
        layer_mod.W_mod.fill_(-5.0)  # Adversarial opposite-sign values must be Dale-clamped for excitatory synapses
    x_pos = torch.ones(2, 10)
    st_no_psi = layer_mod.forward_basal(x_pos, astro_psi=torch.zeros(2, 2))
    st_pos_psi = layer_mod.forward_basal(x_pos, astro_psi=torch.ones(2, 2))
    # For inhibitory columns (sign -1), negative W_mod adds negative a_mod; for excitatory (sign +1), clamped to 0!
    assert torch.all(st_pos_psi.a <= st_no_psi.a + 1e-6)


def test_compact_sparse_memory_and_batched_dserine_logic_gate_switching() -> None:
    """Verify compact sparse memory (0.5x DenseMLP) AND irreducible Pillar 1 x Pillar 2 synergy (XOR <-> OR in eval())."""
    # 1. Compact sparse weight storage audit (eliminates 17x dense mask overhead)
    d_in, d_out, k_b, fan_in = 64, 64, 4, 8
    sparse_layer = DendriticLayer(d_in=d_in, d_out=d_out, num_branches=k_b, branch_fan_in=fan_in, use_soma_bias=False)
    dense_mlp_weights = d_in * d_out
    assert sparse_layer.W.shape == (d_out, k_b, fan_in)
    assert sparse_layer.W.numel() == dense_mlp_weights // 2  # Exactly 0.5x DenseMLP!

    # 2. Irreducible Pillar 1 x Pillar 2 Synergy:
    # Train a SINGLE 3-parameter dCaAP branch on XOR at resting astrocyte baseline (psi = 0).
    # Then couple it to a live `ExcitableAstrocyteSyncytium` in `eval()` with D-serine threshold shift `beta_theta=1.0`.
    # With ZERO weight changes: resting Ca2+ -> 100% XOR; astrocyte Ca2+ burst -> 100% OR; post-refractory -> 100% XOR!
    x_bool = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_xor = torch.tensor([[-0.65], [0.65], [0.65], [-0.65]])
    y_or = torch.tensor([[-1.0], [1.0], [1.0], [1.0]])

    torch.manual_seed(7)
    unit = DendriticNMDAUnit(
        d_in=2,
        num_branches=1,
        theta_d=1.0,
        beta_theta=1.1,
        alpha_tail=0.05,
        sigma_ei=0.25,
        use_branch_bias=False,
        use_soma_bias=True,
        use_dale_ei=True,
        excitatory_frac=1.0,
    )
    with torch.no_grad():
        for _ in range(1200):
            st = unit.forward_basal(x_bool)
            unit.local_branch_update(x_bool, st, y_xor - st.r_basal, lr=0.4)

    sync = ExcitableAstrocyteSyncytium(num_astrocytes=1, topology="line")
    unit.eval()
    sync.eval()

    with torch.no_grad():
        # Phase 1 (Resting astrocyte, psi = 0): Fixed 3-param branch computes 100% XOR
        st_rest = sync.reset_state(batch_size=1)
        psi_rest = st_rest.mod_gain.expand(4, 1)
        pred_rest = torch.where(unit(x_bool, astro_psi=psi_rest) >= 0.0, 1.0, -1.0)
        assert float((pred_rest == torch.sign(y_xor)).float().mean().item()) == 1.0

        # Phase 2 (Suprathreshold context burst drives excitable Ca2+ wave in eval()):
        # Same FIXED weights flip dynamically to 100% OR via D-serine theta_eff shift!
        for _ in range(25):
            st_burst = sync.step(torch.tensor([[0.95]]))
        psi_burst = st_burst.mod_gain.expand(4, 1)
        assert float(psi_burst[0, 0].item()) > 0.80
        pred_burst = torch.where(unit(x_bool, astro_psi=psi_burst) >= 0.0, 1.0, -1.0)
        assert float((pred_burst == y_or).float().mean().item()) == 1.0

        # Phase 3 (Refractory recovery back to baseline in eval()): flips cleanly back to 100% XOR!
        for _ in range(250):
            st_rec = sync.step(torch.tensor([[0.0]]))
        psi_rec = st_rec.mod_gain.expand(4, 1)
        pred_rec = torch.where(unit(x_bool, astro_psi=psi_rec) >= 0.0, 1.0, -1.0)
        assert float((pred_rec == torch.sign(y_xor)).float().mean().item()) == 1.0
