"""Verification Suite for Minimal Self-Calibrating TDAN Core (`src/tdan/core.py`).

Enforces:
1. Public API minimalism: `TDANCore.__init__` exposes strictly `<= 5` positional/default user
   hyperparameters (`dims, lr, num_branches, num_astrocytes, seed`) with zero per-dataset knobs.
2. Exact `float64` (`atol <= 1e-10`) differential parity for ALL three core operators:
   - `SelfCalibratingAstrocyte` (dissipative `-kappa * c @ L` Cx43 wave propagation, strict resting
     linear monostability & perturbation decay at `u = 0`, convex CFL `<= 1.0`, and `10x`
     homeostatic scale invariance in the `u >> sigma_0` operating regime).
   - `MinimalDendriticLayer` (Gidon 2020 resonant dCaAP + Polsky 2004 NMDA + `(g_mod, b_mod)` +
     E/I divisive norm & QuadraticDivisiveSoftWTA).
   - `TDANCore.learn_step_masked` (exact 3-factor eligibility traces, Benna-Fusi metaplasticity,
     Turrigiano homeostasis, Kolen-Pollack feedback, exact `0.0` drift across ALL buffers including
     `u_homeo` on all-False masks, and unbiased partial-mask `u_homeo` update).
3. Qualitative Bio-AI micro-lab gates:
   - Single dendritic neuron solves XOR (`acc == 1.0`)
   - Context-Reversal (`B1`, sign flip via branch gain/excitability modulation without `W_mod`)
   - 4-layer stack (`3` hidden + `1` readout) converges `>= 90%` locally with positive KP alignment
     and `0.0%` dormant branches.
4. `TDANCoreGraphRunner` CUDA Graph `atol <= 1e-5` parity, `data_ptr()` invariance, and
   `capture_count == 1` across repeated `reset_state(..., reset_traces=True)` calls.
"""

from __future__ import annotations

import copy
import inspect
import math

import torch

from src.tdan.core import (
    MinimalDendriticLayer,
    SelfCalibratingAstrocyte,
    TDANCore,
    TDANCoreGraphRunner,
)


def test_core_public_api_has_at_most_five_user_hyperparameters() -> None:
    sig = inspect.signature(TDANCore.__init__)
    user_params = [
        p.name
        for p in sig.parameters.values()
        if p.name != "self" and p.kind != inspect.Parameter.KEYWORD_ONLY
    ]
    assert user_params == ["dims", "lr", "num_branches", "num_astrocytes", "seed"], (
        f"TDANCore must expose strictly the 5 universal user hyperparameters, got {user_params}"
    )


def test_self_calibrating_astrocyte_float64_monostability_cfl_wave_and_scale_invariance() -> None:
    astro = SelfCalibratingAstrocyte(num_astrocytes=6).to(dtype=torch.float64)
    astro.reset_state(batch_size=2, dtype=torch.float64)

    # 1. Exact convex CFL <= 1.0 and resting monostability bound across ALL astrocytes
    cfl = 0.15 * (astro.k_inact_vec + astro.k_rec_vec)
    assert float(cfl.max()) <= 1.0, f"Refractory CFL violated: {cfl.tolist()}"
    s0_check = torch.sigmoid(-astro.g_vec * astro.theta_vec)
    eig0 = astro.gamma_vec * astro.g_vec * s0_check - 0.20
    assert float(eig0.max()) < 0.0, f"Resting state (0,0) linearly unstable: eig0={eig0.tolist()}"

    # 2. Exact fixed point at u=0, c=0 AND strict decay of small perturbation c=1e-3 at u=0
    c_zero = torch.zeros((2, 6), dtype=torch.float64)
    r_zero = torch.zeros((2, 6), dtype=torch.float64)
    u_zero = torch.zeros((2, 6), dtype=torch.float64)
    c_n, r_n, _ = astro.step_functional(c_zero, r_zero, u_zero)
    assert float(c_n.abs().max()) == 0.0
    assert float(r_n.abs().max()) == 0.0

    c_pert = torch.full((1, 6), 1e-3, dtype=torch.float64)
    r_pert = torch.zeros((1, 6), dtype=torch.float64)
    for _ in range(120):
        c_pert, r_pert, _ = astro.step_functional(c_pert, r_pert, torch.zeros((1, 6), dtype=torch.float64))
    assert float(c_pert.max()) < 2e-4, f"Small perturbation failed to decay to rest: {c_pert.tolist()}"

    # 3. Exact float64 differential match vs reference equations (with dissipative -kappa * c @ L!)
    gen = torch.Generator().manual_seed(42)
    c_in = torch.rand((2, 6), generator=gen, dtype=torch.float64) * 0.6
    r_in = torch.rand((2, 6), generator=gen, dtype=torch.float64) * 0.5
    u_raw = torch.rand((2, 6), generator=gen, dtype=torch.float64) * 1.2
    u_tilde = astro.calibrate_drive(u_raw, update_homeo=False)
    c_out, r_out, psi_out = astro.step_functional(c_in, r_in, u_tilde)

    th = astro.theta_vec.to(torch.float64).unsqueeze(0)
    gv = astro.g_vec.to(torch.float64).unsqueeze(0)
    gam = astro.gamma_vec.to(torch.float64).unsqueeze(0)
    s0 = torch.sigmoid(-gv * th)
    inv_sp = 1.0 / torch.clamp(1.0 - s0, min=1e-12)
    kr = astro.k_rec_vec.to(torch.float64).unsqueeze(0)
    ki = astro.k_inact_vec.to(torch.float64).unsqueeze(0)
    lap = astro.laplacian.to(torch.float64)

    cicr = (1.0 - r_in) * torch.clamp((torch.sigmoid(gv * (u_tilde + gam * c_in - th)) - s0) * inv_sp, min=0.0)
    serca = (0.55 * c_in * c_in) / (0.25 * 0.25 + c_in * c_in)
    leak = 0.20 * c_in
    diff = c_in @ lap
    c_ref = torch.clamp(c_in + 0.15 * (cicr - serca - leak - 0.20 * diff), 0.0, 1.0)
    r_ref = torch.clamp(r_in + 0.15 * (ki * c_in * (1.0 - r_in) - kr * r_in), 0.0, 1.0)
    psi_ref = torch.tanh(2.0 * (c_ref - 0.10))

    assert float((c_out - c_ref).abs().max()) <= 1e-12
    assert float((r_out - r_ref).abs().max()) <= 1e-12
    assert float((psi_out - psi_ref).abs().max()) <= 1e-12

    # 4. Dissipative Cx43 wave propagation: stimulating node 0 propagates positive Ca to neighbors 1 & 2
    c_w = torch.zeros((1, 6), dtype=torch.float64)
    r_w = torch.zeros((1, 6), dtype=torch.float64)
    hist = []
    for t in range(60):
        u_w = torch.zeros((1, 6), dtype=torch.float64)
        if t < 15:
            u_w[0, 0] = 2.0
        c_w, r_w, _ = astro.step_functional(c_w, r_w, u_w)
        hist.append(c_w[0].clone())
    hist_t = torch.stack(hist, dim=0)  # [T, 6]
    assert float(hist_t[:, 1].max()) > 0.05, f"Cx43 diffusion failed to recruit neighbor 1: max={float(hist_t[:, 1].max())}"
    assert int(hist_t[:, 0].argmax()) < int(hist_t[:, 1].argmax()) < int(hist_t[:, 2].argmax())

    # 5. Homeostatic scale invariance across 10x input scale shift (0.5x vs 5.0x, u >> sigma_0)
    base_sig = 0.4 + 0.3 * torch.sin(torch.linspace(0.0, 12.0 * math.pi, 400, dtype=torch.float64))
    steady_ca = []
    for scale in (0.5, 5.0):
        a_sc = SelfCalibratingAstrocyte(num_astrocytes=6).to(dtype=torch.float64)
        a_sc.train()
        a_sc.reset_state(batch_size=1, dtype=torch.float64)
        ca_vals = []
        for t in range(400):
            u_t = (base_sig[t] * scale).view(1, 1).expand(1, 6)
            ca_t, _ = a_sc.step(u_t, update_homeo=True)
            if t >= 300:
                ca_vals.append(float(ca_t.mean()))
        steady_ca.append(sum(ca_vals) / len(ca_vals))
    assert abs(steady_ca[0] - steady_ca[1]) < 0.15, f"Homeostatic calibration failed: {steady_ca}"


def test_core_dendrite_and_learning_float64_differential_reference() -> None:
    """Exact float64 (`atol <= 1e-10`) differential check of `MinimalDendriticLayer` and `TDANCore.learn_step_masked`."""
    net = TDANCore(dims=[6, 4, 3], lr=0.03, num_branches=4, num_astrocytes=4, seed=13).to(dtype=torch.float64)
    net.train()
    net.reset_state(batch_size=2, reset_traces=True, dtype=torch.float64)
    # Seed non-zero astrocyte ca and mod parameters so every branch term is exercised
    for lyr in net.layers:
        lyr.astrocyte.ca.fill_(0.45)
        with torch.no_grad():
            lyr.g_mod.fill_(0.35)
            lyr.b_mod.fill_(-0.20)

    gen = torch.Generator().manual_seed(77)
    x = torch.randn((2, 6), generator=gen, dtype=torch.float64)
    y = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)

    # Snapshot pre-step parameters & feedback for exact reference computation
    w0 = [lyr.W.detach().clone() for lyr in net.layers]
    bb0 = [lyr.b_branch.detach().clone() for lyr in net.layers]
    bs0 = [lyr.b_soma.detach().clone() for lyr in net.layers]
    gm0 = [lyr.g_mod.detach().clone() for lyr in net.layers]
    bm0 = [lyr.b_mod.detach().clone() for lyr in net.layers]
    fb0 = [net._get_feedback(i).clone() for i in range(len(net.layers))]

    # Manual reference forward pass (update_astrocytes=False isolates dendritic + 3-factor math cleanly)
    h_ref = x
    ref_sts = []
    for idx, lyr in enumerate(net.layers):
        psi = lyr.current_psi_hk(2, x.device, x.dtype)
        a_pre = (h_ref.unsqueeze(1).unsqueeze(2) * w0[idx].unsqueeze(0)).sum(dim=-1)
        th_half = torch.tanh(0.5 * gm0[idx].unsqueeze(0) * psi)
        gain = 1.0 + 2.0 * th_half
        z = gain * a_pre + bb0[idx].unsqueeze(0) + bm0[idx].unsqueeze(0) * psi
        u = z / 1.60
        u2 = u * u
        th = torch.tanh(u)
        s_inv = 1.0 / (1.0 + u2)
        nmda_f = 1.0 - 0.50 * s_inv
        d_nmda = th * nmda_f
        dp_nmda = ((1.0 - th * th) * nmda_f + 1.0 * u * th * s_inv * s_inv) / 1.60
        u4 = u2 * u2
        env = torch.exp(torch.clamp(0.25 * (1.0 - u4), min=-60.0))
        d_dcaap = u * env + 0.05 * th
        dp_dcaap = ((1.0 - u4) * env + 0.05 * (1.0 - th * th)) / 1.60
        d_act = torch.where(lyr.monotone_mask, d_nmda, d_dcaap)
        d_pr = torch.where(lyr.monotone_mask, dp_nmda, dp_dcaap)
        v_s = d_act.sum(dim=-1) * (1.0 / math.sqrt(4.0)) + bs0[idx].unsqueeze(0)
        if idx == 1:
            sv = torch.sqrt(v_s * v_s + 0.25)
            vp = torch.where(v_s >= 0.0, 0.5 * (v_s + sv), (0.5 * 0.25) / (sv - v_s))
            vsq = vp * vp
            out_r = vsq / (0.25 * 0.25 + vsq.sum(dim=-1, keepdim=True))
        else:
            rms = torch.sqrt((v_s * v_s).mean(dim=-1, keepdim=True) + 1e-6)
            out_r = v_s / (0.25 + rms)
        ref_sts.append((h_ref, a_pre, psi, th_half, gain, d_pr, v_s, out_r))
        h_ref = out_r

    # Manual reference local errors & single-step update
    sv_last = torch.sqrt(ref_sts[1][6] ** 2 + 0.25)
    dv1 = (2.0 / sv_last) * (y - ref_sts[1][7])
    da1 = dv1.unsqueeze(-1) * ref_sts[1][5] * (1.0 / math.sqrt(4.0))
    u_ap0 = ((da1 * ref_sts[1][4]).unsqueeze(-1) * fb0[1].unsqueeze(0)).sum(dim=(1, 2))
    vp0 = ref_sts[0][6]
    rms0 = torch.sqrt((vp0 * vp0).mean(dim=-1, keepdim=True) + 1e-6)
    den0 = 0.25 + rms0
    dloc0 = (1.0 + 1.25 * vp0.abs()) * torch.tanh(u_ap0)
    q0 = (dloc0 * vp0) / (den0 * den0 * rms0)
    dv0 = (dloc0 / den0) - vp0 * q0.mean(dim=-1, keepdim=True)
    da0 = dv0.unsqueeze(-1) * ref_sts[0][5] * (1.0 / math.sqrt(4.0))

    out_actual = net.learn_step_masked(x, y, valid_mask=None, update_astrocytes=False)
    assert float((out_actual - ref_sts[1][7]).abs().max()) <= 1e-12

    for idx, (dv, da) in enumerate(((dv0, da0), (dv1, da1))):
        h_in, a_pre, psi, th_h, gain, _, _, _ = ref_sts[idx]
        gw = ((da * gain).unsqueeze(-1) * h_in.unsqueeze(1).unsqueeze(2)).mean(dim=0)
        p_st = 1.0 - 0.70 * 0.45
        w_ref = w0[idx] + 0.03 * p_st * (
            gw / (1.0 + w0[idx] ** 2) - 0.005 * ((w0[idx] ** 2).sum(dim=-1, keepdim=True) - 1.60 * 1.60) * w0[idx]
        )
        fb_ref = fb0[idx] + 0.03 * p_st * (gw - 0.04 * fb0[idx])
        dg = (da * (1.0 - th_h * th_h) * psi * a_pre).mean(dim=0)
        gm_ref = gm0[idx] + 0.09 * (dg / (1.0 + gm0[idx] ** 2) - 0.01 * gm0[idx])
        assert float((net.layers[idx].W.detach() - w_ref).abs().max()) <= 1e-10
        assert float((net._get_feedback(idx) - fb_ref).abs().max()) <= 1e-10
        assert float((net.layers[idx].g_mod.detach() - gm_ref).abs().max()) <= 1e-10


def test_core_empty_and_partial_mask_zero_drift_and_memory_budget() -> None:
    net = TDANCore(dims=[12, 16, 4], lr=0.02, num_branches=4, num_astrocytes=6, seed=7).to(dtype=torch.float64)
    net.train()
    net.reset_state(batch_size=4, reset_traces=True, dtype=torch.float64)

    x = torch.randn((4, 12), dtype=torch.float64)
    y = torch.eye(4, dtype=torch.float64)
    net.learn_step_masked(x, y, valid_mask=torch.ones(4, dtype=torch.bool))

    # Snapshot EVERY learnable parameter, feedback, trace, and astrocyte buffer (including u_homeo & ref!)
    w_before = [p.detach().clone() for p in net.parameters()]
    fb_before = [net._get_feedback(i).clone() for i in range(len(net.layers))]
    tr_before = [
        (t.e_w.clone(), t.e_b_branch.clone(), t.e_b_soma.clone(), t.e_g_mod.clone(), t.e_b_mod.clone())
        for t in net.traces
    ]
    astro_before = [
        (lyr.astrocyte.ca.clone(), lyr.astrocyte.ref.clone(), lyr.astrocyte.u_homeo.clone()) for lyr in net.layers
    ]

    # 1. All-False mask must produce EXACT 0.0 change across EVERY state buffer (including u_homeo!)
    net.learn_step_masked(x * 3.0, y, valid_mask=torch.zeros(4, dtype=torch.bool))
    for p0, p1 in zip(w_before, net.parameters()):
        assert float((p1.detach() - p0).abs().max()) == 0.0
    for f0, i in zip(fb_before, range(len(net.layers))):
        assert float((net._get_feedback(i) - f0).abs().max()) == 0.0
    for t0, tr in zip(tr_before, net.traces):
        for a, b in zip(t0, (tr.e_w, tr.e_b_branch, tr.e_b_soma, tr.e_g_mod, tr.e_b_mod)):
            assert float((b - a).abs().max()) == 0.0
    for (c0, r0, u0), lyr in zip(astro_before, net.layers):
        assert float((lyr.astrocyte.ca - c0).abs().max()) == 0.0
        assert float((lyr.astrocyte.ref - r0).abs().max()) == 0.0
        assert float((lyr.astrocyte.u_homeo - u0).abs().max()) == 0.0

    # 2. Partial mask: padded invalid rows must NEVER contaminate u_homeo or parameters
    net_full = copy.deepcopy(net)
    net_pad = copy.deepcopy(net)
    net_full.reset_state(batch_size=2, reset_traces=True, dtype=torch.float64)
    net_pad.reset_state(batch_size=4, reset_traces=True, dtype=torch.float64)
    x_pad = torch.cat([x[:2], torch.full((2, 12), 99.0, dtype=torch.float64)], dim=0)
    y_pad = torch.cat([y[:2], torch.zeros((2, 4), dtype=torch.float64)], dim=0)
    m_pad = torch.tensor([True, True, False, False], dtype=torch.bool)
    net_full.learn_step_masked(x[:2], y[:2], valid_mask=torch.ones(2, dtype=torch.bool))
    net_pad.learn_step_masked(x_pad, y_pad, valid_mask=m_pad)
    for l_f, l_p in zip(net_full.layers, net_pad.layers):
        assert float((l_f.astrocyte.u_homeo - l_p.astrocyte.u_homeo).abs().max()) <= 1e-12
        assert float((l_f.W.detach() - l_p.W.detach()).abs().max()) <= 1e-12

    # 3. Verify memory audit: trace_kb == param_kb (strictly less than AdamW's 2x)
    audit = net.memory_audit(batch_size=4)
    assert abs(audit["trace_kb"] - audit["param_kb"]) <= 1e-9
    assert audit["astrocyte_kb"] < 1.0


def test_core_micro_labs_single_neuron_xor_and_deep_four_layer_convergence() -> None:
    # 1. Single dendritic neuron (dims=[2, 1]) solves XOR with zero Backprop/AdamW
    xor_x = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=torch.float32)
    xor_y = torch.tensor([[-0.8], [0.8], [0.8], [-0.8]], dtype=torch.float32)
    neuron = TDANCore(dims=[2, 1], lr=0.05, num_branches=4, num_astrocytes=4, seed=3)
    neuron.train()
    neuron.reset_state(batch_size=4, reset_traces=True)
    for _ in range(300):
        neuron.learn_step(xor_x, xor_y, update_astrocytes=False)
    neuron.eval()
    pred, _ = neuron.forward_step(xor_x, update_astrocytes=False)
    xor_acc = float(((pred > 0.0) == (xor_y > 0.0)).float().mean())
    assert xor_acc == 1.0, f"Single dendritic neuron failed XOR: acc={xor_acc}, pred={pred.view(-1).tolist()}"

    # 2. Deep 4-layer stack (3 hidden + 1 readout) converges locally with positive KP alignment
    gen = torch.Generator().manual_seed(19)
    n_cls, d_in = 5, 20
    centers = torch.randn((n_cls, d_in), generator=gen) * 1.4
    xs = torch.cat([centers[c].unsqueeze(0) + 0.35 * torch.randn((24, d_in), generator=gen) for c in range(n_cls)], dim=0)
    ys = torch.cat([torch.full((24,), c, dtype=torch.long) for c in range(n_cls)], dim=0)
    y_oh = torch.zeros((xs.shape[0], n_cls))
    y_oh.scatter_(1, ys.unsqueeze(-1), 1.0)

    deep = TDANCore(dims=[d_in, 28, 24, 20, n_cls], lr=0.03, num_branches=4, num_astrocytes=6, seed=11)
    cos_before = [
        float(
            (deep.layers[i].W.detach() * deep._get_feedback(i)).sum()
            / (deep.layers[i].W.detach().norm() * deep._get_feedback(i).norm() + 1e-8)
        )
        for i in range(1, len(deep.layers))
    ]

    deep.train()
    deep.reset_state(batch_size=30, reset_traces=True)
    for _ in range(80):
        perm = torch.randperm(xs.shape[0], generator=gen)
        for s0 in range(0, xs.shape[0], 30):
            sl = perm[s0 : s0 + 30]
            deep.learn_step(xs[sl], y_oh[sl], update_astrocytes=True)

    deep.eval()
    deep.reset_state(batch_size=xs.shape[0], reset_traces=False)
    out, sts = deep.forward_step(xs, update_astrocytes=True)
    acc = float((out.argmax(dim=-1) == ys).float().mean())
    assert acc >= 0.90, f"Deep 4-layer TDANCore failed to converge: acc={acc:.4f}"

    for i, st in enumerate(sts):
        dorm = float((st.d_prime.abs().mean(dim=0) < 0.05).float().mean())
        assert dorm == 0.0, f"Layer {i} has dormant branches: {dorm:.3f}"

    for k, i in enumerate(range(1, len(deep.layers))):
        cos_after = float(
            (deep.layers[i].W.detach() * deep._get_feedback(i)).sum()
            / (deep.layers[i].W.detach().norm() * deep._get_feedback(i).norm() + 1e-8)
        )
        assert cos_after > cos_before[k] and cos_after > 0.0, (
            f"Layer {i} KP alignment failed: before={cos_before[k]:.4f}, after={cos_after:.4f}"
        )


def test_core_context_reversal_with_branch_gain_modulation_no_w_mod() -> None:
    """Verify branch-level `(g_mod, b_mod)` alone solves Context-Reversal without `W_mod`."""
    x_pat = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=torch.float32)
    y_a = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]], dtype=torch.float32)
    y_b = 1.0 - y_a

    net = TDANCore(dims=[2, 12, 2], lr=0.04, num_branches=4, num_astrocytes=4, seed=5)
    net.train()
    for _ in range(180):
        net.reset_state(batch_size=4, reset_traces=True)
        for _ in range(4):
            net.learn_step(x_pat, y_a, update_astrocytes=True, context_drive=torch.zeros(4))
        net.reset_state(batch_size=4, reset_traces=True)
        for _ in range(6):
            net.learn_step(x_pat, y_b, update_astrocytes=True, context_drive=torch.full((4,), 1.5))

    net.eval()
    net.reset_state(batch_size=4, reset_traces=False)
    for _ in range(4):
        out_a, _ = net.forward_step(x_pat, update_astrocytes=True, context_drive=torch.zeros(4))
    acc_a = float((out_a.argmax(dim=-1) == y_a.argmax(dim=-1)).float().mean())

    net.reset_state(batch_size=4, reset_traces=False)
    for _ in range(6):
        out_b, _ = net.forward_step(x_pat, update_astrocytes=True, context_drive=torch.full((4,), 1.5))
    acc_b = float((out_b.argmax(dim=-1) == y_b.argmax(dim=-1)).float().mean())

    assert acc_a == 1.0 and acc_b == 1.0, (
        f"Branch-gain (g_mod, b_mod) failed Context-Reversal without W_mod: acc_a={acc_a}, acc_b={acc_b}"
    )


def test_core_minimal_dendritic_layer_no_w_mod_buffer() -> None:
    lyr = MinimalDendriticLayer(d_in=16, d_out=8, num_branches=4, num_astrocytes=6)
    assert not hasattr(lyr, "W_mod"), "W_mod must be eliminated from MinimalDendriticLayer"
    assert not hasattr(lyr.astrocyte, "micro"), "3rd astrocyte micro state must be eliminated"


def test_core_cuda_graph_parity_and_single_capture_across_resets() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net_eager = TDANCore(dims=[16, 24, 5], lr=0.02, num_branches=4, num_astrocytes=6, seed=9).to(dev)
    net_graph = copy.deepcopy(net_eager)
    runner = TDANCoreGraphRunner(net_graph, use_cuda_graph=True)

    gen = torch.Generator(device=dev).manual_seed(123)
    net_eager.train()
    net_graph.train()
    net_eager.reset_state(batch_size=8, reset_traces=True, device=dev)
    net_graph.reset_state(batch_size=8, reset_traces=True, device=dev)
    ptrs_init = runner._ptrs()

    for step in range(25):
        if step in (8, 16):
            net_eager.reset_state(batch_size=8, reset_traces=True, device=dev)
            net_graph.reset_state(batch_size=8, reset_traces=True, device=dev)
            assert runner._ptrs() == ptrs_init, "reset_state(reset_traces=True) reallocated buffers!"
        x = torch.randn((8, 16), generator=gen, device=dev)
        y = torch.zeros((8, 5), device=dev)
        y.scatter_(1, torch.randint(0, 5, (8, 1), generator=gen, device=dev), 1.0)
        m = torch.ones((8,), device=dev, dtype=torch.bool)
        if step % 7 == 0:
            m[5:] = False
        o_e = net_eager.learn_step_masked(x, y, valid_mask=m)
        o_g = runner.step_train(x, y, valid_mask=m)
        assert float((o_e - o_g).abs().max()) <= 1e-5

    if runner.cuda_graph_enabled:
        assert runner.capture_count == 1, f"Expected single CUDA Graph capture, got {runner.capture_count}"

    for p_e, p_g in zip(net_eager.parameters(), net_graph.parameters()):
        assert float((p_e.detach() - p_g.detach()).abs().max()) <= 1e-5
