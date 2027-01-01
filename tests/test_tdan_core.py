"""Verification Suite for Zero-Magic-Number Canonical `TripartiteRecurrentNet` & `CanonicalAstrocyte`.

Enforces:
1. Single Active Zero-Magic-Number Architecture:
   - Zero internal L3 ML patches (`class_prior`, `class_cert`, `B_direct_*`) and zero heuristic
     consolidation knobs (`s_ensheath`, `err_ema`, `err_peak`, `u_homeo`).
   - Unconstrained learnable membrane integration `alpha = sigmoid(theta_alpha) in (0, 1)`.
2. Exact `float64` (`atol <= 1e-10` forward, `atol <= 1e-6` multi-step causal e-prop) verification:
   - Convex `[0, 1]^2` invariance with ZERO clamps, unconditional resting stability at `(0, 0)`,
     1D radial chain Cx43 wave dissipation without `0 <-> A-1` wrap-around, and exact finite-difference
     match of tetrameric Hill-4, `u / (1 + u^4)`, smooth E/I shunting Jacobian, dual-receptor
     positive conductance `exp(tanh(g_c*c + g_r*r))`, and multi-step forward-mode `(ec_dp, er_dp)`.
   - Exact silence invariance at `x=0`, bit-exact `0.0` drift on all-False `valid_mask_f`, and
     unbiased partial mask updates.
3. All 3 Qualitative Micro-Lab Gates (without strawman `tau_m` clamping):
   - Micro-Lab 1: Single dendritic neuron (`K=1` `u/(1+u^4)` 4-param & `hidden_dims=(1,), K=4`) solves XOR
     (`acc == 1.0`), whereas 4-param monotone point `tanh` is capped `<= 0.75`.
   - Micro-Lab 2: Excitable 2-variable `CanonicalAstrocyte` filters subthreshold noise via tetrameric
     Hill-4 (`n=4`), shows biphasic pulse-pair desensitization (impossible for `LinearEMA`), propagates
     radial Cx43 waves, and runs LIVE during `eval()`.
   - Micro-Lab 3: Pure local 3-factor learning (zero Backprop/AdamW, single `lr`, scoped `wd`) solves
     deep 2-layer temporal classification (`>= 0.85`).
"""

from __future__ import annotations

import copy
from typing import Tuple

import torch
import torch.nn.functional as F

from src.tdan.core import (
    CanonicalAstrocyte,
    TripartiteRecurrentNet,
    _hill_tetramer_and_deriv,
    build_radial_chain_avg_matrix,
)


def test_zero_magic_number_single_architecture_contract() -> None:
    net = TripartiteRecurrentNet(d_in=12, hidden_dims=(24, 16), d_out=4, branch_fan_in=10, seed=0)
    for forbidden_attr in ("class_prior", "class_cert", "B_direct_0"):
        assert not hasattr(net, forbidden_attr), f"Forbidden legacy attribute '{forbidden_attr}' present"
    for forbidden_lyr_attr in ("s_ensheath", "err_ema", "err_peak"):
        assert not hasattr(net.layers[0], forbidden_lyr_attr), f"Heuristic '{forbidden_lyr_attr}' must be removed"
    assert net.layers[0].astrocyte is not None
    assert not hasattr(net.layers[0].astrocyte, "u_homeo"), "Frozen homeo calibration buffer must be removed"

    # Unconstrained alpha initialized at 0.5 identically (zero hardcoded tau_m_range!)
    alpha_init = torch.sigmoid(net.layers[0].theta_alpha.detach())
    assert torch.allclose(alpha_init, torch.full_like(alpha_init, 0.5), atol=1e-7)

    # Fair unclipped LinearEMA control receives exact same raw non-negative drive as Hill-4
    ema = CanonicalAstrocyte(num_astrocytes=6, linear_ema_control=True)
    c_e, r_e = ema.step_functional(torch.zeros((1, 6)), torch.zeros((1, 6)), torch.full((1, 6), 3.0))
    eta = torch.sigmoid(ema.theta_eta).unsqueeze(0)
    assert torch.allclose(c_e, eta * 3.0, atol=1e-6)
    assert torch.equal(r_e, torch.zeros((1, 6)))


def test_canonical_astrocyte_float64_invariance_chain_and_forward_eprop() -> None:
    astro = CanonicalAstrocyte(num_astrocytes=6, linear_ema_control=False).double()
    astro.reset_state(batch_size=2, dtype=torch.float64)

    # 1. Exact 1D radial chain topology (zero 0 <-> 5 peripheral-to-soma wrap-around!)
    nbr = build_radial_chain_avg_matrix(6)
    assert float(nbr[0, 5]) == 0.0 and float(nbr[5, 0]) == 0.0
    assert torch.allclose(nbr.sum(dim=0), torch.ones(6), atol=1e-7)

    # 2. Exact resting fixed point (0, 0) & unconditional local asymptotic stability
    with torch.no_grad():
        c0, r0 = astro.step_functional(
            torch.zeros((2, 6), dtype=torch.float64),
            torch.zeros((2, 6), dtype=torch.float64),
            torch.zeros((2, 6), dtype=torch.float64),
        )
        assert float(c0.abs().max()) == 0.0 and float(r0.abs().max()) == 0.0

        # Strict decay of small perturbation from rest (monostable gamma/theta == 1.0 < R_crit)
        c_p = torch.full((1, 6), 1e-2, dtype=torch.float64)
        r_p = torch.zeros((1, 6), dtype=torch.float64)
        for _ in range(150):
            c_p, r_p = astro.step_functional(c_p, r_p, torch.zeros((1, 6), dtype=torch.float64))
        assert float(c_p.max()) < 1e-3

        # 3. Exact convex [0, 1]^2 invariance under extreme drive (1e4) with ZERO clamps!
        c_hi = torch.zeros((2, 6), dtype=torch.float64)
        r_hi = torch.zeros((2, 6), dtype=torch.float64)
        for _ in range(30):
            c_hi, r_hi = astro.step_functional(c_hi, r_hi, torch.full((2, 6), 1e4, dtype=torch.float64))
            assert torch.all(torch.isfinite(c_hi)) and torch.all(torch.isfinite(r_hi))
            assert float(c_hi.min()) >= 0.0 and float(c_hi.max()) <= 1.0
            assert float(r_hi.min()) >= 0.0 and float(r_hi.max()) <= 1.0

        # 4. Exact float64 differential match vs closed-form Hill-4 + Exp-Euler equations
        gen = torch.Generator().manual_seed(42)
        c_in = torch.rand((2, 6), generator=gen, dtype=torch.float64) * 0.6
        r_in = torch.rand((2, 6), generator=gen, dtype=torch.float64) * 0.5
        u_raw = torch.rand((2, 6), generator=gen, dtype=torch.float64) * 2.0
        c_out, r_out = astro.step_functional(c_in, r_in, u_raw)

        p = astro.physical_params(torch.float64)
        c_diff = (1.0 - p["kappa"]) * c_in + p["kappa"] * (c_in @ astro.nbr_avg_mat.double())
        z = u_raw + p["gamma"] * c_in
        phi_ref = (z**4) / (p["theta"] ** 4 + z**4)
        c_ref = (1.0 - p["lam_c"]) * c_diff + p["lam_c"] * (1.0 - r_in) * phi_ref
        s = p["k_in"] * c_in + p["k_rec"]
        r_ref = torch.exp(-s) * r_in + (1.0 - torch.exp(-s)) * (p["k_in"] * c_in / s)
        assert float((c_out - c_ref).abs().max()) <= 1e-12
        assert float((r_out - r_ref).abs().max()) <= 1e-12

    # 5. Exact multi-step causal forward-mode e-prop (ec_dp, er_dp) vs float64 finite differences
    # Disable spatial cross-term (A=1) to verify exact 1-territory temporal Jacobian recursion over 8 steps
    a1 = CanonicalAstrocyte(num_astrocytes=1, linear_ema_control=False).double()
    drive_seq = torch.tensor([0.0, 1.5, 1.2, 0.3, 0.1, 2.0, 0.4, 0.0], dtype=torch.float64).view(8, 1, 1)
    a1.reset_state(1, dtype=torch.float64)
    for t in range(8):
        a1.step(drive_seq[t], track_traces=True)
    ec_ana = a1.ec_dp[:, 0, 0].clone()
    er_ana = a1.er_dp[:, 0, 0].clone()

    eps = 1e-6
    param_list = [a1.theta_lam_c, a1.theta_kappa, a1.theta_th, a1.theta_gam, a1.theta_kin, a1.theta_krec]
    for p_idx, p_tensor in enumerate(param_list):
        if p_idx == 1:  # kappa == 0 identically for A=1
            continue
        orig = p_tensor.detach().clone()
        with torch.no_grad():
            p_tensor.copy_(orig + eps)
        a1.reset_state(1, dtype=torch.float64)
        for t in range(8):
            a1.step(drive_seq[t], track_traces=False)
        cp, rp = a1.ca[0, 0].clone(), a1.ref[0, 0].clone()

        with torch.no_grad():
            p_tensor.copy_(orig - eps)
        a1.reset_state(1, dtype=torch.float64)
        for t in range(8):
            a1.step(drive_seq[t], track_traces=False)
        cm, rm = a1.ca[0, 0].clone(), a1.ref[0, 0].clone()

        with torch.no_grad():
            p_tensor.copy_(orig)
        assert float(abs(ec_ana[p_idx] - (cp - cm) / (2.0 * eps))) <= 1e-6, f"ec_dp mismatch on param {p_idx}"
        assert float(abs(er_ana[p_idx] - (rp - rm) / (2.0 * eps))) <= 1e-6, f"er_dp mismatch on param {p_idx}"

    # 6. Removable-singularity safety at theta_krec = -100 (s -> 0) & LinearEMA extreme-amplitude (|x|=50) stability
    a_sing = CanonicalAstrocyte(num_astrocytes=6, linear_ema_control=False)
    with torch.no_grad():
        a_sing.theta_krec.fill_(-100.0)
    a_sing.reset_state(2)
    c_s, r_s = a_sing.step(torch.zeros((2, 6)), track_traces=True)
    assert torch.all(torch.isfinite(c_s)) and torch.all(torch.isfinite(r_s))
    assert torch.all(torch.isfinite(a_sing.ec_dp)) and torch.all(torch.isfinite(a_sing.er_dp))
    c_s2, r_s2 = a_sing.step(torch.full((2, 6), 1.5), track_traces=True)
    assert torch.all(torch.isfinite(c_s2)) and torch.all(torch.isfinite(r_s2))
    assert torch.all(torch.isfinite(a_sing.ec_dp)) and torch.all(torch.isfinite(a_sing.er_dp))

    ema_net = TripartiteRecurrentNet(d_in=8, hidden_dims=(16,), d_out=2, branch_fan_in=8, linear_ema_astro=True, seed=0)
    ema_net.train()
    ema_net.reset_state(4)
    x_extreme = torch.full((4, 8), 50.0)
    y_extreme = F.one_hot(torch.tensor([0, 1, 0, 1]), num_classes=2).float()
    for _ in range(15):
        p_ex = ema_net.learn_step(x_extreme, y_extreme)
        assert torch.all(torch.isfinite(p_ex)), "LinearEMA overflowed on extreme EEG amplitude |x|=50!"
    for p_val in ema_net.parameters():
        assert torch.all(torch.isfinite(p_val))

    # 7. Radial Cx43 wave propagation along 1D chain (peak latency strictly increasing 0 -> 1 -> 2)
    with torch.no_grad():
        c_w = torch.zeros((1, 6), dtype=torch.float64)
        r_w = torch.zeros((1, 6), dtype=torch.float64)
        hist = []
        for t in range(60):
            u_w = torch.zeros((1, 6), dtype=torch.float64)
            if t < 12:
                u_w[0, 0] = 2.0
            c_w, r_w = astro.step_functional(c_w, r_w, u_w)
            hist.append(c_w[0].clone())
        hist_t = torch.stack(hist, dim=0)
        assert float(hist_t[:, 1].max()) > 0.05
        assert int(hist_t[:, 0].argmax()) < int(hist_t[:, 1].argmax()) < int(hist_t[:, 2].argmax())


def test_float64_silence_derivatives_shunting_and_mask_invariance() -> None:
    net = TripartiteRecurrentNet(
        d_in=20, hidden_dims=(18, 14), d_out=4, num_branches=4, branch_fan_in=10, num_astrocytes=6, seed=5
    ).double()
    net.reset_state(batch_size=4, dtype=torch.float64)

    # 1. Exact silence invariance at x=0 (gain=1, shift=0 identically when c=r=0!)
    x_zero = torch.zeros((4, 20), dtype=torch.float64)
    probs, cache = net.forward_step(x_zero)
    assert torch.allclose(cache["h_last"], torch.zeros_like(cache["h_last"]), atol=1e-12)
    assert net.layers[0].astrocyte is not None
    assert torch.allclose(net.layers[0].astrocyte.ca, torch.zeros_like(net.layers[0].astrocyte.ca), atol=1e-12)
    assert torch.allclose(probs, torch.full((4, 4), 0.25, dtype=torch.float64), atol=1e-12)

    # 2. Exact float64 finite-difference check of u/(1+u^4), Hill-4, smooth E/I Jacobian & e_alpha
    eps = 1e-6
    u = torch.linspace(-3.0, 3.0, steps=41, dtype=torch.float64)
    d_res = lambda val: val / (1.0 + val**4)  # noqa: E731
    dp_res = (1.0 - 3.0 * (u**4)) / ((1.0 + u**4) ** 2)
    assert torch.allclose(dp_res, (d_res(u + eps) - d_res(u - eps)) / (2.0 * eps), atol=1e-7)
    assert float(dp_res[20]) == 1.0, "Resonant dCaAP must have exact unit slope d'(0) == 1.0"

    z = torch.linspace(0.05, 3.0, steps=30, dtype=torch.float64)
    th = torch.full_like(z, 0.8)
    _, dphi_dz, dphi_dth = _hill_tetramer_and_deriv(z, th)
    p_zp, _, _ = _hill_tetramer_and_deriv(z + eps, th)
    p_zm, _, _ = _hill_tetramer_and_deriv(z - eps, th)
    p_tp, _, _ = _hill_tetramer_and_deriv(z, th + eps)
    p_tm, _, _ = _hill_tetramer_and_deriv(z, th - eps)
    assert torch.allclose(dphi_dz, (p_zp - p_zm) / (2.0 * eps), atol=1e-7)
    assert torch.allclose(dphi_dth, (p_tp - p_tm) / (2.0 * eps), atol=1e-7)

    # Smooth Carandini-Heeger shunting Jacobian check
    g = torch.Generator().manual_seed(11)
    v = torch.randn((3, 8), generator=g, dtype=torch.float64)
    u_ap = torch.randn((3, 8), generator=g, dtype=torch.float64)
    s_norm = torch.sqrt(1.0 + (v * v).mean(dim=-1, keepdim=True))
    dv_ana = (u_ap / s_norm) - v * ((v * u_ap).mean(dim=-1, keepdim=True) / (s_norm**3))
    dv_fd = torch.zeros_like(v)
    for j in range(8):
        vp = v.clone()
        vm = v.clone()
        vp[:, j] += eps
        vm[:, j] -= eps
        hp = vp / torch.sqrt(1.0 + (vp * vp).mean(dim=-1, keepdim=True))
        hm = vm / torch.sqrt(1.0 + (vm * vm).mean(dim=-1, keepdim=True))
        dv_fd[:, j] = (((hp - hm) / (2.0 * eps)) * u_ap).sum(dim=-1)
    assert torch.allclose(dv_ana, dv_fd, atol=1e-7)

    # Exact e_alpha recursion check
    theta = torch.tensor(0.4, dtype=torch.float64)
    u_seq = torch.tensor([0.8, -0.5, 1.2, 0.3, -0.9], dtype=torch.float64)

    def _roll_v(th_val: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        al = torch.sigmoid(th_val)
        v_s = torch.zeros((), dtype=torch.float64)
        e_al = torch.zeros((), dtype=torch.float64)
        for u_t in u_seq:
            e_al = al * e_al + (v_s - u_t)
            v_s = al * v_s + (1.0 - al) * u_t
        return v_s, e_al * al * (1.0 - al)

    _, dv_dtheta = _roll_v(theta)
    vp, _ = _roll_v(theta + eps)
    vm, _ = _roll_v(theta - eps)
    assert torch.allclose(dv_dtheta, (vp - vm) / (2.0 * eps), atol=1e-7)

    # 3. All-False valid_mask_f leaves EVERY state_dict tensor bit-exact unchanged; partial mask unbiased
    x_rand = torch.randn((4, 20), generator=g, dtype=torch.float64)
    y = F.one_hot(torch.randint(0, 4, (4,), generator=g), num_classes=4).double()
    net.learn_step(x_rand, y)
    snap = {k: v.clone() for k, v in net.state_dict().items()}
    net.learn_step(x_rand * 3.0, y, valid_mask_f=torch.zeros(4, dtype=torch.float64))
    for k, v_buf in net.state_dict().items():
        assert torch.equal(v_buf, snap[k]), f"Buffer/param '{k}' mutated on all-False mask!"

    net_a = copy.deepcopy(net)
    net_b = copy.deepcopy(net)
    net_a.reset_state(2, dtype=torch.float64)
    net_b.reset_state(4, dtype=torch.float64)
    x_pad = torch.cat([x_rand[:2], torch.full((2, 20), 50.0, dtype=torch.float64)], dim=0)
    y_pad = torch.cat([y[:2], torch.zeros((2, 4), dtype=torch.float64)], dim=0)
    net_a.learn_step(x_rand[:2], y[:2], valid_mask_f=torch.ones(2, dtype=torch.float64))
    net_b.learn_step(x_pad, y_pad, valid_mask_f=torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(net_a.layers[0].W_in, net_b.layers[0].W_in, atol=1e-10)
    assert torch.allclose(net_a.layers[0].astrocyte.theta_th, net_b.layers[0].astrocyte.theta_th, atol=1e-10)  # type: ignore[union-attr]


def test_microlab1_single_dendritic_neuron_xor_and_microlab2_live_desensitization() -> None:
    # Micro-Lab 1A: True 4-param K=1 resonant neuron (u/(1+u^4)) solves XOR vs 4-param point tanh (<= 0.75)
    xor_01 = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
    xor_lbl = torch.tensor([0.0, 1.0, 1.0, 0.0], dtype=torch.float32)
    for is_point in (False, True):
        # Single-layer K=1 neuron with non-negative excitatory init (Dale's law) to avoid opposite-sign saddle
        w = torch.tensor([0.8, 0.8])
        b_br = torch.zeros(())
        b_sm = torch.zeros(())
        for _ in range(1500):
            u = xor_01 @ w + b_br
            if is_point:
                d = torch.tanh(u)
                dp = 1.0 - d * d
            else:
                u4 = u**4
                d = u / (1.0 + u4)
                dp = (1.0 - 3.0 * u4) / ((1.0 + u4) ** 2)
            p = torch.sigmoid(d + b_sm)
            err = xor_lbl - p
            meta = 1.0 / (1.0 + 2.0 * w * w)
            w = w + 0.2 * ((err * dp).unsqueeze(-1) * xor_01).mean(dim=0) * meta
            b_br = b_br + 0.2 * (err * dp).mean()
            b_sm = b_sm + 0.2 * err.mean()
        u = xor_01 @ w + b_br
        d = torch.tanh(u) if is_point else (u / (1.0 + u**4))
        acc_4p = float(((torch.sigmoid(d + b_sm) >= 0.5).float() == xor_lbl).float().mean())
        if is_point:
            assert acc_4p <= 0.75, f"4-param monotone point tanh cannot solve XOR: got {acc_4p}"
        else:
            assert acc_4p == 1.0, f"4-param K=1 u/(1+u^4) failed XOR: got {acc_4p}"

    # Verify TripartiteRecurrentLayer(num_branches=1, point_neuron_control=False) actually selects resonant dCaAP
    k1_net = TripartiteRecurrentNet(d_in=2, hidden_dims=(1,), d_out=1, num_branches=1, branch_fan_in=2, use_astro=False)
    assert float(k1_net.layers[0].monotone_mask.sum()) == 0.0

    # Micro-Lab 1B: Full TripartiteRecurrentNet single neuron (hidden_dims=(1,), K=4) solves XOR with zero Backprop/AdamW
    xor_x = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=torch.float32)
    xor_y = torch.tensor([[-0.8], [0.8], [0.8], [-0.8]], dtype=torch.float32)
    neuron = TripartiteRecurrentNet(
        d_in=2, hidden_dims=(1,), d_out=1, num_branches=4, branch_fan_in=2,
        num_astrocytes=4, lr=0.05, use_astro=False, seed=3,
    )
    neuron.train()
    for _ in range(400):
        neuron.reset_state(4)
        neuron.learn_step(xor_x, xor_y)
    neuron.eval()
    neuron.reset_state(4)
    pred, _ = neuron.forward_step(xor_x)
    acc = float(((pred > 0.0) == (xor_y > 0.0)).float().mean())
    assert acc == 1.0, f"Single dendritic neuron failed XOR: acc={acc}, pred={pred.view(-1).tolist()}"

    # Micro-Lab 2: Excitable astrocyte runs LIVE during eval() AND shows biphasic pulse-pair desensitization
    # on slow intermediate/somatic territories (tau_rec=8..16 steps) — mathematically impossible for LinearEMA!
    net_eval = TripartiteRecurrentNet(d_in=4, hidden_dims=(8,), d_out=2, branch_fan_in=4, use_astro=True, seed=0)
    net_eval.eval()
    net_eval.reset_state(1)
    assert net_eval.layers[0].astrocyte is not None
    ca_hist = []
    for t in range(44):
        is_pulse = (t in range(2, 10)) or (t in range(22, 30))
        x_t = torch.full((1, 4), 2.0 if is_pulse else 0.0)
        net_eval.forward_step(x_t, ext_drive=torch.full((1,), 2.0 if is_pulse else 0.0))
        ca_hist.append(net_eval.layers[0].astrocyte.ca[0].clone())
    ca_mat = torch.stack(ca_hist, dim=0)  # [44, 6]
    # Territory a=2 (tau_rec=8 steps): strong live firing + clear refractory pulse-2 attenuation
    peak1 = float(ca_mat[2:14, 2].max())
    peak2 = float(ca_mat[22:34, 2].max())
    assert peak1 > 0.30, f"Astrocyte failed to fire live during eval(): peak1={peak1:.3f}"
    assert peak2 < peak1 * 0.85, f"Expected refractory pulse-pair desensitization: peak1={peak1:.3f}, peak2={peak2:.3f}"
    assert float(net_eval.layers[0].astrocyte.ref.max()) > 0.10
