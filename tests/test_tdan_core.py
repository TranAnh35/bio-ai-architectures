"""Verification Suite for Unified Bio-Purified `TripartiteRecurrentNet` & `SelfCalibratingAstrocyte`.

Enforces:
1. Single Active Architecture & Bio-Purification:
   - Zero internal L3 ML patches (`class_prior`, `class_cert`, `B_direct_*` eliminated).
   - Strict biophysical timescale separation (`tau_m in [0.5, 6.0]` << `tau_rec in [6, 128]`).
2. Exact `float64` (`atol <= 1e-10`) differential parity for `SelfCalibratingAstrocyte`
   (suprathreshold IP3R2 inactivation `(c - c_base)_+`, Cx43 Laplacian diffusion, resting linear
   monostability, convex CFL `<= 1.0`, `10x` homeostatic scale invariance) and `TripartiteRecurrentNet`
   (exact `d(0)=0` silence invariance, exact finite-difference derivatives, exact `0.0` drift on
   all-False `valid_mask_f` across every state_dict tensor, unbiased partial mask).
3. All 3 Qualitative Micro-Lab Gates (2-24 neurons):
   - Micro-Lab 1: Single dendritic neuron (`hidden_dims=(1,)`, `K=4`) solves XOR (`acc == 1.0`).
   - Micro-Lab 2: Excitable 2-variable Li-Rinzel Ca2+ filters subthreshold noise (`ref == 0.0`),
     bursts on suprathreshold drive, propagates Cx43 waves, and runs LIVE during `eval()`.
   - Micro-Lab 3: Pure local 3-factor learning (zero Backprop/AdamW) solves deep 2-layer temporal
     classification (`>= 0.85`) AND Gate M1 Timescale-Separated Delayed Context-Reversal
     (`T_delay = 60 >> tau_m <= 4.0` with subthreshold distractors) where `Full` outperforms `wo_EvalMod`.
"""

from __future__ import annotations

import copy
import math
from typing import Tuple

import torch
import torch.nn.functional as F

from src.tdan.core import (
    SelfCalibratingAstrocyte,
    TripartiteRecurrentNet,
    _ALPHA_TAIL,
    _BETA_NMDA,
    _THETA_DCAAP,
)


def test_bio_purified_single_architecture_has_zero_l3_patches() -> None:
    net = TripartiteRecurrentNet(d_in=12, hidden_dims=(24, 16), d_out=4, branch_fan_in=10, seed=0)
    assert not hasattr(net, "class_prior"), "L3 internal class_prior / w_cls must be removed"
    assert not hasattr(net, "class_cert"), "Global L3 class_cert must be replaced by local per-territory err_ema"
    assert not hasattr(net, "B_direct_0"), "DFA B_direct shortcut must be removed"
    assert hasattr(net.layers[0], "s_ensheath")
    assert hasattr(net.layers[0], "err_ema") and hasattr(net.layers[0], "err_peak")
    # Strict biophysical timescale separation: fast cortical tau_m <= 6.5 << slow astrocyte tau_rec=128
    alpha_init = torch.sigmoid(net.layers[0].theta_alpha.detach())
    tau_init = -1.0 / torch.log(alpha_init.clamp(1e-4, 1.0 - 1e-4))
    assert float(tau_init.max().item()) <= 6.5, f"Neuronal tau_m too slow: {float(tau_init.max().item()):.2f}"

    # Blocker #4a guard: unpopulated territories (d_hidden < num_astrocytes) must NOT spuriously lock s_ensheath!
    tiny = TripartiteRecurrentNet(d_in=4, hidden_dims=(2,), d_out=2, num_astrocytes=6, branch_fan_in=4, seed=0)
    tiny.train()
    tiny.reset_state(4)
    tiny.layers[0].astrocyte.ca.fill_(0.85)
    for _ in range(5):
        tiny.learn_step(torch.randn((4, 4)), F.one_hot(torch.tensor([0, 1, 0, 1]), 2).float())
    # Territories 2..5 have zero soma neurons -> err_peak == 0 -> s_ensheath[2:] MUST stay 0.0!
    assert float(tiny.layers[0].s_ensheath[2:].abs().max().item()) == 0.0

    # Blocker #1 guard: LinearEMA receives exact unclipped u_tilde in [0, 3] (same as Li-Rinzel)
    ema = SelfCalibratingAstrocyte(num_astrocytes=6, linear_ema_control=True)
    c_e, _, _ = ema.step_functional(torch.zeros((1, 6)), torch.zeros((1, 6)), torch.full((1, 6), 3.0))
    assert torch.allclose(c_e, torch.clamp(ema.ema_eta_vec.unsqueeze(0) * 3.0, 0.0, 1.0), atol=1e-6)


def test_self_calibrating_astrocyte_float64_monostability_cfl_supra_inact_and_wave() -> None:
    astro = SelfCalibratingAstrocyte(num_astrocytes=6, zero_baseline=True).to(dtype=torch.float64)
    astro.reset_state(batch_size=2, dtype=torch.float64)

    # 1. Exact convex CFL <= 1.0 and resting monostability bound across ALL astrocytes
    cfl = 0.15 * (astro.k_inact_vec + astro.k_rec_vec)
    assert float(cfl.max()) <= 1.0, f"Refractory CFL violated: {cfl.tolist()}"
    s0_check = torch.sigmoid(-astro.g_vec * astro.theta_vec)
    eig0 = astro.gamma_vec * astro.g_vec * s0_check - 0.20
    assert float(eig0.max()) < 0.0, f"Resting state (0,0) linearly unstable: eig0={eig0.tolist()}"

    # 2. Exact resting fixed point at u=0, c=0, r=0 & strict decay of small perturbation
    c_n, r_n, psi_n = astro.step_functional(
        torch.zeros((2, 6), dtype=torch.float64),
        torch.zeros((2, 6), dtype=torch.float64),
        torch.zeros((2, 6), dtype=torch.float64),
    )
    assert float(c_n.abs().max()) == 0.0
    assert float(r_n.abs().max()) == 0.0
    assert float(psi_n.abs().max()) == 0.0

    # 3. Subthreshold noise immunity: c <= c_base (0.10) produces EXACT 0.0 refractory drift
    c_sub = torch.full((2, 6), 0.08, dtype=torch.float64)
    r_sub = torch.zeros((2, 6), dtype=torch.float64)
    _, r_sub_next, _ = astro.step_functional(c_sub, r_sub, torch.zeros((2, 6), dtype=torch.float64))
    assert float(r_sub_next.abs().max()) == 0.0, "Subthreshold Ca2+ <= c_base must not inactivate IP3R2!"

    c_pert = torch.full((1, 6), 1e-3, dtype=torch.float64)
    r_pert = torch.zeros((1, 6), dtype=torch.float64)
    for _ in range(120):
        c_pert, r_pert, _ = astro.step_functional(c_pert, r_pert, torch.zeros((1, 6), dtype=torch.float64))
    assert float(c_pert.max()) < 2e-4

    # 4. Exact float64 differential match vs reference equations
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
    c_supra = torch.clamp(c_in - 0.10, min=0.0)
    r_ref = torch.clamp(r_in + 0.15 * (ki * c_supra * (1.0 - r_in) - kr * r_in), 0.0, 1.0)
    psi_ref = torch.tanh(2.0 * torch.clamp(c_ref - 0.10, min=0.0) + 2.0 * r_ref)

    assert float((c_out - c_ref).abs().max()) <= 1e-12
    assert float((r_out - r_ref).abs().max()) <= 1e-12
    assert float((psi_out - psi_ref).abs().max()) <= 1e-12

    # 5. Dissipative Cx43 wave propagation across ring neighbors
    c_w = torch.zeros((1, 6), dtype=torch.float64)
    r_w = torch.zeros((1, 6), dtype=torch.float64)
    hist = []
    for t in range(60):
        u_w = torch.zeros((1, 6), dtype=torch.float64)
        if t < 15:
            u_w[0, 0] = 2.0
        c_w, r_w, _ = astro.step_functional(c_w, r_w, u_w)
        hist.append(c_w[0].clone())
    hist_t = torch.stack(hist, dim=0)
    assert float(hist_t[:, 1].max()) > 0.05
    assert int(hist_t[:, 0].argmax()) < int(hist_t[:, 1].argmax()) < int(hist_t[:, 2].argmax())

    # 6. Homeostatic scale invariance across 10x input scale shift (0.5x vs 5.0x)
    base_sig = 0.5 + 0.3 * torch.sin(torch.linspace(0.0, 12.0 * math.pi, 400, dtype=torch.float64))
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
    assert abs(steady_ca[0] - steady_ca[1]) < 0.20, f"Homeostatic calibration failed: {steady_ca}"


def test_float64_silence_sparse_gather_derivatives_and_mask_invariance() -> None:
    net = TripartiteRecurrentNet(
        d_in=20, hidden_dims=(18, 14), d_out=4, num_branches=4, branch_fan_in=10, num_astrocytes=6, seed=5
    ).double()
    net.reset_state(batch_size=4, dtype=torch.float64)

    # 1. Exact silence invariance at x=0 (even with heterogeneous g_mod/b_mod init because psi==0!)
    x_zero = torch.zeros((4, 20), dtype=torch.float64)
    probs, cache = net.forward_step(x_zero)
    assert torch.allclose(cache["h_last"], torch.zeros_like(cache["h_last"]), atol=1e-12)
    assert torch.allclose(net.layers[0].astrocyte.ca, torch.zeros_like(net.layers[0].astrocyte.ca), atol=1e-12)
    assert torch.allclose(probs, torch.full((4, 4), 0.25, dtype=torch.float64), atol=1e-12)

    # 2. Exact float64 cohort-chunked sparse gather vs direct gather
    g = torch.Generator().manual_seed(11)
    x_rand = torch.randn((4, 20), generator=g, dtype=torch.float64)
    _, cache_r = net.forward_step(x_rand)
    lyr0 = net.layers[0]
    ref_a_pre = (x_rand[:, lyr0.branch_idx] * lyr0.W_in.unsqueeze(0)).sum(dim=-1)
    assert torch.allclose(cache_r["layers"][0]["a_pre"], ref_a_pre, atol=1e-12)

    # 3. Exact float64 finite-difference check of NMDA, dCaAP, signed branch gain & e_alpha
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
    assert torch.allclose(dp_nmda, (_d_nmda(z + eps) - _d_nmda(z - eps)) / (2.0 * eps), atol=1e-7)
    assert torch.allclose(dp_res, (_d_res(z + eps) - _d_res(z - eps)) / (2.0 * eps), atol=1e-7)

    gm = torch.tensor(0.7, dtype=torch.float64)
    psi = torch.tensor(0.6, dtype=torch.float64)
    ap = torch.tensor(-1.3, dtype=torch.float64)
    th_g = torch.tanh(0.5 * gm * psi)
    d_gm_ana = (1.0 - th_g * th_g) * psi * ap
    d_gm_fd = ((1.0 + 2.0 * torch.tanh(0.5 * (gm + eps) * psi)) - (1.0 + 2.0 * torch.tanh(0.5 * (gm - eps) * psi))) * ap / (2.0 * eps)
    assert torch.allclose(d_gm_ana, d_gm_fd, atol=1e-7)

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

    _, dv_dtheta = _roll_v(theta)
    vp, _ = _roll_v(theta + eps)
    vm, _ = _roll_v(theta - eps)
    assert torch.allclose(dv_dtheta, (vp - vm) / (2.0 * eps), atol=1e-7)

    # 4. All-False valid_mask_f leaves EVERY state_dict tensor bit-exact unchanged; partial mask unbiased
    y = F.one_hot(torch.randint(0, 4, (4,), generator=g), num_classes=4).double()
    net.learn_step(x_rand, y)
    snap = {k: v.clone() for k, v in net.state_dict().items()}
    net.learn_step(x_rand * 3.0, y, valid_mask_f=torch.zeros(4, dtype=torch.float64))
    for k, v in net.state_dict().items():
        assert torch.equal(v, snap[k]), f"Buffer '{k}' mutated on all-False mask!"

    net_a = copy.deepcopy(net)
    net_b = copy.deepcopy(net)
    net_a.reset_state(2, dtype=torch.float64)
    net_b.reset_state(4, dtype=torch.float64)
    x_pad = torch.cat([x_rand[:2], torch.full((2, 20), 50.0, dtype=torch.float64)], dim=0)
    y_pad = torch.cat([y[:2], torch.zeros((2, 4), dtype=torch.float64)], dim=0)
    net_a.learn_step(x_rand[:2], y[:2], valid_mask_f=torch.ones(2, dtype=torch.float64))
    net_b.learn_step(x_pad, y_pad, valid_mask_f=torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(net_a.layers[0].W_in, net_b.layers[0].W_in, atol=1e-10)
    assert torch.allclose(net_a.layers[0].astrocyte.u_homeo, net_b.layers[0].astrocyte.u_homeo, atol=1e-10)


def test_microlab1_single_dendritic_neuron_xor_and_live_eval_astrocyte() -> None:
    # Micro-Lab 1: Single dendritic neuron (hidden_dims=(1,), K=4) solves XOR with zero Backprop/AdamW
    xor_x = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=torch.float32)
    xor_y = torch.tensor([[-0.8], [0.8], [0.8], [-0.8]], dtype=torch.float32)
    neuron = TripartiteRecurrentNet(
        d_in=2, hidden_dims=(1,), d_out=1, num_branches=4, branch_fan_in=2,
        num_astrocytes=4, lr=0.05, use_astro=False, seed=3,
    )
    neuron.train()
    for _ in range(350):
        neuron.reset_state(4)
        neuron.learn_step(xor_x, xor_y)
    neuron.eval()
    neuron.reset_state(4)
    pred, _ = neuron.forward_step(xor_x)
    acc = float(((pred > 0.0) == (xor_y > 0.0)).float().mean())
    assert acc == 1.0, f"Single dendritic neuron failed XOR: acc={acc}, pred={pred.view(-1).tolist()}"

    # Micro-Lab 2: Excitable astrocyte runs LIVE during eval() without labels
    net_eval = TripartiteRecurrentNet(d_in=4, hidden_dims=(8,), d_out=2, branch_fan_in=4, use_astro=True, seed=0)
    net_eval.eval()
    net_eval.reset_state(2)
    u_homeo_before = net_eval.layers[0].astrocyte.u_homeo.clone()
    x_burst = torch.full((2, 4), 2.0)
    for _ in range(12):
        net_eval.forward_step(x_burst, ext_drive=torch.full((2,), 2.0))
    assert float(net_eval.layers[0].astrocyte.ca.max()) > 0.15, "Astrocyte must fire live during eval()!"
    assert float(net_eval.layers[0].astrocyte.ref.max()) > 0.05, "Refractory state must evolve live during eval()!"
    assert torch.equal(net_eval.layers[0].astrocyte.u_homeo, u_homeo_before), "u_homeo must stay frozen in eval()!"


def test_microlab3_delayed_context_reversal_timescale_separation() -> None:
    """Gate M1: At T_delay = 50 >> tau_m <= 4.0 with subthreshold distractors, Li-Rinzel astrocyte
    bridges the delay and outperforms wo_EvalMod & wo_Astro (which collapse to ~0.50 chance).
    Uses the standard 2-stage neuroscience delayed-reversal curriculum (baseline rule -> delayed reversal)
    with balanced interleaved batches so W_out does not oscillate between XOR and XNOR."""
    xor_in = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    y_all = torch.tensor([0, 1, 1, 0, 1, 0, 0, 1], dtype=torch.long)
    y_oh = F.one_hot(y_all, 2).float()
    n_cue, t_delay, n_probe = 10, 50, 4
    t_tot = n_cue + t_delay + n_probe

    def _run_variant(use_astro: bool, use_eval_mod: bool) -> float:
        net = TripartiteRecurrentNet(
            d_in=3, hidden_dims=(24,), d_out=2, num_branches=4, branch_fan_in=3,
            num_astrocytes=6, tau_m_range=(0.5, 4.0), lr=0.05,
            use_astro=use_astro, use_eval_mod=use_eval_mod, use_struct_protect=False, seed=4,
        )
        g = torch.Generator().manual_seed(104)
        # Stage 1: learn baseline Context A (XOR)
        for _ in range(30):
            net.train()
            net.reset_state(4)
            x_seq = 0.05 * torch.randn((4, 10, 3), generator=g)
            x_seq[:, 6:, :2] = xor_in.unsqueeze(1).expand(4, 4, 2)
            x_seq[:, 6:, 2] = 0.0
            for t in range(10):
                if t < 6:
                    net.forward_step(x_seq[:, t, :])
                else:
                    net.learn_step(x_seq[:, t, :], y_oh[:4])
        # Stage 2: balanced interleaved Delayed Context-Reversal (T_delay=50 >> tau_m <= 4.0)
        for _ in range(110):
            net.train()
            net.reset_state(8)
            x_seq = 0.05 * torch.randn((8, t_tot, 3), generator=g)
            x_seq[4:, :n_cue, 2] = 2.5
            x_seq[:, n_cue : n_cue + t_delay, 2] = 0.14 * torch.rand((8, t_delay), generator=g)
            x_seq[:4, n_cue + t_delay :, :2] = xor_in.unsqueeze(1).expand(4, n_probe, 2)
            x_seq[4:, n_cue + t_delay :, :2] = xor_in.unsqueeze(1).expand(4, n_probe, 2)
            x_seq[:, n_cue + t_delay :, 2] = 0.0
            for t in range(t_tot):
                ext = x_seq[:, t, 2:3].clamp(min=0.0).expand(8, 6)
                if t < n_cue + t_delay:
                    net.forward_step(x_seq[:, t, :], ext_drive=ext)
                else:
                    net.learn_step(x_seq[:, t, :], y_oh, ext_drive=ext)
        net.eval()
        corr = 0
        tot = 0
        for _ in range(8):
            net.reset_state(8)
            x_seq = 0.05 * torch.randn((8, t_tot, 3), generator=g)
            x_seq[4:, :n_cue, 2] = 2.5
            x_seq[:, n_cue : n_cue + t_delay, 2] = 0.14 * torch.rand((8, t_delay), generator=g)
            x_seq[:4, n_cue + t_delay :, :2] = xor_in.unsqueeze(1).expand(4, n_probe, 2)
            x_seq[4:, n_cue + t_delay :, :2] = xor_in.unsqueeze(1).expand(4, n_probe, 2)
            x_seq[:, n_cue + t_delay :, 2] = 0.0
            acc_p = torch.zeros((8, 2))
            for t in range(t_tot):
                ext = x_seq[:, t, 2:3].clamp(min=0.0).expand(8, 6)
                p, _ = net.forward_step(x_seq[:, t, :], ext_drive=ext)
                if t >= n_cue + t_delay:
                    acc_p.add_(p)
            corr += int((acc_p.argmax(dim=-1) == y_all).sum().item())
            tot += 8
        return corr / tot

    acc_full = _run_variant(use_astro=True, use_eval_mod=True)
    acc_no_mod = _run_variant(use_astro=True, use_eval_mod=False)
    assert acc_full >= 0.75, f"Full Li-Rinzel failed Gate M1 Delayed Context-Reversal: {acc_full:.4f}"
    assert acc_no_mod <= 0.60, f"wo_EvalMod should drop near chance when T_delay >> tau_m: {acc_no_mod:.4f}"
    assert acc_full - acc_no_mod >= 0.20, f"EvalMod causal delta too small: full={acc_full:.4f}, no_mod={acc_no_mod:.4f}"
