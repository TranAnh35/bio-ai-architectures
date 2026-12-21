"""Task 3 — Micro-Lab 3 Hardened Verification Suite: Three-Factor Local Learning (Zero AdamW, Zero Backprop).

Verifies all Gate 3 acceptance criteria + ALL Reviewer #2 hardening audits:
1. Exact `float64` differential match (`atol=1e-9`) across `capture_gate`, factorized sparse
   `B_eff = B + psi * B_mod`, `/ lambda_ap` phase error, traces (`e_struct, e_mod, biases`),
   and Ca2+-gated consolidation (including Dale-clamped `use_dale_ei=True` & `B_mod`).
2. Zero autograd (`torch.no_grad()`), zero AdamW: BOTH 2-layer and 3-layer stacks hit `>= 95%`
   held-out accuracy across 5/5 seeds AND strictly outperform a frozen-hidden-layer ELM control
   (proving hidden layers genuinely learn via local apical credit assignment!).
3. True gradient cosine alignment (`> 0.35`) across **5 seeds** INCLUDING adversarial antiparallel
   feedback init (`cos(B0, W0) <= -0.20`), under active `gamma_meta` & `eta_homeo`, on EVERY layer
   (hidden + output) with KP alignment `cos(B, W) > 0.70` and zero weight transport.
4. Exact zero drift (`== 0.0` bit-for-bit) over 100 noisy steps when Ca2+ gate `Phi_cap == 0`
   (covering `W_struct`, `W_mod`, `b_branch`, `b_soma`, `B`, `B_mod`), plus unambiguous `[B, A]` vs
   `[H, K, 1]` gate alignment & dtype/device safety.
5. Boundary-free 10-task bidirectional metaplasticity (ZERO oracle `reset_traces()` between tasks,
   5/5 seeds): proves metaplasticity actively damps weights (`mean(meta_scale) < 0.80`) while
   Task #10 hits `>= 90%` of Task #1 with `0%` dead units (zero over-freeze!).
6. Real-time Synaptic Tagging & Capture (STC) with `ExcitableAstrocyteSyncytium`: NO time-freeze
   (traces decay synchronously on EVERY tick `t=1..20` as Ca2+ rises!).
7. Reviewer #2 Killer Falsifying Experiment: **Antiparallel Tripartite Context Reversal** (`psi=0 -> f_A`,
   `psi=0.85 -> f_B = -f_A`, 5/5 seeds, zero autograd, zero weight transport): `B_mod` keeps hidden-layer
   gradient alignment `> 0.35` in Context B and achieves `>= 95%` SIMULTANEOUSLY on BOTH contexts!
"""

from __future__ import annotations

import math
from typing import List, Tuple

import pytest
import torch

from src.tdan.astrocyte_ca import ExcitableAstrocyteSyncytium
from src.tdan.dendrite import DendriticLayer
from src.tdan.plasticity import (
    ThreeFactorSynapticPlasticity,
    capture_gate,
    sparse_apical_feedback,
)


def _make_rotated_xor_dataset(
    angle_rad: float,
    n_per_quad: int,
    noise_std: float,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """2D nonlinear rotated 4-quadrant XOR dataset with achievable physiological targets `+-0.65`."""
    gen = torch.Generator().manual_seed(seed)
    centers = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=torch.float32)
    labels = torch.tensor([[-0.65], [0.65], [0.65], [-0.65]], dtype=torch.float32)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    rot = torch.tensor([[c, -s], [s, c]], dtype=torch.float32)
    pts = centers.repeat_interleave(n_per_quad, dim=0) + noise_std * torch.randn((4 * n_per_quad, 2), generator=gen)
    pts = pts @ rot.t()
    ys = labels.repeat_interleave(n_per_quad, dim=0)
    return pts, ys


def _make_concentric_rings_dataset(n_per_ring: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """2D nonlinear concentric rings (linearly inseparable, radial symmetry)."""
    gen = torch.Generator().manual_seed(seed)
    ang0 = torch.rand(n_per_ring, generator=gen) * (2.0 * math.pi)
    r0 = 0.45 + 0.08 * torch.randn(n_per_ring, generator=gen)
    x0 = torch.stack([r0 * torch.cos(ang0), r0 * torch.sin(ang0)], dim=-1)

    ang1 = torch.rand(n_per_ring, generator=gen) * (2.0 * math.pi)
    r1 = 1.35 + 0.10 * torch.randn(n_per_ring, generator=gen)
    x1 = torch.stack([r1 * torch.cos(ang1), r1 * torch.sin(ang1)], dim=-1)

    x = torch.cat([x0, x1], dim=0)
    y = torch.cat([torch.full((n_per_ring, 1), -0.65), torch.full((n_per_ring, 1), 0.65)], dim=0)
    return x, y


def _build_stack(
    dims: List[int],
    seed: int,
    use_tripartite_mod: bool = False,
    dale_layer0: bool = False,
) -> List[DendriticLayer]:
    layers: List[DendriticLayer] = []
    for idx in range(len(dims) - 1):
        d_in, d_out = dims[idx], dims[idx + 1]
        fan = d_in if d_in <= 8 else max(6, d_in // 2)
        pool = 3 if d_out >= 3 else 1
        torch.manual_seed(seed * 31 + idx)
        layers.append(
            DendriticLayer(
                d_in=d_in,
                d_out=d_out,
                num_branches=2,
                branch_fan_in=fan,
                theta_d=1.0,
                alpha_tail=0.05,
                lambda_ap=0.4,
                lambda_coinc=0.4,
                pool_size=pool,
                sigma_ei=0.25,
                use_branch_bias=True,
                use_soma_bias=True,
                use_dale_ei=(dale_layer0 and idx == 0),
                use_tripartite_mod=use_tripartite_mod,
                mask_seed=seed * 17 + idx,
            )
        )
    return layers


def test_plasticity_float64_differential_and_dale_safety() -> None:
    """Exact 1-to-1 float64 differential match (`atol=1e-9`) across `B_eff = B + psi*B_mod`, traces, & Dale."""
    torch.manual_seed(77)
    l1 = DendriticLayer(
        d_in=4,
        d_out=6,
        num_branches=3,
        branch_fan_in=3,
        use_branch_bias=True,
        use_soma_bias=True,
        use_tripartite_mod=True,
        mask_seed=1,
    ).double()
    l2 = DendriticLayer(
        d_in=6,
        d_out=2,
        num_branches=2,
        branch_fan_in=4,
        use_branch_bias=True,
        use_soma_bias=True,
        use_tripartite_mod=True,
        mask_seed=2,
    ).double()
    layers = [l1, l2]

    plast = ThreeFactorSynapticPlasticity(
        layers=layers,
        lr_struct=0.2,
        lr_mod=0.1,
        lambda_e=0.4,
        gamma_meta=0.6,
        eta_homeo=0.01,
        rho_target=1.5,
        lambda_mod_decay=0.02,
        lambda_kp=0.03,
        c_cap=0.25,
        apical_gain=1.2,
        feedback_seed=99,
    )
    # Give B_mod non-zero initial values to verify B_eff = B + psi * B_mod in float64 differential!
    with torch.no_grad():
        plast.feedback_mod_weights[0].copy_(0.25 * torch.randn_like(plast.feedback_mod_weights[0]))

    x = torch.randn(5, 4, dtype=torch.float64)
    y = torch.randn(5, 2, dtype=torch.float64).clamp(-0.6, 0.6)
    psi1 = torch.rand(5, 3, dtype=torch.float64)
    psi2 = torch.rand(5, 2, dtype=torch.float64)
    ca1 = torch.tensor([0.10, 0.55, 0.85], dtype=torch.float64)
    ca2 = torch.tensor([0.60, 0.90], dtype=torch.float64)

    w1_0, wm1_0 = l1.W.detach().clone(), l1.W_mod.detach().clone()
    bb1_0, bs1_0 = l1.b_branch.detach().clone(), l1.b_soma.detach().clone()
    w2_0, wm2_0 = l2.W.detach().clone(), l2.W_mod.detach().clone()
    bb2_0, bs2_0 = l2.b_branch.detach().clone(), l2.b_soma.detach().clone()
    fb0_0 = plast.feedback_weights[0].detach().clone()
    fbm0_0 = plast.feedback_mod_weights[0].detach().clone()

    st1 = l1.forward_basal(x, astro_psi=psi1)
    st2 = l2.forward_basal(st1.r_basal, astro_psi=psi2)

    u_ap2 = 1.2 * (y - st2.r_basal)
    _, r_s2 = l2.forward_soma(st2, u_apical=u_ap2)
    dl2 = (r_s2 - st2.r_basal) / l2.lambda_ap
    dv2 = l2.ei_norm.local_vjp(st2.v_basal, st2.ei_denom, st2.ei_rms, dl2)
    da2 = dv2.unsqueeze(-1) * (st2.d_prime / math.sqrt(2.0))

    # Independent nested-loop reference for B_eff = B + psi * B_mod
    u_ap1_ref = torch.zeros(5, 6, dtype=torch.float64)
    for b in range(5):
        for i in range(2):
            for k in range(2):
                for f_idx in range(4):
                    j = int(l2.branch_idx[i, k, f_idx].item())
                    b_eff = fb0_0[i, k, f_idx] + st2.psi[b, i, k] * fbm0_0[i, k, f_idx]
                    u_ap1_ref[b, j] += 1.2 * b_eff * da2[b, i, k]
    u_ap1_vec = 1.2 * sparse_apical_feedback(
        da2, fb0_0, l2.branch_idx, d_prev=6, feedback_mod_weights=fbm0_0, psi_next=st2.psi
    )
    assert torch.allclose(u_ap1_vec, u_ap1_ref, atol=1e-12, rtol=0.0)

    _, r_s1 = l1.forward_soma(st1, u_apical=u_ap1_ref)
    dl1 = (r_s1 - st1.r_basal) / l1.lambda_ap
    dv1 = l1.ei_norm.local_vjp(st1.v_basal, st1.ei_denom, st1.ei_rms, dl1)
    da1 = dv1.unsqueeze(-1) * (st1.d_prime / math.sqrt(3.0))

    x1_b, x2_b = x[:, l1.branch_idx], st1.r_basal[:, l2.branch_idx]
    e1_s_ref = (da1.unsqueeze(-1) * x1_b).mean(dim=0)
    e1_m_ref = ((da1 * st1.psi).unsqueeze(-1) * x1_b).mean(dim=0)
    e2_s_ref = (da2.unsqueeze(-1) * x2_b).mean(dim=0)
    e2_m_ref = ((da2 * st2.psi).unsqueeze(-1) * x2_b).mean(dim=0)

    g1_raw = capture_gate(ca1, c_cap=0.25)
    assert float(g1_raw[0].item()) == 0.0
    g1_hk = g1_raw[torch.arange(6 * 3) % 3].view(6, 3)
    g2_hk = capture_gate(ca2, c_cap=0.25)[torch.arange(2 * 2) % 2].view(2, 2)

    dw1_ref = g1_hk.unsqueeze(-1) * 0.2 * (
        e1_s_ref / (1.0 + 0.6 * w1_0 * w1_0) - 0.01 * ((w1_0 * w1_0).sum(dim=-1, keepdim=True) - 1.5) * w1_0
    )
    dw2_ref = g2_hk.unsqueeze(-1) * 0.2 * (
        e2_s_ref / (1.0 + 0.6 * w2_0 * w2_0)
        - 0.01 * ((w2_0 * w2_0).sum(dim=-1, keepdim=True) - 1.5) * w2_0
        - 0.03 * w2_0
    )
    dfb0_ref = g2_hk.unsqueeze(-1) * 0.2 * (
        e2_s_ref / (1.0 + 0.6 * fb0_0 * fb0_0)
        - 0.01 * ((fb0_0 * fb0_0).sum(dim=-1, keepdim=True) - 1.5) * fb0_0
        - 0.03 * fb0_0
    )
    dwm1_ref = g1_hk.unsqueeze(-1) * 0.1 * (e1_m_ref - 0.02 * wm1_0)
    dwm2_ref = g2_hk.unsqueeze(-1) * 0.1 * (e2_m_ref - 0.02 * wm2_0)
    dfbm0_ref = g2_hk.unsqueeze(-1) * 0.1 * (e2_m_ref - 0.02 * fbm0_0)

    out, applied = plast.step(layers, x, y, ca_states=[ca1, ca2], astro_psis=[psi1, psi2])
    assert torch.allclose(out, st2.r_basal, atol=1e-12)
    assert torch.allclose(applied[0], dw1_ref, atol=1e-9, rtol=0.0)
    assert torch.allclose(applied[1], dw2_ref, atol=1e-9, rtol=0.0)
    assert torch.allclose(l1.W, w1_0 + dw1_ref, atol=1e-9, rtol=0.0)
    assert torch.allclose(l2.W, w2_0 + dw2_ref, atol=1e-9, rtol=0.0)
    assert torch.allclose(l1.W_mod, wm1_0 + dwm1_ref, atol=1e-9, rtol=0.0)
    assert torch.allclose(l2.W_mod, wm2_0 + dwm2_ref, atol=1e-9, rtol=0.0)
    assert torch.allclose(l1.b_branch, bb1_0 + g1_hk * (0.2 * da1.mean(dim=0)), atol=1e-9, rtol=0.0)
    assert torch.allclose(l1.b_soma, bs1_0 + g1_hk.mean(dim=-1) * (0.2 * dv1.mean(dim=0)), atol=1e-9, rtol=0.0)
    assert torch.allclose(l2.b_branch, bb2_0 + g2_hk * (0.2 * da2.mean(dim=0)), atol=1e-9, rtol=0.0)
    assert torch.allclose(l2.b_soma, bs2_0 + g2_hk.mean(dim=-1) * (0.2 * dv2.mean(dim=0)), atol=1e-9, rtol=0.0)
    assert torch.allclose(plast.feedback_weights[0], fb0_0 + dfb0_ref, atol=1e-9, rtol=0.0)
    assert torch.allclose(plast.feedback_mod_weights[0], fbm0_0 + dfbm0_ref, atol=1e-9, rtol=0.0)

    # Also verify Dale's Law sign invariance on W, W_mod, B, B_mod when use_dale_ei=True!
    dale_layers = [
        DendriticLayer(4, 5, num_branches=2, branch_fan_in=3, use_dale_ei=True, use_tripartite_mod=True, mask_seed=10),
        DendriticLayer(5, 2, num_branches=2, branch_fan_in=4, use_dale_ei=True, use_tripartite_mod=True, mask_seed=11),
    ]
    dale_plast = ThreeFactorSynapticPlasticity(dale_layers, lr_struct=0.5, lr_mod=0.5)
    for _ in range(10):
        dale_plast.step(
            dale_layers,
            torch.rand(6, 4) + 0.1,
            torch.randn(6, 2) * 3.0,
            astro_psis=[torch.ones(6, 2), torch.ones(6, 2)],
        )
    for lyr in dale_layers:
        assert bool((lyr.W * lyr.branch_dale_signs >= -1e-7).all())
        assert bool((lyr.W_mod * lyr.branch_dale_signs >= -1e-7).all())
    assert bool((dale_plast.feedback_weights[0] * dale_layers[1].branch_dale_signs >= -1e-7).all())
    assert bool((dale_plast.feedback_mod_weights[0] * dale_layers[1].branch_dale_signs >= -1e-7).all())


def test_zero_autograd_zero_adamw_learning_beats_frozen_hidden_control() -> None:
    """Gate 3 Test #1: 2-layer & 3-layer stacks hit `>= 95%` (5/5 seeds) in `no_grad()` AND beat frozen-hidden control."""
    for depth_dims, dataset_fn in [
        ([2, 12, 1], lambda s: _make_rotated_xor_dataset(0.4, n_per_quad=40, noise_std=0.18, seed=s)),
        ([2, 12, 10, 1], lambda s: _make_concentric_rings_dataset(n_per_ring=80, seed=s)),
    ]:
        full_losses: List[float] = []
        frozen_losses: List[float] = []
        for seed in range(5):
            x_tr, y_tr = dataset_fn(100 + seed)
            x_te, y_te = dataset_fn(500 + seed)
            layers = _build_stack(depth_dims, seed=seed)
            plast = ThreeFactorSynapticPlasticity(
                layers=layers,
                lr_struct=0.25,
                lambda_e=0.7,
                gamma_meta=0.15,
                eta_homeo=0.02,
                lambda_kp=0.05,
                apical_gain=1.0,
                feedback_seed=700 + seed,
            )

            # Control: identical init, ONLY top layer updated (hidden layers strictly frozen -> rules out ELM readout!)
            ctrl_layers = _build_stack(depth_dims, seed=seed)
            ctrl_plast = ThreeFactorSynapticPlasticity(
                layers=ctrl_layers,
                lr_struct=0.25,
                lambda_e=0.7,
                gamma_meta=0.15,
                eta_homeo=0.02,
                lambda_kp=0.05,
                apical_gain=1.0,
                feedback_seed=700 + seed,
            )
            ca_frozen = [torch.zeros(1) for _ in range(len(ctrl_layers) - 1)] + [torch.ones(1)]

            with torch.no_grad():
                assert not torch.is_grad_enabled()
                _, init_st = plast.forward_basal_stack(layers, x_tr)
                loss_init = float(((y_tr - init_st[-1].r_basal) ** 2).mean().item())

                for _ in range(450):
                    plast.step(layers, x_tr, y_tr)
                    ctrl_plast.step(ctrl_layers, x_tr, y_tr, ca_states=ca_frozen)

                _, final_tr = plast.forward_basal_stack(layers, x_tr)
                loss_final = float(((y_tr - final_tr[-1].r_basal) ** 2).mean().item())
                _, te_st = plast.forward_basal_stack(layers, x_te)
                acc_te = float((torch.where(te_st[-1].r_basal >= 0.0, 1.0, -1.0) == torch.sign(y_te)).float().mean().item())

                _, ctrl_te = ctrl_plast.forward_basal_stack(ctrl_layers, x_te)
                loss_ctrl = float(((y_te - ctrl_te[-1].r_basal) ** 2).mean().item())
                loss_full_te = float(((y_te - te_st[-1].r_basal) ** 2).mean().item())

            full_losses.append(loss_full_te)
            frozen_losses.append(loss_ctrl)
            assert loss_final < 0.25 * loss_init, f"Loss failed to drop for {depth_dims} seed={seed}: {loss_init:.3f}->{loss_final:.3f}"
            assert acc_te >= 0.95, f"3-factor no-grad accuracy < 95% for {depth_dims} seed={seed}: {acc_te:.3f}"

        # Proves hidden-layer apical learning genuinely reduces held-out MSE well below frozen-hidden ELM control!
        assert sum(full_losses) / 5.0 < 0.5 * (sum(frozen_losses) / 5.0), (
            f"Hidden layers did not outperform frozen-hidden ELM control on {depth_dims}: "
            f"full={sum(full_losses)/5:.4f} vs frozen={sum(frozen_losses)/5:.4f}"
        )


def test_local_update_alignment_5seeds_antiparallel_and_active_metaplasticity() -> None:
    """Gate 3 Test #2: Mean cosine `> 0.35` across 5 seeds (incl. antiparallel init & active meta/homeo) on EVERY layer."""
    gen = torch.Generator().manual_seed(42)
    x_tr = torch.randn((160, 2), generator=gen)
    y_tr = torch.stack(
        [
            0.6 * torch.sin(2.0 * x_tr[:, 0] * x_tr[:, 1]),
            0.6 * torch.cos(1.5 * (x_tr[:, 0] - x_tr[:, 1])),
            0.6 * torch.tanh(x_tr[:, 0] ** 2 - x_tr[:, 1] ** 2),
        ],
        dim=-1,
    )

    for depth_dims in ([2, 12, 3], [2, 12, 10, 3]):
        for seed in range(5):
            layers = _build_stack(depth_dims, seed=10 + seed)
            plast = ThreeFactorSynapticPlasticity(
                layers=layers,
                lr_struct=0.15,
                lambda_e=1.0,
                gamma_meta=0.25,  # Active metaplasticity (not zeroed!)
                eta_homeo=0.005,  # Active homeostasis (eta_homeo*rho_0 = 0.005 << lambda_kp = 0.08 -> KP contractive!)
                lambda_kp=0.08,
                apical_gain=1.0,
                feedback_seed=900 + seed,
            )
            # Adversarial antiparallel feedback init on seed == 0 (`cos(B0, W0) <= -0.25`, worst-case!)
            if seed == 0:
                with torch.no_grad():
                    for l_idx in range(len(layers) - 1):
                        w_ref = layers[l_idx + 1].W.detach()
                        b_cur = plast.feedback_weights[l_idx]
                        if float((b_cur.flatten() @ w_ref.flatten()).item()) > -0.25 * float(
                            b_cur.norm().item() * w_ref.norm().item()
                        ):
                            b_cur.copy_(-0.5 * w_ref + 0.5 * b_cur)
                        cos0 = float(
                            (b_cur.flatten() @ w_ref.flatten()).item() / (b_cur.norm().item() * w_ref.norm().item() + 1e-12)
                        )
                        assert cos0 <= -0.20, f"Failed to construct antiparallel init: cos0={cos0:.3f}"
            else:
                for l_idx in range(len(layers) - 1):
                    b0 = plast.feedback_weights[l_idx].detach().flatten()
                    w0 = layers[l_idx + 1].W.detach().flatten()
                    assert abs(float((b0 @ w0).item() / (b0.norm().item() * w0.norm().item() + 1e-12))) < 0.45

            cos_per_layer: List[List[float]] = [[] for _ in layers]
            for step_idx in range(360):
                for lyr in layers:
                    if lyr.W.grad is not None:
                        lyr.W.grad.zero_()
                h = x_tr
                for lyr in layers:
                    h = lyr.forward_basal(h).r_basal
                loss = 0.5 * ((y_tr - h) ** 2).sum() / float(x_tr.shape[0])
                loss.backward()
                true_neg_grads = [-lyr.W.grad.detach().clone() for lyr in layers]
                for lyr in layers:
                    lyr.W.grad = None

                _, applied_dw = plast.step(layers, x_tr, y_tr)
                if step_idx >= 70:
                    for l_idx, (dw_loc, g_true) in enumerate(zip(applied_dw, true_neg_grads)):
                        denom = float(dw_loc.norm().item() * g_true.norm().item())
                        if denom > 1e-10:
                            cos_per_layer[l_idx].append(float((dw_loc.flatten() @ g_true.flatten()).item() / denom))

            for l_idx, cos_list in enumerate(cos_per_layer):
                mean_cos = sum(cos_list) / len(cos_list)
                assert mean_cos > 0.35, f"dims={depth_dims} seed={seed} L{l_idx} cos={mean_cos:.3f} <= 0.35"

            for l_idx in range(len(layers) - 1):
                bf = plast.feedback_weights[l_idx].detach().flatten()
                wf = layers[l_idx + 1].W.detach().flatten()
                final_bw = float((bf @ wf).item() / (bf.norm().item() * wf.norm().item() + 1e-12))
                assert final_bw > 0.70, f"dims={depth_dims} seed={seed} KP cos(B^{l_idx},W)={final_bw:.3f} <= 0.70"


def test_no_noise_amplification_under_gate_zero_and_shape_guards() -> None:
    """Gate 3 Test #3: EXACT `0.0` drift over 100 noisy steps when `Phi_cap == 0`, plus unambiguous 2D `[B, A]` guards."""
    layers = [
        DendriticLayer(
            d_in=4, d_out=6, num_branches=2, branch_fan_in=3, use_branch_bias=True, use_soma_bias=True, use_tripartite_mod=True
        ),
        DendriticLayer(
            d_in=6, d_out=2, num_branches=2, branch_fan_in=4, use_branch_bias=True, use_soma_bias=True, use_tripartite_mod=True
        ),
    ]
    plast = ThreeFactorSynapticPlasticity(layers=layers, c_cap=0.30, eta_homeo=0.05, lambda_kp=0.05)

    snaps = [
        (lyr.W.detach().clone(), lyr.W_mod.detach().clone(), lyr.b_branch.detach().clone(), lyr.b_soma.detach().clone())
        for lyr in layers
    ]
    fb_snap = plast.feedback_weights[0].detach().clone()
    fbm_snap = plast.feedback_mod_weights[0].detach().clone()

    gen = torch.Generator().manual_seed(55)
    # Deliberately test B=2, A=2 on layer with H=2, K=2 to prove zero [B, A] vs [H, K] collision!
    ca_closed = [torch.full((2, 2), 0.25), torch.full((2, 2), 0.30)]

    with torch.no_grad():
        for _ in range(100):
            x_noise = torch.randn((2, 4), generator=gen) * 3.0
            y_noise = torch.randn((2, 2), generator=gen) * 2.0
            psi_noise = [torch.rand((2, 2), generator=gen), torch.rand((2, 2), generator=gen)]
            plast.step(layers, x_noise, y_noise, ca_states=ca_closed, astro_psis=psi_noise)

    for idx, (lyr, (w0, wm0, bb0, bs0)) in enumerate(zip(layers, snaps)):
        assert float((lyr.W - w0).norm().item()) == 0.0
        assert float((lyr.W_mod - wm0).norm().item()) == 0.0
        assert float((lyr.b_branch - bb0).norm().item()) == 0.0
        assert float((lyr.b_soma - bs0).norm().item()) == 0.0
    assert float((plast.feedback_weights[0] - fb_snap).norm().item()) == 0.0
    assert float((plast.feedback_mod_weights[0] - fbm_snap).norm().item()) == 0.0

    # Verify unambiguous [B, A] interpretation: batch_size=2, A=2 on H=2, K=2 averages over batch (row 0 != row 1)
    ca_hetero = torch.tensor([[0.0, 1.0], [1.0, 0.0]])  # Batch mean is [0.5, 0.5] -> identical across both neurons!
    g_b, _ = plast._align_layer_capture_gate(layers[1], ca_hetero)
    assert torch.allclose(g_b[0], g_b[1], atol=1e-7)

    # Verify validation guards & dtype safety after decay_traces_only()
    with pytest.raises(ValueError, match="Expected 2 layers"):
        plast.forward_basal_stack(layers[:1], torch.randn(2, 4))
    with pytest.raises(ValueError, match="rho_target"):
        ThreeFactorSynapticPlasticity(layers, rho_target=-1.0)
    with pytest.raises(ValueError, match="apical_gain"):
        ThreeFactorSynapticPlasticity(layers, apical_gain=0.0)

    layers_f64 = [lyr.double() for lyr in layers]
    plast.decay_traces_only()
    plast.consolidate_with_ca(layers_f64, ca_states=[torch.ones(2), torch.ones(2)])  # Must not crash on dtype cast!


def test_bidirectional_metaplasticity_boundary_free_10_tasks_actively_engaged() -> None:
    """Gate 3 Test #4: Boundary-free 10 sequential tasks (NO `reset_traces()`, active metaplasticity < 0.80, 5/5 seeds)."""
    for seed in range(5):
        layers = _build_stack([2, 12, 1], seed=seed)
        plast = ThreeFactorSynapticPlasticity(
            layers=layers,
            lr_struct=0.35,
            lambda_e=0.75,
            gamma_meta=1.5,  # Strong metaplasticity so 1/(1 + gamma_meta*W^2) actively damps large weights (< 0.80)!
            eta_homeo=0.03,
            lambda_kp=0.04,
            apical_gain=1.0,
            feedback_seed=300 + seed,
        )

        task_accs: List[float] = []
        with torch.no_grad():
            for task_id in range(10):
                angle = task_id * (math.pi / 10.0)
                x_tr, y_tr = _make_rotated_xor_dataset(angle, n_per_quad=30, noise_std=0.16, seed=1000 + seed * 20 + task_id)
                x_te, y_te = _make_rotated_xor_dataset(angle, n_per_quad=30, noise_std=0.16, seed=2000 + seed * 20 + task_id)
                if task_id % 2 == 1:
                    y_tr, y_te = -y_tr, -y_te

                # Boundary-free: ZERO oracle `plast.reset_traces()` between tasks!
                for _ in range(320):
                    plast.step(layers, x_tr, y_tr)

                _, te_st = plast.forward_basal_stack(layers, x_te)
                acc = float((torch.where(te_st[-1].r_basal >= 0.0, 1.0, -1.0) == torch.sign(y_te)).float().mean().item())
                task_accs.append(acc)

        # Verify metaplasticity was genuinely engaged (not trivial ~1.0!)
        mean_meta_l0 = float((1.0 / (1.0 + plast.gamma_meta * (layers[0].W ** 2))).mean().item())
        assert mean_meta_l0 < 0.80, f"Metaplasticity barely engaged: mean_meta={mean_meta_l0:.3f} >= 0.80"

        assert task_accs[0] >= 0.95, f"Seed {seed}: Task #1 accuracy too low: {task_accs[0]:.3f}"
        assert task_accs[-1] >= 0.90 * task_accs[0], f"Seed {seed}: Over-freeze detected: {task_accs}"
        for lyr in layers:
            assert float(lyr.W.norm().item()) < 15.0
        _, chk_st = plast.forward_basal_stack(layers, x_te)
        assert float((chk_st[0].r_basal.abs().mean(dim=0) < 1e-5).float().mean().item()) == 0.0


def test_realtime_synaptic_tagging_and_capture_with_excitable_ca() -> None:
    """Real-time coupled STC (NO time-freeze!): traces decay synchronously on EVERY tick while delayed Ca2+ rises."""
    layers = _build_stack([2, 8, 1], seed=21)
    plast = ThreeFactorSynapticPlasticity(
        layers=layers,
        lr_struct=0.03,  # Per-tick continuous capture rate (integrated over the 15-tick Ca2+ burst ~ 0.18)
        lambda_e=0.10,  # Realistic Early-LTP trace decay (~10-tick time constant)
        gamma_meta=0.1,
        eta_homeo=0.0,
        lambda_kp=0.01,
        c_cap=0.30,
    )
    sync = ExcitableAstrocyteSyncytium(num_astrocytes=4, topology="ring")
    sync.eval()

    x_cue = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    y_cue = torch.tensor([[0.65], [0.65], [-0.65], [-0.65]])

    with torch.no_grad():
        st_ca = sync.reset_state(batch_size=1)
        w0_snap = [lyr.W.detach().clone() for lyr in layers]
        _, st_init = plast.forward_basal_stack(layers, x_cue)
        loss_before = float(((y_cue - st_init[-1].r_basal) ** 2).mean().item())

        # t=0: Present cue & tag Early-LTP trace while astrocyte Ca2+ is still at rest (0.0 <= c_cap -> ZERO update!)
        plast.step(layers, x_cue, y_cue, ca_states=[st_ca.c, st_ca.c])
        for lyr, w0 in zip(layers, w0_snap):
            assert float((lyr.W - w0).norm().item()) == 0.0

        # t=1..5: Silent subthreshold jitter (traces decay EVERY tick, Ca2+ stays < c_cap -> ZERO update!)
        for _ in range(5):
            st_ca = sync.step(torch.full((1, 4), 0.15))
            plast.decay_traces_only()
            plast.consolidate_with_ca(layers, ca_states=[st_ca.c, st_ca.c])
        for lyr, w0 in zip(layers, w0_snap):
            assert float((lyr.W - w0).norm().item()) == 0.0

        # t=6..20: Real-time delayed novelty/NE burst: sync.step, decay_traces_only, AND consolidate_with_ca
        # ALL run synchronously on EVERY tick (zero time-freeze cheat!) without re-presenting x_cue!
        for _ in range(15):
            st_ca = sync.step(torch.full((1, 4), 0.95))
            plast.decay_traces_only()
            plast.consolidate_with_ca(layers, ca_states=[st_ca.c, st_ca.c])

        _, st_after = plast.forward_basal_stack(layers, x_cue)
        loss_after = float(((y_cue - st_after[-1].r_basal) ** 2).mean().item())

    assert float(st_ca.c.mean().item()) > plast.c_cap
    assert loss_after < loss_before - 1e-2, f"Real-time delayed STC failed: {loss_before:.4f} -> {loss_after:.4f}"


def test_killer_experiment_antiparallel_tripartite_context_reversal() -> None:
    """Reviewer #2 Killer Experiment: Dual-context reversal (`f_A` at `psi=0` vs `f_B=-f_A` at `psi=0.85`, 5/5 seeds).

    Verifies that zero-weight-transport reciprocal `B_mod^(l)` preserves positive hidden-layer gradient alignment
    (`> 0.35`) when `W_mod` reverses readout polarity AND achieves `>= 95%` on BOTH contexts simultaneously
    with ZERO forgetting of `W_struct`!
    """
    for seed in range(5):
        x_tr, y_a_tr = _make_rotated_xor_dataset(0.35, n_per_quad=35, noise_std=0.16, seed=100 + seed)
        x_te, y_a_te = _make_rotated_xor_dataset(0.35, n_per_quad=35, noise_std=0.16, seed=500 + seed)
        y_b_tr, y_b_te = -y_a_tr, -y_a_te

        layers = _build_stack([2, 12, 1], seed=20 + seed, use_tripartite_mod=True)
        plast_a = ThreeFactorSynapticPlasticity(
            layers=layers,
            lr_struct=0.25,
            lr_mod=0.0,
            lambda_e=0.75,
            gamma_meta=0.15,
            eta_homeo=0.01,
            lambda_kp=0.05,
            feedback_seed=400 + seed,
        )
        # Enforce adversarial antiparallel feedback init B^(0) vs W_struct^(1)
        with torch.no_grad():
            w1_0 = layers[1].W.detach()
            plast_a.feedback_weights[0].copy_(-0.6 * w1_0 + 0.4 * plast_a.feedback_weights[0])
            cos_init = float(
                (plast_a.feedback_weights[0].flatten() @ w1_0.flatten()).item()
                / (plast_a.feedback_weights[0].norm().item() * w1_0.norm().item() + 1e-12)
            )
            assert cos_init <= -0.20

        # Phase 1 (Context A, psi = 0): Train W_struct to >= 95% on f_A
        with torch.no_grad():
            for _ in range(360):
                plast_a.step(layers, x_tr, y_a_tr)
            _, st_a = plast_a.forward_basal_stack(layers, x_te)
            acc_a_p1 = float((torch.where(st_a[-1].r_basal >= 0.0, 1.0, -1.0) == torch.sign(y_a_te)).float().mean().item())
        assert acc_a_p1 >= 0.95, f"Seed {seed}: Context A failed: {acc_a_p1:.3f}"
        w_struct_snap = [lyr.W.detach().clone() for lyr in layers]

        # Phase 2 (Context B, psi = 0.85, lr_struct = 0.0 so W_struct is preserved; ONLY W_mod & B_mod learn f_B = -f_A!)
        plast_b = ThreeFactorSynapticPlasticity(
            layers=layers,
            lr_struct=0.0,
            lr_mod=0.30,
            lambda_e=1.0,
            lambda_mod_decay=0.02,
            feedback_seed=400 + seed,
        )
        with torch.no_grad():
            plast_b.feedback_weights[0].copy_(plast_a.feedback_weights[0])

        psi_b_tr = [torch.full((x_tr.shape[0], 4), 0.85), torch.full((x_tr.shape[0], 4), 0.85)]
        psi_b_te = [torch.full((x_te.shape[0], 4), 0.85), torch.full((x_te.shape[0], 4), 0.85)]

        hidden_mod_cos: List[float] = []
        for step_idx in range(320):
            # External oracle: true -grad_{W_mod^(0)} L in Context B
            for lyr in layers:
                if lyr.W_mod.grad is not None:
                    lyr.W_mod.grad.zero_()
            h = x_tr
            for l_i, lyr in enumerate(layers):
                h = lyr.forward_basal(h, astro_psi=psi_b_tr[l_i]).r_basal
            loss_b = 0.5 * ((y_b_tr - h) ** 2).sum() / float(x_tr.shape[0])
            loss_b.backward()
            g_mod0_true = -layers[0].W_mod.grad.detach().clone()
            for lyr in layers:
                lyr.W_mod.grad = None

            plast_b.step(layers, x_tr, y_b_tr, astro_psis=psi_b_tr)
            if step_idx >= 50:
                e_m0 = plast_b.traces[0].e_mod
                denom = float(e_m0.norm().item() * g_mod0_true.norm().item())
                if denom > 1e-10:
                    hidden_mod_cos.append(float((e_m0.flatten() @ g_mod0_true.flatten()).item() / denom))

        mean_mod_cos = sum(hidden_mod_cos) / len(hidden_mod_cos)
        assert mean_mod_cos > 0.35, f"Seed {seed}: Hidden W_mod alignment collapsed in Context B: cos={mean_mod_cos:.3f}"

        # Simultaneous dual-context accuracy with ZERO forgetting of W_struct!
        with torch.no_grad():
            for lyr, ws0 in zip(layers, w_struct_snap):
                assert float((lyr.W - ws0).norm().item()) == 0.0
            _, st_a2 = plast_b.forward_basal_stack(layers, x_te)
            _, st_b2 = plast_b.forward_basal_stack(layers, x_te, astro_psis=psi_b_te)
            acc_a_final = float((torch.where(st_a2[-1].r_basal >= 0.0, 1.0, -1.0) == torch.sign(y_a_te)).float().mean().item())
            acc_b_final = float((torch.where(st_b2[-1].r_basal >= 0.0, 1.0, -1.0) == torch.sign(y_b_te)).float().mean().item())
        assert acc_a_final >= 0.95 and acc_b_final >= 0.95, (
            f"Seed {seed}: Dual-context reversal failed: acc_A={acc_a_final:.3f}, acc_B={acc_b_final:.3f}"
        )
