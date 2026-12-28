"""Task 18 — Dual-Compartment Astrocyte & W_mod Metaplasticity Verification Tests.

Verifies:
1. Exact `float64` (`atol <= 1e-12`) differential parity of Dual-Compartment `(m_a, c_a, r_a)`
   dynamics, intrinsic `[0, 1]` convex invariance of `m_a`, subthreshold-vs-suprathreshold
   channel separation, and bit-exact backwards compatibility when `alpha_micro = 0.0`.
2. Exact `float64` (`atol <= 1e-12`) differential parity of `W_mod` & `B_mod` bidirectional
   metaplasticity + homeostatic branch-norm scaling, exact `0.0` drift when `Phi_cap(c) == 0`,
   and norm stabilization under sustained drift error.
3. Full `TDANFusedRunner` CUDA Graph pointer invariance (including `astro.micro`) & `atol <= 1e-5`
   parity over 50 train + outside-graph MEGF10 + 50 `eval()` steps.
4. Deep 4-layer stack (`3` hidden + `1` readout) Kolen-Pollack feedback alignment
   (`cos_after > cos_before` and `cos_after > 0.0` across all 3 hidden layers) and stable
   zero-Backprop convergence (`>= 90%` accuracy, `0.0%` dormant branches).
"""

from __future__ import annotations

import copy

import torch

from src.tdan import (
    ExcitableAstrocyteSyncytium,
    MEGF10SynapticRewiring,
    TDANFusedRunner,
    TDANNet,
    build_heterogeneous_astrocyte_profile,
)


def test_dual_compartment_astrocyte_float64_differential_and_separation() -> None:
    """Exact float64 parity (atol <= 1e-12), convex invariance, and subthreshold vs suprathreshold separation."""
    prof = build_heterogeneous_astrocyte_profile(
        num_astrocytes=5,
        theta_range=(0.30, 0.58),
        g_range=(8.0, 14.0),
        k_rec_range=(0.80, 0.12),
        rho_range=(2.0, 0.5),
        c_base_range=(0.08, 0.15),
    )
    eta_m = (0.30, 0.18, 0.10, 0.05, 0.025)
    m_base = (0.05, 0.06, 0.07, 0.08, 0.09)
    astro = ExcitableAstrocyteSyncytium(
        num_astrocytes=5,
        topology="ring",
        dt=0.12,
        kappa_gap=0.25,
        refractory_mode="asymmetric",
        heterogeneous_profile=prof,
        alpha_micro=1.5,
        eta_micro=eta_m,
        m_base=m_base,
        w_micro_obs=0.65,
    )
    astro_single = ExcitableAstrocyteSyncytium(
        num_astrocytes=5,
        topology="ring",
        dt=0.12,
        kappa_gap=0.25,
        refractory_mode="asymmetric",
        heterogeneous_profile=prof,
        alpha_micro=0.0,
        w_micro_obs=0.0,
    )

    c0 = torch.tensor([[0.10, 0.05, 0.02, 0.15, 0.08]], dtype=torch.float64)
    r0 = torch.tensor([[0.05, 0.10, 0.02, 0.04, 0.01]], dtype=torch.float64)
    m0 = torch.tensor([[0.20, 0.15, 0.10, 0.05, 0.02]], dtype=torch.float64)
    inp = torch.tensor([[0.35, 0.25, 0.40, 0.18, 0.12]], dtype=torch.float64)
    surp = torch.tensor([[0.10]], dtype=torch.float64)

    st = astro.step_functional(c0, r0, micro_input=inp, surprise=surp, m=m0)
    assert st.m is not None

    # Exact analytical float64 reference for m_next, mod_gain, and observed_fluorescence
    eta_t = torch.tensor([eta_m], dtype=torch.float64)
    mb_t = torch.tensor([m_base], dtype=torch.float64)
    cb_t = torch.tensor([prof.c_base], dtype=torch.float64)
    m_drive = torch.clamp(inp + astro.kappa_ne * surp, min=0.0, max=1.0)
    m_ref = (1.0 - eta_t) * m0 + eta_t * m_drive
    assert torch.allclose(st.m, m_ref, atol=1e-12, rtol=0.0)
    assert float(st.m.min()) >= 0.0 and float(st.m.max()) <= 1.0

    psi_ref = torch.tanh(
        astro.alpha_mod * torch.clamp(st.c - cb_t, min=0.0) + astro.alpha_micro * torch.clamp(st.m - mb_t, min=0.0)
    )
    assert torch.allclose(st.mod_gain, psi_ref, atol=1e-12, rtol=0.0)

    obs_ref = 0.35 * st.c + 0.65 * st.m
    assert torch.allclose(astro.observed_fluorescence(st.c, st.m), obs_ref, atol=1e-12, rtol=0.0)

    # Somatic (c, r) trajectory is 100% identical to single-compartment astrocyte
    st_s = astro_single.step_functional(c0, r0, micro_input=inp, surprise=surp)
    assert torch.allclose(st.c, st_s.c, atol=1e-12, rtol=0.0)
    assert torch.allclose(st.r, st_s.r, atol=1e-12, rtol=0.0)

    # Subthreshold vs suprathreshold separation:
    # Under weak continuous drive (0.14 < theta_cicr=0.45..0.65), single-compartment stays silent
    # while dual-compartment responds smoothly via perisynaptic microdomain `m_a`!
    prof_sep = build_heterogeneous_astrocyte_profile(
        num_astrocytes=5,
        theta_range=(0.45, 0.65),
        g_range=(10.0, 14.0),
        k_rec_range=(0.80, 0.12),
        rho_range=(2.0, 0.5),
        c_base_range=(0.10, 0.15),
    )
    astro_d_sep = ExcitableAstrocyteSyncytium(
        num_astrocytes=5,
        topology="ring",
        dt=0.12,
        kappa_gap=0.25,
        refractory_mode="asymmetric",
        heterogeneous_profile=prof_sep,
        alpha_micro=2.0,
        eta_micro=eta_m,
        m_base=0.04,
    )
    astro_1_sep = ExcitableAstrocyteSyncytium(
        num_astrocytes=5,
        topology="ring",
        dt=0.12,
        kappa_gap=0.25,
        refractory_mode="asymmetric",
        heterogeneous_profile=prof_sep,
        alpha_micro=0.0,
    )
    astro_d_sep.reset_state(batch_size=1, dtype=torch.float64)
    astro_1_sep.reset_state(batch_size=1, dtype=torch.float64)
    weak_inp = torch.full((1, 5), 0.14, dtype=torch.float64)
    for _ in range(30):
        st_d = astro_d_sep.step(weak_inp)
        st_1 = astro_1_sep.step(weak_inp)
    assert float(st_1.mod_gain.mean()) < 0.05, f"Expected single-compartment silent on weak input, got {st_1.mod_gain}"
    assert float(st_d.mod_gain.mean()) > 0.15, f"Expected dual-compartment smooth response, got {st_d.mod_gain}"


def test_w_mod_metaplasticity_float64_zero_drift_and_norm_bound() -> None:
    """Verify exact float64 W_mod/B_mod metaplasticity + homeostatic norm, 0.0 drift at Phi_cap=0, and bounded growth."""
    net = TDANNet(
        dims=[8, 6, 3],
        num_branches=2,
        branch_fan_in=[6, 4],
        num_astrocytes=4,
        topology="ring",
        theta_d=1.5,
        use_tripartite_mod=True,
        lr_struct=0.02,
        lr_mod=0.08,
        gamma_meta=1.0,
        eta_homeo=0.005,
        gamma_meta_mod=2.0,
        eta_homeo_mod=0.02,
        rho_target_mod=0.8,
        lambda_mod_decay=0.01,
        c_cap=0.20,
        num_monotone_branches=1,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        seed=5,
    ).to(dtype=torch.float64)

    net.reset_state(batch_size=4, reset_traces=True, dtype=torch.float64)
    # Seed non-zero W_mod, B_mod, and e_mod
    with torch.no_grad():
        for lyr in net.layers:
            assert lyr.dendrite.W_mod is not None
            lyr.dendrite.W_mod.fill_(0.5)
        for p in net.plasticity.feedback_mod_weights:
            if p.numel() > 0:
                p.fill_(0.4)
        for tr in net.plasticity.traces:
            assert tr.e_mod is not None
            tr.e_mod.fill_(0.9)

    # 1. Zero-drift gate: c <= c_cap -> EXACT 0.0 change on W_mod and B_mod
    wm_before = [lyr.dendrite.W_mod.clone() for lyr in net.layers if lyr.dendrite.W_mod is not None]
    bm_before = [p.clone() for p in net.plasticity.feedback_mod_weights]
    ca_closed = [torch.full((lyr.dendrite.d_out, lyr.dendrite.num_branches, 1), 0.15, dtype=torch.float64) for lyr in net.layers]
    net.plasticity.consolidate_with_ca(net.dendrite_layers, ca_states=ca_closed)
    for lyr, wb in zip(net.layers, wm_before):
        assert lyr.dendrite.W_mod is not None
        assert torch.equal(lyr.dendrite.W_mod, wb)
    for p, bb in zip(net.plasticity.feedback_mod_weights, bm_before):
        assert torch.equal(p, bb)

    # 2. Exact float64 differential step at open gate c = 1.0 (Phi_cap = 1.0)
    ca_open = [torch.ones(lyr.dendrite.d_out, lyr.dendrite.num_branches, 1, dtype=torch.float64) for lyr in net.layers]
    wm0 = net.layers[1].dendrite.W_mod.clone()
    bm0 = net.plasticity.feedback_mod_weights[0].clone()
    em0 = net.plasticity.traces[1].e_mod.clone()
    net.plasticity.consolidate_with_ca(net.dendrite_layers, ca_states=ca_open)

    dw_ref = 0.08 * (
        em0 / (1.0 + 2.0 * wm0 * wm0) - 0.02 * ((wm0 * wm0).sum(dim=-1, keepdim=True) - 0.8) * wm0 - 0.01 * wm0
    )
    db_ref = 0.08 * (
        em0 / (1.0 + 2.0 * bm0 * bm0) - 0.02 * ((bm0 * bm0).sum(dim=-1, keepdim=True) - 0.8) * bm0 - 0.01 * bm0
    )
    assert torch.allclose(net.layers[1].dendrite.W_mod, wm0 + dw_ref, atol=1e-12, rtol=0.0)
    assert torch.allclose(net.plasticity.feedback_mod_weights[0], bm0 + db_ref, atol=1e-12, rtol=0.0)

    # 3. Norm stabilization under sustained high drift error vs unconstrained W_mod
    net_unconst = TDANNet(
        dims=[8, 6, 3],
        num_branches=2,
        branch_fan_in=[6, 4],
        num_astrocytes=4,
        topology="ring",
        theta_d=1.5,
        use_tripartite_mod=True,
        lr_struct=0.02,
        lr_mod=0.08,
        gamma_meta_mod=0.0,
        eta_homeo_mod=0.0,
        lambda_mod_decay=0.01,
        c_cap=0.20,
        num_monotone_branches=1,
        readout_mode="divisive_wta",
        seed=5,
    ).to(dtype=torch.float64)
    for _ in range(150):
        for n_cur in (net, net_unconst):
            for tr in n_cur.plasticity.traces:
                assert tr.e_mod is not None
                tr.e_mod.fill_(1.5)
            n_cur.plasticity.consolidate_with_ca(n_cur.dendrite_layers, ca_states=ca_open)
    norm_stab = float(net.layers[0].dendrite.W_mod.detach().norm())
    norm_raw = float(net_unconst.layers[0].dendrite.W_mod.detach().norm())
    assert norm_stab < 0.35 * norm_raw, f"Expected stabilized W_mod norm << raw ({norm_stab:.3f} vs {norm_raw:.3f})"


def test_dual_compartment_cuda_graph_parity_and_ptr_invariance() -> None:
    """Verify TDANFusedRunner maintains exact pointer invariance (including astro.micro) & atol <= 1e-5."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prof = build_heterogeneous_astrocyte_profile(num_astrocytes=5, theta_range=(0.25, 0.58), rho_range=(2.0, 0.5))
    net_e = TDANNet(
        dims=[16, 12, 5],
        num_branches=4,
        branch_fan_in=[8, 8],
        num_astrocytes=5,
        topology="ring",
        theta_d=1.6,
        beta_theta=0.22,
        use_tripartite_mod=True,
        lr_struct=0.03,
        lr_mod=0.05,
        gamma_meta=1.2,
        gamma_meta_mod=2.0,
        eta_homeo_mod=0.02,
        astro_refractory_mode="asymmetric",
        astro_profile=prof,
        astro_alpha_micro=1.2,
        astro_eta_micro=(0.30, 0.15, 0.08, 0.04, 0.02),
        astro_m_base=0.06,
        num_monotone_branches=2,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        seed=13,
    ).to(device=dev)
    rew_e = MEGF10SynapticRewiring(net=net_e, maturity_steps=10, prune_fraction=0.05, layer_indices=[0, 1], seed=17)
    net_f, rew_f = copy.deepcopy(net_e), copy.deepcopy(rew_e)
    rew_e._gen = torch.Generator(device=dev).manual_seed(rew_e.seed)
    rew_f._gen = torch.Generator(device=dev).manual_seed(rew_f.seed)
    runner = TDANFusedRunner(net_f, rewirer=rew_f, use_cuda_graph=True, warmup_steps=2)

    gen = torch.Generator().manual_seed(404)
    bsz, t_steps = 6, 50
    x_tr = torch.randn(bsz, t_steps, 16, generator=gen).to(device=dev)
    y_cls = torch.randint(0, 5, (bsz, t_steps), generator=gen)
    y_tr = torch.zeros(bsz, t_steps, 5)
    y_tr.scatter_(2, y_cls.unsqueeze(-1), 1.0)
    y_tr = y_tr.to(device=dev)
    m_tr = torch.ones(bsz, t_steps, dtype=torch.bool)
    m_tr[4:, 25:] = False
    m_tr[:, 49] = False
    m_tr = m_tr.to(device=dev)
    x_ev = torch.randn(bsz, t_steps, 16, generator=gen).to(device=dev)

    net_e.train()
    net_e.reset_state(batch_size=bsz, reset_traces=True, device=dev)
    e_tr = []
    for t in range(t_steps):
        o_t, cas = net_e.learn_step_masked(x_tr[:, t, :], y_tr[:, t, :], valid_mask=m_tr[:, t], rewirer=rew_e)
        e_tr.append(o_t)
        if (t + 1) % 25 == 0:
            ca_rw = [c[m_tr[:, t]] for c in cas] if bool(m_tr[:, t].any()) else None
            rew_e.rewire_step(net_e, ca_states=ca_rw)
    e_tr_seq = torch.stack(e_tr, dim=1)

    net_e.eval()
    net_e.reset_state(batch_size=bsz, reset_traces=False, device=dev)
    e_ev_seq = torch.stack([net_e.forward_step(x_ev[:, t, :])[0] for t in range(t_steps)], dim=1)

    net_f.train()
    runner.reset_state(batch_size=bsz, reset_traces=True)
    ptrs0 = runner.snapshot_buffer_ptrs()
    assert "L0.astro.micro" in ptrs0
    f_tr_seq, _ = runner.run_train_sequence(
        x_tr, y_tr, valid_mask_seq=m_tr, chunk_size=10, rewire_stride=25, return_outputs=True
    )
    assert f_tr_seq is not None
    assert runner.snapshot_buffer_ptrs() == ptrs0

    net_f.eval()
    runner.reset_state(batch_size=bsz, reset_traces=False)
    f_ev_seq = runner.run_eval_sequence(x_ev, chunk_size=10)
    assert runner.snapshot_buffer_ptrs() == ptrs0

    assert torch.allclose(e_tr_seq, f_tr_seq, atol=1e-5, rtol=0.0)
    assert torch.allclose(e_ev_seq, f_ev_seq, atol=1e-5, rtol=0.0)
    for le, lf in zip(net_e.layers, net_f.layers):
        assert torch.allclose(le.astrocyte.micro, lf.astrocyte.micro, atol=1e-5, rtol=0.0)
        assert torch.allclose(le.dendrite.W_mod, lf.dendrite.W_mod, atol=1e-5, rtol=0.0)


def test_deep_four_layer_kolen_pollack_alignment_and_convergence() -> None:
    """Verify 4-layer deep TDAN (3 hidden + 1 readout) maintains positive KP alignment & converges without Backprop."""
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(77)
    n_samples, d_in, n_cls = 200, 20, 5
    centers = torch.randn(n_cls, d_in, generator=gen) * 1.4
    y_cls = torch.arange(n_samples) % n_cls
    x_data = centers[y_cls] + 0.35 * torch.randn(n_samples, d_in, generator=gen)
    y_oh = torch.zeros(n_samples, n_cls)
    y_oh.scatter_(1, y_cls.unsqueeze(-1), 1.0)

    prof = build_heterogeneous_astrocyte_profile(num_astrocytes=5, theta_range=(0.25, 0.55), rho_range=(2.0, 0.5))
    net = TDANNet(
        dims=[d_in, 28, 24, 20, n_cls],
        num_branches=4,
        branch_fan_in=[12, 16, 14, 12],
        num_astrocytes=5,
        topology="ring",
        theta_d=1.5,
        use_tripartite_mod=True,
        lr_struct=0.08,
        lr_mod=0.06,
        lambda_e=0.75,
        gamma_meta=0.5,
        gamma_meta_mod=1.5,
        eta_homeo=0.005,
        eta_homeo_mod=0.01,
        lambda_kp=0.12,
        c_cap=0.02,
        struct_protect=0.10,
        tonic_background=0.25,
        astro_refractory_mode="asymmetric",
        astro_profile=prof,
        astro_alpha_micro=1.0,
        astro_eta_micro=0.15,
        astro_m_base=0.05,
        num_monotone_branches=3,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        seed=3,
    )

    cos_before = [
        float(
            torch.dot(
                net.layers[idx + 1].dendrite.W.detach().reshape(-1),
                net.plasticity.feedback_weights[idx].detach().reshape(-1),
            )
            / (
                net.layers[idx + 1].dendrite.W.detach().norm()
                * net.plasticity.feedback_weights[idx].detach().norm()
                + 1e-12
            )
        )
        for idx in range(len(net.layers) - 1)
    ]

    net.train()
    net.reset_state(batch_size=n_samples, reset_traces=True)
    init_acc = float((net.predict(x_data).argmax(dim=-1) == y_cls).float().mean())
    for _ in range(150):
        net.learn_step_masked(x_data, y_oh)

    net.eval()
    net.reset_state(batch_size=n_samples, reset_traces=False)
    out_ev, _, sts_ev, _, _ = net.forward_step(x_data, update_astrocytes=True)
    final_acc = float((out_ev.argmax(dim=-1) == y_cls).float().mean())
    assert final_acc >= 0.90 and final_acc > init_acc + 0.50, (
        f"4-layer deep TDAN failed to converge: {init_acc:.3f} -> {final_acc:.3f}"
    )
    # Zero dead branches across all 4 layers
    for idx, st in enumerate(sts_ev):
        dorm_l = float((st.d_prime.abs().mean(dim=0) < 0.05).float().mean())
        assert dorm_l == 0.0, f"Deep layer {idx} has dormant branches: {dorm_l:.3f}"

    # Verify Kolen-Pollack reciprocal alignment strictly improves across ALL 3 hidden layers
    for idx in range(len(net.layers) - 1):
        w_next = net.layers[idx + 1].dendrite.W.detach().reshape(-1)
        b_fb = net.plasticity.feedback_weights[idx].detach().reshape(-1)
        cos_after = float(torch.dot(w_next, b_fb) / (w_next.norm() * b_fb.norm() + 1e-12))
        assert cos_after > cos_before[idx] and cos_after > 0.0, (
            f"Deep layer {idx} KP alignment did not improve: {cos_before[idx]:.3f} -> {cos_after:.3f}"
        )
