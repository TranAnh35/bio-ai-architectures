"""Task 13 — Micro-Lab Verification of Asymmetric Li-Rinzel IP3R2 Kinetics & Heterogeneous Astrocyte Populations.

Verifies every Hard Go/No-Go Gate 13 requirement from `docs/tdan_master_spec.md` §8:
  1. Float64 differential reference parity (`atol <= 1e-8`) for homogeneous & heterogeneous profiles,
     internal convex invariance `r_raw in [0, 1]` without clipping under `dt*(k_inact + k_rec) <= 1`,
     constructor guards against per-node resting instability (`max_a gamma_a*g_a*sig0_a >= lambda_leak`)
     and CFL violation, and in-place pointer stability of `(ca, ref)` without `forward()` aliasing.
  2. Exact `10 s` pulse / `144 s` rest timescale separation on BOTH forced step `c in {0, 1}` AND
     fully coupled `(c, r)` ODE with SERCA decay tails: proves symmetric `tau_ref in [1, 500]` cannot
     simultaneously charge fast and retain desensitization across `144 s`, while asymmetric Li-Rinzel
     achieves strong physiological paired-pulse desensitization while keeping resting equilibrium,
     sub-threshold filtering, CICR bursts, and regenerative Cx43 wave propagation.
  3. Exact open-channel crossover law `1 - r_inf^asym(c*) > 1 - r_inf^sym(c*) <=> c* > 1 - 1/rho`,
     anatomical division of labor (`rho_a > 1` microdomains vs `rho_a <= 1` integrative somata over
     a sustained 30-minute bout), and accurate `memory_audit()` / `flops_per_sample()` accounting.
  4. Preservation of all 4 Task 7 in-silico pharmacological knockouts (IP3R2-KO, Carbenoxolone Cx43,
     D-APV double dissociation, and Norepinephrine inverted-U Yerkes-Dodson sweep) under asymmetric kinetics.
"""

from __future__ import annotations

import pytest
import torch

from src.tdan.astrocyte_ca import (
    ExcitableAstrocyteSyncytium,
    build_cx43_laplacian,
    build_heterogeneous_astrocyte_profile,
)
from src.tdan.benchmarks import (
    _binary_acc,
    _build_b1_tdan,
    _build_b3_tdan,
    _eval_b1_with_net,
    _sample_b3_concentric_shell,
    _sample_iso_orth_xor,
    welch_t_pvalue,
)
from src.tdan.in_silico_knockouts import _apply_ip3r2_ko, _eval_b2_delayed_with_net, _eval_single_neuron_tdan_xor
from src.tdan.network import TDANNet


def _ref_asymmetric_step_f64(
    c: torch.Tensor,
    r: torch.Tensor,
    micro: torch.Tensor,
    surp: torch.Tensor,
    lap: torch.Tensor,
    *,
    dt: float,
    v_serca: float,
    k_serca: float,
    lambda_leak: float,
    kappa_ne: float,
    kappa_gap: float,
    alpha_mod: float,
    g_v: torch.Tensor,
    th_v: torch.Tensor,
    gam_v: torch.Tensor,
    ki_v: torch.Tensor,
    kr_v: torch.Tensor,
    cb_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sig0 = 1.0 / (1.0 + torch.exp(g_v * th_v))
    drive = micro + gam_v * c + kappa_ne * surp
    phi = torch.clamp((torch.sigmoid(g_v * (drive - th_v)) - sig0) / (1.0 - sig0), min=0.0)
    serca = v_serca * (c * c / (k_serca * k_serca + c * c)) + lambda_leak * c
    diff = kappa_gap * (c @ lap)
    c_next = torch.clamp(c + dt * (-serca + (1.0 - r) * phi - diff), min=0.0, max=1.0)
    r_raw = r + dt * (ki_v * c * (1.0 - r) - kr_v * r)
    psi = torch.tanh(alpha_mod * torch.clamp(c_next - cb_v, min=0.0))
    return c_next, r_raw, r_raw, psi


def test_asymmetric_li_rinzel_float64_differential_and_convex_invariance() -> None:
    """Gate 13.1: float64 parity <= 1e-8, unclipped convex invariance, stability guards, in-place pointers."""
    profile = build_heterogeneous_astrocyte_profile(
        num_astrocytes=5,
        theta_range=(0.24, 0.62),
        g_range=(6.0, 14.0),
        k_rec_range=(0.08, 0.005),
        rho_range=(8.0, 0.5),
        gamma_cicr_base=1.25,
        lambda_leak=0.20,
        c_base_range=(0.08, 0.18),
    )
    sync = ExcitableAstrocyteSyncytium(
        num_astrocytes=5,
        topology="line",
        dt=0.12,
        kappa_gap=0.45,
        refractory_mode="asymmetric",
        heterogeneous_profile=profile,
    )
    assert sync.is_heterogeneous
    assert sync.max_resting_cicr_slope < sync.lambda_leak
    assert sync.cfl_refractory <= 1.0
    # Low-threshold peripheral node (g=6, theta=0.24) must have been safely capped below gamma=1.25
    assert profile.gamma_cicr[0] < 1.25
    assert profile.gamma_cicr[-1] == pytest.approx(1.25)

    # Exact float64 differential parity across 25 coupled steps
    gen = torch.Generator().manual_seed(2026)
    c = torch.rand((4, 5), generator=gen, dtype=torch.float64) * 0.6
    r = torch.rand((4, 5), generator=gen, dtype=torch.float64) * 0.5
    lap = build_cx43_laplacian(5, topology="line").to(torch.float64)
    g_v = torch.tensor(profile.g_cicr, dtype=torch.float64).view(1, 5)
    th_v = torch.tensor(profile.theta_cicr, dtype=torch.float64).view(1, 5)
    gam_v = torch.tensor(profile.gamma_cicr, dtype=torch.float64).view(1, 5)
    ki_v = torch.tensor(profile.k_inact, dtype=torch.float64).view(1, 5)
    kr_v = torch.tensor(profile.k_rec, dtype=torch.float64).view(1, 5)
    cb_v = torch.tensor(profile.c_base, dtype=torch.float64).view(1, 5)

    c_ref, r_ref = c.clone(), r.clone()
    for _ in range(25):
        micro = torch.rand((4, 5), generator=gen, dtype=torch.float64) * 0.9
        surp = torch.rand((4, 1), generator=gen, dtype=torch.float64) * 0.7
        st = sync.step_functional(c, r, micro_input=micro, surprise=surp)
        c_r, r_r, r_raw, psi_r = _ref_asymmetric_step_f64(
            c_ref,
            r_ref,
            micro,
            surp,
            lap,
            dt=sync.dt,
            v_serca=sync.v_serca,
            k_serca=sync.k_serca,
            lambda_leak=sync.lambda_leak,
            kappa_ne=sync.kappa_ne,
            kappa_gap=sync.kappa_gap,
            alpha_mod=sync.alpha_mod,
            g_v=g_v,
            th_v=th_v,
            gam_v=gam_v,
            ki_v=ki_v,
            kr_v=kr_v,
            cb_v=cb_v,
        )
        assert float(torch.max(torch.abs(st.c - c_r))) <= 1e-8
        assert float(torch.max(torch.abs(st.r - r_r))) <= 1e-8
        assert float(torch.max(torch.abs(st.mod_gain - psi_r))) <= 1e-8
        assert float(r_raw.min()) >= -1e-15 and float(r_raw.max()) <= 1.0 + 1e-15
        c, r = st.c, st.r
        c_ref, r_ref = c_r, r_r

    # Exact float64 differential parity for HOMOGENEOUS asymmetric syncytium (`*_vec is None`)
    sync_homo = ExcitableAstrocyteSyncytium(
        num_astrocytes=4,
        topology="ring",
        dt=0.12,
        kappa_gap=0.45,
        refractory_mode="asymmetric",
        k_inact=0.24,
        k_rec=0.03,
    )
    assert not sync_homo.is_heterogeneous
    c_h = torch.rand((3, 4), generator=gen, dtype=torch.float64) * 0.5
    r_h = torch.rand((3, 4), generator=gen, dtype=torch.float64) * 0.4
    lap_h = build_cx43_laplacian(4, topology="ring").to(torch.float64)
    g_h = torch.full((1, 4), sync_homo.g_cicr, dtype=torch.float64)
    th_h = torch.full((1, 4), sync_homo.theta_cicr, dtype=torch.float64)
    gam_h = torch.full((1, 4), sync_homo.gamma_cicr, dtype=torch.float64)
    ki_h = torch.full((1, 4), sync_homo.k_inact, dtype=torch.float64)
    kr_h = torch.full((1, 4), sync_homo.k_rec, dtype=torch.float64)
    cb_h = torch.full((1, 4), sync_homo.c_base, dtype=torch.float64)
    c_hr, r_hr = c_h.clone(), r_h.clone()
    for _ in range(15):
        micro_h = torch.rand((3, 4), generator=gen, dtype=torch.float64) * 0.85
        surp_h = torch.rand((3, 1), generator=gen, dtype=torch.float64) * 0.6
        st_h = sync_homo.step_functional(c_h, r_h, micro_input=micro_h, surprise=surp_h)
        c_rr, r_rr, _, psi_rr = _ref_asymmetric_step_f64(
            c_hr,
            r_hr,
            micro_h,
            surp_h,
            lap_h,
            dt=sync_homo.dt,
            v_serca=sync_homo.v_serca,
            k_serca=sync_homo.k_serca,
            lambda_leak=sync_homo.lambda_leak,
            kappa_ne=sync_homo.kappa_ne,
            kappa_gap=sync_homo.kappa_gap,
            alpha_mod=sync_homo.alpha_mod,
            g_v=g_h,
            th_v=th_h,
            gam_v=gam_h,
            ki_v=ki_h,
            kr_v=kr_h,
            cb_v=cb_h,
        )
        assert float(torch.max(torch.abs(st_h.c - c_rr))) <= 1e-8
        assert float(torch.max(torch.abs(st_h.r - r_rr))) <= 1e-8
        assert float(torch.max(torch.abs(st_h.mod_gain - psi_rr))) <= 1e-8
        c_h, r_h = st_h.c, st_h.r
        c_hr, r_hr = c_rr, r_rr

    # Boundary convex invariance test near CFL boundary dt*(k_inact + k_rec) == 1.0 - 1e-5 in BOTH fp32 & fp64
    sync_cfl = ExcitableAstrocyteSyncytium(
        num_astrocytes=3,
        dt=0.10,
        kappa_gap=0.0,
        refractory_mode="asymmetric",
        k_inact=(7.9999, 4.9999, 0.0),
        k_rec=(2.0, 5.0, 9.9999),
    )
    for dtp in (torch.float32, torch.float64):
        grid_vals = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=dtp)
        cc, rr = torch.meshgrid(grid_vals, grid_vals, indexing="ij")
        c_grid = cc.reshape(-1, 1).expand(-1, 3)
        r_grid = rr.reshape(-1, 1).expand(-1, 3)
        r_raw_boundary = sync_cfl.refractory_step_raw(c_grid, r_grid)
        assert float(r_raw_boundary.min()) >= 0.0
        assert float(r_raw_boundary.max()) <= 1.0

    # Extreme g*theta overflow safety check
    sync_extreme = ExcitableAstrocyteSyncytium(
        num_astrocytes=2, dt=0.12, g_cicr=100.0, theta_cicr=10.0, refractory_mode="asymmetric", k_inact=0.1, k_rec=0.05
    )
    assert sync_extreme.sig0 == 0.0

    # Constructor guards: must reject per-node resting instability (Reviewer #2 C2 example) & CFL violation
    with pytest.raises(ValueError, match="Unstable resting equilibrium"):
        ExcitableAstrocyteSyncytium(
            num_astrocytes=2,
            dt=0.12,
            g_cicr=(6.0, 14.0),
            theta_cicr=(0.20, 0.56),
            gamma_cicr=1.25,
            lambda_leak=0.20,
            refractory_mode="asymmetric",
            k_inact=0.20,
            k_rec=0.02,
        )
    with pytest.raises(ValueError, match="convex invariance CFL"):
        ExcitableAstrocyteSyncytium(
            num_astrocytes=2,
            dt=0.20,
            refractory_mode="asymmetric",
            k_inact=4.5,
            k_rec=1.0,
        )
    with pytest.raises(ValueError, match="min\\(k_rec\\) > 0"):
        ExcitableAstrocyteSyncytium(
            num_astrocytes=2,
            dt=0.12,
            refractory_mode="asymmetric",
            k_inact=0.5,
            k_rec=0.0,
        )

    # In-place pointer stability of (ca, ref) across reset_state() & step(), with zero aliasing in forward()
    sync.reset_state(batch_size=3)
    ca_ptr = sync.ca.data_ptr()
    ref_ptr = sync.ref.data_ptr()
    seq_in = torch.zeros(3, 12, 5)
    seq_in[:, :4, 0] = 0.85
    c_hist, r_hist, _ = sync(seq_in, reset=True)
    assert sync.ca.data_ptr() == ca_ptr
    assert sync.ref.data_ptr() == ref_ptr
    assert float(c_hist[:, 0, 0].mean()) != float(c_hist[:, 4, 0].mean())
    assert float(r_hist[:, 0, 0].mean()) < float(r_hist[:, 5, 0].mean())

    # Batch-size-invariant checkpoint round-trip with heterogeneous buffers intact
    sd = sync.state_dict()
    assert "ca" not in sd and "ref" not in sd
    assert "theta_cicr_vec" in sd and "k_inact_vec" in sd and "k_rec_vec" in sd
    sync_loaded = ExcitableAstrocyteSyncytium(
        num_astrocytes=5,
        topology="line",
        dt=0.12,
        kappa_gap=0.45,
        refractory_mode="asymmetric",
        heterogeneous_profile=profile,
    )
    sync_loaded.load_state_dict(sd)
    c_l, r_l, _ = sync_loaded(seq_in, reset=True)
    assert float(torch.max(torch.abs(c_l - c_hist))) == 0.0
    assert float(torch.max(torch.abs(r_l - r_hist))) == 0.0

    # Critical shadow-state sync check: ablate_ip3r2() -> state_dict() -> load_state_dict() must match in fp32 & fp64!
    sync_abl = ExcitableAstrocyteSyncytium(
        num_astrocytes=5,
        topology="line",
        dt=0.12,
        kappa_gap=0.45,
        refractory_mode="asymmetric",
        heterogeneous_profile=profile,
    )
    sync_abl.ablate_ip3r2()
    sync_reloaded = ExcitableAstrocyteSyncytium(
        num_astrocytes=5,
        topology="line",
        dt=0.12,
        kappa_gap=0.45,
        refractory_mode="asymmetric",
        heterogeneous_profile=profile,
    )
    sync_reloaded.load_state_dict(sync_abl.state_dict())
    strong_in = torch.full((2, 5), 1.5, dtype=torch.float64)
    st_f64 = sync_reloaded.step_functional(
        torch.zeros(2, 5, dtype=torch.float64), torch.zeros(2, 5, dtype=torch.float64), strong_in
    )
    st_f32 = sync_reloaded.step_functional(
        torch.zeros(2, 5, dtype=torch.float32), torch.zeros(2, 5, dtype=torch.float32), strong_in.to(torch.float32)
    )
    assert float(st_f64.c.max()) == 0.0
    assert float(st_f32.c.max()) == 0.0
    # After .double(), `_match_vec` must return the on-device buffer itself (zero allocation)
    sync_reloaded.double()
    assert sync_reloaded._match_vec("theta_cicr_vec", sync_reloaded.theta_cicr_vec, strong_in).data_ptr() == (
        sync_reloaded.theta_cicr_vec.data_ptr()
    )


def test_asymmetric_10s_144s_separation_forced_and_coupled_ode() -> None:
    """Gate 13.2: 10s charge / 144s desensitization separation on BOTH forced step & full coupled (c, r) ODE."""
    t_pulse = 10.0
    t_gap = 144.0
    dt = 0.1
    n_pulse = int(round(t_pulse / dt))
    n_gap = int(round(t_gap / dt))
    ratio_r = t_gap / t_pulse
    sym_sharp_ceiling = (ratio_r**ratio_r) / ((ratio_r + 1.0) ** (ratio_r + 1.0))  # ~0.0247

    # 1. Forced-step c in {0, 1}: sweep dense symmetric tau_ref in [1, 500]
    sym_max_retained = 0.0
    for tau_ref in (1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 100.0, 144.0, 200.0, 350.0, 500.0):
        sync_s = ExcitableAstrocyteSyncytium(num_astrocytes=1, dt=dt, kappa_gap=0.0, tau_ref=tau_ref)
        r = torch.zeros(1, 1, dtype=torch.float64)
        c_hi = torch.ones(1, 1, dtype=torch.float64)
        c_lo = torch.zeros(1, 1, dtype=torch.float64)
        for _ in range(n_pulse):
            r = torch.clamp(sync_s.refractory_step_raw(c_hi, r), 0.0, 1.0)
        for _ in range(n_gap):
            r = torch.clamp(sync_s.refractory_step_raw(c_lo, r), 0.0, 1.0)
        sym_max_retained = max(sym_max_retained, float(r[0, 0]))
    assert sym_max_retained <= sym_sharp_ceiling + 1e-3
    assert sym_max_retained < 0.03

    # Asymmetric Li-Rinzel easily achieves r(10s) >= 0.50 AND r(154s) >= 0.25 on BOTH forced step & coupled ODE
    sync_a = ExcitableAstrocyteSyncytium(
        num_astrocytes=1,
        dt=dt,
        kappa_gap=0.0,
        refractory_mode="asymmetric",
        k_inact=0.30,
        k_rec=0.004,
    )
    r_a = torch.zeros(1, 1, dtype=torch.float64)
    c_hi = torch.ones(1, 1, dtype=torch.float64)
    c_lo = torch.zeros(1, 1, dtype=torch.float64)
    for _ in range(n_pulse):
        r_a = sync_a.refractory_step_raw(c_hi, r_a)
    r_after_pulse = float(r_a[0, 0])
    for _ in range(n_gap):
        r_a = sync_a.refractory_step_raw(c_lo, r_a)
    r_after_gap = float(r_a[0, 0])
    assert r_after_pulse >= 0.60
    assert r_after_gap >= 0.35

    # 2. Fully coupled (c, r) ODE with SERCA decay tails: paired 10s pulses separated by 144s rest
    t_total = n_pulse + n_gap + n_pulse
    drive = torch.zeros(1, t_total, 1, dtype=torch.float64)
    drive[:, :n_pulse, :] = 0.85
    drive[:, n_pulse + n_gap :, :] = 0.85

    # Symmetric coupled ODE cannot produce strong paired-pulse desensitization across 144s rest:
    # for tau_ref <= 100s it recovers completely (ratio ~1.0), and even at tau_ref=200s where pulse 1
    # suffers prolonged self-sustaining CICR lockup, ratio remains > 0.80.
    sym_coupled_ratios = []
    for tau_ref in (7.0, 15.0, 40.0, 100.0, 200.0):
        s_ode = ExcitableAstrocyteSyncytium(num_astrocytes=1, dt=dt, kappa_gap=0.0, tau_ref=tau_ref)
        c_tr, _, _ = s_ode(drive, reset=True)
        p1 = float(c_tr[0, : n_pulse + 40, 0].max())
        p2 = float(c_tr[0, n_pulse + n_gap :, 0].max())
        sym_coupled_ratios.append(p2 / max(p1, 1e-6))
    assert min(sym_coupled_ratios[:4]) > 0.98
    assert min(sym_coupled_ratios) > 0.80

    # Asymmetric coupled ODE reproduces physiological paired-pulse desensitization (ratio ~0.49)
    # AND satisfies BOTH Gate 13.2 hard bounds directly on the coupled ODE: r(10s) >= 0.50 & r(154s) >= 0.25!
    c_tr_a, r_tr_a, _ = sync_a(drive, reset=True)
    p1_a = float(c_tr_a[0, : n_pulse + 40, 0].max())
    p2_a = float(c_tr_a[0, n_pulse + n_gap :, 0].max())
    ratio_a = p2_a / max(p1_a, 1e-6)
    assert p1_a >= 0.55
    assert float(c_tr_a[0, n_pulse + n_gap - 1, 0]) < 0.02
    assert float(r_tr_a[0, n_pulse - 1, 0]) >= 0.50
    assert float(r_tr_a[0, n_pulse + n_gap - 1, 0]) >= 0.25
    assert 0.30 <= ratio_a <= 0.72
    assert ratio_a <= min(sym_coupled_ratios) - 0.12

    # Core excitable properties still hold under asymmetric kinetics: resting (0,0), sub-threshold filter, Cx43 wave
    # With k_inact=0.14 (~1/7.0) and k_rec=0.02 (7x slower recovery, rho=7.0), regenerative wave propagates all 6 nodes
    wave_sync = ExcitableAstrocyteSyncytium(
        num_astrocytes=6,
        topology="line",
        dt=0.12,
        kappa_gap=0.65,
        refractory_mode="asymmetric",
        k_inact=0.14,
        k_rec=0.02,
    )
    zero_seq = torch.zeros(1, 20, 6)
    c_zero, r_zero, _ = wave_sync(zero_seq, reset=True)
    assert float(c_zero.abs().max()) == 0.0 and float(r_zero.abs().max()) == 0.0

    sub_seq = torch.full((1, 40, 6), 0.12)
    c_sub, _, _ = wave_sync(sub_seq, reset=True)
    assert float(c_sub.max()) < 0.08

    wave_in = torch.full((1, 200, 6), 0.21)
    wave_in[:, :12, 0] = 1.65
    c_wave, _, _ = wave_sync(wave_in, reset=True)
    assert float(c_wave[0, :, 0].max()) >= 0.55
    assert float(c_wave[0, :, 5].max()) >= 0.55


def test_asymmetric_crossover_law_and_long_bout_heterogeneous_plateau() -> None:
    """Gate 13.3: exact open-channel crossover `c* > 1 - 1/rho`, 30-min bout plateau, & honest memory/FLOPs audit."""
    # Exact crossover verification: 1 - r_inf^asym(c*) = 1/(1 + rho*c*) vs 1 - c*
    for rho in (10.0, 4.0):
        crossover = 1.0 - 1.0 / rho
        for c_star in (0.15, 0.25, crossover - 0.05):
            open_asym = 1.0 / (1.0 + rho * c_star)
            open_sym = 1.0 - c_star
            assert open_asym < open_sym
        for c_star in (crossover + 0.03, 0.99, 1.0):
            open_asym = 1.0 / (1.0 + rho * c_star)
            open_sym = 1.0 - c_star
            assert open_asym > open_sym

    # For rho <= 1, asymmetric open-channel fraction strictly dominates symmetric across ALL c* in (0, 1]
    rho_sustained = 0.5
    for c_star in (0.1, 0.25, 0.5, 0.8, 1.0):
        assert (1.0 / (1.0 + rho_sustained * c_star)) > (1.0 - c_star)

    # Heterogeneous 5-node population over a TRUE 30-minute physical bout: 7200 steps * dt=0.25s = 1800.0s
    profile = build_heterogeneous_astrocyte_profile(
        num_astrocytes=5,
        theta_range=(0.30, 0.58),
        g_range=(9.0, 14.0),
        k_rec_range=(0.05, 0.015),
        rho_range=(6.0, 0.45),
        gamma_cicr_base=1.25,
        lambda_leak=0.20,
    )
    sync_het = ExcitableAstrocyteSyncytium(
        num_astrocytes=5,
        topology="line",
        dt=0.25,
        kappa_gap=0.10,
        refractory_mode="asymmetric",
        heterogeneous_profile=profile,
    )
    sustained_in = torch.full((1, 7200, 5), 0.72)
    c_bout, r_bout, _ = sync_het(sustained_in, reset=True)
    # Peripheral microdomain (node 0, rho=6.0) shows strong desensitization; deep soma (node 4, rho=0.45)
    # holds a steady-state open-channel plateau across the full 1800s (near-zero drift over final 600s)
    r_micro_end = float(r_bout[0, -1, 0])
    r_soma_end = float(r_bout[0, -1, 4])
    c_soma_end = float(c_bout[0, -1, 4])
    drift_last_600s = float((c_bout[0, -2400:, 4] - c_bout[0, -1, 4]).abs().max())
    assert r_micro_end > r_soma_end + 0.25
    assert (1.0 - r_soma_end) >= 0.65
    assert c_soma_end >= 0.45
    assert drift_last_600s <= 1e-4

    # Honest memory_audit() & flops_per_sample() accounting in TDANNet
    net_sym = TDANNet(dims=[8, 10, 3], num_branches=2, num_astrocytes=5, readout_mode="divisive_wta", seed=0)
    net_asym = TDANNet(
        dims=[8, 10, 3],
        num_branches=2,
        num_astrocytes=5,
        readout_mode="divisive_wta",
        astro_refractory_mode="asymmetric",
        astro_profile=profile,
        seed=0,
    )
    aud_sym = net_sym.memory_audit(batch_size=4)
    aud_asym = net_asym.memory_audit(batch_size=4)
    # Heterogeneous profile adds 8 float32 [1, 5] buffers = 160 bytes per layer = 320 bytes total across 2 layers
    expected_delta_kb = (2 * 8 * 5 * 4) / 1024.0
    assert aud_asym["buffers_kb"] - aud_sym["buffers_kb"] == pytest.approx(expected_delta_kb, abs=1e-6)
    # Asymmetric Li-Rinzel adds +4*A FLOPs per layer = +40 FLOPs across 2 layers
    assert net_asym.flops_per_sample() - net_sym.flops_per_sample() == 2 * 4 * 5


def test_asymmetric_preserves_four_in_silico_pharmacological_knockouts() -> None:
    """Gate 13.4: all 4 Task 7 in-silico pharmacological knockouts hold (p < 0.02, 5 seeds) under asymmetric kinetics."""
    seeds = (0, 1, 2, 3, 4)

    def _make_b1_asym(seed_val: int) -> TDANNet:
        net_b1 = _build_b1_tdan("none", seed=seed_val)
        for lyr in net_b1.layers:
            lyr.astrocyte = ExcitableAstrocyteSyncytium(
                num_astrocytes=lyr.num_astrocytes,
                topology="ring",
                dt=0.15,
                kappa_gap=0.65,
                c_base=0.22,
                refractory_mode="asymmetric",
                k_inact=0.16,
                k_rec=0.05,
            )
        return net_b1

    def _make_b2_asym(seed_val: int) -> TDANNet:
        net_b2 = TDANNet(
            dims=[2, 13, 1],
            num_branches=2,
            branch_fan_in=None,
            num_astrocytes=3,
            topology="ring",
            theta_d=1.0,
            beta_theta=0.40,
            use_tripartite_mod=True,
            ablation="none",
            lr_struct=0.55,
            lr_mod=0.58,
            lambda_e=0.06,
            gamma_meta=0.14,
            eta_homeo=0.01,
            lambda_mod_decay=0.008,
            lambda_kp=0.15,
            c_cap=0.08,
            struct_protect=0.92,
            tonic_background=0.21,
            cue_node_only=True,
            astro_dt=0.15,
            astro_kappa_gap=0.65,
            astro_c_base=0.22,
            astro_kappa_ne=0.50,
            astro_refractory_mode="asymmetric",
            astro_k_inact=0.20,
            astro_k_rec=0.11,
            seed=seed_val,
        )
        gi = torch.Generator().manual_seed(seed_val * 67 + 17)
        with torch.no_grad():
            for lyr in net_b2.layers:
                if lyr.dendrite.b_branch is not None:
                    lyr.dendrite.b_branch.copy_(
                        (torch.rand(lyr.dendrite.b_branch.shape, generator=gi) * 2.0 - 1.0) * 0.50
                    )
        return net_b2

    # 1. IP3R2-KO vs Intact (5 seeds): B1 context switch + B2 delayed credit collapse (p < 0.02) + spared asymmetric XOR
    b1_intact, b1_ko, b2_ok_list, b2_ko_list, xor_ok, xor_ko = [], [], [], [], [], []
    for s in seeds:
        net_ok = _make_b1_asym(s)
        net_ko = _make_b1_asym(s)
        _apply_ip3r2_ko(net_ko)
        b1_intact.append(_eval_b1_with_net(net_ok, seed=s)["acc"])
        b1_ko.append(_eval_b1_with_net(net_ko, seed=s)["acc"])

        nb2_ok = _make_b2_asym(s)
        nb2_ko = _make_b2_asym(s)
        _apply_ip3r2_ko(nb2_ko)
        b2_ok_list.append(_eval_b2_delayed_with_net(nb2_ok, seed=s, n_eps=100, ne_scale=1.0)["acc"])
        b2_ko_list.append(_eval_b2_delayed_with_net(nb2_ko, seed=s, n_eps=100, ne_scale=1.0)["acc"])

        xor_ok.append(
            _eval_single_neuron_tdan_xor(
                mode="intact", seed=s, astro_refractory_mode="asymmetric", astro_k_inact=0.20, astro_k_rec=0.05
            )
        )
        xor_ko.append(
            _eval_single_neuron_tdan_xor(
                mode="ip3r2_ko", seed=s, astro_refractory_mode="asymmetric", astro_k_inact=0.20, astro_k_rec=0.05
            )
        )
    assert (sum(b1_intact) / len(b1_intact)) >= 0.88
    assert (sum(b1_intact) - sum(b1_ko)) / len(b1_intact) >= 0.25
    assert welch_t_pvalue(b1_intact, b1_ko) < 0.02
    assert (sum(b2_ok_list) / len(b2_ok_list)) >= 0.85
    assert (sum(b2_ok_list) - sum(b2_ko_list)) / len(b2_ok_list) >= 0.20
    assert welch_t_pvalue(b2_ok_list, b2_ko_list) < 0.02
    assert (sum(xor_ok) / len(xor_ok)) == 1.0
    assert (sum(xor_ko) / len(xor_ko)) == 1.0

    # 2. Carbenoxolone / Cx43 blockade (`kappa_gap = 0`): 6-node wave >90% abolished + 5-seed acute B1 collapse (p < 0.02)
    wave_in = torch.full((1, 200, 6), 0.21)
    wave_in[:, :12, 0] = 1.65
    sync_ok = ExcitableAstrocyteSyncytium(
        num_astrocytes=6, topology="line", dt=0.12, kappa_gap=0.65, refractory_mode="asymmetric", k_inact=0.14, k_rec=0.02
    )
    sync_cbx = ExcitableAstrocyteSyncytium(
        num_astrocytes=6, topology="line", dt=0.12, kappa_gap=0.0, refractory_mode="asymmetric", k_inact=0.14, k_rec=0.02
    )
    c_ok, _, _ = sync_ok(wave_in, reset=True)
    c_cbx, _, _ = sync_cbx(wave_in, reset=True)
    assert float(c_ok[0, :, 5].max()) >= 0.55
    assert float(c_cbx[0, :, 0].max()) >= float(c_ok[0, :, 0].max())
    remote_drop = 1.0 - float(c_cbx[0, :, 5].max()) / max(float(c_ok[0, :, 5].max()), 1e-6)
    assert remote_drop >= 0.90

    def _eval_only_b1(net_m: TDANNet, s_val: int) -> float:
        net_m.eval()
        bsz = 16
        gen_ev = torch.Generator().manual_seed(5000 + s_val)
        net_m.reset_state(batch_size=bsz)
        a1, b_p, a2 = [], [], []
        for _ in range(14):
            xe, ye = _sample_iso_orth_xor(bsz, ctx_b=False, gen=gen_ev)
            a1.append(_binary_acc(net_m.predict(xe, context_drive=torch.rand((bsz, 1), generator=gen_ev) * 0.06), ye))
        for _ in range(8):
            xc, _ = _sample_iso_orth_xor(bsz, ctx_b=True, gen=gen_ev)
            net_m.predict(xc, context_drive=torch.full((bsz, 1), 1.45))
        for _ in range(16):
            xd, _ = _sample_iso_orth_xor(bsz, ctx_b=True, gen=gen_ev)
            net_m.predict(xd, context_drive=torch.rand((bsz, 1), generator=gen_ev) * 0.06)
        for _ in range(14):
            xe, ye = _sample_iso_orth_xor(bsz, ctx_b=True, gen=gen_ev)
            b_p.append(_binary_acc(net_m.predict(xe, context_drive=torch.rand((bsz, 1), generator=gen_ev) * 0.06), ye))
        for _ in range(95):
            xr, _ = _sample_iso_orth_xor(bsz, ctx_b=False, gen=gen_ev)
            net_m.predict(xr, context_drive=torch.rand((bsz, 1), generator=gen_ev) * 0.06)
        for _ in range(14):
            xe, ye = _sample_iso_orth_xor(bsz, ctx_b=False, gen=gen_ev)
            a2.append(_binary_acc(net_m.predict(xe, context_drive=torch.rand((bsz, 1), generator=gen_ev) * 0.06), ye))
        return 0.5 * (0.5 * (sum(a1) / len(a1) + sum(a2) / len(a2)) + sum(b_p) / len(b_p))

    b1_cbx_intact, b1_cbx_acute = [], []
    for s in seeds:
        net_adult = _make_b1_asym(s)
        b1_cbx_intact.append(_eval_b1_with_net(net_adult, seed=s)["acc"])
        for lyr in net_adult.layers:
            if isinstance(lyr.astrocyte, ExcitableAstrocyteSyncytium):
                lyr.astrocyte.kappa_gap = 0.0
        b1_cbx_acute.append(_eval_only_b1(net_adult, s))
    assert (sum(b1_cbx_intact) - sum(b1_cbx_acute)) / len(seeds) >= 0.15
    assert welch_t_pvalue(b1_cbx_intact, b1_cbx_acute) < 0.02

    # 3. D-APV blockade double dissociation (5 seeds): asymmetric XOR + B3 4-shell collapse (p < 0.02),
    #    while astrocyte Ca2+ wave under REAL non-zero sensory drive (`micro_gain=0.78`) is spared (>= 95%)
    xor_apv, b3_ok_list, b3_apv_list = [], [], []
    bsz_b3 = 8
    for s in seeds:
        xor_apv.append(
            _eval_single_neuron_tdan_xor(
                mode="apv_block", seed=s, astro_refractory_mode="asymmetric", astro_k_inact=0.20, astro_k_rec=0.05
            )
        )
        gen_ev = torch.Generator().manual_seed(7000 + s)
        ev_streams = [[_sample_b3_concentric_shell(tid, n_samples=bsz_b3, gen=gen_ev) for _ in range(16)] for tid in range(4)]
        for abl_mode, bucket in (("none", b3_ok_list), ("wo_dendrite", b3_apv_list)):
            net_b3 = _build_b3_tdan(abl_mode, seed=s)
            for lyr in net_b3.layers:
                lyr.astrocyte = ExcitableAstrocyteSyncytium(
                    num_astrocytes=lyr.num_astrocytes,
                    topology="ring",
                    dt=0.14,
                    kappa_gap=0.01,
                    c_base=0.35,
                    refractory_mode="asymmetric",
                    k_inact=0.08,
                    k_rec=0.04,
                )
            gen_b3 = torch.Generator().manual_seed(3000 + s)
            net_b3.train()
            net_b3.reset_state(batch_size=bsz_b3)
            for tid in range(4):
                net_b3.reset_state(batch_size=bsz_b3, reset_traces=False)
                for _ in range(80):
                    xb, yb = _sample_b3_concentric_shell(tid, n_samples=bsz_b3, gen=gen_b3)
                    net_b3.learn_step(xb, yb, context_drive=None, use_ca_gating=True)
            net_b3.eval()
            t_accs = []
            for tid in range(4):
                net_b3.reset_state(batch_size=bsz_b3)
                a_list = []
                for idx_b, (xe, ye) in enumerate(ev_streams[tid]):
                    pred = net_b3.predict(xe)
                    if idx_b >= 6:
                        a_list.append(_binary_acc(pred, ye))
                t_accs.append(sum(a_list) / len(a_list))
            bucket.append(sum(t_accs) / 4.0)

    assert (sum(xor_apv) / len(xor_apv)) <= 0.75
    assert (sum(b3_ok_list) - sum(b3_apv_list)) / len(seeds) >= 0.10
    assert welch_t_pvalue(b3_ok_list, b3_apv_list) < 0.02

    # Non-zero sensory input + active microdomain coupling (`micro_gain=0.78`) Ca2+ wave sparing under D-APV (5 seeds)
    ca_sparing_ratios = []
    for s in seeds:
        net_apv = TDANNet(
            dims=[2, 13, 1],
            num_branches=2,
            num_astrocytes=4,
            ablation="wo_dendrite",
            micro_gain=0.78,
            tonic_background=0.21,
            astro_refractory_mode="asymmetric",
            astro_k_inact=0.20,
            astro_k_rec=0.05,
            seed=s,
        )
        net_full = TDANNet(
            dims=[2, 13, 1],
            num_branches=2,
            num_astrocytes=4,
            ablation="none",
            micro_gain=0.78,
            tonic_background=0.21,
            astro_refractory_mode="asymmetric",
            astro_k_inact=0.20,
            astro_k_rec=0.05,
            seed=s,
        )
        gen_x = torch.Generator().manual_seed(9000 + s)
        net_apv.eval()
        net_full.eval()
        net_apv.reset_state(batch_size=4)
        net_full.reset_state(batch_size=4)
        p_apv, p_full = 0.0, 0.0
        for t in range(30):
            x_real = torch.randn((4, 2), generator=gen_x) * 1.2
            cue = torch.full((4, 1), 1.45 if t < 8 else 0.0)
            net_apv.predict(x_real, context_drive=cue)
            net_full.predict(x_real, context_drive=cue)
            p_apv = max(p_apv, float(net_apv.layers[0].astrocyte.ca.max()))
            p_full = max(p_full, float(net_full.layers[0].astrocyte.ca.max()))
        ca_sparing_ratios.append(p_apv / max(p_full, 1e-6))
    assert min(ca_sparing_ratios) >= 0.95

    # 4. Norepinephrine alpha1-AR Inverted-U (Yerkes-Dodson): 0x < 1x > 3x (p < 0.02, 5 seeds)
    b2_0x, b2_3x = [], []
    for s in seeds:
        b2_0x.append(_eval_b2_delayed_with_net(_make_b2_asym(s), seed=s, n_eps=100, ne_scale=0.0)["acc"])
        b2_3x.append(
            _eval_b2_delayed_with_net(_make_b2_asym(s), seed=s, n_eps=100, ne_scale=3.0, tonic_ne_stress=1.6)["acc"]
        )
    b2_1x = b2_ok_list
    m0 = sum(b2_0x) / len(b2_0x)
    m1 = sum(b2_1x) / len(b2_1x)
    m3 = sum(b2_3x) / len(b2_3x)
    assert m1 >= 0.85
    assert m1 > m0 + 0.08
    assert m1 > m3 + 0.08
    assert welch_t_pvalue(b2_1x, b2_0x) < 0.02
    assert welch_t_pvalue(b2_1x, b2_3x) < 0.02
    # Verify chronic stress elevates r_pre and crushes novel-burst contrast under asymmetric kinetics
    sync_ne = ExcitableAstrocyteSyncytium(
        num_astrocytes=1, dt=0.12, kappa_gap=0.0, kappa_ne=0.60, refractory_mode="asymmetric", k_inact=0.25, k_rec=0.06
    )
    t_pre, t_pulse = 40, 20
    s_phys = torch.zeros(1, t_pre + t_pulse, 1)
    s_phys[:, t_pre:, :] = 1.5
    c_p, r_p, _ = sync_ne(torch.zeros_like(s_phys), surprise_sequence=s_phys, reset=True)
    contrast_phys = float(c_p[0, t_pre:, 0].max() - c_p[0, t_pre - 1, 0])

    s_str = torch.full((1, t_pre + t_pulse, 1), 1.6)
    s_str[:, t_pre:, :] = 3.1
    c_s, r_s, _ = sync_ne(torch.zeros_like(s_str), surprise_sequence=s_str, reset=True)
    contrast_str = float(c_s[0, t_pre:, 0].max() - c_s[0, t_pre - 1, 0])
    assert float(r_s[0, t_pre - 1, 0]) > float(r_p[0, t_pre - 1, 0]) + 0.40
    assert contrast_phys > contrast_str + 0.30
