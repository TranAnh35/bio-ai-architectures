"""Task 2 Verification Suite — Monostable Excitable 2-Var Ca2+ Dynamics, Regenerative Cx43 Wave & Honest Bio-Validation."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from src.tdan.astrocyte_ca import ExcitableAstrocyteSyncytium, build_cx43_laplacian
from src.tdan.bio_validation import (
    evaluate_out_of_sample_gain,
    extract_grid_dff,
    run_rupprecht2024_centripetal_validation,
    run_synthetic_excitable_positive_control,
)
from tests.test_repo_guardrails import check_bio_metric_anti_tautology

REPO_ROOT = Path(__file__).resolve().parent.parent
RUPPRECHT_DIR = REPO_ROOT / "data" / "rupprecht2024"


def _reference_step_float64(
    c: torch.Tensor,
    r: torch.Tensor,
    micro_input: torch.Tensor,
    surprise: torch.Tensor | None,
    laplacian: torch.Tensor,
    *,
    dt: float,
    v_serca: float,
    k_serca: float,
    lambda_leak: float,
    g_cicr: float,
    theta_cicr: float,
    gamma_cicr: float,
    kappa_ne: float,
    kappa_gap: float,
    tau_ref: float,
    alpha_mod: float,
    c_base: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent scalar-equation reference implementation in float64."""
    c64 = torch.clamp(c.to(torch.float64), min=0.0, max=1.0)
    r64 = torch.clamp(r.to(torch.float64), min=0.0, max=1.0)
    u64 = micro_input.to(torch.float64)
    lap64 = laplacian.to(torch.float64)

    drive = u64 + gamma_cicr * c64
    if surprise is not None:
        s64 = surprise.to(torch.float64)
        if s64.ndim == 1:
            s64 = s64.unsqueeze(-1)
        drive = drive + kappa_ne * s64

    sig0 = 1.0 / (1.0 + math.exp(g_cicr * theta_cicr))
    phi = torch.clamp((torch.sigmoid(g_cicr * (drive - theta_cicr)) - sig0) / (1.0 - sig0), min=0.0)
    serca = v_serca * (c64 * c64) / (k_serca * k_serca + c64 * c64) + lambda_leak * c64
    diff = kappa_gap * torch.matmul(c64, lap64)

    c_next = torch.clamp(c64 + dt * (-serca + (1.0 - r64) * phi - diff), min=0.0, max=1.0)
    r_next = torch.clamp(r64 + (dt / tau_ref) * (c64 - r64), min=0.0, max=1.0)
    mod_gain = torch.tanh(alpha_mod * torch.clamp(c_next - c_base, min=0.0))
    return c_next, r_next, mod_gain


@pytest.mark.parametrize("topology,n_a,rows,cols", [("line", 5, None, None), ("ring", 6, None, None), ("grid", 9, 3, 3)])
def test_ca2_float64_differential(topology: str, n_a: int, rows: int | None, cols: int | None) -> None:
    """Exact 1-to-1 float64 differential match (`atol=1e-9`) at default parameters across line/ring/grid."""
    gen = torch.Generator().manual_seed(42)
    sync = ExcitableAstrocyteSyncytium(
        num_astrocytes=n_a,
        topology=topology,
        grid_rows=rows,
        grid_cols=cols,
    ).double()

    c0 = torch.rand((4, n_a), generator=gen, dtype=torch.float64)
    r0 = torch.rand((4, n_a), generator=gen, dtype=torch.float64)
    u = torch.rand((4, n_a), generator=gen, dtype=torch.float64) * 1.2
    surp = torch.rand((4,), generator=gen, dtype=torch.float64) * 0.8

    st = sync.step_functional(c0, r0, micro_input=u, surprise=surp)
    ref_c, ref_r, ref_m = _reference_step_float64(
        c0,
        r0,
        u,
        surp,
        sync.laplacian,
        dt=sync.dt,
        v_serca=sync.v_serca,
        k_serca=sync.k_serca,
        lambda_leak=sync.lambda_leak,
        g_cicr=sync.g_cicr,
        theta_cicr=sync.theta_cicr,
        gamma_cicr=sync.gamma_cicr,
        kappa_ne=sync.kappa_ne,
        kappa_gap=sync.kappa_gap,
        tau_ref=sync.tau_ref,
        alpha_mod=sync.alpha_mod,
        c_base=sync.c_base,
    )

    assert torch.allclose(st.c, ref_c, atol=1e-9, rtol=0.0)
    assert torch.allclose(st.r, ref_r, atol=1e-9, rtol=0.0)
    assert torch.allclose(st.mod_gain, ref_m, atol=1e-9, rtol=0.0)


def test_ca2_resting_fixed_point_and_default_subthreshold_energy_dissipation() -> None:
    """Exact resting fixed point `(0, 0)` and strict subthreshold Lyapunov decay at EXACT DEFAULT params on 4x4 grid."""
    sync = ExcitableAstrocyteSyncytium(num_astrocytes=16, topology="grid", grid_rows=4, grid_cols=4).double()
    assert sync.cfl_positivity < 0.99 and sync.cfl_spectral < 0.99

    # 1. Exact resting equilibrium at I=0, c=0, r=0
    zero_u = torch.zeros(1, 16, dtype=torch.float64)
    st0 = sync.step_functional(zero_u, zero_u, zero_u)
    assert float(st0.c.abs().max()) <= 1e-12
    assert float(st0.r.abs().max()) <= 1e-12
    assert float(st0.mod_gain.abs().max()) <= 1e-12

    # 2. Strict subthreshold energy decay E(t+1) < E(t) at EXACT DEFAULTS on 4x4 grid (no lowering dt/kappa_gap!)
    gen = torch.Generator().manual_seed(7)
    c = torch.rand((1, 16), generator=gen, dtype=torch.float64) * 0.25 + 0.02
    r = torch.zeros_like(c)
    energies = [0.5 * float((c * c).sum())]
    for _ in range(150):
        st = sync.step_functional(c, r, zero_u)
        c, r = st.c, st.r
        energies.append(0.5 * float((c * c).sum()))

    for t in range(len(energies) - 1):
        assert energies[t + 1] < energies[t] + 1e-12, f"Energy failed to dissipate at step {t}: {energies[t]} -> {energies[t+1]}"
    assert energies[-1] < 1e-4, f"Subthreshold Ca2+ failed to return to baseline: final E={energies[-1]:.6f}"


def test_ca2_monostable_excitable_properties_regenerative_wave_and_2pole_challenge() -> None:
    """Verify all 4 excitable properties + Reviewer #2 Killer Falsifying Experiments (Parts A & B) + 10k stability."""
    # (1) Subthreshold noise filtering: sustained drive u in [0, 0.25] stays << 0.15
    sync_sub = ExcitableAstrocyteSyncytium(num_astrocytes=1, topology="line")
    gen = torch.Generator().manual_seed(11)
    u_sub = torch.clamp(0.18 + 0.04 * torch.randn((300, 1), generator=gen), min=0.0, max=0.25)
    c_sub, _, _ = sync_sub(u_sub, reset=True)
    assert float(c_sub.max()) < 0.08, f"Subthreshold filtering failed: max(c)={float(c_sub.max()):.4f} >= 0.08"

    # (2) All-or-none post-stimulus CICR self-amplification (Reviewer #2 Part A1)
    sync_pulse = ExcitableAstrocyteSyncytium(num_astrocytes=1, topology="line")
    u_pulse = torch.zeros(300, 1)
    u_pulse[:10, 0] = 0.90  # Brief suprathreshold pulse, then ZERO input
    c_pulse, _, _ = sync_pulse(u_pulse, reset=True)
    c_at_offset = float(c_pulse[9, 0])
    c_post_peak = float(c_pulse[10:, 0].max())
    assert c_post_peak > c_at_offset + 0.15, (
        f"No post-stimulus all-or-none CICR self-amplification: c[9]={c_at_offset:.3f} -> post_peak={c_post_peak:.3f}"
    )
    assert float(c_pulse[-1, 0]) < 0.01, f"Failed to return to resting baseline after burst: {float(c_pulse[-1, 0]):.4f}"

    # (3) Suprathreshold CICR burst + Refractory recovery >= 30% under CONSTANT sustained drive
    sync_sup = ExcitableAstrocyteSyncytium(num_astrocytes=1, topology="line")
    u_const = torch.full((500, 1), 0.90)
    c_sup, r_sup, _ = sync_sup(u_const, reset=True)
    peak_c = float(c_sup.max())
    final_c = float(c_sup[-1, 0])
    drop_frac = (peak_c - final_c) / max(peak_c, 1e-6)
    assert peak_c > 0.85 and drop_frac >= 0.35 and float(r_sup[-1, 0]) > 0.35

    # (4) True Regenerative Cx43 Soliton Wave on 6-node primed syncytium (Reviewer #2 Part A2)
    # Priming tone u_bg=0.22 stays completely silent alone (c < 0.04), but pulse on node 0 ignites undamped wave!
    sync_wave_on = ExcitableAstrocyteSyncytium(num_astrocytes=6, topology="line")
    sync_wave_off = ExcitableAstrocyteSyncytium(num_astrocytes=6, topology="line", gamma_cicr=0.0)
    u_bg_only = torch.full((300, 6), 0.22)
    c_bg_only, _, _ = sync_wave_on(u_bg_only, reset=True)
    assert float(c_bg_only.max()) < 0.05, "Priming background must remain subthreshold when unstimulated"

    u_wave = torch.full((350, 6), 0.22)
    u_wave[:30, 0] = 1.0  # Stimulate ONLY node 0
    c_on, _, _ = sync_wave_on(u_wave, reset=True)
    c_off, _, _ = sync_wave_off(u_wave, reset=True)
    t_peaks = [int(torch.argmax(c_on[:, k])) for k in range(6)]
    assert t_peaks[0] < t_peaks[1] < t_peaks[2] < t_peaks[3] < t_peaks[4] < t_peaks[5], (
        f"Finite-speed regenerative wave ordering failed: {t_peaks}"
    )
    # Regenerative wave maintains > 0.55 amplitude all the way to node 5, whereas CICR-ablated collapses < 0.05!
    assert float(c_on[:, 3].max()) > 0.55 and float(c_on[:, 5].max()) > 0.55
    assert float(c_off[:, 3].max()) < 0.06 and float(c_off[:, 5].max()) < 0.04
    assert float(c_on[:, 3].max()) > 10.0 * float(c_off[:, 3].max())

    # (5) Reviewer #2 Part B: Beats matched 2-pole linear adapting filter on SNR & refractory suppression + recovery!
    gen_b = torch.Generator().manual_seed(0)
    u_b = torch.rand((600, 1), generator=gen_b) * 0.25
    u_b[80:95, 0] = 0.90  # Burst 1
    u_b[150:165, 0] = 0.90  # Burst 2 (inside refractory window)
    u_b[420:435, 0] = 0.90  # Burst 3 (after full recovery)
    sync_b = ExcitableAstrocyteSyncytium(num_astrocytes=1, topology="line")
    c_b, _, _ = sync_b(u_b, reset=True)
    snr_tdan = float(c_b[80:140, 0].max()) / (float(c_b[15:75, 0].max()) + 1e-6)
    b1 = float(c_b[80:140, 0].max())
    b2 = float(c_b[150:220, 0].max())
    b3 = float(c_b[420:500, 0].max())
    # Matched 2-pole linear adapting filter
    cl, rl = 0.0, 0.0
    cl_hist = []
    for t in range(600):
        cl_n = 0.88 * cl + 0.12 * (float(u_b[t, 0]) - 0.65 * rl)
        rl_n = 0.985 * rl + 0.015 * cl
        cl, rl = cl_n, rl_n
        cl_hist.append(cl)
    cl_t = torch.tensor(cl_hist)
    snr_lin = float(cl_t[80:140].max()) / (float(cl_t[15:75].max()) + 1e-6)
    assert snr_tdan > 5.0 * snr_lin, f"TDAN SNR ({snr_tdan:.1f}x) failed to crush 2-pole linear ({snr_lin:.1f}x)"
    assert b2 / b1 < 0.65, f"Insufficient refractory suppression: b2/b1={b2/b1:.2f}"
    assert b3 / b1 > 0.85, f"Failed monostable recovery before burst 3: b3/b1={b3/b1:.2f}"

    # (6) 10,000-step long-horizon stability with random mixed inputs & NE surprise
    sync_long = ExcitableAstrocyteSyncytium(num_astrocytes=8, topology="ring")
    sync_long.reset_state(batch_size=1)
    gen_long = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for step_idx in range(10_000):
            u_t = torch.rand((1, 8), generator=gen_long) * (1.2 if (step_idx % 200) < 40 else 0.25)
            surp_t = torch.rand((1,), generator=gen_long) * 0.5
            st = sync_long.step(u_t, surprise=surp_t)
            if step_idx % 1000 == 0 or step_idx == 9_999:
                assert torch.isfinite(st.c).all() and torch.isfinite(st.r).all() and torch.isfinite(st.mod_gain).all()
                assert float(st.c.min()) >= 0.0 and float(st.c.max()) <= 1.0
                assert float(st.r.min()) >= 0.0 and float(st.r.max()) <= 1.0


def test_ca2_alive_during_eval_without_labels() -> None:
    """Ca2+ and refractory `r` MUST evolve dynamically during `model.eval()` on unlabeled streams."""
    sync = ExcitableAstrocyteSyncytium(num_astrocytes=4, topology="ring")
    sync.eval()
    assert not sync.training

    stream = torch.zeros(360, 4)
    stream[20:80, 0] = 0.95
    stream[20:80, 1] = 0.95

    with torch.no_grad():
        c_hist, r_hist, m_hist = sync(stream, reset=True)

    assert float(c_hist[:20].abs().max()) <= 1e-7
    assert float(c_hist[20:110, 0].max()) > 0.55
    assert float(m_hist[20:110, 0].max()) > 0.50
    assert float(r_hist[20:130, 0].max()) > 0.30
    assert float(c_hist[20:140, 2].max()) > 0.10
    assert float(c_hist[-1].max()) < 0.02


def test_cfl_positivity_spectral_guards_checkpoint_and_dtype_safety() -> None:
    """Verify exact spectral/positivity CFL guards, resting stability guard, persistent=False, dtype & surprise safety."""
    lap = build_cx43_laplacian(16, topology="grid", grid_rows=4, grid_cols=4)
    assert torch.allclose(lap, lap.T, atol=1e-7)
    assert torch.allclose(lap.sum(dim=-1), torch.zeros(16), atol=1e-7)
    assert float(torch.linalg.eigvalsh(lap).min()) >= -1e-6

    # Reviewer #2's exact 8x8 period-2 checkerboard failure case MUST be rejected!
    with pytest.raises(ValueError, match="CFL"):
        ExcitableAstrocyteSyncytium(
            num_astrocytes=64, topology="grid", grid_rows=8, grid_cols=8, dt=0.25, kappa_gap=0.90
        )

    # Unstable resting equilibrium (gamma_cicr * g_cicr * sig0 >= lambda_leak) MUST be rejected!
    with pytest.raises(ValueError, match="Unstable resting equilibrium"):
        ExcitableAstrocyteSyncytium(
            num_astrocytes=4, topology="line", g_cicr=2.0, theta_cicr=0.1, gamma_cicr=1.0, lambda_leak=0.1
        )

    # Checkpoint batch-size invariance (persistent=False for ca/ref) + dtype safety + surprise alignment
    sync = ExcitableAstrocyteSyncytium(num_astrocytes=4, topology="line")
    st_b = sync.step(torch.rand(5, 4, dtype=torch.float64), surprise=torch.rand(5, dtype=torch.float64))
    assert st_b.c.shape == (5, 4) and st_b.c.dtype == torch.float64

    fresh = ExcitableAstrocyteSyncytium(num_astrocytes=4, topology="line")
    fresh.load_state_dict(sync.state_dict())  # MUST NOT fail despite batch_size=5 resize!
    assert "ca" not in sync.state_dict() and "ref" not in sync.state_dict()

    # 1D per-astrocyte surprise [A] with 1D input [A] must stay batch_size=1 (no [A, A] silent broadcast!)
    st_1 = fresh.step(torch.rand(4), surprise=torch.rand(4))
    assert st_1.c.shape == (1, 4)


def test_causal_dff_no_future_leakage_anti_tautology_and_positive_control() -> None:
    """Verify causal F0 has zero future leakage, 3-surrogate Anti-Tautology PASS, and synthetic positive control PASS."""
    # 1. Causal extract_grid_dff(baseline_end=split) must be 100% invariant to future frame perturbations
    gen = torch.Generator().manual_seed(3)
    mov1 = torch.rand((120, 16, 16), generator=gen) * 100.0 + 200.0
    mov2 = mov1.clone()
    mov2[60:] = mov2[60:] * 3.0 + 500.0
    dff1 = extract_grid_dff(mov1, 4, 4, baseline_end=60)
    dff2 = extract_grid_dff(mov2, 4, 4, baseline_end=60)
    assert torch.allclose(dff1[:60], dff2[:60], atol=1e-7)

    # 2. Anti-Tautology across ALL 3 null surrogates (white noise, independent & joint multivariate phase-shuffle)
    passed, mean_null = check_bio_metric_anti_tautology(
        evaluate_out_of_sample_gain,
        max_allowed_null_score=0.05,
        n_trials=5,
    )
    assert passed, f"Bio-validation failed 3-surrogate Anti-Tautology: mean_null={mean_null:.4f} > 0.05"
    # Negative null gain is expected & desirable on joint linear surrogates (Linear EMA wins on linear data!)
    assert mean_null <= 0.05

    # 3. Positive control: on genuine upstream-drive excitable data, canonical TDAN decisively beats Linear EMA!
    pos = run_synthetic_excitable_positive_control(n_trials=8)
    assert pos["r2_tdan_mean"] > 0.70, f"Positive control TDAN R2 too low: {pos}"
    assert pos["bounded_r2_gain_mean"] > 0.20, f"Positive control failed to beat EMA decisively: {pos}"
    assert pos["wins"] == 8 and pos["p_paired"] < 0.01, f"Positive control not statistically significant: {pos}"


@pytest.mark.skipif(not any(RUPPRECHT_DIR.glob("*.tif")), reason="data/rupprecht2024/*.tif not present")
def test_rupprecht2024_real_recordings_honest_l2_validation() -> None:
    """Honest LORO validation on all 14 real 2-photon recordings (ADR-001: Fidelity Grade L2 on video-only excerpts)."""
    res = run_rupprecht2024_centripetal_validation(str(RUPPRECHT_DIR))
    assert res["num_recordings"] == 14
    assert res["positive_lag_count"] == 14
    assert res["mean_centripetal_lag_frames"] >= 5.0
    assert res["r2_tdan_adapted_mean"] > 0.65
    assert res["pearson_tdan_adapted_mean"] > 0.85
    assert res["fidelity_grade"] == "L2"
