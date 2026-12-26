"""Task 9 & Task 14 Verification Suite — Strictly Causal Multimodal LC-NE/Arousal -> Astrocyte Ca2+."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from src.tdan.bio_validation import (
    TASK14_BASELINE_NAMES,
    TASK14_MODEL_NAMES,
    _fit_ols_1d,
    _simulate_l1_model,
    _simulate_l1_model_batch,
    causal_ema_baseline_subtract,
    default_asymmetric_l1_model_grids,
    duss2026_asymmetric_l1_grids,
    evaluate_asymmetric_l1_out_of_sample_gain,
    evaluate_l1_out_of_sample_gain,
    evaluate_multimodal_l1_cohort,
    generate_asymmetric_lc_ne_positive_control,
    generate_multimodal_lc_ne_positive_control,
    run_duss2026_asymmetric_l1_validation,
    run_duss2026_l1_validation,
    run_excitable_ca_1d,
    run_excitable_ca_population,
    run_heterogeneous_static_ln,
    run_linear_two_pole,
    run_multi_timescale_linear_ema_bank,
    run_static_threshold_ln,
)
from src.tdan.astrocyte_ca import ExcitableAstrocyteSyncytium, build_heterogeneous_astrocyte_profile
from tests.test_repo_guardrails import check_bio_metric_anti_tautology, phase_shuffle_1d

REPO_ROOT = Path(__file__).resolve().parent.parent
DUSS_COMPACT_BUNDLE = REPO_ROOT / "data" / "neuro_l1" / "duss2026_astrocytes_compact.pt"


def test_l1_operators_float64_differential_and_strict_causality() -> None:
    """Exact float64 differential match (`atol <= 1e-8`) + zero future leakage across all 5 causal models."""
    gen = torch.Generator().manual_seed(17)
    raw = torch.randn((160,), generator=gen, dtype=torch.float64) * 0.5 + 1.2
    raw[60:80] += 2.5

    # 1. Differential float64 check for causal_ema_baseline_subtract
    alpha_b, scale_b = 0.02, 1.5
    got_sub = causal_ema_baseline_subtract(raw, alpha_base=alpha_b, scale=scale_b, clamp_nonneg=True)
    ref_sub = torch.empty_like(raw)
    base = float(raw[0])
    for t in range(raw.shape[0]):
        x_t = float(raw[t])
        base = (1.0 - alpha_b) * base + alpha_b * x_t
        ref_sub[t] = max(0.0, (x_t - base) / scale_b)
    assert torch.allclose(got_sub, ref_sub, atol=1e-9, rtol=0.0)

    # 2. Differential float64 check for Linear 2-Pole & Static-Threshold LN
    drive = got_sub
    ar, ad, ag, aa = 0.22, 0.08, 0.40, 0.02
    got_2p = run_linear_two_pole(drive, alpha_rise=ar, alpha_decay=ad, adapt_gain=ag, alpha_adapt=aa)
    ref_2p = torch.empty_like(drive)
    z, x, w = 0.0, 0.0, 0.0
    for t in range(drive.shape[0]):
        z_n = (1.0 - ar) * z + ar * float(drive[t])
        x_n = (1.0 - ad) * x + ad * (z - ag * w)
        w_n = (1.0 - aa) * w + aa * x
        z, x, w = z_n, x_n, w_n
        ref_2p[t] = x
    assert torch.allclose(got_2p, ref_2p, atol=1e-9, rtol=0.0)

    gain_nl, theta_nl = 10.0, 0.35
    got_ln = run_static_threshold_ln(drive, alpha_rise=ar, alpha_decay=ad, gain_nl=gain_nl, theta_nl=theta_nl)
    lin_no_ad = run_linear_two_pole(drive, alpha_rise=ar, alpha_decay=ad, adapt_gain=0.0)
    sig0 = 1.0 / (1.0 + math.exp(gain_nl * theta_nl))
    ref_ln = torch.clamp((torch.sigmoid(gain_nl * (lin_no_ad - theta_nl)) - sig0) / (1.0 - sig0), min=0.0)
    assert torch.allclose(got_ln, ref_ln, atol=1e-9, rtol=0.0)

    # 3. Exact `wo_Refractory` ablation keeps r(t) == 0 everywhere while full TDAN builds r(t) > 0
    sustained = torch.full((260,), 0.90, dtype=torch.float64)
    c_full, r_full = run_excitable_ca_1d(sustained, enable_refractory=True)
    c_noref, r_noref = run_excitable_ca_1d(sustained, enable_refractory=False)
    assert float(r_noref.abs().max()) == 0.0
    assert float(r_full[-1]) > 0.35
    assert float(c_noref[-1]) > float(c_full[-1]) + 0.30

    # 4. Strict causality check: corrupting future t >= 45 leaves outputs at t < 45 bit-identical
    # Covers BOTH fixed scale AND causal running-MAD normalization (`scale=None`, used on Duss 2026 pupil/paw)
    split = 45
    raw_corrupt = raw.clone()
    raw_corrupt[split:] = raw_corrupt[split:] + 1e4
    sub_orig = causal_ema_baseline_subtract(raw, alpha_base=0.02, scale=1.5)
    sub_corr = causal_ema_baseline_subtract(raw_corrupt, alpha_base=0.02, scale=1.5)
    assert torch.allclose(sub_orig[:split], sub_corr[:split], atol=1e-12, rtol=0.0)

    # Differential float64 + strict causality for causal running-MAD normalization (`scale=None`)
    got_mad = causal_ema_baseline_subtract(raw, alpha_base=0.02, scale=None, alpha_scale=0.02, scale_floor=1e-2)
    ref_mad = torch.empty_like(raw)
    b_m = float(raw[0])
    s_m = 1e-2
    for t in range(raw.shape[0]):
        x_t = float(raw[t])
        b_m = 0.98 * b_m + 0.02 * x_t
        diff = x_t - b_m
        s_m = 0.98 * s_m + 0.02 * abs(diff)
        ref_mad[t] = max(0.0, diff / max(s_m, 1e-2))
    assert torch.allclose(got_mad, ref_mad, atol=1e-9, rtol=0.0)
    mad_corr = causal_ema_baseline_subtract(
        raw_corrupt, alpha_base=0.02, scale=None, alpha_scale=0.02, scale_floor=1e-2
    )
    assert torch.allclose(got_mad[:split], mad_corr[:split], atol=1e-12, rtol=0.0)

    assert torch.allclose(
        run_linear_two_pole(sub_orig)[:split],
        run_linear_two_pole(sub_corr)[:split],
        atol=1e-12,
        rtol=0.0,
    )
    assert torch.allclose(
        run_static_threshold_ln(sub_orig)[:split],
        run_static_threshold_ln(sub_corr)[:split],
        atol=1e-12,
        rtol=0.0,
    )
    c_o, r_o = run_excitable_ca_1d(sub_orig, enable_refractory=True)
    c_c, r_c = run_excitable_ca_1d(sub_corr, enable_refractory=True)
    assert torch.allclose(c_o[:split], c_c[:split], atol=1e-12, rtol=0.0)
    assert torch.allclose(r_o[:split], r_c[:split], atol=1e-12, rtol=0.0)


def test_l1_anti_tautology_three_surrogate_families() -> None:
    """L1 out-of-sample gain MUST NOT exceed 0.05 on white noise, indep. or joint phase-shuffled AR(1)."""
    passed, worst_null = check_bio_metric_anti_tautology(
        evaluate_l1_out_of_sample_gain,
        max_allowed_null_score=0.05,
        n_trials=5,
    )
    assert passed, f"Task 9 L1 metric FAILED 3-surrogate Anti-Tautology: worst_family_mean={worst_null:.4f} > 0.05"

    # Cohort-level grid-searched Anti-Tautology: actual `evaluate_multimodal_l1_cohort` MUST NOT claim false gain
    small_grids = {
        "linear_ema": [{"eta": 0.05}, {"eta": 0.12}],
        "linear_2pole": [
            {"alpha_rise": 0.25, "alpha_decay": 0.08, "adapt_gain": 0.0, "alpha_adapt": 0.02},
            {"alpha_rise": 0.20, "alpha_decay": 0.05, "adapt_gain": 0.4, "alpha_adapt": 0.015},
        ],
        "static_ln": [
            {"alpha_rise": 0.25, "alpha_decay": 0.08, "gain_nl": 8.0, "theta_nl": 0.35},
            {"alpha_rise": 0.20, "alpha_decay": 0.05, "gain_nl": 10.0, "theta_nl": 0.45},
        ],
        "wo_refractory": [
            {"dt": 0.12, "theta_cicr": 0.56, "scale_in": 1.0, "tau_ref": 7.0},
            {"dt": 0.08, "theta_cicr": 0.48, "scale_in": 1.5, "tau_ref": 7.0},
        ],
        "tdan_excitable": [
            {"dt": 0.12, "theta_cicr": 0.56, "scale_in": 1.0, "tau_ref": 7.0},
            {"dt": 0.08, "theta_cicr": 0.48, "scale_in": 1.5, "tau_ref": 5.5},
        ],
    }
    for fam_name, is_phase_shuf in (("white_noise", False), ("joint_phase_shuffled_ar1", True)):
        null_sessions = []
        for idx in range(4):
            gen = torch.Generator().manual_seed(900 + idx + (50 if is_phase_shuf else 0))
            raw_pair = torch.randn((240, 2), generator=gen)
            if is_phase_shuf:
                ar = torch.zeros_like(raw_pair)
                for t in range(1, 240):
                    ar[t] = 0.88 * ar[t - 1] + 0.12 * raw_pair[t]
                ar[:, 1] = 0.7 * ar[:, 0] + 0.3 * ar[:, 1]
                raw_pair = phase_shuffle_1d(ar, seed=700 + idx, joint=True)
            drive = torch.clamp(causal_ema_baseline_subtract(raw_pair[:, 0], scale=None), max=3.0)
            null_sessions.append(
                {
                    "session_id": f"{fam_name}_{idx}",
                    "group_id": f"grp_{idx}",
                    "drive": drive,
                    "target_ca": raw_pair[:, 1],
                }
            )
        null_res = evaluate_multimodal_l1_cohort(null_sessions, model_grids=small_grids)
        assert not null_res["beats_all_four_baselines_p05"], f"Cohort evaluator falsely passed on {fam_name}: {null_res}"
        best_base_r2 = max(
            0.0,
            null_res["r2_linear_ema_mean"],
            null_res["r2_linear_2pole_mean"],
            null_res["r2_static_ln_mean"],
            null_res["r2_wo_refractory_mean"],
        )
        bounded_gain = max(0.0, null_res["r2_tdan_excitable_mean"]) - best_base_r2
        assert bounded_gain <= 0.05, f"Cohort evaluator false R2 gain {bounded_gain:.4f} > 0.05 on {fam_name}"


def test_l1_multimodal_lc_ne_synthetic_positive_control_beats_all_four_baselines() -> None:
    """In-family positive control: full TDAN decisively beats EMA, 2-Pole, Static-LN AND wo_Refractory out-of-sample."""
    cohort = generate_multimodal_lc_ne_positive_control(n_sessions=8, t_len=640, seed=123)
    res = evaluate_multimodal_l1_cohort(cohort)

    assert res["beats_all_four_baselines_p05"], f"TDAN failed to beat all 4 baselines on positive control: {res}"
    assert res["r2_tdan_excitable_mean"] > 0.90
    for baseline in ("linear_ema", "linear_2pole", "static_ln", "wo_refractory"):
        assert res[f"r2_gain_vs_{baseline}"] > 0.10, (
            f"Insufficient positive-control R2 gain vs {baseline}: {res[f'r2_gain_vs_{baseline}']:.4f}"
        )
        assert res[f"p_r2_group_vs_{baseline}"] < 0.01, (
            f"Positive-control group p-value vs {baseline} too large: {res[f'p_r2_group_vs_{baseline}']:.4e}"
        )

    # Shift-invariant evoked desensitization ratio tracks paired-pulse adaptation far better than LN or r==0
    assert res["desensitization_ratio_target"] < 0.70
    assert res["desensitization_err_tdan_excitable"] < 0.10
    assert res["desensitization_err_tdan_excitable"] < 0.5 * res["desensitization_err_static_ln"]
    assert res["desensitization_err_tdan_excitable"] < 0.5 * res["desensitization_err_wo_refractory"]


@pytest.mark.skipif(
    not DUSS_COMPACT_BUNDLE.is_file(),
    reason="External Duss et al. (2026) Zenodo 18672975 compact bundle not present locally.",
)
def test_l1_duss2026_real_multimodal_cohort_honest_adr003() -> None:
    """Verify real Duss et al. (2026) 4-mouse cohort reproduces honest ADR-003 across ALL 16 physiological sessions."""
    # 1. Full 16-session physiological cohort (A + B across all 4 mice — zero cherry-picking!)
    res_ab = run_duss2026_l1_validation(
        str(DUSS_COMPACT_BUNDLE), drive_mode="opto_only", conditions=("A", "B"), target_fs=1.0
    )
    assert res_ab["num_sessions"] == 16 and res_ab["num_groups"] == 4
    assert not res_ab["beats_all_four_baselines_p05"]
    assert res_ab["fidelity_grade"] == "L2"
    # Honest negative result on full 16-session population FOV: TDAN trails Linear EMA, while beating wo_refractory
    assert res_ab["r2_tdan_excitable_mean"] < res_ab["r2_linear_ema_mean"]
    assert res_ab["r2_tdan_excitable_mean"] > res_ab["r2_wo_refractory_mean"]

    # 2. Pure optogenetic LC-NE anesthesia subset (4 independent mice)
    res_a = run_duss2026_l1_validation(
        str(DUSS_COMPACT_BUNDLE), drive_mode="opto_only", conditions=("A",), target_fs=1.0
    )
    assert res_a["num_sessions"] == 4 and res_a["num_groups"] == 4
    assert res_a["r2_tdan_excitable_mean"] > 0.55
    assert res_a["pearson_tdan_excitable_mean"] > 0.85
    assert res_a["r2_tdan_excitable_mean"] > res_a["r2_static_ln_mean"]
    assert res_a["r2_tdan_excitable_mean"] > res_a["r2_linear_2pole_mean"]
    assert res_a["r2_tdan_excitable_mean"] > res_a["r2_linear_ema_mean"]
    assert not res_a["beats_all_four_baselines_p05"]
    assert res_a["fidelity_grade"] == "L2"


# =============================================================================
# Task 14 — Asymmetric Li-Rinzel Heterogeneous Population L1 Verification Suite
# =============================================================================


def test_task14_multi_compartment_operators_float64_causality_and_batch_parity() -> None:
    """Differential float64 (`atol<=1e-8`), strict causality, equal-budget grids, and batch parity."""
    gen = torch.Generator().manual_seed(41)
    drive = torch.clamp(torch.randn((140,), generator=gen, dtype=torch.float64) * 0.35 + 0.35, min=0.0, max=2.5)
    drive[40:55] = 1.4

    # 1. Float64 differential check for Multi-Timescale Linear EMA Bank (unweighted mean of A EMAs)
    num_nodes = 6
    ef, es = 0.25, 0.005
    got_bank = run_multi_timescale_linear_ema_bank(drive, num_nodes=num_nodes, eta_fast=ef, eta_slow=es)
    ref_bank = torch.empty_like(drive)
    etas = [ef * ((es / ef) ** (a / float(num_nodes - 1))) for a in range(num_nodes)]
    states = [0.0 for _ in range(num_nodes)]
    for t in range(drive.shape[0]):
        u_t = float(drive[t])
        for a in range(num_nodes):
            states[a] = (1.0 - etas[a]) * states[a] + etas[a] * u_t
        ref_bank[t] = sum(states) / float(num_nodes)
    assert torch.allclose(got_bank, ref_bank, atol=1e-9, rtol=0.0)

    # 2. Float64 differential check for Heterogeneous Static-LN (unweighted mean of A zero-anchored sigmoids)
    ar, ad = 0.20, 0.04
    g_rng, th_rng = (6.0, 14.0), (0.08, 0.42)
    got_hln = run_heterogeneous_static_ln(
        drive, num_nodes=num_nodes, alpha_rise=ar, alpha_decay=ad, gain_range=g_rng, theta_range=th_rng
    )
    lin_x = run_linear_two_pole(drive, alpha_rise=ar, alpha_decay=ad, adapt_gain=0.0)
    ref_hln = torch.zeros_like(drive)
    for a in range(num_nodes):
        s = a / float(num_nodes - 1)
        g_a = g_rng[0] + (g_rng[1] - g_rng[0]) * s
        th_a = th_rng[0] + (th_rng[1] - th_rng[0]) * s
        s0 = 1.0 / (1.0 + math.exp(g_a * th_a))
        ref_hln = ref_hln + torch.clamp((torch.sigmoid(g_a * (lin_x - th_a)) - s0) / (1.0 - s0), min=0.0)
    ref_hln = ref_hln / float(num_nodes)
    assert torch.allclose(got_hln, ref_hln, atol=1e-9, rtol=0.0)

    # 3. Float64 differential check for Asymmetric Heterogeneous ExcitableCa population (unweighted mean)
    c_pop, r_pop = run_excitable_ca_population(
        drive,
        num_astrocytes=num_nodes,
        dt=0.05,
        kappa_gap=0.15,
        theta_range=(0.20, 0.72),
        g_range=(6.0, 14.0),
        k_rec_range=(0.10, 0.035),
        rho_range=(45.0, 15.0),
        scale_in=1.2,
        enable_refractory=True,
    )
    prof = build_heterogeneous_astrocyte_profile(
        num_astrocytes=num_nodes,
        theta_range=(0.20, 0.72),
        g_range=(6.0, 14.0),
        k_rec_range=(0.10, 0.035),
        rho_range=(45.0, 15.0),
        gamma_cicr_base=1.25,
        lambda_leak=0.20,
    )
    sync_ref = ExcitableAstrocyteSyncytium(
        num_astrocytes=num_nodes,
        topology="line",
        dt=0.05,
        kappa_gap=0.15,
        refractory_mode="asymmetric",
        heterogeneous_profile=prof,
    ).double()
    sync_ref.eval()
    u_ref = torch.clamp(drive * 1.2, min=0.0, max=3.0).view(-1, 1).expand(-1, num_nodes)
    with torch.no_grad():
        c_full, r_full, _ = sync_ref(u_ref, reset=True)
    assert torch.allclose(c_pop, c_full.mean(dim=-1), atol=1e-9, rtol=0.0)
    assert torch.allclose(r_pop, r_full.mean(dim=-1), atol=1e-9, rtol=0.0)

    c_hnoref, r_hnoref = run_excitable_ca_population(drive, num_astrocytes=num_nodes, enable_refractory=False)
    assert float(r_hnoref.abs().max()) == 0.0
    assert float(r_pop.max()) > 0.25

    # 4. Strict causality check across all 3 new operators (future corruption at t >= 50 leaves t < 50 bit-identical)
    split = 50
    drive_corr = drive.clone()
    drive_corr[split:] = drive_corr[split:] + 1e3
    assert torch.allclose(
        run_multi_timescale_linear_ema_bank(drive)[:split],
        run_multi_timescale_linear_ema_bank(drive_corr)[:split],
        atol=1e-12,
        rtol=0.0,
    )
    assert torch.allclose(
        run_heterogeneous_static_ln(drive)[:split],
        run_heterogeneous_static_ln(drive_corr)[:split],
        atol=1e-12,
        rtol=0.0,
    )
    c_p1, r_p1 = run_excitable_ca_population(drive)
    c_p2, r_p2 = run_excitable_ca_population(drive_corr)
    assert torch.allclose(c_p1[:split], c_p2[:split], atol=1e-12, rtol=0.0)
    assert torch.allclose(r_p1[:split], r_p2[:split], atol=1e-12, rtol=0.0)

    # 5. Exact batch-vs-single parity across ALL 9 models with heterogeneous lengths (zero cross-session coupling)
    d2 = drive[:95] * 0.7 + 0.1
    d3 = drive[:120] * 1.1
    d_list = [drive, d2, d3]
    grids = duss2026_asymmetric_l1_grids()
    assert len(TASK14_MODEL_NAMES) == 9
    for m in TASK14_MODEL_NAMES:
        assert len(grids[m]) == 12, f"Unequal Duss 2026 grid budget for {m}: {len(grids[m])} != 12"
        cfg = grids[m][0]
        batched = _simulate_l1_model_batch(m, d_list, cfg)
        singles = [_simulate_l1_model(m, d_i, cfg) for d_i in d_list]
        for b_out, s_out in zip(batched, singles):
            assert torch.allclose(b_out, s_out, atol=1e-12, rtol=0.0), f"Batch mismatch on {m}"

    pos_grids = default_asymmetric_l1_model_grids()
    for m in TASK14_MODEL_NAMES:
        assert len(pos_grids[m]) == 8, f"Unequal positive-control grid budget for {m}: {len(pos_grids[m])} != 8"

    # 6. Strict 2-DOF positive-slope OLS prevents sign inversion on anti-correlated inputs
    x_neg = torch.linspace(0.0, 1.0, 50, dtype=torch.float64)
    y_neg = -3.0 * x_neg + 5.0
    sl_pos, ic_pos = _fit_ols_1d(x_neg, y_neg, positive_slope=True)
    assert sl_pos > 0.0 and sl_pos <= 1e-8
    assert abs(ic_pos - float(y_neg.mean())) < 1e-6


def test_task14_desensitization_mae_prevents_sign_cancellation() -> None:
    """Verify per-session desensitization MAE catches opposite-sign (+0.4/-0.4) errors that cohort-diff hides."""
    t_len = 220
    drive = torch.zeros(t_len, dtype=torch.float64)
    drive[30:40] = 1.0
    drive[130:140] = 1.0

    # Session 0 target has ratio 0.60, Session 1 target has ratio 1.40 -> cohort mean target == 1.00
    # Linear EMA has identical ratio ~1.00 on both -> cohort_diff ~ 0.00, while true per-session MAE ~ 0.40!
    base_resp = run_linear_two_pole(drive, alpha_rise=0.25, alpha_decay=0.08, adapt_gain=0.0)
    y0 = base_resp.clone()
    y0[125:] = y0[125:] * 0.60
    y1 = base_resp.clone()
    y1[125:] = y1[125:] * 1.40

    sessions = [
        {"session_id": "s0", "group_id": "g0", "drive": drive, "target_ca": y0, "pulse_windows": [(30, 70), (130, 170)]},
        {"session_id": "s1", "group_id": "g1", "drive": drive, "target_ca": y1, "pulse_windows": [(30, 70), (130, 170)]},
    ]
    tiny_grids = {
        "linear_ema": [{"eta": 0.12}],
        "tdan_asymmetric_hetero": [default_asymmetric_l1_model_grids()["tdan_asymmetric_hetero"][0]],
    }
    res = evaluate_multimodal_l1_cohort(
        sessions,
        model_grids=tiny_grids,
        model_names=("tdan_asymmetric_hetero", "linear_ema"),
        target_model="tdan_asymmetric_hetero",
        positive_slope=True,
    )
    assert abs(res["desensitization_ratio_target"] - 1.0) < 0.02
    assert res["desensitization_cohort_diff_linear_ema"] < 0.05
    assert res["desensitization_mae_linear_ema"] > 0.35
    assert abs(res["desensitization_err_linear_ema"] - res["desensitization_mae_linear_ema"]) < 1e-12


def test_task14_asymmetric_l1_anti_tautology_three_surrogate_families() -> None:
    """Task 14 asymmetric metric MUST NOT exceed 0.05 on white noise, indep. or joint phase-shuffled AR(1)."""
    passed, worst_null = check_bio_metric_anti_tautology(
        evaluate_asymmetric_l1_out_of_sample_gain,
        max_allowed_null_score=0.05,
        n_trials=5,
    )
    assert passed, f"Task 14 L1 metric FAILED 3-surrogate Anti-Tautology: worst_family_mean={worst_null:.4f} > 0.05"

    # Cohort-level grid-searched Anti-Tautology across ALL 9 models with positive-slope OLS
    full_grids = default_asymmetric_l1_model_grids()
    small_grids = {m: full_grids[m][:2] for m in TASK14_MODEL_NAMES}
    for fam_name, is_phase_shuf in (("white_noise", False), ("joint_phase_shuffled_ar1", True)):
        null_sessions = []
        for idx in range(4):
            gen = torch.Generator().manual_seed(1400 + idx + (70 if is_phase_shuf else 0))
            raw_pair = torch.randn((240, 2), generator=gen)
            if is_phase_shuf:
                ar = torch.zeros_like(raw_pair)
                for t in range(1, 240):
                    ar[t] = 0.88 * ar[t - 1] + 0.12 * raw_pair[t]
                ar[:, 1] = 0.7 * ar[:, 0] + 0.3 * ar[:, 1]
                raw_pair = phase_shuffle_1d(ar, seed=1700 + idx, joint=True)
            drive = torch.clamp(causal_ema_baseline_subtract(raw_pair[:, 0], scale=None), max=3.0)
            null_sessions.append(
                {
                    "session_id": f"{fam_name}_{idx}",
                    "group_id": f"grp_{idx}",
                    "drive": drive,
                    "target_ca": raw_pair[:, 1],
                }
            )
        null_res = evaluate_multimodal_l1_cohort(
            null_sessions,
            model_grids=small_grids,
            model_names=TASK14_MODEL_NAMES,
            target_model="tdan_asymmetric_hetero",
            positive_slope=True,
        )
        assert not null_res["beats_all_baselines_p05"], f"Task 14 cohort falsely passed on {fam_name}"
        best_base_r2 = max([0.0] + [null_res[f"r2_{b}_mean"] for b in TASK14_BASELINE_NAMES])
        bounded_gain = max(0.0, null_res["r2_tdan_asymmetric_hetero_mean"]) - best_base_r2
        assert bounded_gain <= 0.05, f"Task 14 cohort false R2 gain {bounded_gain:.4f} > 0.05 on {fam_name}"


def test_task14_asymmetric_positive_control_beats_all_eight_baselines() -> None:
    """In-family positive control: Asymmetric Heterogeneous ExcitableCa beats ALL 8 baselines (p_grp < 0.01)."""
    cohort = generate_asymmetric_lc_ne_positive_control(n_sessions=8, t_len=640, seed=42)
    res = evaluate_multimodal_l1_cohort(
        cohort,
        model_grids=default_asymmetric_l1_model_grids(),
        model_names=TASK14_MODEL_NAMES,
        target_model="tdan_asymmetric_hetero",
        positive_slope=True,
    )
    assert res["beats_all_baselines_p05"], f"Failed to beat all 8 baselines on positive control: {res}"
    assert res["r2_tdan_asymmetric_hetero_mean"] > 0.90
    for b in TASK14_BASELINE_NAMES:
        assert res[f"r2_gain_group_vs_{b}"] > 0.05, f"Low R2 gain vs {b}: {res[f'r2_gain_group_vs_{b}']:.4f}"
        assert res[f"pearson_gain_group_vs_{b}"] > 0.01, f"Low r gain vs {b}: {res[f'pearson_gain_group_vs_{b}']:.4f}"
        assert res[f"p_r2_group_vs_{b}"] < 0.01, f"High p_r2_group vs {b}: {res[f'p_r2_group_vs_{b}']:.4e}"

    # 10 s / 144 s asymmetric desensitization MAE beats ALL 8 baselines (and < 0.5x + p < 0.01 on all 7 linear/LN/sym/1d)
    assert res["desensitization_ratio_target"] < 0.66
    assert res["desensitization_mae_tdan_asymmetric_hetero"] < 0.10
    for b in TASK14_BASELINE_NAMES:
        assert res["desensitization_mae_tdan_asymmetric_hetero"] < res[f"desensitization_mae_{b}"]
    for b in (
        "hetero_static_ln",
        "multi_ema_bank",
        "tdan_excitable",
        "wo_refractory",
        "static_ln",
        "linear_2pole",
        "linear_ema",
    ):
        assert res["desensitization_mae_tdan_asymmetric_hetero"] < 0.5 * res[f"desensitization_mae_{b}"]
        assert res[f"p_desens_mae_group_vs_{b}"] < 0.01


@pytest.mark.skipif(
    not DUSS_COMPACT_BUNDLE.is_file(),
    reason="External Duss et al. (2026) Zenodo 18672975 compact bundle not present locally.",
)
def test_task14_duss2026_real_cohort_honest_adr006() -> None:
    """Verify real Duss et al. (2026) 4-mouse cohort reproduces honest ADR-006 across ALL 16 sessions."""
    # 1. Full 16-session physiological cohort (A+B, 4 independent mice, zero cherry-picking)
    res_ab = run_duss2026_asymmetric_l1_validation(
        str(DUSS_COMPACT_BUNDLE), drive_mode="opto_only", conditions=("A", "B"), target_fs=1.0
    )
    assert res_ab["num_sessions"] == 16 and res_ab["num_groups"] == 4
    assert 120.0 < res_ab["prev_pulse_gap_s_stats"]["median_s"] < 150.0
    # Honest L2 retention (ADR-006): R2 does NOT beat Linear EMA / Multi-EMA Bank, DesMAE=0.241 > 0.20
    assert not res_ab["beats_all_baselines_p05"]
    assert not res_ab["l1_upgraded"]
    assert res_ab["fidelity_grade"] == "L2"
    assert res_ab["r2_tdan_asymmetric_hetero_mean"] < res_ab["r2_linear_ema_mean"]
    assert res_ab["r2_tdan_asymmetric_hetero_mean"] > res_ab["r2_tdan_excitable_mean"]
    assert res_ab["pearson_tdan_asymmetric_hetero_mean"] > res_ab["pearson_tdan_excitable_mean"]
    # Core mechanistic breakthrough in opto_only: cuts per-session desensitization MAE 1.92x-2.11x
    # (>2x vs 7/8 baselines, 1.92x vs Phase 2 tdan_excitable); unadjusted nominal mouse-level p<0.05
    # against 7/8 baselines (BH-FDR 7/8, Holm-Bonferroni 0/8 at n=4) + descriptive session-level p<0.02 (n=16)
    assert res_ab["desensitization_mae_tdan_asymmetric_hetero"] < 0.28
    assert res_ab["desensitization_cohort_diff_tdan_asymmetric_hetero"] < 0.10
    for b in (
        "linear_ema",
        "linear_2pole",
        "static_ln",
        "multi_ema_bank",
        "hetero_static_ln",
        "hetero_wo_refractory",
        "tdan_excitable",
    ):
        assert res_ab[f"p_desens_mae_group_vs_{b}"] < 0.05, (
            f"Expected mouse-level desensitization MAE advantage vs {b}, got p={res_ab[f'p_desens_mae_group_vs_{b}']}"
        )
    for b in TASK14_BASELINE_NAMES:
        assert res_ab[f"p_desens_mae_vs_{b}"] < 0.02

    # 2. Awake B opto-only (12 sessions / 4 mice): lowest RMSE of all 9 models + significant r gain over symmetric/LN
    res_b = run_duss2026_asymmetric_l1_validation(
        str(DUSS_COMPACT_BUNDLE), drive_mode="opto_only", conditions=("B",), target_fs=1.0
    )
    assert res_b["num_sessions"] == 12 and res_b["num_groups"] == 4
    assert res_b["rmse_tdan_asymmetric_hetero_mean"] < res_b["rmse_linear_ema_mean"]
    assert res_b["rmse_tdan_asymmetric_hetero_mean"] < res_b["rmse_multi_ema_bank_mean"]
    assert res_b["p_pearson_group_vs_tdan_excitable"] < 0.05
    assert res_b["p_pearson_group_vs_hetero_static_ln"] < 0.05
    assert res_b["desensitization_mae_tdan_asymmetric_hetero"] < 0.22

    # 3. Combined (opto + causal running-MAD pupil/paw): rescues correlation 3.8x over Phase 2, still trails EMA
    res_comb = run_duss2026_asymmetric_l1_validation(
        str(DUSS_COMPACT_BUNDLE), drive_mode="combined", conditions=("A", "B"), target_fs=1.0
    )
    assert res_comb["num_sessions"] == 16 and res_comb["num_groups"] == 4
    assert res_comb["pearson_tdan_asymmetric_hetero_mean"] > 0.50
    assert res_comb["p_pearson_group_vs_tdan_excitable"] < 0.01
    assert res_comb["r2_tdan_asymmetric_hetero_mean"] < res_comb["r2_linear_ema_mean"]
    assert res_comb["fidelity_grade"] == "L2"

