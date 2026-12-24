"""Task 9 Verification Suite — Strictly Causal Multimodal LC-NE/Arousal -> Astrocyte Ca2+ (L1 Anchor)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from src.tdan.bio_validation import (
    causal_ema_baseline_subtract,
    evaluate_l1_out_of_sample_gain,
    evaluate_multimodal_l1_cohort,
    generate_multimodal_lc_ne_positive_control,
    run_duss2026_l1_validation,
    run_excitable_ca_1d,
    run_linear_two_pole,
    run_static_threshold_ln,
)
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
