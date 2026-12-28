"""Task 18 — Quantitative Falsification Suite Against `tdan-phase3` (`feat/dual-compartment-scale`).

Tests both equation-level fixes (Dual-Compartment Astrocyte + `W_mod` Metaplasticity & Homeostatic
Branch-Norm Scaling) on all 3 bottlenecks diagnosed after `tdan-phase3`:
  1. Duss et al. (2026) `16/16` sessions (4 mice, strictly causal Leave-One-Mouse-Out, equal
     12-config budget, unweighted population mean + 2-DOF OLS): `opto_only` & `combined` +
     3-surrogate Anti-Tautology (`<= 0.05`).
  2. Sleep-EDF-20 Part A (`SC414..SC419`, 5 seeds, CUDA Graph bit-exact): strictly zero-leak
     internal train-val selection (`SC400..SC409 -> SC410..SC413`, 6 candidates) -> single locked
     config vs `tdan-phase3` `TDAN_Asymmetric_Hetero` & `TDAN_wo_ExcitableCa (2-Scale EMA)` +
     matched-weight `wo_EvalCa`.
  3. Sleep-EDF-20 Part B Continual 4-Block Spectral-Shift (`19` subjects, zero replay, 5 seeds):
     tests whether `W_mod` Metaplasticity + Dual-Compartment eliminates the `wo_EvalCa > Full`
     inversion (`ADR-007`: `0.6092 > 0.6012`) and improves `FinalAvgF1`.

Saves complete manifest to `outputs/task18_falsification.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tdan.astrocyte_ca import build_heterogeneous_astrocyte_profile  # noqa: E402
from src.tdan.bio_validation import (  # noqa: E402
    TASK18_MODEL_NAMES,
    evaluate_dual_compartment_l1_out_of_sample_gain,
    run_duss2026_dual_compartment_l1_validation,
)
from tests.test_repo_guardrails import check_bio_metric_anti_tautology  # noqa: E402
from src.tdan.sleep_staging import (  # noqa: E402
    SLEEP_STAGES,
    load_sleep_edf_cohort,
    load_sleep_spectral_shift_blocks,
    run_sleep_continual_spectral_drift,
    run_sleep_edf_benchmark,
)


def _load_phase3_locked_configs(repo_root: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    p15 = repo_root / "outputs" / "task15_sleep_edf_pareto.json"
    if not p15.is_file():
        raise FileNotFoundError(f"Task 15 reference manifest not found: {p15}")
    d15 = json.loads(p15.read_text(encoding="utf-8"))
    sel = d15["val_selection_log"]["selected"]
    return sel["TDAN_Asymmetric_Hetero"]["config"], sel["TDAN_wo_ExcitableCa"]["config"]


def _task18_val_candidates() -> List[Dict[str, Any]]:
    """Equal 6-candidate biophysical grid for Dual-Compartment + W_mod Metaplasticity (selected on SC410..SC413)."""
    return [
        {
            "name": "dual_c0_gentle_micro_meta",
            "astro_alpha_micro": 0.25,
            "astro_eta_micro": 0.25,
            "astro_m_base": 0.08,
            "gamma_meta_mod": 0.8,
            "eta_homeo_mod": 0.005,
        },
        {
            "name": "dual_c1_balanced_micro_meta",
            "astro_alpha_micro": 0.40,
            "astro_eta_micro": 0.25,
            "astro_m_base": 0.08,
            "gamma_meta_mod": 1.2,
            "eta_homeo_mod": 0.008,
        },
        {
            "name": "dual_c2_fast_micro_strong_meta",
            "astro_alpha_micro": 0.50,
            "astro_eta_micro": 0.35,
            "astro_m_base": 0.06,
            "gamma_meta_mod": 1.5,
            "eta_homeo_mod": 0.010,
        },
        {
            "name": "dual_c3_slow_micro_balanced_meta",
            "astro_alpha_micro": 0.45,
            "astro_eta_micro": 0.12,
            "astro_m_base": 0.08,
            "gamma_meta_mod": 1.2,
            "eta_homeo_mod": 0.008,
        },
        {
            "name": "dual_c4_strong_micro_gentle_meta",
            "astro_alpha_micro": 0.65,
            "astro_eta_micro": 0.20,
            "astro_m_base": 0.08,
            "gamma_meta_mod": 0.8,
            "eta_homeo_mod": 0.005,
        },
        {
            "name": "dual_c5_meta_dominant",
            "astro_alpha_micro": 0.30,
            "astro_eta_micro": 0.15,
            "astro_m_base": 0.08,
            "gamma_meta_mod": 2.0,
            "eta_homeo_mod": 0.015,
        },
    ]


def _select_dual_on_internal_val(
    cohort: Dict[str, Any],
    locked_profile: Any,
    device: str,
) -> Dict[str, Any]:
    val_sub_set = {"SC410", "SC411", "SC412", "SC413"}
    test_subs = {str(n["subject_id"]) for n in cohort["test_nights"]}
    if val_sub_set.intersection(test_subs):
        raise AssertionError("CRITICAL LEAKAGE: val_subjects overlaps test_subjects")

    inner_train = [n for n in cohort["train_nights"] if str(n["subject_id"]) not in val_sub_set]
    inner_val = [n for n in cohort["train_nights"] if str(n["subject_id"]) in val_sub_set]
    inner_tr_y = torch.cat([n["y"] for n in inner_train], dim=0)
    inner_va_y = torch.cat([n["y"] for n in inner_val], dim=0)
    inner_cohort = {
        "train_nights": inner_train,
        "test_nights": inner_val,
        "n_train_nights": len(inner_train),
        "n_test_nights": len(inner_val),
        "n_train_subjects": len({str(n["subject_id"]) for n in inner_train}),
        "n_test_subjects": len({str(n["subject_id"]) for n in inner_val}),
        "subject_overlap": 0,
        "n_train_epochs": int(inner_tr_y.shape[0]),
        "n_test_epochs": int(inner_va_y.shape[0]),
        "d_in": int(cohort["d_in"]),
        "classes": cohort["classes"],
        "train_class_counts": {SLEEP_STAGES[c]: int((inner_tr_y == c).sum()) for c in range(len(SLEEP_STAGES))},
        "test_class_counts": {SLEEP_STAGES[c]: int((inner_va_y == c).sum()) for c in range(len(SLEEP_STAGES))},
    }

    candidates = _task18_val_candidates()
    entries: List[Dict[str, Any]] = []
    best_idx = 0
    best_score = -1.0
    for idx, cfg in enumerate(candidates):
        res = run_sleep_edf_benchmark(
            cohort=inner_cohort,
            seeds=(0,),
            models_order=("TDAN_DualCompartment_AsymHetero",),
            num_epochs=4,
            batch_nights=len(inner_train),
            astro_profile=locked_profile,
            astro_alpha_micro=float(cfg["astro_alpha_micro"]),
            astro_eta_micro=float(cfg["astro_eta_micro"]),
            astro_m_base=float(cfg["astro_m_base"]),
            gamma_meta_mod=float(cfg["gamma_meta_mod"]),
            eta_homeo_mod=float(cfg["eta_homeo_mod"]),
            use_fused_runner=True,
            device=device,
            include_vram_curve=False,
        )
        s = res["summary"]["TDAN_DualCompartment_AsymHetero"]
        s_wo = res["summary"]["TDAN_DualCompartment_AsymHetero_wo_EvalCa"]
        mf1 = float(s["macro_f1"])
        entry = {
            "candidate_idx": idx,
            "config": dict(cfg),
            "val_macro_f1": mf1,
            "val_wo_eval_ca_f1": float(s_wo["macro_f1"]),
            "val_eval_ca_gain": mf1 - float(s_wo["macro_f1"]),
            "val_n1_f1": float(s["per_class_f1"]["N1"]),
            "val_accuracy": float(s["accuracy"]),
        }
        entries.append(entry)
        print(
            f"  [val {idx+1}/6] {cfg['name']:<32}: F1={mf1:.4f} (wo_EvalCa={entry['val_wo_eval_ca_f1']:.4f}, "
            f"gain={entry['val_eval_ca_gain']:+.4f}, N1={entry['val_n1_f1']:.3f})",
            flush=True,
        )
        if mf1 > best_score:
            best_score = mf1
            best_idx = idx

    return {
        "inner_train_subjects": sorted({str(n["subject_id"]) for n in inner_train}),
        "inner_val_subjects": sorted({str(n["subject_id"]) for n in inner_val}),
        "held_out_test_subjects_untouched": sorted(test_subs),
        "equal_candidate_budget": len(candidates),
        "candidates": entries,
        "selected": entries[best_idx],
    }


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_path = REPO_ROOT / "outputs" / "task18_falsification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "task": "Task18_DualCompartment_and_Wmod_Metaplasticity_Falsification",
        "device": device,
        "seeds": [0, 1, 2, 3, 4],
    }

    # -------------------------------------------------------------------------
    # 1. Duss et al. (2026) 16/16 sessions (opto_only & combined) + Anti-Tautology
    # -------------------------------------------------------------------------
    print("\n=== [1/3] Duss et al. (2026) Dual-Compartment L1 Falsification ===", flush=True)
    bundle = str(REPO_ROOT / "data" / "neuro_l1" / "duss2026_astrocytes_compact.pt")
    duss_out: Dict[str, Any] = {}
    for label, dmode in (("ALL_AB_opto_only", "opto_only"), ("ALL_AB_combined", "combined")):
        ts = time.perf_counter()
        res = run_duss2026_dual_compartment_l1_validation(
            bundle_path=bundle,
            drive_mode=dmode,
            conditions=("A", "B"),
            target_fs=1.0,
        )
        res["elapsed_s"] = round(time.perf_counter() - ts, 2)
        duss_out[label] = res
        print(f"\n--- Duss 2026 {label} ({res['elapsed_s']}s) ---", flush=True)
        for m in TASK18_MODEL_NAMES:
            r2s = res[f"r2_{m}_mean"]
            r2g = res[f"r2_{m}_group_mean"]
            prs = res[f"pearson_{m}_mean"]
            dmae = res.get(f"desensitization_mae_{m}", float("nan"))
            p_r2 = "-" if m == "tdan_dual_compartment" else f"{res[f'p_r2_group_vs_{m}']:.4f}"
            print(
                f"  {m:<24} R2_sess={r2s:>7.4f}  R2_grp={r2g:>7.4f}  r_sess={prs:>7.4f}  DesMAE={dmae:>6.4f}  p_R2={p_r2}",
                flush=True,
            )

    # Anti-Tautology check on Dual-Compartment L1 metric
    passed_at, worst_null_at = check_bio_metric_anti_tautology(
        evaluate_dual_compartment_l1_out_of_sample_gain,
        max_allowed_null_score=0.05,
    )
    duss_out["anti_tautology"] = {
        "passed": bool(passed_at),
        "worst_null_score": float(worst_null_at),
    }
    print(f"  Anti-Tautology (3 surrogates <= 0.05): {duss_out['anti_tautology']}", flush=True)
    payload["duss2026"] = duss_out
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # 2. Sleep-EDF-20 Part A (SC414..SC419, 5 seeds, zero-leak val selection)
    # -------------------------------------------------------------------------
    print("\n=== [2/3] Sleep-EDF-20 Part A (Internal Val Selection -> 5-Seed Held-Out SC414..SC419) ===", flush=True)
    asym_cfg, ema2_cfg = _load_phase3_locked_configs(REPO_ROOT)
    locked_profile = build_heterogeneous_astrocyte_profile(
        num_astrocytes=5,
        theta_range=tuple(asym_cfg["theta_range"]),
        g_range=tuple(asym_cfg["g_range"]),
        k_rec_range=tuple(asym_cfg["k_rec_range"]),
        rho_range=tuple(asym_cfg["rho_range"]),
        c_base_range=tuple(asym_cfg["c_base_range"]),
    )
    data_dir = REPO_ROOT / "data" / "sleep_edf"
    cohort = load_sleep_edf_cohort(data_dir, pad_epochs=60, use_cache=True)

    val_log = _select_dual_on_internal_val(cohort, locked_profile, device=device)
    sel_cfg = val_log["selected"]["config"]
    print(f"  [VAL LOCKED] {sel_cfg['name']} (val_F1={val_log['selected']['val_macro_f1']:.4f})", flush=True)
    payload["sleep_val_selection_log"] = val_log

    part_a = run_sleep_edf_benchmark(
        cohort=cohort,
        seeds=(0, 1, 2, 3, 4),
        models_order=(
            "TDAN_DualCompartment_AsymHetero",
            "TDAN_Asymmetric_Hetero",
            "TDAN_wo_ExcitableCa",
        ),
        num_epochs=6,
        batch_nights=27,
        astro_profile=locked_profile,
        ema_eta_fast=float(ema2_cfg["ema_eta_fast"]),
        ema_eta_slow=float(ema2_cfg["ema_eta_slow"]),
        ema_2scale_c_base=float(ema2_cfg["c_base"]),
        astro_alpha_micro=float(sel_cfg["astro_alpha_micro"]),
        astro_eta_micro=float(sel_cfg["astro_eta_micro"]),
        astro_m_base=float(sel_cfg["astro_m_base"]),
        gamma_meta_mod=float(sel_cfg["gamma_meta_mod"]),
        eta_homeo_mod=float(sel_cfg["eta_homeo_mod"]),
        use_fused_runner=True,
        device=device,
        include_vram_curve=False,
    )
    payload["sleep_part_a"] = part_a
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n--- Sleep-EDF Part A (5 seeds, SC414..SC419) ---", flush=True)
    for m, s in part_a["summary"].items():
        print(
            f"  {m:<40} MacroF1={s['macro_f1']:.4f}+/-{s['macro_f1_std']:.4f}  "
            f"N1={s['per_class_f1']['N1']:.3f}  REM={s['per_class_f1']['REM']:.3f}  "
            f"Acc={s['accuracy']:.4f}  Dorm={100.0*s['dormant_ratio']:.1f}%",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 3. Sleep-EDF-20 Part B Continual 4-Block Spectral-Shift (19 subjects, 5 seeds)
    # -------------------------------------------------------------------------
    print("\n=== [3/3] Sleep-EDF-20 Part B Continual Spectral-Shift (19 subjects, 0 replay, 5 seeds) ===", flush=True)
    blocks_bundle = load_sleep_spectral_shift_blocks(data_dir, pad_epochs=60, num_blocks=4, use_cache=True)
    part_b = run_sleep_continual_spectral_drift(
        blocks_bundle=blocks_bundle,
        seeds=(0, 1, 2, 3, 4),
        models_order=(
            "TDAN_DualCompartment_AsymHetero",
            "TDAN_Asymmetric_Hetero",
            "TDAN_wo_ExcitableCa",
        ),
        num_epochs_per_block=2,
        astro_profile=locked_profile,
        ema_eta_fast=float(ema2_cfg["ema_eta_fast"]),
        ema_eta_slow=float(ema2_cfg["ema_eta_slow"]),
        ema_2scale_c_base=float(ema2_cfg["c_base"]),
        astro_alpha_micro=float(sel_cfg["astro_alpha_micro"]),
        astro_eta_micro=float(sel_cfg["astro_eta_micro"]),
        astro_m_base=float(sel_cfg["astro_m_base"]),
        gamma_meta_mod=float(sel_cfg["gamma_meta_mod"]),
        eta_homeo_mod=float(sel_cfg["eta_homeo_mod"]),
        use_fused_runner=True,
        device=device,
    )
    payload["sleep_part_b"] = part_b
    print("\n--- Sleep-EDF Part B Continual Spectral-Shift (5 seeds, 0 replay) ---", flush=True)
    for m, s in part_b["summary"].items():
        print(
            f"  {m:<40} FinalAvgF1={s['final_avg_macro_f1']:.4f}+/-{s['final_avg_macro_f1_std']:.4f}  "
            f"BWT={s['bwt']:+.4f}  Forgot={s['forgetting']:.4f}  Blk4={s['block_last_plasticity_f1']:.4f}",
            flush=True,
        )

    payload["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Task 18 falsification manifest to {out_path} ({payload['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
