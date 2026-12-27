"""Task 15 — Deterministic 5-Seed RTX 3050 Runner for `Sleep-EDF-20` 2x2 Factorial & Continual Spectral-Shift Drift.

Protocol (zero test leakage, tamper-proof validation selection):
  1. Equal-budget internal validation (`SC400..SC409 -> SC410..SC413`, 6 candidates each for
     `TDAN_Asymmetric_Hetero`, `TDAN_LinearEMA_5Scale`, and `TDAN_wo_ExcitableCa`) locking all
     hyperparameters BEFORE touching `SC414..SC419` and saving `val_selection_log`.
  2. Part A (5 seeds, RTX 3050 CUDA GPU): Whole-night frozen-`eval()` 2x2 factorial matrix
     (`Asymmetric_Hetero` + matched-weight `wo_EvalCa`, `Asymmetric_Homo`, `Symmetric_Hetero`,
     `Symmetric_Homo`), `2-Scale Linear EMA` + matched `wo_EvalCa`, `5-Scale Linear EMA` + matched
     `wo_EvalCa`, and all Task 11 baselines (`DenseMLP`, `DenseMLP_Slow`, `SmallGRU_T64`,
     `SmallGRU_T128_4e3`, `EPropRSNN`, `FastWeightsFiLM`).
  3. Part B (5 seeds, RTX 3050 CUDA GPU): 4-block Continual Multi-Subject Spectral-Shift Drift
     on all 19 two-night subjects (`Block 1 -> 2 -> 3 -> 4`, zero replay, Night-1-only ordering,
     Block-1 Night-1-only normalization, frozen `eval()` on Night 2 of all 4 blocks).

Saves complete manifest to `outputs/task15_sleep_edf_pareto.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tdan.astrocyte_ca import build_heterogeneous_astrocyte_profile  # noqa: E402
from src.tdan.sleep_staging import (  # noqa: E402
    SLEEP_STAGES,
    TASK15_PART_A_MODELS,
    TASK15_PART_B_MODELS,
    load_sleep_edf_cohort,
    load_sleep_spectral_shift_blocks,
    run_sleep_continual_spectral_drift,
    run_sleep_edf_benchmark,
    select_task15_hyperparams_on_train_val,
)


def _print_part_a(res: Dict[str, Any]) -> None:
    print(
        f"\n=== Task 15 Part A: Sleep-EDF-20 2x2 Factorial & 5-Scale EMA "
        f"({res['n_train_nights']} tr / {res['n_test_nights']} te nights, device={res['device']}) ===",
        flush=True,
    )
    hdr = (
        f"{'Model':<34} {'Params':>7} {'MacroF1':>14} {'NightF1':>8} {'Acc':>6} "
        f"{'N1':>6} {'REM':>6} {'Dorm%':>6} {'dVRAM':>7} {'TrKB':>8}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for name, s in res["summary"].items():
        r = res["resources"][name]
        print(
            f"{name:<34} {int(r['learnable_params']):>7} "
            f"{s['macro_f1']:>6.4f}+/-{s['macro_f1_std']:<6.4f} {s['night_mean_macro_f1']:>8.4f} "
            f"{s['accuracy']:>6.4f} {s['per_class_f1']['N1']:>6.3f} {s['per_class_f1']['REM']:>6.3f} "
            f"{100.0 * s['dormant_ratio']:>5.1f}% {s['delta_peak_vram_mb']:>6.2f}M {r['train_total_kb']:>7.1f}K",
            flush=True,
        )
    print("\nPart A Per-Class F1 & Eval Telemetry:", flush=True)
    for name, s in res["summary"].items():
        cls_str = " ".join(f"{c}={s['per_class_f1'][c]:.3f}" for c in SLEEP_STAGES)
        extra = ""
        if "eval_ca_telemetry" in s:
            tel = s["eval_ca_telemetry"]
            extra = f" | Ca={tel['ca_mean']:.3f} psi={tel['psi_mean']:.3f} r={tel['ref_mean']:.3f}"
        print(f"  {name:<34}: {cls_str}{extra}", flush=True)

    print("\nPart A p-values (TDAN_Asymmetric_Hetero vs opponent | Welch / Paired):", flush=True)
    for k, wv in res["p_values_macro_f1"].items():
        if k.startswith("TDAN_Asymmetric_Hetero_vs_"):
            pv = res["paired_p_values_macro_f1"].get(k, float("nan"))
            print(f"  {k:<56}: Welch={wv:.5g} | Paired={pv:.5g}", flush=True)


def _print_part_b(res: Dict[str, Any]) -> None:
    print(
        f"\n=== Task 15 Part B: Continual 4-Block Spectral-Shift Drift "
        f"({res['num_subjects']} subjects, zero replay, norm={res['normalization_source']}) ===",
        flush=True,
    )
    for bm in res["block_metadata"]:
        print(
            f"  Block {bm['block_idx']+1}: subs={bm['subjects']} "
            f"log(delta/alpha)={bm['mean_log_delta_alpha_n1']:+.3f} N3={bm['mean_n3_frac_n1']*100:4.1f}%",
            flush=True,
        )
    hdr = (
        f"{'Model':<38} {'FinalAvgF1':>14} {'BWT':>8} {'Forgot':>13} {'Blk4F1':>7} "
        f"{'Dorm%':>6} {'pW_F1':>8} {'pP_F1':>8} {'pW_Fg':>8}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for name, s in res["summary"].items():
        if name == "TDAN_Asymmetric_Hetero":
            pw_f1 = pp_f1 = pw_fg = "-"
        else:
            k = f"TDAN_Asymmetric_Hetero_vs_{name}"
            pw_f1 = f"{res['p_values_final_f1'].get(k, float('nan')):.4f}"
            pp_f1 = f"{res['paired_p_values_final_f1'].get(k, float('nan')):.4f}"
            pw_fg = f"{res['p_values_forgetting'].get(k, float('nan')):.4f}"
        print(
            f"{name:<38} {s['final_avg_macro_f1']:>6.4f}+/-{s['final_avg_macro_f1_std']:<6.4f} "
            f"{s['bwt']:>+8.4f} {s['forgetting']:>5.4f}+/-{s['forgetting_std']:<5.4f} "
            f"{s['block_last_plasticity_f1']:>7.4f} {100.0 * s['dormant_ratio']:>5.1f}% "
            f"{pw_f1:>8} {pp_f1:>8} {pw_fg:>8}",
            flush=True,
        )


def run_all(
    data_dir: Path,
    output_path: Path,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    val_seeds: Sequence[int] = (0,),
    val_epochs: int = 4,
    device: str = "cuda",
    num_epochs: int = 6,
    num_epochs_per_block: int = 2,
    resume: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {}
    if resume and output_path.is_file():
        payload = json.loads(output_path.read_text(encoding="utf-8"))

    cohort = load_sleep_edf_cohort(data_dir, pad_epochs=60, use_cache=True)

    if "val_selection_log" in payload:
        val_log = payload["val_selection_log"]
        print("Step 1/3: Loaded existing val_selection_log from checkpoint.", flush=True)
    else:
        print(
            f"Step 1/3: Internal Train-Val Hyperparameter Selection "
            f"(SC400..SC409 -> SC410..SC413, val_seeds={list(val_seeds)}, val_epochs={val_epochs})...",
            flush=True,
        )
        val_log = select_task15_hyperparams_on_train_val(
            cohort=cohort,
            val_seeds=val_seeds,
            num_epochs=val_epochs,
            device=device,
            verbose=True,
        )
        payload["task"] = "Task15_SleepEDF_Asymmetric_2x2_and_Continual_Spectral_Drift"
        payload["val_selection_log"] = val_log
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for fam, sel in val_log["selected"].items():
        print(
            f"  [VAL LOCKED] {fam}: {sel['config']['name']} "
            f"(val_F1={sel['val_macro_f1']:.4f}, N1={sel['val_n1_f1']:.3f})",
            flush=True,
        )

    asym_cfg = val_log["selected"]["TDAN_Asymmetric_Hetero"]["config"]
    ema5_cfg = val_log["selected"]["TDAN_LinearEMA_5Scale"]["config"]
    ema2_cfg = val_log["selected"]["TDAN_wo_ExcitableCa"]["config"]

    locked_profile = build_heterogeneous_astrocyte_profile(
        num_astrocytes=5,
        theta_range=tuple(asym_cfg["theta_range"]),
        g_range=tuple(asym_cfg["g_range"]),
        k_rec_range=tuple(asym_cfg["k_rec_range"]),
        rho_range=tuple(asym_cfg["rho_range"]),
        c_base_range=tuple(asym_cfg["c_base_range"]),
    )

    if "part_a" in payload:
        part_a = payload["part_a"]
        print("\nStep 2/3: Loaded existing Part A from checkpoint.", flush=True)
        _print_part_a(part_a)
    else:
        print("\nStep 2/3: Part A — 5-Seed Whole-Night Sleep-EDF-20 2x2 Factorial Matrix (SC414..SC419)...", flush=True)
        part_a = run_sleep_edf_benchmark(
            cohort=cohort,
            seeds=seeds,
            models_order=TASK15_PART_A_MODELS,
            num_epochs=num_epochs,
            batch_nights=27,
            astro_profile=locked_profile,
            ema_eta_fast=float(ema2_cfg["ema_eta_fast"]),
            ema_eta_slow=float(ema2_cfg["ema_eta_slow"]),
            ema_2scale_c_base=float(ema2_cfg["c_base"]),
            ema_5scale_eta_fast=float(ema5_cfg["ema_eta_fast"]),
            ema_5scale_eta_slow=float(ema5_cfg["ema_eta_slow"]),
            ema_5scale_c_base=float(ema5_cfg["c_base"]),
            device=device,
            include_vram_curve=False,
        )
        _print_part_a(part_a)
        payload["part_a"] = part_a

        # Also run Phase 2's exact 2-Scale EMA default (0.25, 0.025, 0.10) if val selected a different 2-Scale candidate
        part_a_phase2_ema_ref: Dict[str, Any] | None = None
        if (
            abs(float(ema2_cfg["ema_eta_fast"]) - 0.25) > 1e-9
            or abs(float(ema2_cfg["ema_eta_slow"]) - 0.025) > 1e-9
            or abs(float(ema2_cfg["c_base"]) - 0.10) > 1e-9
        ):
            part_a_phase2_ema_ref = run_sleep_edf_benchmark(
                cohort=cohort,
                seeds=seeds,
                models_order=("TDAN_wo_ExcitableCa",),
                num_epochs=num_epochs,
                batch_nights=27,
                ema_eta_fast=0.25,
                ema_eta_slow=0.025,
                ema_2scale_c_base=0.10,
                device=device,
                include_vram_curve=False,
            )
            s_ref = part_a_phase2_ema_ref["summary"]["TDAN_wo_ExcitableCa"]
            print(
                f"\n  [Phase 2 exact 2-Scale EMA ref (0.25/0.025/0.10)]: "
                f"MacroF1={s_ref['macro_f1']:.4f}+/-{s_ref['macro_f1_std']:.4f}, "
                f"N1={s_ref['per_class_f1']['N1']:.3f}",
                flush=True,
            )
        payload["part_a_phase2_ema_ref"] = part_a_phase2_ema_ref
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nStep 3/3: Part B — 5-Seed Continual 4-Block Spectral-Shift Drift (19 2-night subjects)...", flush=True)
    blocks_bundle = load_sleep_spectral_shift_blocks(data_dir, pad_epochs=60, num_blocks=4, use_cache=True)
    part_b = run_sleep_continual_spectral_drift(
        blocks_bundle=blocks_bundle,
        seeds=seeds,
        models_order=TASK15_PART_B_MODELS,
        num_epochs_per_block=num_epochs_per_block,
        astro_profile=locked_profile,
        ema_eta_fast=float(ema2_cfg["ema_eta_fast"]),
        ema_eta_slow=float(ema2_cfg["ema_eta_slow"]),
        ema_2scale_c_base=float(ema2_cfg["c_base"]),
        ema_5scale_eta_fast=float(ema5_cfg["ema_eta_fast"]),
        ema_5scale_eta_slow=float(ema5_cfg["ema_eta_slow"]),
        ema_5scale_c_base=float(ema5_cfg["c_base"]),
        device=device,
    )
    _print_part_b(part_b)

    payload["part_b"] = part_b
    payload["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete Task 15 results to {output_path} ({payload['elapsed_sec']:.1f}s)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 15 Sleep-EDF-20 2x2 Factorial & Continual Spectral Drift")
    parser.add_argument("--data-dir", type=Path, default=Path("data/sleep_edf"))
    parser.add_argument("--output", type=Path, default=Path("outputs/task15_sleep_edf_pareto.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--val-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--val-epochs", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-epochs", type=int, default=6)
    parser.add_argument("--num-epochs-per-block", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_all(
        data_dir=args.data_dir,
        output_path=args.output,
        seeds=args.seeds,
        val_seeds=args.val_seeds,
        val_epochs=args.val_epochs,
        device=args.device,
        num_epochs=args.num_epochs,
        num_epochs_per_block=args.num_epochs_per_block,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
