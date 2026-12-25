"""Task 11 — Deterministic 5-Seed RTX 3050 Runner for Whole-Night Streaming `Sleep-EDF-20`.

Runs the complete Task 11 benchmark on real subject-disjoint PhysioNet Sleep-EDF Expanded
(`SC400`..`SC419`, 39 whole nights: 27 train / 12 test, 14/6 subjects, `subject_overlap == 0`,
strict in-bed `+-30 min` trimming, 48 causal single-epoch features normalized on train subjects only):
  1. Primary 14-entry 5-seed whole-night frozen-`eval()` benchmark (`TDAN_Ecosystem`, all 5
     mandatory ablations including fair 2-timescale Linear EMA `TDAN_wo_ExcitableCa` with
     `tau_fast = 2 min [4 epochs]` & `tau_slow = 20 min [40 epochs]`, matched-weight un-confounded
     `TDAN_EMA_wo_EvalCa`, plus 7 equal-parameter ML/Bio baselines: `DenseMLP`, `DenseMLP_Slow`,
     stateful TBPTT `SmallGRU_T64`, `SmallGRU_T128`, `SmallGRU_T128_4e3`, online O(1) `EPropRSNN`,
     and stateful TBPTT `FastWeightsFiLM`).
  2. Secondary 2-timescale Linear EMA `"bandpass"` (`c_fast - alpha * c_slow`) sensitivity check
     confirming our `"dual_bank"` 2-timescale Linear EMA control is non-strawman.
  3. Isolated GPU `delta_peak_vram_mb` & analytical `train_total_kb` VRAM-vs-horizon `T` curve
     across `T in [16, 32, 64, 128, 256, 512]`.

Saves full JSON report (including complete `config` provenance) to `outputs/task11_sleep_edf_pareto.json`.

Usage:
  python scripts/run_task11_sleep_edf.py
  python scripts/run_task11_sleep_edf.py --seeds 0 1 2 3 4 --device cuda
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Sequence

from tdan.sleep_staging import SLEEP_STAGES, load_sleep_edf_cohort, run_sleep_edf_benchmark


def _print_table(title: str, res: Dict[str, Any]) -> None:
    print(f"\n=== {title} ({res['n_train_nights']} tr / {res['n_test_nights']} te nights, "
          f"{res['n_train_epochs']}/{res['n_test_epochs']} epochs, device={res['device']}) ===", flush=True)
    header = (
        f"{'Model':<22} {'Params':>7} {'Steps':>6} {'MacroF1':>14} {'NightF1':>8} {'Acc':>6} "
        f"{'Dorm%':>6} {'ERank':>6} {'ms/st':>6} {'dVRAM':>7} {'TrKB':>8} {'InfKB':>7}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for name, s in res["summary"].items():
        r = res["resources"][name]
        print(
            f"{name:<22} {int(r['learnable_params']):>7} {int(r['optimizer_steps']):>6} "
            f"{s['macro_f1']:>6.4f}+/-{s['macro_f1_std']:<6.4f} {s['night_mean_macro_f1']:>8.4f} "
            f"{s['accuracy']:>6.4f} {100.0 * s['dormant_ratio']:>5.1f}% {s['effective_rank']:>6.1f} "
            f"{s['wall_ms_per_step']:>6.2f} {s['delta_peak_vram_mb']:>6.2f}M "
            f"{r['train_total_kb']:>7.1f}K {r['infer_total_kb']:>6.1f}K",
            flush=True,
        )
    print("\nPer-class F1:", flush=True)
    for name, s in res["summary"].items():
        cls_str = " ".join(f"{c}={s['per_class_f1'][c]:.3f}" for c in SLEEP_STAGES)
        extra = ""
        if "eval_ca_telemetry" in s:
            tel = s["eval_ca_telemetry"]
            extra = (
                f" | eval Ca={tel['ca_mean']:.3f}+/-{tel['ca_std']:.3f} "
                f"psi={tel['psi_mean']:.3f} (sp_std={tel['psi_spatial_std']:.3f}) r={tel['ref_mean']:.3f}"
            )
        print(f"  {name:<22}: {cls_str}{extra}", flush=True)

    if res["p_values_macro_f1"]:
        print("\nWelch t-test p-values (TDAN_Ecosystem vs opponent):", flush=True)
        for k, v in res["p_values_macro_f1"].items():
            print(f"  {k:<40}: p = {v:.5g}", flush=True)

    if res.get("vram_vs_horizon"):
        vc = res["vram_vs_horizon"]
        print(f"\nVRAM vs Horizon T (batch={vc['batch_size']}, params~{vc['target_params']}):", flush=True)
        for idx, t_h in enumerate(vc["horizons"]):
            td = vc["curve"]["TDAN_Ecosystem"][idx]
            ep = vc["curve"]["EPropRSNN"][idx]
            gr = vc["curve"]["SmallGRU"][idx]
            print(
                f"  T={t_h:>3}: TDAN dVRAM={td['delta_peak_vram_mb']:5.2f}MB ({td['audit_train_kb']:7.1f}KB) | "
                f"EProp dVRAM={ep['delta_peak_vram_mb']:5.2f}MB ({ep['audit_train_kb']:7.1f}KB) | "
                f"SmallGRU dVRAM={gr['delta_peak_vram_mb']:5.2f}MB ({gr['audit_train_kb']:7.1f}KB)",
                flush=True,
            )


def run_all(
    data_dir: Path,
    output_path: Path,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    device: str = "cuda",
    num_epochs: int = 6,
    batch_nights: int = 27,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cohort = load_sleep_edf_cohort(data_dir, pad_epochs=60, use_cache=True)

    primary = run_sleep_edf_benchmark(
        cohort=cohort,
        seeds=seeds,
        num_epochs=num_epochs,
        batch_nights=batch_nights,
        ema_two_scale_mode="dual_bank",
        device=device,
        include_vram_curve=True,
    )
    _print_table("Sleep-EDF-20 Whole-Night Streaming (Primary 14 Entries)", primary)

    bandpass_check = run_sleep_edf_benchmark(
        cohort=cohort,
        seeds=seeds,
        models_order=("TDAN_wo_ExcitableCa",),
        num_epochs=num_epochs,
        batch_nights=batch_nights,
        ema_two_scale_mode="bandpass",
        ema_adapt_alpha=0.65,
        device=device,
        include_vram_curve=False,
    )
    _print_table("2-Timescale Linear EMA Bandpass Sensitivity Control", bandpass_check)

    payload = {
        "task": "Task11_SleepEDF_WholeNight_Streaming",
        "elapsed_sec": time.perf_counter() - t0,
        "primary": primary,
        "ema_bandpass_control": bandpass_check,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Task 11 results to {output_path} ({payload['elapsed_sec']:.1f}s)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 11 Whole-Night Sleep-EDF-20 5-Seed Runner")
    parser.add_argument("--data-dir", type=Path, default=Path("data/sleep_edf"))
    parser.add_argument("--output", type=Path, default=Path("outputs/task11_sleep_edf_pareto.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-epochs", type=int, default=6)
    parser.add_argument("--batch-nights", type=int, default=27)
    args = parser.parse_args()
    run_all(
        data_dir=args.data_dir,
        output_path=args.output,
        seeds=args.seeds,
        device=args.device,
        num_epochs=args.num_epochs,
        batch_nights=args.batch_nights,
    )


if __name__ == "__main__":
    main()
