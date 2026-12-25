"""Task 10 — Reproducible 5-Seed GPU Runner for Scaled PTB-XL 12-Lead ECG (`scripts/run_task10_ptbxl.py`).

Reproduces `outputs/task10_ptbxl_pareto.json` end-to-end with strict per-model GPU memory isolation,
unconfounded iso-hyperparameter `TDAN_ResonantMSE`, `SmallGRU_3e3` compensating for 10x fewer BPTT
steps, and Reviewer #2 Axis-F ablations (`wo_eval_ca` and parameter-matched `use_tripartite_mod=False`).

Usage:
  python scripts/run_task10_ptbxl.py
  python scripts/run_task10_ptbxl.py --seeds 0,1,2,3,4 --output outputs/task10_ptbxl_pareto.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tdan.benchmarks import welch_t_pvalue  # noqa: E402
from src.tdan.continual_and_ecg import (  # noqa: E402
    load_ptbxl_streaming_cohort,
    run_ptbxl_ecosystem_ecg_benchmark,
)


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "unknown"


def _print_table(title: str, res: Dict[str, Any]) -> None:
    print(f"\n=== {title} ===", flush=True)
    print(
        f"device={res['device']} | n_train={res['n_train']} ({res['n_train_patients']} pts) | "
        f"n_test={res['n_test']} ({res['n_test_patients']} pts) | overlap={res['patient_overlap']}",
        flush=True,
    )
    for m, s in res["summary"].items():
        r = res["resources"][m]
        print(
            f"  {m:18s} | P={int(r['learnable_params']):6d} | F1={s['macro_f1']:.4f}+-{s['macro_f1_std']:.4f} "
            f"| Acc={s['accuracy']:.4f} | Dorm={s['dormant_ratio']:.4f} | ERank={s['effective_rank']:.2f} "
            f"| ms={s['wall_ms_per_step']:.3f} | dVRAM={s['delta_peak_vram_mb']:.2f}MB "
            f"| TrKB={r['train_total_kb']:.1f} | B1KB={r['online_b1_train_kb']:.1f} "
            f"| InfKB={r['infer_total_kb']:.1f} | OptSteps={int(s['optimizer_steps'])}",
            flush=True,
        )
    print("  p_values_macro_f1:", json.dumps({k: round(v, 6) for k, v in res["p_values_macro_f1"].items()}), flush=True)
    print(
        f"  iso_delta_vs_res={res['iso_protocol_delta_vs_resonant_mse']:+.4f} | "
        f"ratio_vs_MLP_Slow={res['ratio_vs_dense_mlp_slow']:.4f} | "
        f"ratio_vs_GRU={res['ratio_vs_small_gru']:.4f} | "
        f"ratio_vs_GRU3e3={res['ratio_vs_small_gru_3e3']:.4f}",
        flush=True,
    )


def run_task10_benchmark(
    ptbxl_dir: Path,
    output_path: Path,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    device: str = "auto",
) -> Dict[str, Any]:
    cohort_600 = load_ptbxl_streaming_cohort(ptbxl_dir, manifest_name="cohort_manifest.csv")
    cohort_scaled = load_ptbxl_streaming_cohort(ptbxl_dir, manifest_name="scaled_cohort_manifest.csv")

    # 1. Scaled 2,675-rec single-label cohort (online_streaming, iso-HP ResonantMSE + SmallGRU_3e3)
    res_scaled = run_ptbxl_ecosystem_ecg_benchmark(
        ptbxl_dir,
        manifest_name="scaled_cohort_manifest.csv",
        stream_mode="online_streaming",
        seeds=seeds,
        hidden_dim=80,
        num_branches=4,
        num_monotone_branches=3,
        branch_fan_in=(24, 60),
        theta_d=2.0,
        use_tripartite_mod=True,
        num_epochs=8,
        batch_size=64,
        lr_struct=0.06,
        lr_mod=0.04,
        gamma_meta=0.20,
        eta_homeo=0.002,
        struct_protect=0.10,
        astro_dt=0.16,
        astro_kappa_gap=0.40,
        micro_gain=1.35,
        tonic_background=0.35,
        megf10_prune_fraction=0.005,
        megf10_rewire_stride=197,
        mlp_lr=1e-3,
        mlp_slow_lr=1e-4,
        gru_lr=1e-3,
        gru_fast_lr=3e-3,
        eprop_lr=8.0e-2,
        eprop_alpha=0.80,
        device=device,
        cohort_override=cohort_scaled,
    )
    _print_table("SCALED 2,675-REC COHORT (online_streaming, iso-HP control, isolated VRAM)", res_scaled)

    # 2. Reviewer #2 Axis-F Killer Falsification Ablations on scaled 2,675-rec (5 seeds, isolated VRAM):
    #    (a) `wo_eval_ca` (freeze live Ca2+ during eval) at exact same 18,185 params
    #    (b) `use_tripartite_mod=False` parameter-matched to ~18.2k (H=156, fan=[24, 120] -> 18,197 params!)
    res_wo_eval_ca = run_ptbxl_ecosystem_ecg_benchmark(
        ptbxl_dir,
        manifest_name="scaled_cohort_manifest.csv",
        stream_mode="online_streaming",
        seeds=seeds,
        hidden_dim=80,
        num_branches=4,
        num_monotone_branches=3,
        branch_fan_in=(24, 60),
        theta_d=2.0,
        use_tripartite_mod=True,
        tdan_ablation="wo_eval_ca",
        num_epochs=8,
        batch_size=64,
        lr_struct=0.06,
        lr_mod=0.04,
        gamma_meta=0.20,
        eta_homeo=0.002,
        struct_protect=0.10,
        astro_dt=0.16,
        astro_kappa_gap=0.40,
        micro_gain=1.35,
        tonic_background=0.35,
        megf10_prune_fraction=0.005,
        megf10_rewire_stride=197,
        models_to_run=("TDAN_Ecosystem",),
        device=device,
        cohort_override=cohort_scaled,
    )
    res_no_mod = run_ptbxl_ecosystem_ecg_benchmark(
        ptbxl_dir,
        manifest_name="scaled_cohort_manifest.csv",
        stream_mode="online_streaming",
        seeds=seeds,
        hidden_dim=156,
        num_branches=4,
        num_monotone_branches=3,
        branch_fan_in=(24, 120),
        theta_d=2.0,
        use_tripartite_mod=False,
        num_epochs=8,
        batch_size=64,
        lr_struct=0.06,
        lr_mod=0.0,
        gamma_meta=0.20,
        eta_homeo=0.002,
        struct_protect=0.10,
        astro_dt=0.16,
        astro_kappa_gap=0.40,
        micro_gain=1.35,
        tonic_background=0.35,
        megf10_prune_fraction=0.005,
        megf10_rewire_stride=197,
        models_to_run=("TDAN_Ecosystem",),
        device=device,
        cohort_override=cohort_scaled,
    )
    eco_f1s = [r["macro_f1"] for r in res_scaled["per_seed"]["TDAN_Ecosystem"]]
    wo_ev_f1s = [r["macro_f1"] for r in res_wo_eval_ca["per_seed"]["TDAN_Ecosystem"]]
    no_mod_f1s = [r["macro_f1"] for r in res_no_mod["per_seed"]["TDAN_Ecosystem"]]
    axis_f = {
        "TDAN_Ecosystem_wo_EvalCa": {
            "config": res_wo_eval_ca["config"],
            "summary": res_wo_eval_ca["summary"]["TDAN_Ecosystem"],
            "resources": res_wo_eval_ca["resources"]["TDAN_Ecosystem"],
            "per_seed": res_wo_eval_ca["per_seed"]["TDAN_Ecosystem"],
            "p_value_vs_TDAN_Ecosystem": welch_t_pvalue(eco_f1s, wo_ev_f1s),
        },
        "TDAN_Ecosystem_NoTripartiteMod_Matched18k": {
            "config": res_no_mod["config"],
            "summary": res_no_mod["summary"]["TDAN_Ecosystem"],
            "resources": res_no_mod["resources"]["TDAN_Ecosystem"],
            "per_seed": res_no_mod["per_seed"]["TDAN_Ecosystem"],
            "p_value_vs_TDAN_Ecosystem": welch_t_pvalue(eco_f1s, no_mod_f1s),
        },
    }
    print("\n=== AXIS-F ABLATIONS ON SCALED 2,675-REC (5 seeds, matched ~18.2k params) ===", flush=True)
    for k, v in axis_f.items():
        s, r = v["summary"], v["resources"]
        print(
            f"  {k:42s} | P={int(r['learnable_params']):6d} | F1={s['macro_f1']:.4f}+-{s['macro_f1_std']:.4f} "
            f"| dVRAM={s['delta_peak_vram_mb']:.2f}MB | p_vs_Eco={v['p_value_vs_TDAN_Ecosystem']:.5f}",
            flush=True,
        )

    # 3. Control 600-rec cohort (online_streaming, ~14.5k params)
    res_600_online = run_ptbxl_ecosystem_ecg_benchmark(
        ptbxl_dir,
        manifest_name="cohort_manifest.csv",
        stream_mode="online_streaming",
        seeds=seeds,
        hidden_dim=64,
        num_branches=4,
        num_monotone_branches=3,
        branch_fan_in=(24, 48),
        theta_d=2.0,
        use_tripartite_mod=True,
        num_epochs=8,
        batch_size=32,
        lr_struct=0.06,
        lr_mod=0.04,
        gamma_meta=0.20,
        eta_homeo=0.002,
        struct_protect=0.10,
        astro_dt=0.16,
        astro_kappa_gap=0.40,
        micro_gain=1.35,
        tonic_background=0.35,
        megf10_prune_fraction=0.005,
        megf10_rewire_stride=197,
        mlp_lr=1e-3,
        mlp_slow_lr=1e-4,
        gru_lr=1e-3,
        gru_fast_lr=3e-3,
        eprop_lr=8.0e-2,
        eprop_alpha=0.80,
        device=device,
        cohort_override=cohort_600,
    )
    _print_table("CONTROL 600-REC COHORT (online_streaming, iso-HP control, isolated VRAM)", res_600_online)

    # 4. Control 600-rec cohort (continual_wards — exact ADR-002 4-ward zero-replay stream)
    res_600_wards = run_ptbxl_ecosystem_ecg_benchmark(
        ptbxl_dir,
        manifest_name="cohort_manifest.csv",
        stream_mode="continual_wards",
        seeds=seeds,
        hidden_dim=64,
        num_branches=4,
        num_monotone_branches=3,
        branch_fan_in=(24, 48),
        theta_d=1.0,
        use_tripartite_mod=True,
        passes_per_ward=6,
        batch_size=10,
        lr_struct=0.0004,
        lr_mod=0.0004,
        gamma_meta=5.0,
        eta_homeo=0.001,
        struct_protect=0.75,
        astro_dt=0.16,
        astro_kappa_gap=0.40,
        micro_gain=1.35,
        tonic_background=0.35,
        megf10_prune_fraction=0.005,
        megf10_rewire_stride=197,
        mlp_lr=1e-3,
        mlp_slow_lr=1e-4,
        gru_lr=1e-3,
        gru_fast_lr=3e-3,
        eprop_lr=1.0e-3,
        eprop_alpha=0.80,
        device=device,
        cohort_override=cohort_600,
    )
    _print_table("CONTROL 600-REC COHORT (continual_wards ADR-002 stream, iso-HP, isolated VRAM)", res_600_wards)

    payload: Dict[str, Any] = {
        "schema_version": "tdan_task10_ptbxl_pareto",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "seeds": list(seeds),
        "scaled_2675_online": res_scaled,
        "scaled_2675_axis_f_ablations": axis_f,
        "control_600_online": res_600_online,
        "control_600_continual_wards": res_600_wards,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[saved] {output_path}", flush=True)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible 5-seed Task 10 PTB-XL GPU benchmark suite.")
    parser.add_argument("--ptbxl-dir", default="data/ptbxl", help="PTB-XL directory")
    parser.add_argument("--output", default="outputs/task10_ptbxl_pareto.json", help="Output JSON manifest path")
    parser.add_argument("--seeds", default="0,1,2,3,4", help="Comma-separated integer seeds")
    parser.add_argument("--device", default="auto", help="Device: auto, cuda, or cpu")
    args = parser.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    run_task10_benchmark(
        ptbxl_dir=REPO_ROOT / args.ptbxl_dir,
        output_path=REPO_ROOT / args.output,
        seeds=seeds,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
