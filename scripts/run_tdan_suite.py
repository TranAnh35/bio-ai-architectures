"""Task 5 — Unified 4-Axis Pareto & Reproducibility Suite Runner for TDAN (`scripts/run_tdan_suite.py`).

Runs the complete TDAN verification benchmarks (B1, B2, B3 from Task 4 + B4 200-Regime Loss of Plasticity
vs CBP + B5 Real Streaming Clinical ECG PTB-XL 12-Lead from Task 5), emits a reproducible
`run_manifest.json`, and prints a full 4-Axis Pareto + Memory Break-Even Audit table:
  - Axis 1 (Performance): Accuracy / Macro-F1 / Forgetting / Plasticity Drop
  - Axis 2 (Latency): Wall-clock `ms/step`
  - Axis 3 (Memory): Total Train & Infer VRAM KB (including weights, buffers, feedback, traces, `(c, r)`, MEGF10)
  - Axis 4 (Compute & Health): FLOPs/sample, Effective SynOps, Dormant Ratio, Effective Rank, Learnable Params

Usage:
  python scripts/run_tdan_suite.py --suites b4,b5 --output-dir outputs/tdan_suite
  python scripts/run_tdan_suite.py --suites all --output-dir outputs/tdan_suite
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tdan.benchmarks import run_task4_ablation_matrix  # noqa: E402
from src.tdan.continual_and_ecg import (  # noqa: E402
    run_loss_of_plasticity_200_benchmark,
    run_ptbxl_streaming_ecg_benchmark,
)


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "unknown"


def _build_pareto_rows(results: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for key, res in results.items():
        if key in ("b1", "b2", "b3"):
            mlp_kb = float(res.get("DenseMLP", {}).get("train_kb", 0.0))
            mlp_b1 = float(res.get("DenseMLP", {}).get("online_b1_kb", mlp_kb))
            for model_name, metrics in res.items():
                train_kb = float(metrics.get("train_kb", 0.0))
                online_b1_kb = float(metrics.get("online_b1_kb", train_kb))
                rows.append(
                    {
                        "suite": key.upper(),
                        "model": model_name,
                        "params": int(round(float(metrics.get("params", 0.0)))),
                        "primary_metric": float(metrics.get("acc_mean", 0.0)),
                        "secondary_metric": float(metrics.get("forgetting_mean", 0.0)),
                        "wall_ms_per_step": float(metrics.get("wall_ms_per_step", 0.0)),
                        "train_total_kb": train_kb,
                        "online_b1_train_kb": online_b1_kb,
                        "infer_total_kb": float(metrics.get("infer_kb", 0.0)),
                        "mem_ratio_vs_mlp": (train_kb / mlp_kb) if mlp_kb > 0.0 else 0.0,
                        "online_b1_mem_ratio_vs_mlp": (online_b1_kb / mlp_b1) if mlp_b1 > 0.0 else 0.0,
                        "flops_per_sample": int(round(float(metrics.get("flops", 0.0)))),
                        "effective_synops": int(round(float(metrics.get("effective_synops", 0.0)))),
                        "dormant_ratio": float(metrics.get("dormant_ratio", 0.0)),
                        "effective_rank": float(metrics.get("effective_rank", 0.0)),
                    }
                )
            continue

        summary = res.get("summary", {})
        resources = res.get("resources", {})
        mlp_kb = float(resources.get("DenseMLP", {}).get("train_total_kb", 0.0))
        mlp_b1 = float(resources.get("DenseMLP", {}).get("online_b1_train_kb", mlp_kb))
        for model_name, metrics in summary.items():
            rsrc = resources.get(model_name, {})
            train_kb = float(rsrc.get("train_total_kb", 0.0))
            online_b1_kb = float(rsrc.get("online_b1_train_kb", train_kb))
            infer_kb = float(rsrc.get("infer_total_kb", 0.0))
            row: Dict[str, Any] = {
                "suite": res.get("suite", key),
                "model": model_name,
                "params": int(round(float(rsrc.get("learnable_params", 0.0)))),
                "primary_metric": float(
                    metrics.get(
                        "macro_f1",
                        metrics.get("late_acc", metrics.get("mean_acc", metrics.get("acc_mean", 0.0))),
                    )
                ),
                "secondary_metric": float(
                    metrics.get(
                        "plasticity_drop",
                        metrics.get("forgetting_mean", metrics.get("accuracy", 0.0)),
                    )
                ),
                "wall_ms_per_step": float(metrics.get("wall_ms_per_step", 0.0)),
                "train_total_kb": train_kb,
                "online_b1_train_kb": online_b1_kb,
                "infer_total_kb": infer_kb,
                "mem_ratio_vs_mlp": (train_kb / mlp_kb) if mlp_kb > 0.0 else 0.0,
                "online_b1_mem_ratio_vs_mlp": (online_b1_kb / mlp_b1) if mlp_b1 > 0.0 else 0.0,
                "flops_per_sample": int(round(float(rsrc.get("flops_per_sample", 0.0)))),
                "effective_synops": int(round(float(rsrc.get("effective_synops", 0.0)))),
                "dormant_ratio": float(metrics.get("dormant_ratio", -1.0)),
                "effective_rank": float(metrics.get("effective_rank", -1.0)),
            }
            rows.append(row)
    return rows


def _format_pareto_markdown(rows: List[Dict[str, Any]]) -> str:
    header = (
        "| Suite | Model | Params | Primary | Drop/Forg/Acc | ms/step | Train KB | B=1 KB | vs MLP B=1 | Infer KB | FLOPs | SynOps | Dormant | EffRank |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for r in rows:
        dorm_s = f"{r['dormant_ratio']:.3f}" if r["dormant_ratio"] >= 0.0 else "n/a"
        erank_s = f"{r['effective_rank']:.2f}" if r["effective_rank"] >= 0.0 else "n/a"
        ms_s = f"{r['wall_ms_per_step']:.3f}" if r["wall_ms_per_step"] > 0.0 else "n/a"
        b1_ratio = float(r.get("online_b1_mem_ratio_vs_mlp", r.get("mem_ratio_vs_mlp", 0.0)))
        lines.append(
            f"| {r['suite']} | {r['model']} | {r['params']} | {r['primary_metric']:.4f} | "
            f"{r['secondary_metric']:.4f} | {ms_s} | {r['train_total_kb']:.2f} | "
            f"{float(r.get('online_b1_train_kb', r['train_total_kb'])):.2f} | {b1_ratio:.2f}x | "
            f"{r['infer_total_kb']:.2f} | {r['flops_per_sample']} | {r['effective_synops']} | {dorm_s} | {erank_s} |"
        )
    return "\n".join(lines)


def run_suite(
    suites: List[str],
    seeds: List[int],
    ptbxl_dir: Path,
    output_dir: Path,
    quick: bool = False,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    suite_set = {s.strip().lower() for s in suites}
    if "all" in suite_set:
        suite_set = {"b1", "b2", "b3", "b4", "b5"}

    if suite_set.intersection({"b1", "b2", "b3"}):
        print("[run] Task 4 Suites (B1, B2, B3)...", flush=True)
        t4 = run_task4_ablation_matrix(seeds=seeds)
        for s_key in ("b1", "b2", "b3"):
            if s_key in suite_set:
                results[s_key] = t4[s_key.upper()]
    if "b4" in suite_set:
        n_reg = 40 if quick else 300
        print(f"[run] Suite B4 — {n_reg}-Regime Loss of Plasticity (MEGF10 vs CBP & DenseMLP)...", flush=True)
        results["b4"] = run_loss_of_plasticity_200_benchmark(
            seeds=seeds,
            num_regimes=n_reg,
            steps_per_regime=14 if quick else 16,
        )
    if "b5" in suite_set:
        if (ptbxl_dir / "cohort_manifest.csv").is_file():
            print(f"[run] Suite B5 — Real Streaming Clinical ECG (PTB-XL 12-Lead, {ptbxl_dir})...", flush=True)
            results["b5"] = run_ptbxl_streaming_ecg_benchmark(
                data_dir=ptbxl_dir,
                seeds=seeds,
                passes_per_ward=2 if quick else 6,
            )
        else:
            print(f"[skip] Suite B5 skipped: {ptbxl_dir / 'cohort_manifest.csv'} not found.", flush=True)

    pareto_rows = _build_pareto_rows(results)
    manifest: Dict[str, Any] = {
        "schema_version": "tdan_pareto_manifest_1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": "cpu",
        "seeds": seeds,
        "quick_mode": quick,
        "suites_executed": sorted(results.keys()),
        "pareto_4axis_table": pareto_rows,
        "results": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[saved] {manifest_path}", flush=True)
    print("\n" + _format_pareto_markdown(pareto_rows), flush=True)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TDAN 4-Axis Pareto & Reproducibility Suite.")
    parser.add_argument("--suites", default="b4,b5", help="Comma-separated suites: b1,b2,b3,b4,b5 or all")
    parser.add_argument("--seeds", default="0,1,2,3,4", help="Comma-separated integer seeds")
    parser.add_argument("--ptbxl-dir", default="data/ptbxl", help="Directory containing PTB-XL cohort")
    parser.add_argument("--output-dir", default="outputs/tdan_suite", help="Directory for run_manifest.json")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run for CI tests")
    args = parser.parse_args()

    suites = [s for s in args.suites.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    run_suite(
        suites=suites,
        seeds=seeds,
        ptbxl_dir=REPO_ROOT / args.ptbxl_dir,
        output_dir=REPO_ROOT / args.output_dir,
        quick=args.quick,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
