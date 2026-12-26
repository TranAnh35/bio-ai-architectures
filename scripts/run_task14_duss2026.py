"""Task 14 Reproducible Evaluation — Asymmetric Li-Rinzel Heterogeneous Population on Duss et al. (2026).

Runs strictly causal Leave-One-Mouse-Out (n=4 independent mice, ALL 16 physiological A+B sessions,
zero session cherry-picking) across `tdan_asymmetric_hetero` and all 8 matched baselines (equal
12-config biophysical grid budget per model, unweighted population mean readout + 2-DOF positive-slope
OLS), and saves complete results to `outputs/task14_duss2026_l1.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tdan.bio_validation import (  # noqa: E402
    TASK14_BASELINE_NAMES,
    TASK14_MODEL_NAMES,
    run_duss2026_asymmetric_l1_validation,
)


def _format_summary(label: str, res: Dict[str, Any]) -> str:
    lines = [
        f"\n=== {label} (sessions={res['num_sessions']}, groups={res['num_groups']}, "
        f"grade={res['fidelity_grade']}, beats_all_p05={res['beats_all_baselines_p05']}, "
        f"desens_mae_ok={res['desens_mae_passed']}) ===",
        f"Intervals (s): consecutive={res['consecutive_opto_gap_s_stats']} | "
        f"probe_pair={res['probe_pair_gap_s_stats']} | prev_pulse={res['prev_pulse_gap_s_stats']}",
        f"{'Model':<24} {'R2_sess':>9} {'R2_grp':>9} {'r_sess':>8} {'r_grp':>8} "
        f"{'RMSE':>8} {'DesMAE':>8} {'DesDiff':>8} {'p_R2_g':>8} {'p_r_g':>8} {'p_Des_g':>8} {'Wins':>6}",
    ]
    for m in TASK14_MODEL_NAMES:
        r2s = res[f"r2_{m}_mean"]
        r2g = res[f"r2_{m}_group_mean"]
        prs = res[f"pearson_{m}_mean"]
        prg = res[f"pearson_{m}_group_mean"]
        rms = res[f"rmse_{m}_mean"]
        dmae = res.get(f"desensitization_mae_{m}", float("nan"))
        ddiff = res.get(f"desensitization_cohort_diff_{m}", float("nan"))
        if m == "tdan_asymmetric_hetero":
            p_r2 = "-"
            p_pr = "-"
            p_des = "-"
            wins = "-"
        else:
            p_r2 = f"{res[f'p_r2_group_vs_{m}']:.4f}"
            p_pr = f"{res[f'p_pearson_group_vs_{m}']:.4f}"
            p_des = f"{res.get(f'p_desens_mae_group_vs_{m}', float('nan')):.4f}"
            wins = f"{res[f'group_wins_r2_vs_{m}']}/{res['num_groups']}"
        lines.append(
            f"{m:<24} {r2s:>9.4f} {r2g:>9.4f} {prs:>8.4f} {prg:>8.4f} "
            f"{rms:>8.4f} {dmae:>8.4f} {ddiff:>8.4f} {p_r2:>8} {p_pr:>8} {p_des:>8} {wins:>6}"
        )
    if "desensitization_ratio_target" in res:
        lines.append(
            f"Desensitization ratio target={res['desensitization_ratio_target']:.4f} "
            f"(n={res['desensitization_count']}) | "
            f"tdan_asym={res['desensitization_ratio_tdan_asymmetric_hetero']:.4f} "
            f"(MAE={res['desensitization_mae_tdan_asymmetric_hetero']:.4f}, "
            f"cohort_diff={res['desensitization_cohort_diff_tdan_asymmetric_hetero']:.4f})"
        )
    return "\n".join(lines)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    bundle = str(repo_root / "data" / "neuro_l1" / "duss2026_astrocytes_compact.pt")
    out_path = repo_root / "outputs" / "task14_duss2026_l1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    runs = [
        ("ALL_AB_opto_only", "opto_only", ("A", "B")),
        ("Anesthesia_A_opto_only", "opto_only", ("A",)),
        ("Awake_B_opto_only", "opto_only", ("B",)),
        ("ALL_AB_combined", "combined", ("A", "B")),
        ("Awake_B_combined", "combined", ("B",)),
    ]

    results: Dict[str, Any] = {
        "bundle": "data/neuro_l1/duss2026_astrocytes_compact.pt",
        "models": list(TASK14_MODEL_NAMES),
        "baselines": list(TASK14_BASELINE_NAMES),
        "runs": {},
    }

    t0 = time.perf_counter()
    for label, dmode, conds in runs:
        ts = time.perf_counter()
        res = run_duss2026_asymmetric_l1_validation(
            bundle_path=bundle,
            drive_mode=dmode,
            conditions=conds,
            target_fs=1.0,
        )
        res["elapsed_s"] = round(time.perf_counter() - ts, 2)
        results["runs"][label] = res
        print(_format_summary(label, res), flush=True)

    results["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full Task 14 Duss 2026 manifest to {out_path} ({results['total_elapsed_s']}s)")


if __name__ == "__main__":
    main()
