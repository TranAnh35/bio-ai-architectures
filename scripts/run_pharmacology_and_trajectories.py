"""Run ADR-009 5-Seed In-Silico Pharmacology Suite, Paired Stats & Real-EEG Mechanistic Trajectories.

Outputs:
  - `<out_dir>/pharmacology_5seed.json`: 4 falsifiable wet-lab interventions on unmodified `ADR-009`
    (`IP3R2-KO`, `Cx43 Block`, `D-APV`, `NE Inverted-U`), 5 seeds with paired t-test & Wilcoxon.
  - `<out_dir>/tier1_paired_stats.json`: 5-seed paired t-test, Wilcoxon & 95% CI comparing `TDAN_Full`
    against all 4 ablations and 3 ML baselines on `sleep_continual` & `chbmit`.
  - `<out_dir>/trajectories_real_eeg.json`: Live vs frozen `(ca, ref, gain, prob)` trajectories
    extracted from trained seed-0 `TDAN_Full` checkpoints on real `Sleep-EDF-20` & `CHB-MIT 65h`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tdan.baselines.pharmacology_suite import (  # noqa: E402
    extract_mechanistic_trajectories,
    paired_stat_test,
    run_adr009_pharmacology_suite,
    summarize_canonical_astrocyte_diagnostics,
)
from src.tdan.chbmit_benchmark import CHBMIT_FEATURE_DIM, load_chbmit_cohort  # noqa: E402
from src.tdan.core import TripartiteRecurrentNet  # noqa: E402
from src.tdan.edf_io import load_sleep_edf_cohort  # noqa: E402


def compute_tier1_paired_stats(results_store_path: Path) -> Dict[str, Any]:
    """Compute paired statistical comparisons across all matched seeds in `results_store.json`."""
    store = json.loads(results_store_path.read_text(encoding="utf-8"))
    out: Dict[str, Any] = {}

    if "sleep_continual" in store:
        sc = store["sleep_continual"]
        full_map = sc.get("TDAN_Full", {})
        common_seeds = sorted(full_map.keys(), key=int)
        sc_stats: Dict[str, Any] = {"seeds": [int(s) for s in common_seeds], "comparisons": {}}
        full_avg = [float(full_map[s]["avg_f1"]) for s in common_seeds]
        full_bwt = [float(full_map[s]["bwt"]) for s in common_seeds]
        for other_name, other_map in sc.items():
            if other_name == "TDAN_Full":
                continue
            if not all(s in other_map for s in common_seeds):
                continue
            sc_stats["comparisons"][f"TDAN_Full_vs_{other_name}"] = {
                "avg_f1": paired_stat_test(full_avg, [float(other_map[s]["avg_f1"]) for s in common_seeds]),
                "bwt": paired_stat_test(full_bwt, [float(other_map[s]["bwt"]) for s in common_seeds]),
            }
        # 2x2 super-additive interaction per seed: (Full - wo_Dendrite) - (wo_Astro - Point_LocalOnly)
        req_2x2 = ("TDAN_Full", "TDAN_wo_Dendrite", "TDAN_wo_Astro", "TDAN_Point_LocalOnly")
        if all(k in sc and all(s in sc[k] for s in common_seeds) for k in req_2x2):
            inter_vals = [
                (float(sc["TDAN_Full"][s]["avg_f1"]) - float(sc["TDAN_wo_Dendrite"][s]["avg_f1"]))
                - (float(sc["TDAN_wo_Astro"][s]["avg_f1"]) - float(sc["TDAN_Point_LocalOnly"][s]["avg_f1"]))
                for s in common_seeds
            ]
            sc_stats["interaction_2x2_vs_zero"] = paired_stat_test(inter_vals, [0.0] * len(inter_vals))
            sc_stats["interaction_2x2_per_seed"] = inter_vals
        out["sleep_continual"] = sc_stats

    if "chbmit" in store:
        ch = store["chbmit"]
        full_map = ch.get("TDAN_Full", {})
        common_seeds = sorted(full_map.keys(), key=int)
        ch_stats: Dict[str, Any] = {"seeds": [int(s) for s in common_seeds], "comparisons": {}}
        full_prc = [float(full_map[s]["test_auprc"]) for s in common_seeds]
        full_roc = [float(full_map[s]["test_auroc"]) for s in common_seeds]
        for other_name, other_map in ch.items():
            if other_name == "TDAN_Full":
                continue
            if not all(s in other_map for s in common_seeds):
                continue
            ch_stats["comparisons"][f"TDAN_Full_vs_{other_name}"] = {
                "auprc": paired_stat_test(full_prc, [float(other_map[s]["test_auprc"]) for s in common_seeds]),
                "auroc": paired_stat_test(full_roc, [float(other_map[s]["test_auroc"]) for s in common_seeds]),
            }
        # Live vs Frozen eval() Ca2+ paired check
        if all("wo_eval_ca_auprc" in full_map[s] for s in common_seeds):
            ch_stats["live_vs_frozen_eval_ca"] = {
                "auprc": paired_stat_test(full_prc, [float(full_map[s]["wo_eval_ca_auprc"]) for s in common_seeds]),
                "far_h": paired_stat_test(
                    [float(full_map[s]["test_far_h"]) for s in common_seeds],
                    [float(full_map[s]["wo_eval_ca_far_h"]) for s in common_seeds],
                ),
            }
        out["chbmit"] = ch_stats

    return out


def extract_real_eeg_trajectories(
    suite_dir: Path,
    data_root: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Extract live `(ca, ref, gain)` trajectories from saved `TDAN_Full` seed-0 checkpoints."""
    best_dir = suite_dir / "best_weights"
    out: Dict[str, Any] = {}

    # 1. CHB-MIT 65h seizure-containing test record
    ch_ckpt = best_dir / "chbmit__TDAN_Full__seed0_best.pt"
    if ch_ckpt.is_file():
        cohort = load_chbmit_cohort(cache_dir=str(data_root / "chbmit"))
        te_recs = cohort["test_records"]
        # Pick the test record with the most seizure seconds for clearest pre-ictal/ictal visualization
        best_rec = max(te_recs, key=lambda r: int(r["y"].sum().item()))
        net = TripartiteRecurrentNet(
            d_in=CHBMIT_FEATURE_DIM, hidden_dims=(512,), d_out=2, branch_fan_in=48, seed=0
        )
        net.load_state_dict(torch.load(ch_ckpt, map_location="cpu", weights_only=False))
        traj = extract_mechanistic_trajectories(net, best_rec["x"], best_rec["y"], device=device)
        assert net.layers[0].astrocyte is not None
        traj["record_id"] = str(best_rec.get("filename", best_rec.get("record_id", "chbmit_test_seizure")))
        traj["seizure_seconds"] = int(best_rec["y"].sum().item())
        traj["astrocyte_params"] = summarize_canonical_astrocyte_diagnostics(net.layers[0].astrocyte)
        out["chbmit"] = traj

    # 2. Sleep-EDF-20 Phase A (normal) vs Phase B (flipped) test nights
    sl_ckpt = best_dir / "sleep_continual__TDAN_Full__seed0_best.pt"
    if sl_ckpt.is_file():
        cohort_s = load_sleep_edf_cohort(data_dir=data_root / "sleep_edf")
        d_in = int(cohort_s["d_in"])
        te_nights = cohort_s["test_nights"]
        mid_te = max(1, len(te_nights) // 2)
        rec_a = te_nights[0]
        rec_b = te_nights[mid_te]
        g_sh = torch.Generator().manual_seed(999)
        perm_b = torch.randperm(d_in, generator=g_sh)
        xb_flipped = -rec_b["x"][:, perm_b]

        net_s = TripartiteRecurrentNet(
            d_in=d_in, hidden_dims=(384,), d_out=5, branch_fan_in=d_in, seed=0
        )
        net_s.load_state_dict(torch.load(sl_ckpt, map_location="cpu", weights_only=False))
        assert net_s.layers[0].astrocyte is not None
        out["sleep_continual"] = {
            "phase_a_night": extract_mechanistic_trajectories(net_s, rec_a["x"], rec_a["y"], device=device),
            "phase_b_flipped_night": extract_mechanistic_trajectories(net_s, xb_flipped, rec_b["y"], device=device),
            "astrocyte_params": summarize_canonical_astrocyte_diagnostics(net_s.layers[0].astrocyte),
        }

    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="ADR-009 5-Seed Pharmacology, Paired Stats & Real-EEG Trajectories")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--suite_dir", type=str, default="", help="Path to Tier-1 benchmark_suite dir")
    parser.add_argument("--data_root", type=str, default="/content/tdan_datasets")
    parser.add_argument("--out_dir", type=str, default="outputs/adr009_publication_bundle")
    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    print(f">>> Running ADR-009 4-Intervention In-Silico Pharmacology ({len(args.seeds)} seeds, dev={dev}) ...", flush=True)
    pharm = run_adr009_pharmacology_suite(seeds=args.seeds, device=dev)
    (out_dir / "pharmacology_5seed.json").write_text(json.dumps(pharm, indent=2), encoding="utf-8")

    print(
        f"  [IP3R2-KO] Ctx: {pharm['ip3r2_ko']['ctx_stats']['mean_a']:.4f} -> {pharm['ip3r2_ko']['ctx_stats']['mean_b']:.4f} "
        f"(p={pharm['ip3r2_ko']['ctx_stats']['p_ttest']:.2e}) | XOR: {pharm['ip3r2_ko']['xor_intact_mean']:.3f} -> {pharm['ip3r2_ko']['xor_ko_mean']:.3f}",
        flush=True,
    )
    print(
        f"  [Cx43-Blk] Acc: {pharm['cx43_block']['acc_stats']['mean_a']:.4f} -> {pharm['cx43_block']['acc_stats']['mean_b']:.4f} "
        f"(p={pharm['cx43_block']['acc_stats']['p_ttest']:.2e}) | a0 peak delta: {pharm['cx43_block']['peak_a0_stats']['delta']:+.4f} "
        f"| Distal atten: {pharm['cx43_block']['distal_attenuation_pct']:.1f}%",
        flush=True,
    )
    print(
        f"  [D-APV]    XOR: {pharm['d_apv']['xor_stats']['mean_a']:.3f} -> {pharm['d_apv']['xor_stats']['mean_b']:.3f} "
        f"| Ca2+ wave preservation: {100.0 * pharm['d_apv']['ca_wave_preservation_mean']:.1f}%",
        flush=True,
    )
    print(
        f"  [NE Sweep] Prazosin={pharm['ne_inverted_u']['phys_vs_prazosin_stats']['mean_b']:.4f} < "
        f"Phys={pharm['ne_inverted_u']['phys_vs_prazosin_stats']['mean_a']:.4f} > "
        f"Stress={pharm['ne_inverted_u']['phys_vs_stress_stats']['mean_b']:.4f} "
        f"(p_praz={pharm['ne_inverted_u']['phys_vs_prazosin_stats']['p_ttest']:.2e}, "
        f"p_stress={pharm['ne_inverted_u']['phys_vs_stress_stats']['p_ttest']:.2e}, "
        f"r_pre: {pharm['ne_inverted_u']['r_pre_phys_mean']:.3f}->{pharm['ne_inverted_u']['r_pre_stress_mean']:.3f})",
        flush=True,
    )

    if args.suite_dir:
        sdir = Path(args.suite_dir)
        store_p = sdir / "results_store.json"
        if store_p.is_file():
            print(f">>> Computing 5-seed paired statistics from {store_p} ...", flush=True)
            pstats = compute_tier1_paired_stats(store_p)
            (out_dir / "tier1_paired_stats.json").write_text(json.dumps(pstats, indent=2), encoding="utf-8")
        print(f">>> Extracting real-EEG mechanistic trajectories from {sdir} ...", flush=True)
        trajs = extract_real_eeg_trajectories(sdir, Path(args.data_root), device=dev)
        if trajs:
            (out_dir / "trajectories_real_eeg.json").write_text(json.dumps(trajs, indent=2), encoding="utf-8")
            print(f"  Saved trajectories for arenas: {list(trajs.keys())}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
