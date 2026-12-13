"""Stage 5 CLI: Falsifiable Biological Validation on Rupprecht 2024 2-Photon Astrocyte Ca2+ Recordings."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from candidate1_mgdan.bio_validation import run_rupprecht2024_validation  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5 Rupprecht 2024 2-Photon Astrocyte Ca2+ Validation")
    parser.add_argument("--data-dir", default="data/rupprecht2024", help="Directory containing .tif recordings")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    res = run_rupprecht2024_validation(data_dir=args.data_dir)
    print(f"=== Stage 5 Bio Validation: Rupprecht 2024 ({res['num_recordings']} recordings, M={res['num_territories']} territories) ===")
    print(
        f"  [CT1]  1/e autocorr tau = {res['tau_1e_median']:.1f} frames | "
        f"Exp-contraction R^2 = {res['exp_r2_real_mean']:.3f} vs null {res['exp_r2_null_mean']:.3f} "
        f"(p = {res['p_ct1_vs_null']:.2e})"
    )
    print(
        f"  [SF1]  Active territory frac (z>2) = {res['active_frac_z2_mean']*100:.1f}% | "
        f"Off-diag territory corr = {res['off_diag_corr_mean']:.3f}"
    )
    print(
        f"  [CL1b] Real-trace SF2 lock frac: Intact = {res['locked_frac_intact_mean']*100:.1f}% "
        f"vs IP3R2-KO (0.1x) = {res['locked_frac_ko4_mean']*100:.1f}% "
        f"(p = {res['p_ko4_vs_intact']:.2e})"
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {out_p}")


if __name__ == "__main__":
    main()
