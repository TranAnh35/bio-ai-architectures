"""Unified Resumable CLI Runner for the Tiered Bio-Purified TDAN Benchmark Suite.

Supports:
  - Tier 1 (Bio-Native Core & 6-Variant Synergy): `bio_duss2026`, `delayed_reversal`, `chbmit`, `sleep_continual`
  - Tier 2 (Frozen Honest Boundary — ZERO tuning): `shd`, `pmnist`, `scifar10`
  - Group shortcuts: `--arenas tier1`, `--arenas tier2`, `--arenas all`, or explicit arena names
  - Atomic per-epoch & per-seed checkpointing with seamless `--resume` after Colab disconnects
  - `--eval_only` mode to re-evaluate saved `best_weights/*.pt` without retraining
  - `--synthetic` mode for fast CI & local verification
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tdan.baselines.resumable_runner import (  # noqa: E402
    ALL_ARENAS,
    TIER1_ARENAS,
    TIER2_ARENAS,
    run_benchmark_suite,
)


def _expand_arenas(requested: List[str]) -> List[str]:
    out: List[str] = []
    for item in requested:
        if item == "tier1":
            seq = list(TIER1_ARENAS)
        elif item == "tier2":
            seq = list(TIER2_ARENAS)
        elif item == "all":
            seq = list(ALL_ARENAS)
        else:
            seq = [item]
        for a in seq:
            if a not in out:
                out.append(a)
    return out


def main() -> int:
    choices = list(ALL_ARENAS) + ["tier1", "tier2", "all"]
    parser = argparse.ArgumentParser(description="Unified Resumable Tiered TDAN Benchmark Runner")
    parser.add_argument("--arenas", type=str, nargs="+", default=["all"], choices=choices)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--out_dir", type=str, default="outputs/benchmark_suite")
    parser.add_argument("--data_root", type=str, default="/content/tdan_datasets")
    parser.add_argument("--resume", action="store_true", help="Resume seamlessly from saved epoch/seed checkpoints")
    parser.add_argument("--eval_only", action="store_true", help="Load best_weights/*.pt and run evaluation only")
    parser.add_argument("--synthetic", action="store_true", help="Use tiny synthetic data for fast local/CI checks")
    parser.add_argument("--epochs_scale", type=float, default=1.0, help="Scale default epoch counts (e.g. 0.5 or 1.0)")
    args = parser.parse_args()

    arenas = _expand_arenas(args.arenas)
    run_benchmark_suite(
        arenas=arenas,
        seeds=args.seeds,
        out_dir=args.out_dir,
        data_root=args.data_root,
        resume=args.resume,
        eval_only=args.eval_only,
        synthetic=args.synthetic,
        epochs_scale=args.epochs_scale,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
