"""Unified Resumable CLI Runner for the Diverse 6-Arena Scaled TDAN Benchmark Suite.

Supports:
  - Running all 6 arenas or any subset (`--arenas chbmit sleep_continual shd pmnist scifar10 bio_duss2026`)
  - Atomic per-epoch & per-seed checkpointing with seamless `--resume` after Colab disconnects
  - `--eval_only` mode to re-evaluate saved `best_weights/*.pt` without retraining
  - `--synthetic` mode for fast CI & local verification
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tdan.baselines.resumable_runner import ALL_ARENAS, run_benchmark_suite  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified Resumable 6-Arena Scaled TDAN Benchmark Runner")
    parser.add_argument("--arenas", type=str, nargs="+", default=list(ALL_ARENAS), choices=list(ALL_ARENAS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--out_dir", type=str, default="outputs/benchmark_suite")
    parser.add_argument("--data_root", type=str, default="/content/tdan_datasets")
    parser.add_argument("--resume", action="store_true", help="Resume seamlessly from saved epoch/seed checkpoints")
    parser.add_argument("--eval_only", action="store_true", help="Load best_weights/*.pt and run evaluation only")
    parser.add_argument("--synthetic", action="store_true", help="Use tiny synthetic data for fast local/CI checks")
    parser.add_argument("--epochs_scale", type=float, default=1.0, help="Scale default epoch counts (e.g. 0.5 or 1.0)")
    args = parser.parse_args()

    run_benchmark_suite(
        arenas=args.arenas,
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
