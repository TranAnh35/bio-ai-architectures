"""Milestone 3: Zero-Shortcut Survival Benchmarks & Ablations for P3 on Local GPU.

Evaluates `P3Net` (Unified Superposed Dendrite-Astrocyte Syncytium) with ZERO `x_hat` shortcut,
ZERO dataset truncation, frozen `AuditStamp`, and full 4-axis Pareto + diagnostic metrics across:
  1. `static_cifar100`: Static IID Vision (50k/10k ResNet-18 features, 10 ep)
  2. `split_fmnist`: Replay-Free Split Fashion-MNIST (5 tasks x 2 classes, 4 ep/task)
  3. `streaming_fmnist`: Boundary-Free Blurry Streaming Fashion-MNIST (5 segs x 3 ep)
  4. `permuted_mnist`: Loss of Plasticity (20 tasks x 1 ep)

Usage:
  python scripts/eval_p3_milestone3.py --seeds 3
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.candidate1_mgdan import datasets, protocols  # noqa: E402
from src.candidate1_mgdan.baselines_cl import ACIL, CBP, OnlineEWC  # noqa: E402
from src.candidate1_mgdan.models_native import DenseMLP  # noqa: E402
from src.candidate1_mgdan.p3_syncytium import P3Net  # noqa: E402


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "unknown"


def _agg(rows: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_seeds": len(rows)}
    for k in keys:
        vals = [float(r[k]) for r in rows]
        mean = sum(vals) / max(1, len(vals))
        var = sum((v - mean) ** 2 for v in vals) / max(1, len(vals) - 1) if len(vals) > 1 else 0.0
        out[f"{k}_mean"] = mean
        out[f"{k}_std"] = math.sqrt(var)
    st = rows[0]["audit_stamp"]
    out["trainable_params"] = int(st.trainable_params)
    out["aux_buffers"] = int(st.aux_buffers)
    out["coverage_ok"] = all(bool(r["audit_stamp"].data_coverage_ok) for r in rows)
    out["finite_ok"] = all(bool(r["audit_stamp"].finite_ok) for r in rows)
    return out


def _run_suite_models(
    suite_name: str,
    factories: Dict[str, Callable[[], torch.nn.Module]],
    eval_fn: Callable[[torch.nn.Module, int], Dict[str, Any]],
    metric_keys: List[str],
    seeds: List[int],
    device: torch.device,
) -> Dict[str, Any]:
    print(f"\n=== [{suite_name}] seeds={seeds} device={device} ===", flush=True)
    suite_out: Dict[str, Any] = {}
    for name, fn in factories.items():
        t0 = time.perf_counter()
        rows: List[Dict[str, Any]] = []
        for s in seeds:
            torch.manual_seed(s)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(s)
            model = fn().to(device)
            res = eval_fn(model, s)
            st = res["audit_stamp"]
            assert st.data_coverage_ok, f"{suite_name}/{name} seed={s} failed data_coverage_ok!"
            assert st.finite_ok, f"{suite_name}/{name} seed={s} produced NaN/Inf!"
            rows.append(res)
        agg = _agg(rows, metric_keys)
        suite_out[name] = agg
        primary = metric_keys[0]
        dt = time.perf_counter() - t0
        print(
            f"  {name:22s} | {primary}={agg[f'{primary}_mean']*100:5.2f}±{agg[f'{primary}_std']*100:4.2f}% | "
            f"ms={agg['ms_per_step_mean']:5.2f} | mem={agg['total_mem_kb_mean']:7.0f}KB | "
            f"rank={agg['effective_rank_mean']:5.1f} | ({dt:.1f}s)",
            flush=True,
        )
    return suite_out


def main() -> int:
    parser = argparse.ArgumentParser(description="Milestone 3 P3 Zero-Shortcut Survival Benchmarks.")
    parser.add_argument("--seeds", type=int, default=3, help="Number of random seeds (default: 3).")
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["static_cifar100", "split_fmnist", "streaming_fmnist", "permuted_mnist"],
        help="Suites to run.",
    )
    parser.add_argument("--data-dir", type=str, default=str(REPO_ROOT / "data"))
    parser.add_argument(
        "--out",
        type=str,
        default=str(REPO_ROOT / "research" / "candidate1_dendritic_astrocyte" / "p3_milestone3_results.json"),
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    seeds = list(range(args.seeds))
    results: Dict[str, Any] = {
        "commit": _git_short_sha(),
        "device": dev_name,
        "seeds": seeds,
        "suites": {},
    }
    print(f"Milestone 3 P3 Benchmarks | commit={results['commit']} | device={dev_name} | seeds={seeds}", flush=True)

    # 1. Static IID CIFAR-100 (ResNet-18 features)
    if "static_cifar100" in args.suites:
        Z_tr, y_tr, Z_te, y_te = datasets.load_cifar100_features(args.data_dir, "resnet18", device)
        d_in, d_out, d_model = int(Z_tr.shape[1]), 100, 256
        factories = {
            "DenseMLP": lambda: DenseMLP(d_in, d_model, d_out, num_layers=2),
            "P3_Full(M=16)": lambda: P3Net(d_in, d_model, d_out, num_layers=2, num_astrocytes=16, tau=50.0, alpha=10.0),
            "P3_wo_Mod(M=16)": lambda: P3Net(
                d_in, d_model, d_out, num_layers=2, num_astrocytes=16, tau=50.0, alpha=10.0, use_modulation=False
            ),
            "P3_wo_Cons(M=16)": lambda: P3Net(
                d_in, d_model, d_out, num_layers=2, num_astrocytes=16, tau=50.0, alpha=0.0
            ),
            "P3_wo_InterLam(M=16)": lambda: P3Net(
                d_in, d_model, d_out, num_layers=2, num_astrocytes=16, tau=50.0, alpha=10.0, use_interlaminar=False
            ),
        }
        results["suites"]["static_cifar100"] = _run_suite_models(
            "static_cifar100",
            factories,
            lambda m, _s: protocols.eval_static_iid(
                m, Z_tr, y_tr, Z_te, y_te, epochs=10, batch_size=128, lr=2e-3, device=device
            ),
            ["iid_acc", "ms_per_step", "total_mem_kb", "eff_synops", "dormant_ratio", "effective_rank"],
            seeds,
            device,
        )

    # 2 & 3. Fashion-MNIST (Split Class-IL + Boundary-Free Streaming)
    if "split_fmnist" in args.suites or "streaming_fmnist" in args.suites:
        Xf_tr, yf_tr, Xf_te, yf_te = datasets.load_flat_dataset("fmnist", args.data_dir, device)
        d_in, d_out, d_model = 784, 10, 256

        if "split_fmnist" in args.suites:
            factories = {
                "DenseMLP": lambda: DenseMLP(d_in, d_model, d_out, num_layers=2),
                "OnlineEWC": lambda: OnlineEWC(DenseMLP(d_in, d_model, d_out, num_layers=2), ewc_lambda=250.0),
                "ACIL(2048)": lambda: ACIL(d_in, d_out, d_proj=2048),
                "P3_Full(M=16)": lambda: P3Net(
                    d_in, d_model, d_out, num_layers=2, num_astrocytes=16, tau=50.0, alpha=10.0
                ),
                "P3_Full(M=32)": lambda: P3Net(
                    d_in, d_model, d_out, num_layers=2, num_astrocytes=32, tau=50.0, alpha=10.0
                ),
                "P3_Full(M=64)": lambda: P3Net(
                    d_in, d_model, d_out, num_layers=2, num_astrocytes=64, tau=50.0, alpha=10.0
                ),
                "P3_Full_L3(M=32)": lambda: P3Net(
                    d_in, d_model, d_out, num_layers=3, num_astrocytes=32, tau=50.0, alpha=10.0
                ),
                "P3_wo_Mod(M=32)": lambda: P3Net(
                    d_in, d_model, d_out, num_layers=2, num_astrocytes=32, tau=50.0, alpha=10.0, use_modulation=False
                ),
                "P3_wo_Cons(M=32)": lambda: P3Net(
                    d_in, d_model, d_out, num_layers=2, num_astrocytes=32, tau=50.0, alpha=0.0
                ),
                "P3_wo_InterLam(M=32)": lambda: P3Net(
                    d_in, d_model, d_out, num_layers=2, num_astrocytes=32, tau=50.0, alpha=10.0, use_interlaminar=False
                ),
            }
            results["suites"]["split_fmnist"] = _run_suite_models(
                "split_fmnist",
                factories,
                lambda m, _s: protocols.eval_split_class_il(
                    m, Xf_tr, yf_tr, Xf_te, yf_te,
                    num_tasks=5, classes_per_task=2, epochs_per_task=4, batch_size=128, lr=2e-3, device=device,
                ),
                [
                    "class_il_avg", "old_tasks_ret", "last_task_acc", "aia",
                    "ms_per_step", "total_mem_kb", "eff_synops", "dormant_ratio", "effective_rank",
                ],
                seeds,
                device,
            )

        if "streaming_fmnist" in args.suites:
            factories = {
                "DenseMLP": lambda: DenseMLP(d_in, d_model, d_out, num_layers=2),
                "ACIL(2048)": lambda: ACIL(d_in, d_out, d_proj=2048),
                "P3_Full(M=32)": lambda: P3Net(
                    d_in, d_model, d_out, num_layers=2, num_astrocytes=32, tau=50.0, alpha=10.0
                ),
                "P3_wo_Mod(M=32)": lambda: P3Net(
                    d_in, d_model, d_out, num_layers=2, num_astrocytes=32, tau=50.0, alpha=10.0, use_modulation=False
                ),
                "P3_wo_Cons(M=32)": lambda: P3Net(
                    d_in, d_model, d_out, num_layers=2, num_astrocytes=32, tau=50.0, alpha=0.0
                ),
            }
            results["suites"]["streaming_fmnist"] = _run_suite_models(
                "streaming_fmnist",
                factories,
                lambda m, _s: protocols.eval_boundary_free_stream(
                    m, Xf_tr, yf_tr, Xf_te, yf_te,
                    num_segments=5, classes_per_segment=2, blurry_frac=0.25,
                    epochs_per_segment=3, batch_size=128, lr=2e-3, device=device,
                ),
                [
                    "class_il_avg", "old_tasks_ret", "last_task_acc",
                    "ms_per_step", "total_mem_kb", "eff_synops", "dormant_ratio", "effective_rank",
                ],
                seeds,
                device,
            )

    # 4. Permuted MNIST (Loss of Plasticity: 20 tasks x 1 ep)
    if "permuted_mnist" in args.suites:
        Xm_tr, ym_tr, Xm_te, ym_te = datasets.load_flat_dataset("mnist", args.data_dir, device)
        d_in, d_out, d_model = 784, 10, 256
        perms_by_seed: Dict[int, List[torch.Tensor]] = {}
        for s in seeds:
            gen = torch.Generator(device="cpu").manual_seed(1000 + s)
            perms_by_seed[s] = [torch.randperm(d_in, generator=gen).to(device) for _ in range(20)]

        factories = {
            "DenseMLP": lambda: DenseMLP(d_in, d_model, d_out, num_layers=2),
            "CBP(2-layer)": lambda: CBP(d_in, d_model, d_out, num_layers=2),
            "P3_Full(M=16)": lambda: P3Net(
                d_in, d_model, d_out, num_layers=2, num_astrocytes=16, tau=50.0, alpha=10.0
            ),
            "P3_Full(M=32)": lambda: P3Net(
                d_in, d_model, d_out, num_layers=2, num_astrocytes=32, tau=50.0, alpha=10.0
            ),
        }
        results["suites"]["permuted_mnist"] = _run_suite_models(
            "permuted_mnist",
            factories,
            lambda m, s: protocols.eval_plasticity_stress(
                m, Xm_tr, ym_tr, Xm_te, ym_te,
                perms=perms_by_seed[s], epochs_per_task=1, batch_size=128, lr=1e-2,
                device=device, optimizer_type="adam",
            ),
            [
                "late_plasticity", "early_plasticity", "plasticity_drop", "anchor_retention",
                "ms_per_step", "total_mem_kb", "eff_synops", "dormant_ratio", "effective_rank",
            ],
            seeds,
            device,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Milestone 3 results to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
