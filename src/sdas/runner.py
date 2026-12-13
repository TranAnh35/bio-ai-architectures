"""Unified Benchmark Runner for SDAS (Superposed Dendrite-Astrocyte Syncytium).

Runs full 4-axis Pareto benchmarks (ZERO `x_hat` shortcut, ZERO dataset truncation, frozen AuditStamp)
across 7 suites:
  1. `static_iid`: Static IID CIFAR-100 (ResNet-18 features)
  2. `split_fmnist`: Replay-Free Split Fashion-MNIST (5 tasks x 2 classes)
  3. `split_cifar100`: Replay-Free Split CIFAR-100 (10 tasks x 10 classes)
  4. `streaming_fmnist`: Boundary-Free Blurry Streaming Fashion-MNIST
  5. `permuted_mnist`: Loss of Plasticity (20 tasks in smoke/quick, 100 tasks in full)
  6. `ablation_suite`: Anti-Metaphor Ablation on Split FMNIST & Static CIFAR-100
  7. `bio_rupprecht2024`: Stage 5 Real 2-Photon Bio Validation (Intact vs IP3R2-KO 0.1x alpha)
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import torch

from . import datasets, protocols
from .baselines_bio import ActiveDendrites, XdG
from .baselines_cl import (
    ACIL,
    AGEM,
    CBP,
    DER,
    CosineNCM,
    LwF,
    OnlineEWC,
    RanPAC,
    SynapticIntelligenceWrapper,
)
from .bio_validation import run_rupprecht2024_validation
from .models_baselines import DenseMLP, DenseMLPWithTP
from .syncytium import SDASNet

ALL_SUITES = [
    "static_iid",
    "split_fmnist",
    "split_cifar100",
    "streaming_fmnist",
    "permuted_mnist",
    "ablation_suite",
    "bio_rupprecht2024",
]


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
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


def _run_models(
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
            assert st.data_coverage_ok, f"{suite_name}/{name} seed={s} failed data_coverage_ok"
            assert st.finite_ok, f"{suite_name}/{name} seed={s} produced NaN/Inf"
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
    parser = argparse.ArgumentParser(description="SDAS Unified Benchmark Runner.")
    parser.add_argument("--mode", choices=["smoke", "quick", "full"], default="quick")
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--suites", nargs="+", default=ALL_SUITES)
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=str, default="research/sdas")
    args = parser.parse_args()

    n_seeds = args.seeds if args.seeds is not None else (1 if args.mode == "smoke" else 3)
    seeds = list(range(n_seeds))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    results: Dict[str, Any] = {
        "architecture": "SDAS",
        "mode": args.mode,
        "commit": _git_short_sha(),
        "device": dev_name,
        "seeds": seeds,
        "suites": {},
    }
    print(f"SDAS Runner | mode={args.mode} | commit={results['commit']} | device={dev_name} | seeds={seeds}", flush=True)

    # 1. Static IID CIFAR-100
    if "static_iid" in args.suites:
        Z_tr, y_tr, Z_te, y_te = datasets.load_cifar100_features(args.data_dir, "resnet18", device)
        ep = 2 if args.mode == "smoke" else 10
        factories = {
            "DenseMLP": lambda: DenseMLP(512, 256, 100, num_layers=2),
            "SDAS_Full(M=16)": lambda: SDASNet(512, 256, 100, num_layers=2, num_astrocytes=16, tau=50.0, alpha=10.0),
            "SDAS_wo_Mod(M=16)": lambda: SDASNet(
                512, 256, 100, num_layers=2, num_astrocytes=16, tau=50.0, alpha=10.0, use_modulation=False
            ),
            "SDAS_wo_Cons(M=16)": lambda: SDASNet(512, 256, 100, num_layers=2, num_astrocytes=16, tau=50.0, alpha=0.0),
        }
        results["suites"]["static_iid"] = _run_models(
            "static_iid",
            factories,
            lambda m, _s: protocols.eval_static_iid(m, Z_tr, y_tr, Z_te, y_te, epochs=ep, batch_size=128, lr=2e-3, device=device),
            ["iid_acc", "ms_per_step", "total_mem_kb", "eff_synops", "dormant_ratio", "effective_rank"],
            seeds,
            device,
        )

    # 2, 4, 6. Fashion-MNIST suites
    need_fmnist = any(s in args.suites for s in ("split_fmnist", "streaming_fmnist", "ablation_suite"))
    if need_fmnist:
        Xf_tr, yf_tr, Xf_te, yf_te = datasets.load_flat_dataset("fmnist", args.data_dir, device)

        if "split_fmnist" in args.suites:
            ep = 1 if args.mode == "smoke" else 4
            factories = {
                "DenseMLP": lambda: DenseMLP(784, 256, 10, num_layers=2),
                "DenseMLP_TP": lambda: DenseMLPWithTP(784, 256, 10, num_layers=2, tau=50.0),
                "OnlineEWC": lambda: OnlineEWC(DenseMLP(784, 256, 10, num_layers=2), ewc_lambda=250.0),
                "ACIL(2048)": lambda: ACIL(784, 10, d_proj=2048),
                "SDAS_Full(M=32,a=50)": lambda: SDASNet(784, 256, 10, num_layers=2, num_astrocytes=32, tau=50.0, alpha=50.0),
            }
            if args.mode == "full":
                factories.update(
                    {
                        "SI": lambda: SynapticIntelligenceWrapper(DenseMLP(784, 256, 10, num_layers=2)),
                        "LwF": lambda: LwF(DenseMLP(784, 256, 10, num_layers=2)),
                        "AGEM": lambda: AGEM(DenseMLP(784, 256, 10, num_layers=2)),
                        "DER": lambda: DER(DenseMLP(784, 256, 10, num_layers=2)),
                        "RanPAC": lambda: RanPAC(784, 10, d_proj=2048),
                        "ActiveDendrites": lambda: ActiveDendrites(784, 256, 10),
                        "XdG": lambda: XdG(784, 256, 10, num_tasks=5),
                    }
                )
            results["suites"]["split_fmnist"] = _run_models(
                "split_fmnist",
                factories,
                lambda m, _s: protocols.eval_split_class_il(
                    m, Xf_tr, yf_tr, Xf_te, yf_te, num_tasks=5, classes_per_task=2,
                    epochs_per_task=ep, batch_size=128, lr=2e-3, device=device,
                ),
                [
                    "class_il_avg", "old_tasks_ret", "last_task_acc", "aia",
                    "ms_per_step", "total_mem_kb", "eff_synops", "dormant_ratio", "effective_rank",
                ],
                seeds,
                device,
            )

        if "streaming_fmnist" in args.suites:
            ep = 1 if args.mode == "smoke" else 3
            factories = {
                "DenseMLP": lambda: DenseMLP(784, 256, 10, num_layers=2),
                "DenseMLP_TP": lambda: DenseMLPWithTP(784, 256, 10, num_layers=2, tau=50.0),
                "ACIL(2048)": lambda: ACIL(784, 10, d_proj=2048),
                "CosineNCM": lambda: CosineNCM(784, 10),
                "SDAS_Full(M=32,a=50)": lambda: SDASNet(784, 256, 10, num_layers=2, num_astrocytes=32, tau=50.0, alpha=50.0),
            }
            results["suites"]["streaming_fmnist"] = _run_models(
                "streaming_fmnist",
                factories,
                lambda m, _s: protocols.eval_boundary_free_stream(
                    m, Xf_tr, yf_tr, Xf_te, yf_te, num_segments=5, classes_per_segment=2,
                    blurry_frac=0.25, epochs_per_segment=ep, batch_size=128, lr=2e-3, device=device,
                ),
                [
                    "class_il_avg", "old_tasks_ret", "last_task_acc",
                    "ms_per_step", "total_mem_kb", "eff_synops", "dormant_ratio", "effective_rank",
                ],
                seeds,
                device,
            )

        if "ablation_suite" in args.suites:
            ep = 1 if args.mode == "smoke" else 4
            factories = {
                "SDAS_Full(M=32,a=50)": lambda: SDASNet(784, 256, 10, num_layers=2, num_astrocytes=32, tau=50.0, alpha=50.0),
                "SDAS_wo_TP": lambda: SDASNet(
                    784, 256, 10, num_layers=2, num_astrocytes=32, tau=50.0, alpha=50.0, use_tp_readout=False
                ),
                "SDAS_wo_Mod": lambda: SDASNet(
                    784, 256, 10, num_layers=2, num_astrocytes=32, tau=50.0, alpha=50.0, use_modulation=False
                ),
                "SDAS_wo_Cons": lambda: SDASNet(784, 256, 10, num_layers=2, num_astrocytes=32, tau=50.0, alpha=0.0),
                "SDAS_wo_InterLam": lambda: SDASNet(
                    784, 256, 10, num_layers=2, num_astrocytes=32, tau=50.0, alpha=50.0, use_interlaminar=False
                ),
            }
            results["suites"]["ablation_suite"] = _run_models(
                "ablation_suite",
                factories,
                lambda m, _s: protocols.eval_split_class_il(
                    m, Xf_tr, yf_tr, Xf_te, yf_te, num_tasks=5, classes_per_task=2,
                    epochs_per_task=ep, batch_size=128, lr=2e-3, device=device,
                ),
                ["class_il_avg", "old_tasks_ret", "ms_per_step", "total_mem_kb", "effective_rank"],
                seeds,
                device,
            )

    # 3. Split CIFAR-100 (10 x 10)
    if "split_cifar100" in args.suites:
        Z_tr, y_tr, Z_te, y_te = datasets.load_cifar100_features(args.data_dir, "resnet18", device)
        ep = 1 if args.mode == "smoke" else 4
        factories = {
            "DenseMLP": lambda: DenseMLP(512, 256, 100, num_layers=2),
            "DenseMLP_TP": lambda: DenseMLPWithTP(512, 256, 100, num_layers=2, tau=50.0),
            "ACIL(2048)": lambda: ACIL(512, 100, d_proj=2048),
            "SDAS_Full(M=32,a=50)": lambda: SDASNet(512, 256, 100, num_layers=2, num_astrocytes=32, tau=50.0, alpha=50.0),
        }
        results["suites"]["split_cifar100"] = _run_models(
            "split_cifar100",
            factories,
            lambda m, _s: protocols.eval_split_class_il(
                m, Z_tr, y_tr, Z_te, y_te, num_tasks=10, classes_per_task=10,
                epochs_per_task=ep, batch_size=128, lr=2e-3, device=device,
            ),
            ["class_il_avg", "old_tasks_ret", "aia", "ms_per_step", "total_mem_kb", "effective_rank"],
            seeds,
            device,
        )

    # 5. Permuted MNIST (Loss of Plasticity)
    if "permuted_mnist" in args.suites:
        Xm_tr, ym_tr, Xm_te, ym_te = datasets.load_flat_dataset("mnist", args.data_dir, device)
        n_tasks = 5 if args.mode == "smoke" else (20 if args.mode == "quick" else 100)
        perms_by_seed = {
            s: [torch.randperm(784, generator=torch.Generator(device="cpu").manual_seed(1000 + s)).to(device) for _ in range(n_tasks)]
            for s in seeds
        }
        factories = {
            "DenseMLP": lambda: DenseMLP(784, 256, 10, num_layers=2),
            "CBP(2-layer)": lambda: CBP(784, 256, 10, num_layers=2),
            "SDAS_Full(M=16)": lambda: SDASNet(784, 256, 10, num_layers=2, num_astrocytes=16, tau=50.0, alpha=10.0),
        }
        results["suites"]["permuted_mnist"] = _run_models(
            "permuted_mnist",
            factories,
            lambda m, s: protocols.eval_plasticity_stress(
                m, Xm_tr, ym_tr, Xm_te, ym_te, perms=perms_by_seed[s], epochs_per_task=1,
                batch_size=128, lr=1e-2, device=device, optimizer_type="adam",
            ),
            ["late_plasticity", "early_plasticity", "plasticity_drop", "ms_per_step", "total_mem_kb", "effective_rank"],
            seeds,
            device,
        )

    # 7. Stage 5 Bio Validation (Rupprecht 2024)
    if "bio_rupprecht2024" in args.suites:
        bio_dir = Path(args.data_dir) / "rupprecht2024"
        if bio_dir.is_dir() and list(bio_dir.glob("*.tif")):
            bio_res = run_rupprecht2024_validation(data_dir=str(bio_dir), max_files=(2 if args.mode == "smoke" else None))
            results["suites"]["bio_rupprecht2024"] = {k: v for k, v in bio_res.items() if k != "recordings"}
            print(
                f"\n=== [bio_rupprecht2024] n={bio_res['num_recordings']} | "
                f"Intact={bio_res['locked_frac_intact_mean']*100:.1f}% vs KO4(0.1x alpha)="
                f"{bio_res['locked_frac_ko4_mean']*100:.1f}% (p={bio_res['p_ko4_vs_intact']:.2e}) ===",
                flush=True,
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"sdas_{args.mode}_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved SDAS results to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
