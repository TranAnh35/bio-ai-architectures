"""Google Colab T4 (Base RAM, Latest Env) Smoke-Test & Full Top-Journal Runner for MGDAN v8.

Persists ALL artifacts cleanly to Google Drive (`--drive_root`):
  <drive_root>/datasets/   - Cached MNIST, FashionMNIST, CIFAR-100, and ResNet18 features
  <drive_root>/weights/    - Saved trained model checkpoints (.pt) per (suite, seed, model)
  <drive_root>/logs/       - Timestamped run logs + atomic crash-safe progress JSONs
  <drive_root>/results/    - Aggregated 4-axis Pareto JSON summaries + Markdown report

Usage:
  # Fast 1-2 minute end-to-end smoke test (verifies Drive I/O, VRAM/RAM, checkpoints):
  python -m src.candidate1_mgdan.colab_runner --mode smoke --drive_root /content/drive/MyDrive/BioAI_MGDAN_v8

  # Full Top-Journal multi-seed suite (crash-safe resumable across Colab disconnects):
  python -m src.candidate1_mgdan.colab_runner --mode full --drive_root /content/drive/MyDrive/BioAI_MGDAN_v8
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import time
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models as tv_models, transforms

from .baselines import (
    CosineNCMBaseline,
    DeepCBPBaseline,
    DeepDenseMLPBaseline,
    DeepFrozenSlotMoEBaseline,
    DeepOnlineEWCBaseline,
    RanPACBaseline,
    match_deep_mlp_hidden,
)
from .benchmarks import (
    build_deep_models,
    eval_asymmetric_revisiting,
    eval_plasticity_stress,
    eval_split_class_il,
    load_flat_dataset,
)
from .diagnostics import compute_ci95, welch_t_test_pvalue
from .mgdan_layer import DeepMGDANNet

ALL_SUITES = (
    "asymmetric_revisiting",
    "split_fmnist",
    "dohare_1000tasks",
    "split_cifar100_resnet18",
    "scale_crossover",
)


class DriveLogger:
    """Dual stdout + persistent Google Drive log writer."""

    def __init__(self, log_path: str) -> None:
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def log(self, msg: str) -> None:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_progress(path: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_progress(path: str, data: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _aggregate_suite(
    all_runs: Dict[str, List[Dict[str, float]]], primary_key: str, mgdan_key: str = "DeepMGDAN"
) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    mgdan_primary = [r[primary_key] for r in all_runs[mgdan_key]]
    for name, runs in all_runs.items():
        agg: Dict[str, float] = {}
        for k in runs[0].keys():
            mean, std, ci95 = compute_ci95([r[k] for r in runs])
            agg[f"{k}_mean"] = mean
            agg[f"{k}_std"] = std
            agg[f"{k}_ci95"] = ci95
        agg["p_vs_mgdan"] = (
            1.0 if name == mgdan_key else welch_t_test_pvalue(mgdan_primary, [r[primary_key] for r in runs])
        )
        summary[name] = agg
    return summary


def _extract_or_load_cifar100_resnet18(
    datasets_dir: str, device: torch.device, logger: DriveLogger
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract frozen ResNet18 features once and cache on Google Drive (fits comfortably in T4/Base RAM)."""
    cache_path = os.path.join(datasets_dir, "cifar100_resnet18_features.pt")
    if os.path.exists(cache_path):
        logger.log(f"[CIFAR-100] Loading cached ResNet18 features from {cache_path}")
        blob = torch.load(cache_path, map_location=device, weights_only=True)
        return blob["Z_tr"], blob["y_tr"], blob["Z_te"], blob["y_te"]

    logger.log("[CIFAR-100] Extracting frozen ResNet18 features (batch=256, chunked for Base RAM)...")
    t0 = time.perf_counter()
    tf = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tr_ds = datasets.CIFAR100(root=datasets_dir, train=True, download=True, transform=tf)
    te_ds = datasets.CIFAR100(root=datasets_dir, train=False, download=True, transform=tf)

    backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
    backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()

    @torch.no_grad()
    def _run_extract(ds: datasets.CIFAR100) -> Tuple[torch.Tensor, torch.Tensor]:
        dl = DataLoader(ds, batch_size=256, shuffle=False, num_workers=2)
        xs, ys = [], []
        for x, y in dl:
            xs.append(backbone(x.to(device)).cpu())
            ys.append(y.long())
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0)

    Z_tr_cpu, y_tr_cpu = _run_extract(tr_ds)
    Z_te_cpu, y_te_cpu = _run_extract(te_ds)
    del backbone
    _cleanup_gpu()

    torch.save({"Z_tr": Z_tr_cpu, "y_tr": y_tr_cpu, "Z_te": Z_te_cpu, "y_te": y_te_cpu}, cache_path)
    logger.log(f"[CIFAR-100] Cached ResNet18 features {tuple(Z_tr_cpu.shape)} to {cache_path} in {time.perf_counter() - t0:.1f}s")
    return Z_tr_cpu.to(device), y_tr_cpu.to(device), Z_te_cpu.to(device), y_te_cpu.to(device)


def run_suite_asymmetric_revisiting(
    mode: str, dirs: Dict[str, str], device: torch.device, logger: DriveLogger
) -> Dict[str, Dict[str, float]]:
    num_seeds = 1 if mode == "smoke" else 5
    asym_steps = [15, 10, 15, 10] if mode == "smoke" else [120, 15, 120, 20, 100, 15, 90, 20, 100, 15, 80, 25]
    revisit_ids = (0, 2) if mode == "smoke" else (0, 2, 4)
    revisit_steps = 10 if mode == "smoke" else 20

    X_tr, y_tr, X_te, y_te = load_flat_dataset("mnist", dirs["datasets"], device)
    ckpt_path = os.path.join(dirs["logs"], f"{mode}_asymmetric_revisiting_progress.json")
    completed = _load_progress(ckpt_path)
    all_runs: Dict[str, List[Dict[str, float]]] = {}

    for seed in range(num_seeds):
        sk = str(seed)
        completed.setdefault(sk, {})
        g = torch.Generator(device="cpu").manual_seed(seed + 6000)
        perms = [torch.randperm(784, generator=g).to(device) for _ in range(len(asym_steps))]
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        models = build_deep_models(
            784, 128, 10, device, activation="silu",
            include_ewc=True, include_ncm=True, include_flat_tau=True,
            basis_rank=0, d_plastic=64, use_layernorm=True,
        )
        for name, model in models.items():
            if name in completed[sk]:
                all_runs.setdefault(name, []).append(completed[sk][name])
                continue
            torch.manual_seed(seed + 100)
            res = eval_asymmetric_revisiting(
                model, X_tr, y_tr, X_te, y_te, perms, asym_steps,
                revisit_ids=revisit_ids, revisit_steps=revisit_steps, device=device,
            )
            w_path = os.path.join(dirs["weights"], f"{mode}_asymmetric_revisiting_seed{seed}_{name}.pt")
            torch.save(model.state_dict(), w_path)
            completed[sk][name] = res
            all_runs.setdefault(name, []).append(res)
            _save_progress(ckpt_path, completed)
            logger.log(f"[asymmetric_revisiting][Seed {seed+1}/{num_seeds}] {name:<18} avg={res['all_tasks_avg']*100:5.1f}% long={res['long_task_acc']*100:5.1f}% ms={res['ms_per_step']:.2f}")
        del models
        _cleanup_gpu()

    summary = _aggregate_suite(all_runs, primary_key="all_tasks_avg")
    out_path = os.path.join(dirs["results"], f"{mode}_asymmetric_revisiting_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_suite_split_fmnist(
    mode: str, dirs: Dict[str, str], device: torch.device, logger: DriveLogger
) -> Dict[str, Dict[str, float]]:
    num_seeds = 1 if mode == "smoke" else 5
    steps_per_task = 20 if mode == "smoke" else 120

    X_tr, y_tr, X_te, y_te = load_flat_dataset("fmnist", dirs["datasets"], device)
    ckpt_path = os.path.join(dirs["logs"], f"{mode}_split_fmnist_progress.json")
    completed = _load_progress(ckpt_path)
    all_runs: Dict[str, List[Dict[str, float]]] = {}

    for seed in range(num_seeds):
        sk = str(seed)
        completed.setdefault(sk, {})
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        models = build_deep_models(
            784, 128, 10, device, activation="silu",
            include_ewc=True, include_ncm=True, include_flat_tau=True,
            basis_rank=0, d_plastic=64, use_layernorm=True,
        )
        for name, model in models.items():
            if name in completed[sk]:
                all_runs.setdefault(name, []).append(completed[sk][name])
                continue
            torch.manual_seed(seed + 100)
            res = eval_split_class_il(
                model, X_tr, y_tr, X_te, y_te, num_tasks=5, classes_per_task=2,
                steps_per_task=steps_per_task, lr=2e-3, device=device,
            )
            w_path = os.path.join(dirs["weights"], f"{mode}_split_fmnist_seed{seed}_{name}.pt")
            torch.save(model.state_dict(), w_path)
            completed[sk][name] = res
            all_runs.setdefault(name, []).append(res)
            _save_progress(ckpt_path, completed)
            logger.log(f"[split_fmnist][Seed {seed+1}/{num_seeds}] {name:<18} class_il={res['class_il_avg']*100:5.1f}% old={res['old_tasks_ret']*100:5.1f}% ms={res['ms_per_step']:.2f}")
        del models
        _cleanup_gpu()

    summary = _aggregate_suite(all_runs, primary_key="class_il_avg")
    out_path = os.path.join(dirs["results"], f"{mode}_split_fmnist_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_suite_dohare_1000tasks(
    mode: str, dirs: Dict[str, str], device: torch.device, logger: DriveLogger
) -> Dict[str, Dict[str, float]]:
    num_seeds = 1 if mode == "smoke" else 3
    num_tasks = 10 if mode == "smoke" else 400
    steps_per_task = 10 if mode == "smoke" else 150

    X_tr, y_tr, X_te, y_te = load_flat_dataset("mnist", dirs["datasets"], device)
    ckpt_path = os.path.join(dirs["logs"], f"{mode}_dohare_1000tasks_progress.json")
    completed = _load_progress(ckpt_path)
    all_runs: Dict[str, List[Dict[str, float]]] = {}

    for seed in range(num_seeds):
        sk = str(seed)
        completed.setdefault(sk, {})
        g = torch.Generator(device="cpu").manual_seed(seed + 9000)
        perms = [torch.randperm(784, generator=g).to(device) for _ in range(num_tasks)]
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        mgdan = DeepMGDANNet(
            d_in=784, d_model=64, d_out=10, num_layers=3, num_branches=16, d_branch=8,
            basis_rank=0, top_k_branches=4, tau_a_base=8.0, tau_a_growth=1.0, alpha_res=0.5,
            activation="relu", d_plastic=32, use_sparse_gemm=False,
            stability_triggered=True, stability_beta0=0.35,
            context_anchored_routing=True, committed_only_maturation=True,
            use_bio_divnorm=True, column_local_maturation=True, top_down_certainty=False,
            replenish_every=30, replenish_budget_floor=0.15,
        ).to(device)
        mgdan_no_rep = DeepMGDANNet(
            d_in=784, d_model=64, d_out=10, num_layers=3, num_branches=16, d_branch=8,
            basis_rank=0, top_k_branches=4, tau_a_base=8.0, tau_a_growth=1.0, alpha_res=0.5,
            activation="relu", d_plastic=32, use_sparse_gemm=False,
            stability_triggered=True, stability_beta0=0.35,
            context_anchored_routing=True, committed_only_maturation=True,
            use_bio_divnorm=True, column_local_maturation=True, top_down_certainty=False,
            replenish_every=0,
        ).to(device)
        h_deep = match_deep_mlp_hidden(mgdan.memory_audit()["total_trainable"], 784, 10, num_layers=3, use_layernorm=False)
        models = {
            "Dense_MLP_Dohare": DeepDenseMLPBaseline(784, h_deep, 10, activation="relu", alpha_res=0.0, use_layernorm=False).to(device),
            "CBP_MLP_Dohare": DeepCBPBaseline(784, h_deep, 10, replacement_rate=5e-3, maturity_threshold=50, activation="relu", alpha_res=0.0, use_layernorm=False).to(device),
            "DeepFrozenSlot_MoE": DeepFrozenSlotMoEBaseline(
                784, 64, 10, num_layers=3, num_branches=16, d_branch=8, basis_rank=0,
                top_k_branches=4, freeze_steps=40, alpha_res=0.5, activation="relu",
                d_plastic=32, use_sparse_gemm=False, context_anchored_routing=True, use_bio_divnorm=True,
            ).to(device),
            "DeepMGDAN_NoReplenish": mgdan_no_rep,
            "DeepMGDAN": mgdan,
        }
        for name, model in models.items():
            if name in completed[sk]:
                all_runs.setdefault(name, []).append(completed[sk][name])
                continue
            torch.manual_seed(seed + 100)
            res = eval_plasticity_stress(
                model, X_tr, y_tr, X_te, y_te, perms,
                steps_per_task=steps_per_task, lr=3e-3, device=device, optimizer_type="adam",
            )
            w_path = os.path.join(dirs["weights"], f"{mode}_dohare_1000tasks_seed{seed}_{name}.pt")
            torch.save(model.state_dict(), w_path)
            completed[sk][name] = res
            all_runs.setdefault(name, []).append(res)
            _save_progress(ckpt_path, completed)
            logger.log(f"[dohare_1000tasks][Seed {seed+1}/{num_seeds}] {name:<18} early={res['early_plasticity']*100:5.1f}% late={res['late_plasticity']*100:5.1f}% drop={res['plasticity_drop']*100:+5.1f}% anchor={res['anchor_retention']*100:5.1f}%")
        del models
        _cleanup_gpu()

    summary = _aggregate_suite(all_runs, primary_key="late_plasticity")
    out_path = os.path.join(dirs["results"], f"{mode}_dohare_1000tasks_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_suite_split_cifar100_resnet18(
    mode: str, dirs: Dict[str, str], device: torch.device, logger: DriveLogger
) -> Dict[str, Dict[str, float]]:
    num_seeds = 1 if mode == "smoke" else 5
    num_tasks = 2 if mode == "smoke" else 10
    steps_per_task = 20 if mode == "smoke" else 120

    Z_tr, y_tr, Z_te, y_te = _extract_or_load_cifar100_resnet18(dirs["datasets"], device, logger)
    ckpt_path = os.path.join(dirs["logs"], f"{mode}_split_cifar100_resnet18_progress.json")
    completed = _load_progress(ckpt_path)
    all_runs: Dict[str, List[Dict[str, float]]] = {}

    for seed in range(num_seeds):
        sk = str(seed)
        completed.setdefault(sk, {})
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        mgdan = DeepMGDANNet(
            d_in=512, d_model=256, d_out=100, num_layers=3, num_branches=100, d_branch=8,
            basis_rank=0, top_k_branches=4, tau_a_base=8.0, tau_a_growth=1.0, alpha_res=0.5,
            activation="silu", d_plastic=0, use_sparse_gemm=False,
            stability_triggered=True, stability_beta0=0.35,
            context_anchored_routing=True, committed_only_maturation=True,
            use_bio_divnorm=True, column_local_maturation=True, top_down_certainty=False,
            use_pop_centering=True, use_neuromod_keys=True,
            use_bounded_readout=True, readout_scale=8.0, alpha_spend=0.08,
            use_lateral_whitening=True, whitening_lambda=1.0,
        ).to(device)
        h_deep = match_deep_mlp_hidden(mgdan.memory_audit()["total_trainable"], 512, 100, num_layers=3)
        models = {
            "DeepDense_MLP": DeepDenseMLPBaseline(512, h_deep, 100).to(device),
            "DeepOnline_EWC": DeepOnlineEWCBaseline(512, h_deep, 100, ewc_lambda=400.0).to(device),
            "Cosine_NCM": CosineNCMBaseline(512, 100).to(device),
            "RanPAC_2048": RanPACBaseline(512, 100, d_proj=2048, ridge_lambda=10.0).to(device),
            "DeepFrozenSlot_MoE": DeepFrozenSlotMoEBaseline(
                512, 256, 100, num_layers=3, num_branches=100, d_branch=8, basis_rank=0,
                top_k_branches=4, freeze_steps=40, alpha_res=0.5, d_plastic=0,
                use_sparse_gemm=False, context_anchored_routing=True, use_bio_divnorm=True,
                use_pop_centering=True, use_bounded_readout=True, readout_scale=8.0,
            ).to(device),
            "DeepMGDAN_NoMeta": DeepMGDANNet(
                d_in=512, d_model=256, d_out=100, num_layers=3, num_branches=100, d_branch=8,
                basis_rank=0, top_k_branches=4, tau_a_base=8.0, tau_a_growth=1.0, alpha_res=0.5,
                activation="silu", use_metabolic_gate=False, d_plastic=0, use_sparse_gemm=False,
                context_anchored_routing=True, use_bio_divnorm=True,
                use_pop_centering=True, use_neuromod_keys=True,
                use_bounded_readout=True, readout_scale=8.0,
                use_lateral_whitening=True, whitening_lambda=1.0,
            ).to(device),
            "DeepMGDAN_NoWhite": DeepMGDANNet(
                d_in=512, d_model=256, d_out=100, num_layers=3, num_branches=100, d_branch=8,
                basis_rank=0, top_k_branches=4, tau_a_base=8.0, tau_a_growth=1.0, alpha_res=0.5,
                activation="silu", d_plastic=0, use_sparse_gemm=False,
                stability_triggered=True, stability_beta0=0.35,
                context_anchored_routing=True, committed_only_maturation=True,
                use_bio_divnorm=True, column_local_maturation=True, top_down_certainty=False,
                use_pop_centering=True, use_neuromod_keys=True,
                use_bounded_readout=True, readout_scale=8.0, alpha_spend=0.08,
                use_lateral_whitening=False,
            ).to(device),
            "DeepMGDAN": mgdan,
        }
        for name, model in models.items():
            if name in completed[sk]:
                all_runs.setdefault(name, []).append(completed[sk][name])
                continue
            torch.manual_seed(seed + 100)
            res = eval_split_class_il(
                model, Z_tr, y_tr, Z_te, y_te, num_tasks=num_tasks, classes_per_task=10,
                steps_per_task=steps_per_task, lr=2e-3, device=device,
            )
            w_path = os.path.join(dirs["weights"], f"{mode}_split_cifar100_seed{seed}_{name}.pt")
            torch.save(model.state_dict(), w_path)
            completed[sk][name] = res
            all_runs.setdefault(name, []).append(res)
            _save_progress(ckpt_path, completed)
            logger.log(f"[split_cifar100_resnet18][Seed {seed+1}/{num_seeds}] {name:<18} class_il={res['class_il_avg']*100:5.1f}% old={res['old_tasks_ret']*100:5.1f}% ms={res['ms_per_step']:.2f}")
        del models
        _cleanup_gpu()

    summary = _aggregate_suite(all_runs, primary_key="class_il_avg")
    out_path = os.path.join(dirs["results"], f"{mode}_split_cifar100_resnet18_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_suite_scale_crossover(
    mode: str, dirs: Dict[str, str], device: torch.device, logger: DriveLogger
) -> List[Dict[str, float]]:
    branch_counts = [32, 64] if mode == "smoke" else [32, 64, 128, 256]
    n_iters = 20 if mode == "smoke" else 100
    rows: List[Dict[str, float]] = []

    for B in branch_counts:
        d_in, d_model, d_out = 512, 256, 100
        x = torch.randn(128, d_in, device=device)
        mgdan = DeepMGDANNet(
            d_in, d_model, d_out, num_layers=3, num_branches=B, d_branch=16,
            basis_rank=0, top_k_branches=4, alpha_res=0.5,
            context_anchored_routing=True, use_bio_divnorm=True,
        ).to(device).eval()
        h_d = match_deep_mlp_hidden(mgdan.memory_audit()["total_trainable"], d_in, d_out, num_layers=3)
        dense = DeepDenseMLPBaseline(d_in, h_d, d_out).to(device).eval()

        @torch.no_grad()
        def _bench(m: nn.Module) -> float:
            for _ in range(5):
                _ = m(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_iters):
                _ = m(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / n_iters

        t_dense = _bench(dense)
        t_eager = _bench(mgdan)
        try:
            t_comp = _bench(torch.compile(mgdan))
        except Exception:
            t_comp = -1.0
        row = {
            "B": float(B),
            "dense_ms": t_dense,
            "mgdan_eager_ms": t_eager,
            "mgdan_compile_ms": t_comp,
            "synops_reduction": dense.effective_synops_per_sample(0.0) / max(1.0, mgdan.effective_synops_per_sample(0.0)),
        }
        rows.append(row)
        logger.log(f"[scale_crossover] B={B:<3} dense={t_dense:.2f}ms eager={t_eager:.2f}ms compile={t_comp:.2f}ms synops={row['synops_reduction']:.2f}x")
        del mgdan, dense, x
        _cleanup_gpu()

    out_path = os.path.join(dirs["results"], f"{mode}_scale_crossover_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Colab T4 Drive-Persisted Runner for MGDAN v8")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--drive_root", type=str, default="/content/drive/MyDrive/BioAI_MGDAN_v8")
    parser.add_argument("--suites", nargs="+", default=list(ALL_SUITES), choices=list(ALL_SUITES))
    parser.add_argument("--force", action="store_true", help="Delete existing progress JSON for selected suites before running")
    args = parser.parse_args(argv)

    dirs = {
        "root": args.drive_root,
        "datasets": os.path.join(args.drive_root, "datasets"),
        "weights": os.path.join(args.drive_root, "weights"),
        "logs": os.path.join(args.drive_root, "logs"),
        "results": os.path.join(args.drive_root, "results"),
    }
    for p in dirs.values():
        os.makedirs(p, exist_ok=True)

    logger = DriveLogger(os.path.join(dirs["logs"], f"run_{args.mode}.log"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    logger.log(f"=== MGDAN v8 Colab Runner | mode={args.mode} | device={gpu_name} | drive_root={args.drive_root} ===")

    md_lines = [f"# MGDAN v8 Colab Benchmark Report (`mode={args.mode}`, GPU: `{gpu_name}`)\n"]

    for suite in args.suites:
        if args.force:
            ckpt = os.path.join(dirs["logs"], f"{args.mode}_{suite}_progress.json")
            if os.path.exists(ckpt):
                os.remove(ckpt)
                logger.log(f"[force] Removed previous progress checkpoint: {ckpt}")
        t0 = time.perf_counter()
        logger.log(f"--- Starting suite: {suite} ---")
        if suite == "asymmetric_revisiting":
            s = run_suite_asymmetric_revisiting(args.mode, dirs, device, logger)
            md_lines.append(f"## {suite}\n- `DeepMGDAN`: **{s['DeepMGDAN']['all_tasks_avg_mean']*100:.1f}%** | `DeepMGDAN_FlatTau`: **{s['DeepMGDAN_FlatTau']['all_tasks_avg_mean']*100:.1f}%** | `DeepFrozenSlot_MoE`: {s['DeepFrozenSlot_MoE']['all_tasks_avg_mean']*100:.1f}%\n")
        elif suite == "split_fmnist":
            s = run_suite_split_fmnist(args.mode, dirs, device, logger)
            md_lines.append(f"## {suite}\n- `DeepMGDAN`: **{s['DeepMGDAN']['class_il_avg_mean']*100:.1f}%** | `DeepFrozenSlot_MoE`: {s['DeepFrozenSlot_MoE']['class_il_avg_mean']*100:.1f}% | `Cosine_NCM`: {s['Cosine_NCM']['class_il_avg_mean']*100:.1f}%\n")
        elif suite == "dohare_1000tasks":
            s = run_suite_dohare_1000tasks(args.mode, dirs, device, logger)
            md_lines.append(f"## {suite}\n- `DeepMGDAN` Late P.: **{s['DeepMGDAN']['late_plasticity_mean']*100:.1f}%** | `Dense_MLP_Dohare`: {s['Dense_MLP_Dohare']['late_plasticity_mean']*100:.1f}% | `CBP_MLP_Dohare`: {s['CBP_MLP_Dohare']['late_plasticity_mean']*100:.1f}%\n")
        elif suite == "split_cifar100_resnet18":
            s = run_suite_split_cifar100_resnet18(args.mode, dirs, device, logger)
            md_lines.append(f"## {suite}\n- `DeepMGDAN`: **{s['DeepMGDAN']['class_il_avg_mean']*100:.1f}%** | `RanPAC_2048`: {s['RanPAC_2048']['class_il_avg_mean']*100:.1f}% | `Cosine_NCM`: {s['Cosine_NCM']['class_il_avg_mean']*100:.1f}%\n")
        elif suite == "scale_crossover":
            rows = run_suite_scale_crossover(args.mode, dirs, device, logger)
            md_lines.append(f"## {suite}\n- Benchmarked {len(rows)} branch scales (`B={[int(r['B']) for r in rows]}`)\n")
        logger.log(f"--- Finished suite: {suite} in {time.perf_counter() - t0:.1f}s ---")

    report_path = os.path.join(dirs["results"], f"{args.mode}_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    logger.log(f"=== ALL SUITES COMPLETE! Report saved to {report_path} ===")


if __name__ == "__main__":
    main()
