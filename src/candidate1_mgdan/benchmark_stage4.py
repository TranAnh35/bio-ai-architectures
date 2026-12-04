"""Stage 4 Survival Benchmarks & 4-Axis Pareto Profiling on Real Image Streams.

Two complementary Survival Benchmarks (strictly Task-ID-free, Boundary-free, Replay-free):
1. `permuted_mnist`: Long-Horizon Permuted MNIST (100 tasks, Dohare et al. Nature 2024 regime,
   d_in=784, H=1024) measuring Long-Horizon Plasticity + Anchor Retention simultaneously.
2. `split_fmnist`: Replay-Free Split Fashion-MNIST (5 tasks x 2 classes = 10 classes,
   strict 10-way Class-IL argmax, zero Task-ID, zero replay, d_in=784, H=1024).

Compares MGDAN-Lean (NoCache, -VRAM/-FLOPs) and MGDAN-ShieldedCache against parameter- &
FLOP-matched Anti-Metaphor baselines: Dense_MLP, SwiGLU_SnP, CBP_MLP, AblA_NoMeta_SnP, AblC_ScalarGate.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torchvision import datasets

from .baselines import (
    CBPBaseline,
    ContinualModelBase,
    DenseMLPBaseline,
    MGDANNet,
    SwiGLUSnPBaseline,
    match_mlp_hidden,
)
from .config import MGDANConfig
from .diagnostics import (
    compute_dormant_ratio,
    compute_effective_rank,
    compute_total_memory_kb,
)


def load_flat_dataset(name: str, data_dir: str, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load MNIST or FashionMNIST directly onto GPU as flat float32 tensors [N, 784]."""
    cls = datasets.MNIST if name == "mnist" else datasets.FashionMNIST
    train_ds = cls(root=data_dir, train=True, download=True)
    test_ds = cls(root=data_dir, train=False, download=True)

    X_tr = train_ds.data.float().view(-1, 784) / 255.0
    X_te = test_ds.data.float().view(-1, 784) / 255.0
    mean, std = X_tr.mean(), X_tr.std().clamp(min=1e-6)
    X_tr = ((X_tr - mean) / std).to(device)
    X_te = ((X_te - mean) / std).to(device)
    y_tr = train_ds.targets.long().to(device)
    y_te = test_ds.targets.long().to(device)
    return X_tr, y_tr, X_te, y_te


def build_stage4_models(cfg_lean: MGDANConfig, device: torch.device) -> Dict[str, ContinualModelBase]:
    """Build MGDAN-Lean, MGDAN-ShieldedCache, and parameter-matched Anti-Metaphor baselines."""
    mgdan_lean = MGDANNet(cfg_lean).to(device)
    target_params = mgdan_lean.memory_audit()["total_trainable"]

    # Match dense baselines to MGDAN-Lean trainable params (exact fair Pareto comparison!)
    h_dense = match_mlp_hidden(target_params, cfg_lean.d_in, cfg_lean.d_out, is_swiglu=False)
    h_swiglu = match_mlp_hidden(target_params, cfg_lean.d_in, cfg_lean.d_out, is_swiglu=True)

    cfg_shielded = MGDANConfig(**{**asdict(cfg_lean), "use_fast_cache": True, "shield_fast_cache": True})
    cfg_no_meta = MGDANConfig(**{**asdict(cfg_lean), "use_metabolic_gate": False, "use_rejuvenation": False})
    cfg_scalar = MGDANConfig(**{**asdict(cfg_lean), "use_astrocyte_sheet": False})

    return {
        "Dense_MLP": DenseMLPBaseline(cfg_lean.d_in, h_dense, cfg_lean.d_out).to(device),
        "SwiGLU_SnP": SwiGLUSnPBaseline(cfg_lean.d_in, h_swiglu, cfg_lean.d_out, shrink=1e-3, noise_std=1e-3).to(device),
        "CBP_MLP": CBPBaseline(cfg_lean.d_in, h_dense, cfg_lean.d_out, replacement_rate=5e-3, maturity_threshold=50).to(device),
        "AblA_NoMeta_SnP": MGDANNet(cfg_no_meta, snp_shrink=1e-3, snp_noise=1e-3).to(device),
        "AblC_ScalarGate": MGDANNet(cfg_scalar).to(device),
        "MGDAN_Lean": mgdan_lean,
        "MGDAN_Shielded": MGDANNet(cfg_shielded).to(device),
    }


def eval_permuted_mnist(
    model: ContinualModelBase,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    perms: List[torch.Tensor],
    steps_per_task: int = 40,
    batch_size: int = 128,
    lr: float = 2e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, float]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    n_tr = X_tr.shape[0]
    task_accs: List[float] = []
    total_steps = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for perm in perms:
        model.train()
        for _ in range(steps_per_task):
            idx = torch.randint(0, n_tr, (batch_size,), device=device)
            xb = X_tr[idx][:, perm]
            yb = y_tr[idx]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            model.post_backward_gate()
            optimizer.step()
            model.post_step_update()
            total_steps += 1

        # Evaluate post-task plasticity on 2000 test samples
        model.eval()
        with torch.no_grad():
            preds = model(X_te[:2000][:, perm]).argmax(dim=-1)
            task_accs.append(float((preds == y_te[:2000]).float().mean().item()))

    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_step = ((time.perf_counter() - t0) * 1000.0) / max(1, total_steps)

    # Evaluate Anchor Retention on first 3 permuted tasks (zero replay, zero Task-ID)
    model.eval()
    anchor_accs: List[float] = []
    eval_hiddens: List[torch.Tensor] = []
    with torch.no_grad():
        for perm in perms[:3]:
            preds = model(X_te[:2000][:, perm]).argmax(dim=-1)
            anchor_accs.append(float((preds == y_te[:2000]).float().mean().item()))
            h = model.get_last_hidden()
            if h is not None:
                eval_hiddens.append(h[:512])

    h_cat = torch.cat(eval_hiddens, dim=0) if eval_hiddens else None
    early_p = sum(task_accs[:5]) / 5.0
    late_p = sum(task_accs[-10:]) / 10.0
    ret = sum(anchor_accs) / len(anchor_accs)
    dual = (2.0 * late_p * ret) / max(1e-8, late_p + ret)
    mem = compute_total_memory_kb(model, optimizer)

    return {
        "early_plasticity": early_p,
        "late_plasticity": late_p,
        "anchor_retention": ret,
        "dual_harmonic": dual,
        "ms_per_step": ms_per_step,
        "total_mem_kb": mem["total_kb"],
        "flops_per_sample": float(model.flops_per_sample()),
        "act_sparsity": float((h_cat.abs() < 1e-4).float().mean().item()) if h_cat is not None else 0.0,
        "dormant_ratio": compute_dormant_ratio(h_cat),
        "effective_rank": compute_effective_rank(h_cat),
    }


def eval_split_fmnist(
    model: ContinualModelBase,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    steps_per_task: int = 120,
    batch_size: int = 128,
    lr: float = 2e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, float]:
    """Strict Replay-Free Split Fashion-MNIST (5 tasks x 2 classes, 10-way Class-IL, zero Task-ID)."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    task_splits = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
    total_steps = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for c0, c1 in task_splits:
        mask = (y_tr == c0) | (y_tr == c1)
        Xt, yt = X_tr[mask], y_tr[mask]
        n = Xt.shape[0]
        model.train()
        for _ in range(steps_per_task):
            idx = torch.randint(0, n, (batch_size,), device=device)
            optimizer.zero_grad(set_to_none=True)
            # Boundary-free, Task-ID-free 10-way BCE-with-logits (prevents softmax bias collapse without Task-ID)
            logits = model(Xt[idx])
            targets_1hot = F.one_hot(yt[idx], num_classes=10).float()
            loss = F.binary_cross_entropy_with_logits(logits, targets_1hot)
            loss.backward()
            model.post_backward_gate()
            optimizer.step()
            model.post_step_update()
            total_steps += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_step = ((time.perf_counter() - t0) * 1000.0) / max(1, total_steps)

    # Strict 10-way Class-IL evaluation across all 5 tasks (ZERO Task-ID!)
    model.eval()
    per_task_acc: List[float] = []
    eval_hiddens: List[torch.Tensor] = []
    with torch.no_grad():
        for c0, c1 in task_splits:
            mask = (y_te == c0) | (y_te == c1)
            preds = model(X_te[mask]).argmax(dim=-1)
            per_task_acc.append(float((preds == y_te[mask]).float().mean().item()))
            h = model.get_last_hidden()
            if h is not None:
                eval_hiddens.append(h[:256])

    h_cat = torch.cat(eval_hiddens, dim=0) if eval_hiddens else None
    avg_class_il = sum(per_task_acc) / len(per_task_acc)
    old_ret = sum(per_task_acc[:-1]) / (len(per_task_acc) - 1)
    last_acc = per_task_acc[-1]
    mem = compute_total_memory_kb(model, optimizer)

    return {
        "class_il_avg": avg_class_il,
        "old_tasks_ret": old_ret,
        "last_task_acc": last_acc,
        "ms_per_step": ms_per_step,
        "total_mem_kb": mem["total_kb"],
        "flops_per_sample": float(model.flops_per_sample()),
        "act_sparsity": float((h_cat.abs() < 1e-4).float().mean().item()) if h_cat is not None else 0.0,
        "dormant_ratio": compute_dormant_ratio(h_cat),
        "effective_rank": compute_effective_rank(h_cat),
    }


def run_stage4(benchmark: str, num_seeds: int, num_tasks: int, steps_per_task: int, data_dir: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 4 Survival Benchmark: {benchmark}] Device: {device} | Width H=1024 | Seeds: {num_seeds}")

    ds_name = "mnist" if benchmark == "permuted_mnist" else "fmnist"
    X_tr, y_tr, X_te, y_te = load_flat_dataset(ds_name, data_dir, device)

    cfg_lean = MGDANConfig(
        d_in=784,
        d_hidden=1024,
        d_out=10,
        num_branches=32,
        top_k_branches=4,
        receptive_ratio=1.0,
        cache_rank=4,
        num_astrocytes=8,
        slow_update_every=5,
        use_fast_cache=False,
    )

    all_runs: Dict[str, List[Dict[str, float]]] = {}
    for seed in range(num_seeds):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        perms: List[torch.Tensor] = []
        if benchmark == "permuted_mnist":
            g = torch.Generator(device="cpu").manual_seed(seed + 5000)
            perms = [torch.randperm(784, generator=g).to(device) for _ in range(num_tasks)]

        models = build_stage4_models(cfg_lean, device)
        for name, model in models.items():
            torch.manual_seed(seed + 100)
            if benchmark == "permuted_mnist":
                res = eval_permuted_mnist(model, X_tr, y_tr, X_te, y_te, perms, steps_per_task=steps_per_task, device=device)
            else:
                res = eval_split_fmnist(model, X_tr, y_tr, X_te, y_te, steps_per_task=steps_per_task, device=device)
            all_runs.setdefault(name, []).append(res)

    summary: Dict[str, Dict[str, float]] = {}
    for name, runs in all_runs.items():
        agg: Dict[str, float] = {}
        for k in runs[0].keys():
            vals = torch.tensor([r[k] for r in runs], dtype=torch.float64)
            agg[f"{k}_mean"] = float(vals.mean().item())
            agg[f"{k}_std"] = float(vals.std(unbiased=True).item()) if len(runs) > 1 else 0.0
        summary[name] = agg

    if benchmark == "permuted_mnist":
        print("\n| Model | Early P. | Late P. (T=90..99) | Anchor Ret. | Dual Harmonic | ms/step | Mem (MB) | MFLOPs | Act.Spars | Dormant | Eff.Rank |")
        print("| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |")
        for name, a in summary.items():
            print(
                f"| {name:<15} | {a['early_plasticity_mean']*100:5.1f}% "
                f"| {a['late_plasticity_mean']*100:5.1f}±{a['late_plasticity_std']*100:3.1f}% "
                f"| {a['anchor_retention_mean']*100:5.1f}±{a['anchor_retention_std']*100:3.1f}% "
                f"| **{a['dual_harmonic_mean']*100:5.1f}±{a['dual_harmonic_std']*100:3.1f}%** "
                f"| {a['ms_per_step_mean']:6.3f} | {a['total_mem_kb_mean']/1024.0:6.2f} "
                f"| {a['flops_per_sample_mean']/1e6:6.3f} | {a['act_sparsity_mean']*100:5.1f}% "
                f"| {a['dormant_ratio_mean']*100:5.1f}% | {a['effective_rank_mean']:6.1f} |"
            )
    else:
        print("\n| Model | Class-IL Avg (10-way) | Old Tasks Ret (T0-3) | Last Task (T4) | ms/step | Mem (MB) | MFLOPs | Act.Spars | Dormant | Eff.Rank |")
        print("| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |")
        for name, a in summary.items():
            print(
                f"| {name:<15} | **{a['class_il_avg_mean']*100:5.1f}±{a['class_il_avg_std']*100:3.1f}%** "
                f"| {a['old_tasks_ret_mean']*100:5.1f}±{a['old_tasks_ret_std']*100:3.1f}% "
                f"| {a['last_task_acc_mean']*100:5.1f}% "
                f"| {a['ms_per_step_mean']:6.3f} | {a['total_mem_kb_mean']/1024.0:6.2f} "
                f"| {a['flops_per_sample_mean']/1e6:6.3f} | {a['act_sparsity_mean']*100:5.1f}% "
                f"| {a['dormant_ratio_mean']*100:5.1f}% | {a['effective_rank_mean']:6.1f} |"
            )

    out_path = os.path.join("research", "candidate1_dendritic_astrocyte", f"stage4_{benchmark}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved raw Stage 4 results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=str, choices=["permuted_mnist", "split_fmnist"], required=True)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--tasks", type=int, default=100)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--data_dir", type=str, default="data")
    args = parser.parse_args()
    run_stage4(args.benchmark, args.seeds, args.tasks, args.steps, args.data_dir)
