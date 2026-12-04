"""Stage 4 v2.0 Benchmark: Testing the MGDAN v2.0 Dual-Substrate Associative-Key Structural Leap.

Evaluates MGDAN_v2 against:
- Dense_MLP, SwiGLU_SnP, CBP_MLP (parameter-matched)
- AblA_v2_NoMeta_SnP (EXACT same Associative-Key routing + bias-free readout, stripping ONLY metabolic gate & diversion)
on BOTH:
1. Strict Replay-Free Split Fashion-MNIST (10-way Class-IL, zero Task-ID)
2. Long-Horizon 100-Task Permuted MNIST (Plasticity + Anchor Retention, zero Task-ID)
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from typing import Dict, List

import torch

from .baselines import (
    CBPBaseline,
    ContinualModelBase,
    DenseMLPBaseline,
    SwiGLUSnPBaseline,
    match_mlp_hidden,
)
from .benchmark_stage4 import eval_permuted_mnist, eval_split_fmnist, load_flat_dataset
from .mgdan_v2 import MGDANv2Config, MGDANv2Layer


def build_v2_models(cfg: MGDANv2Config, device: torch.device) -> Dict[str, ContinualModelBase]:
    mgdan_v2 = MGDANv2Layer(cfg).to(device)
    target_params = mgdan_v2.memory_audit()["total_trainable"]

    h_dense = match_mlp_hidden(target_params, cfg.d_in, cfg.d_out, is_swiglu=False)
    h_swiglu = match_mlp_hidden(target_params, cfg.d_in, cfg.d_out, is_swiglu=True)

    cfg_no_meta = MGDANv2Config(**{**asdict(cfg), "use_metabolic_gate": False, "use_rejuvenation": False})

    return {
        "Dense_MLP": DenseMLPBaseline(cfg.d_in, h_dense, cfg.d_out).to(device),
        "SwiGLU_SnP": SwiGLUSnPBaseline(cfg.d_in, h_swiglu, cfg.d_out, shrink=1e-3, noise_std=1e-3).to(device),
        "CBP_MLP": CBPBaseline(cfg.d_in, h_dense, cfg.d_out, replacement_rate=5e-3, maturity_threshold=50).to(device),
        "AblA_v2_NoMeta": MGDANv2Layer(cfg_no_meta, snp_shrink=1e-3, snp_noise=1e-3).to(device),
        "MGDAN_v2": mgdan_v2,
    }


def run_v2(benchmark: str, num_seeds: int, num_tasks: int, steps_per_task: int, data_dir: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[MGDAN v2.0 Benchmark: {benchmark}] Device: {device} | H=1024 | Seeds: {num_seeds}")

    ds_name = "mnist" if benchmark == "permuted_mnist" else "fmnist"
    X_tr, y_tr, X_te, y_te = load_flat_dataset(ds_name, data_dir, device)

    cfg = MGDANv2Config(d_in=784, d_hidden=1024, d_out=10, num_branches=32, top_k_branches=4)
    all_runs: Dict[str, List[Dict[str, float]]] = {}

    for seed in range(num_seeds):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        perms: List[torch.Tensor] = []
        if benchmark == "permuted_mnist":
            g = torch.Generator(device="cpu").manual_seed(seed + 5000)
            perms = [torch.randperm(784, generator=g).to(device) for _ in range(num_tasks)]

        models = build_v2_models(cfg, device)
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

    out_path = os.path.join("research", "candidate1_dendritic_astrocyte", f"v2_{benchmark}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved MGDAN v2.0 results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=str, choices=["permuted_mnist", "split_fmnist"], required=True)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--tasks", type=int, default=100)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--data_dir", type=str, default="data")
    args = parser.parse_args()
    run_v2(args.benchmark, args.seeds, args.tasks, args.steps, args.data_dir)
