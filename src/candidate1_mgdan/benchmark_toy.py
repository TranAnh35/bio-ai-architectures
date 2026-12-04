"""Stage 3 Fail-Fast Micro-Prototype & Dual-Axis Anti-Metaphor Benchmark.

Evaluates all models on a strict Task-ID-free, Boundary-free, Replay-free Continual Stream:
- Axis 1 (Retention / Anti-Forgetting): Accuracy retained on Anchor Tasks (Tasks 0..2) after the full stream.
- Axis 2 (Long-Horizon Plasticity): Mean accuracy on Late Tasks (last 10 tasks) over a non-stationary stream.
- Dual-Axis Score: Harmonic mean of Late Plasticity and Anchor Retention.
- Logs all 4 mandatory Pareto axes + Dormant Unit Ratio + Effective Rank across >= 3 seeds.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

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


class DualAxisStreamGenerator:
    """Generates a deterministic nonlinear multi-task continual stream (Task-ID-free).

    Each task t occupies a distinct random sparse subspace of R^{d_in} with a nonlinear
    teacher mapping to C classes. Tasks 0..(n_anchor-1) are Anchor Tasks evaluated at the
    end of the stream (zero replay) to test Catastrophic Forgetting; Tasks n_anchor..(T-1)
    test Long-Horizon Plasticity under continuous distribution shifts.
    """

    def __init__(
        self,
        num_tasks: int = 35,
        n_anchor: int = 3,
        d_in: int = 128,
        n_classes: int = 5,
        samples_per_task: int = 256,
        seed: int = 0,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.num_tasks = num_tasks
        self.n_anchor = n_anchor
        self.d_in = d_in
        self.n_classes = n_classes
        self.samples_per_task = samples_per_task
        self.device = device

        g = torch.Generator(device="cpu").manual_seed(seed + 1000)
        self.tasks: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        # Create tasks with distinct sparse subspace manifolds & nonlinear decision boundaries
        for t in range(num_tasks):
            mask = torch.zeros(d_in)
            active_idx = torch.randperm(d_in, generator=g)[: d_in // 4]
            mask[active_idx] = 1.0
            center = torch.randn(d_in, generator=g) * 1.2 * mask

            # Nonlinear 2-layer teacher for task t
            W1 = torch.randn(d_in, 24, generator=g) * (1.4 / ((d_in // 4) ** 0.5))
            W2 = torch.randn(24, n_classes, generator=g) * (1.5 / (24 ** 0.5))

            X_all = torch.randn(samples_per_task * 2, d_in, generator=g) * mask + center
            logits = torch.tanh(X_all @ W1) @ W2
            y_all = logits.argmax(dim=-1)

            X_tr, y_tr = X_all[:samples_per_task].to(device), y_all[:samples_per_task].to(device)
            X_te, y_te = X_all[samples_per_task:].to(device), y_all[samples_per_task:].to(device)
            self.tasks.append((X_tr, y_tr, X_te, y_te))


def build_models(cfg: MGDANConfig, device: torch.device) -> Dict[str, ContinualModelBase]:
    """Instantiate MGDAN and parameter-matched Anti-Metaphor baselines."""
    full_mgdan = MGDANNet(cfg).to(device)
    target_params = full_mgdan.memory_audit()["total_trainable"]

    h_dense = match_mlp_hidden(target_params, cfg.d_in, cfg.d_out, is_swiglu=False)
    h_swiglu = match_mlp_hidden(target_params, cfg.d_in, cfg.d_out, is_swiglu=True)

    # Ablation A: No Metabolic Gate / Rejuvenation -> replaced with uniform Shrink-and-Perturb
    cfg_no_meta = MGDANConfig(**{**asdict(cfg), "use_metabolic_gate": False, "use_rejuvenation": False})
    # Ablation B: No Low-Rank Fast Cache
    cfg_no_cache = MGDANConfig(**{**asdict(cfg), "use_fast_cache": False})
    # Ablation C: Scalar slow gate (no low-rank astrocyte sheet)
    cfg_scalar = MGDANConfig(**{**asdict(cfg), "use_astrocyte_sheet": False})

    return {
        "Dense_MLP": DenseMLPBaseline(cfg.d_in, h_dense, cfg.d_out).to(device),
        "SwiGLU_SnP": SwiGLUSnPBaseline(cfg.d_in, h_swiglu, cfg.d_out, shrink=2e-3, noise_std=2e-3).to(device),
        "CBP_MLP": CBPBaseline(cfg.d_in, h_dense, cfg.d_out).to(device),
        "AblA_NoMeta_SnP": MGDANNet(cfg_no_meta, snp_shrink=2e-3, snp_noise=2e-3).to(device),
        "AblB_NoCache": MGDANNet(cfg_no_cache).to(device),
        "AblC_ScalarGate": MGDANNet(cfg_scalar).to(device),
        "MGDAN_Full": full_mgdan,
    }


def evaluate_model_on_stream(
    model: ContinualModelBase,
    stream: DualAxisStreamGenerator,
    steps_per_task: int = 30,
    batch_size: int = 64,
    lr: float = 3e-3,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, float]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    task_post_accs: List[float] = []
    total_steps = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for t in range(stream.num_tasks):
        X_tr, y_tr, X_te, y_te = stream.tasks[t]
        n = X_tr.shape[0]
        model.train()
        for step in range(steps_per_task):
            idx = torch.randint(0, n, (batch_size,), device=device)
            xb, yb = X_tr[idx], y_tr[idx]
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            loss.backward()
            model.post_backward_gate()
            optimizer.step()
            model.post_step_update()
            total_steps += 1

        # Measure task plasticity right after learning task t
        model.eval()
        with torch.no_grad():
            preds = model(X_te).argmax(dim=-1)
            acc = float((preds == y_te).float().mean().item())
            task_post_accs.append(acc)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_step = elapsed_ms / max(1, total_steps)

    # Measure Anchor Retention (zero replay!) & final representation diagnostics
    model.eval()
    anchor_accs: List[float] = []
    eval_hiddens: List[torch.Tensor] = []
    with torch.no_grad():
        for t in range(stream.n_anchor):
            _, _, X_te, y_te = stream.tasks[t]
            preds = model(X_te).argmax(dim=-1)
            anchor_accs.append(float((preds == y_te).float().mean().item()))
            h = model.get_last_hidden()
            if h is not None:
                eval_hiddens.append(h)

    h_cat = torch.cat(eval_hiddens, dim=0) if eval_hiddens else None
    dormant = compute_dormant_ratio(h_cat)
    eff_rank = compute_effective_rank(h_cat)
    act_sparsity = float((h_cat.abs() < 1e-4).float().mean().item()) if h_cat is not None else 0.0

    early_plast = sum(task_post_accs[:5]) / 5.0
    late_plast = sum(task_post_accs[-10:]) / 10.0
    retention = sum(anchor_accs) / len(anchor_accs)
    dual_score = (2.0 * late_plast * retention) / max(1e-8, late_plast + retention)

    mem = compute_total_memory_kb(model, optimizer)
    audit = model.memory_audit()

    return {
        "early_plasticity": early_plast,
        "late_plasticity": late_plast,
        "anchor_retention": retention,
        "dual_harmonic": dual_score,
        "ms_per_step": ms_per_step,
        "total_mem_kb": mem["total_kb"],
        "weights_kb": mem["weights_kb"],
        "buffers_kb": mem["buffers_kb"],
        "trainable_params": float(audit["total_trainable"]),
        "flops_per_sample": float(model.flops_per_sample()),
        "act_sparsity": act_sparsity,
        "dormant_ratio": dormant,
        "effective_rank": eff_rank,
    }


def run_benchmark(num_seeds: int = 3, num_tasks: int = 35, steps_per_task: int = 30) -> Dict[str, Dict[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 3 Dual-Axis Sanity Check v0.2] Device: {device} | Tasks: {num_tasks} | Seeds: {num_seeds}")

    cfg = MGDANConfig(d_in=128, d_hidden=256, d_out=5, num_branches=16, top_k_branches=3, receptive_ratio=1.0, cache_rank=4, num_astrocytes=4)
    all_runs: Dict[str, List[Dict[str, float]]] = {}

    for seed in range(num_seeds):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        stream = DualAxisStreamGenerator(num_tasks=num_tasks, n_anchor=3, d_in=cfg.d_in, n_classes=cfg.d_out, seed=seed, device=device)
        models = build_models(cfg, device)
        for name, model in models.items():
            torch.manual_seed(seed + 42)
            res = evaluate_model_on_stream(model, stream, steps_per_task=steps_per_task, device=device)
            all_runs.setdefault(name, []).append(res)

    summary: Dict[str, Dict[str, float]] = {}
    print("\n| Model | Late Plast. | Anchor Ret. | Dual Harmonic | ms/step | Mem (KB) | FLOPs | Act. Spars. | Dormant % | Eff. Rank |")
    print("| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |")
    for name, runs in all_runs.items():
        agg: Dict[str, float] = {}
        for k in runs[0].keys():
            vals = torch.tensor([r[k] for r in runs], dtype=torch.float64)
            agg[f"{k}_mean"] = float(vals.mean().item())
            agg[f"{k}_std"] = float(vals.std(unbiased=True).item()) if len(runs) > 1 else 0.0
        summary[name] = agg
        print(
            f"| {name:<15} | {agg['late_plasticity_mean']*100:5.1f}±{agg['late_plasticity_std']*100:3.1f}% "
            f"| {agg['anchor_retention_mean']*100:5.1f}±{agg['anchor_retention_std']*100:3.1f}% "
            f"| **{agg['dual_harmonic_mean']*100:5.1f}±{agg['dual_harmonic_std']*100:3.1f}%** "
            f"| {agg['ms_per_step_mean']:6.3f} "
            f"| {agg['total_mem_kb_mean']:6.1f} "
            f"| {int(agg['flops_per_sample_mean']):>6d} "
            f"| {agg['act_sparsity_mean']*100:5.1f}% "
            f"| {agg['dormant_ratio_mean']*100:5.1f}% "
            f"| {agg['effective_rank_mean']:5.1f} |"
        )

    out_path = os.path.join("research", "candidate1_dendritic_astrocyte", "stage3_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved raw results to {out_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--tasks", type=int, default=35)
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()
    run_benchmark(num_seeds=args.seeds, num_tasks=args.tasks, steps_per_task=args.steps)
