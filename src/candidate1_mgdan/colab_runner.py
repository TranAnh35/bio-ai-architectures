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
from .transformer_dropin import (
    TransformerDenseFFNBaseline,
    TransformerMGDANClassifier,
    TransformerOnlineEWCBaseline,
    load_20newsgroups_sequences,
    match_transformer_ffn_dim,
)

ALL_SUITES = (
    "asymmetric_revisiting",
    "split_fmnist",
    "dohare_1000tasks",
    "split_cifar100_resnet18",
    "text_20ng_transformer",
    "scale_crossover",
)

SUITE_META = {
    "asymmetric_revisiting": ("Vision (Permuted MNIST)", "Asymmetric Revisitation & Multi-Timescale Retention"),
    "split_fmnist": ("Vision (Fashion-MNIST)", "Replay-Free 5-Task Class-IL (Shared Substrate)"),
    "dohare_1000tasks": ("Vision (Permuted MNIST)", "Dohare Nature 2024 Loss-of-Plasticity Stress Test"),
    "split_cifar100_resnet18": ("Vision (CIFAR-100 ResNet18)", "Replay-Free 10-Task 100-Class Class-IL"),
    "text_20ng_transformer": ("NLP Text (20 Newsgroups)", "Drop-In Transformer FFN Replay-Free 5-Task Class-IL"),
    "scale_crossover": ("Systems (GPU T4)", "Wall-Clock & SynOps Scaling Across Branch Count B"),
}


class DriveLogger:
    """Dual stdout + persistent Google Drive structured log writer."""

    def __init__(self, log_path: str) -> None:
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def _emit(self, text: str) -> None:
        print(text, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(text + "\n")

    def log(self, msg: str) -> None:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._emit(f"[{ts}] {msg}")

    def banner(self, suite_idx: int, total_suites: int, suite_name: str) -> None:
        domain, goal = SUITE_META.get(suite_name, ("Benchmark", suite_name))
        bar = "=" * 78
        self._emit(f"\n{bar}")
        self._emit(f"  SUITE [{suite_idx}/{total_suites}]: {suite_name.upper()}")
        self._emit(f"  Domain : {domain}")
        self._emit(f"  Goal   : {goal}")
        self._emit(f"{bar}")

    def model_header(
        self, suite: str, seed_idx: int, num_seeds: int, model_idx: int, num_models: int, model_name: str
    ) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        self._emit(
            f"[{ts}] [{suite} | Seed {seed_idx}/{num_seeds} | Model {model_idx}/{num_models}: {model_name}] START"
        )

    def task_progress(
        self,
        suite: str,
        seed_idx: int,
        num_seeds: int,
        model_name: str,
        cur_t: int,
        tot_t: int,
        acc: float,
        e0: float | None,
        elapsed: float,
    ) -> None:
        pct = 100.0 * cur_t / max(1, tot_t)
        eta = (elapsed / max(1, cur_t)) * max(0, tot_t - cur_t)
        e_str = f" | E0={e0:.2f}" if e0 is not None else ""
        self._emit(
            f"    -> [{suite} | S{seed_idx}/{num_seeds} | {model_name}] "
            f"Task {cur_t:>3}/{tot_t:<3} ({pct:5.1f}%) | acc={acc*100:5.1f}%{e_str} | elapsed={elapsed:5.1f}s | ETA={eta:5.1f}s"
        )

    def suite_summary_table(
        self, suite_name: str, summary: Dict[str, Dict[str, float]], k1: str, k2: str, lbl1: str, lbl2: str
    ) -> None:
        self._emit(f"\n--- SUMMARY: {suite_name.upper()} ---")
        hdr = (
            f"{'Model':<22} | {lbl1:>13} | {lbl2:>13} | {'p_vs_MGDAN':>10} | "
            f"{'ms/st':>6} | {'EffSynOps':>10} | {'Dorm%':>5} | {'EffRk':>5} | {'E0/E1/E2':>14}"
        )
        self._emit(hdr)
        self._emit("-" * len(hdr))
        for name, agg in summary.items():
            m1, s1 = agg.get(f"{k1}_mean", 0.0) * 100, agg.get(f"{k1}_std", 0.0) * 100
            m2, s2 = agg.get(f"{k2}_mean", 0.0) * 100, agg.get(f"{k2}_std", 0.0) * 100
            pv = agg.get("p_vs_mgdan", 1.0)
            ms = agg.get("ms_per_step_mean", 0.0)
            syn = agg.get("eff_synops_mean", 0.0)
            dorm = agg.get("dormant_ratio_mean", 0.0) * 100
            rank = agg.get("effective_rank_mean", 0.0)
            if "budget_l0_mean" in agg:
                eb = f"{agg['budget_l0_mean']:.2f}/{agg.get('budget_l1_mean', 0.0):.2f}/{agg.get('budget_l2_mean', 0.0):.2f}"
            else:
                eb = "-"
            self._emit(
                f"{name:<22} | {m1:5.1f} +/- {s1:4.1f}% | {m2:5.1f} +/- {s2:4.1f}% | "
                f"{pv:10.2e} | {ms:6.2f} | {syn:10.0f} | {dorm:5.1f} | {rank:5.1f} | {eb:>14}"
            )
        self._emit("")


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
        model_items = list(models.items())
        for m_idx, (name, model) in enumerate(model_items, start=1):
            if name in completed[sk]:
                all_runs.setdefault(name, []).append(completed[sk][name])
                continue
            logger.model_header("split_fmnist", seed + 1, num_seeds, m_idx, len(model_items), name)
            torch.manual_seed(seed + 100)

            def _cb_f(cur_t: int, tot_t: int, acc: float, el: float, _n=name, _m=model) -> None:
                e0 = float(_m.layers[0].metabolic_budget.mean().item()) if (hasattr(_m, "layers") and hasattr(_m.layers[0], "metabolic_budget")) else None
                logger.task_progress("split_fmnist", seed + 1, num_seeds, _n, cur_t, tot_t, acc, e0, el)

            res = eval_split_class_il(
                model, X_tr, y_tr, X_te, y_te, num_tasks=5, classes_per_task=2,
                steps_per_task=steps_per_task, lr=2e-3, device=device, progress_cb=_cb_f,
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
    num_tasks = 10 if mode == "smoke" else 200
    steps_per_task = 10 if mode == "smoke" else 80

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
            replenish_every=0,
        ).to(device)
        mgdan_no_overflow = DeepMGDANNet(
            d_in=784, d_model=64, d_out=10, num_layers=3, num_branches=16, d_branch=8,
            basis_rank=0, top_k_branches=4, tau_a_base=8.0, tau_a_growth=1.0, alpha_res=0.5,
            activation="relu", d_plastic=0, use_sparse_gemm=False,
            stability_triggered=True, stability_beta0=0.35,
            context_anchored_routing=True, committed_only_maturation=True,
            use_bio_divnorm=True, column_local_maturation=True, top_down_certainty=False,
            replenish_every=20, replenish_budget_floor=0.15,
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
            "DeepMGDAN_NoOverflow": mgdan_no_overflow,
            "DeepMGDAN": mgdan,
        }
        model_items = list(models.items())
        for m_idx, (name, model) in enumerate(model_items, start=1):
            if name in completed[sk]:
                all_runs.setdefault(name, []).append(completed[sk][name])
                continue
            logger.model_header("dohare_1000tasks", seed + 1, num_seeds, m_idx, len(model_items), name)
            torch.manual_seed(seed + 100)

            def _cb_d(cur_t: int, tot_t: int, acc: float, el: float, _n=name, _m=model) -> None:
                e0 = float(_m.layers[0].metabolic_budget.mean().item()) if (hasattr(_m, "layers") and hasattr(_m.layers[0], "metabolic_budget")) else None
                logger.task_progress("dohare_1000tasks", seed + 1, num_seeds, _n, cur_t, tot_t, acc, e0, el)

            res = eval_plasticity_stress(
                model, X_tr, y_tr, X_te, y_te, perms,
                steps_per_task=steps_per_task, lr=1e-2, device=device, optimizer_type="adam",
                progress_cb=_cb_d,
            )
            w_path = os.path.join(dirs["weights"], f"{mode}_dohare_1000tasks_seed{seed}_{name}.pt")
            torch.save(model.state_dict(), w_path)
            completed[sk][name] = res
            all_runs.setdefault(name, []).append(res)
            _save_progress(ckpt_path, completed)
            logger.log(
                f"[dohare_1000tasks | Seed {seed+1}/{num_seeds}] {name:<22} DONE -> "
                f"early={res['early_plasticity']*100:5.1f}% late={res['late_plasticity']*100:5.1f}% "
                f"drop={res['plasticity_drop']*100:+5.1f}% dorm={res['dormant_ratio']*100:4.1f}% anchor={res['anchor_retention']*100:5.1f}%"
            )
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
        model_items = list(models.items())
        for m_idx, (name, model) in enumerate(model_items, start=1):
            if name in completed[sk]:
                all_runs.setdefault(name, []).append(completed[sk][name])
                continue
            logger.model_header("split_cifar100_resnet18", seed + 1, num_seeds, m_idx, len(model_items), name)
            torch.manual_seed(seed + 100)

            def _cb_c(cur_t: int, tot_t: int, acc: float, el: float, _n=name, _m=model) -> None:
                e0 = float(_m.layers[0].metabolic_budget.mean().item()) if (hasattr(_m, "layers") and hasattr(_m.layers[0], "metabolic_budget")) else None
                logger.task_progress("split_cifar100_resnet18", seed + 1, num_seeds, _n, cur_t, tot_t, acc, e0, el)

            res = eval_split_class_il(
                model, Z_tr, y_tr, Z_te, y_te, num_tasks=num_tasks, classes_per_task=10,
                steps_per_task=steps_per_task, lr=2e-3, device=device, progress_cb=_cb_c,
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


def run_suite_text_20ng_transformer(
    mode: str, dirs: Dict[str, str], device: torch.device, logger: DriveLogger
) -> Dict[str, Dict[str, float]]:
    """Non-Image Drop-In Transformer FFN Benchmark: 20 Newsgroups 5-Task Class-IL (4 classes/task)."""
    num_seeds = 1 if mode == "smoke" else 3
    num_tasks = 2 if mode == "smoke" else 5
    steps_per_task = 20 if mode == "smoke" else 100
    seq_len, d_model, d_out = 16, 128, 20

    logger.log("[text_20ng_transformer] Loading or building 20 Newsgroups sequence tensors (seq_len=16, d=128)...")
    X_tr, y_tr, X_te, y_te = load_20newsgroups_sequences(
        dirs["datasets"], seq_len=seq_len, d_model=d_model, device=device
    )
    ckpt_path = os.path.join(dirs["logs"], f"{mode}_text_20ng_transformer_progress.json")
    completed = _load_progress(ckpt_path)
    all_runs: Dict[str, List[Dict[str, float]]] = {}

    for seed in range(num_seeds):
        sk = str(seed)
        completed.setdefault(sk, {})
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        tf_mgdan = TransformerMGDANClassifier(
            d_model=d_model, d_out=d_out, num_layers=2, num_heads=4,
            num_branches=20, d_branch=8, top_k_branches=4, tau_a_base=8.0,
            use_metabolic_gate=True, use_lateral_whitening=True, whitening_lambda=1.0,
            use_neuromod_keys=True, use_pop_centering=True, use_bounded_readout=True,
            readout_scale=8.0, alpha_spend=0.08, seq_len=seq_len,
        ).to(device)
        tf_no_meta = TransformerMGDANClassifier(
            d_model=d_model, d_out=d_out, num_layers=2, num_heads=4,
            num_branches=20, d_branch=8, top_k_branches=4, tau_a_base=8.0,
            use_metabolic_gate=False, use_lateral_whitening=True, whitening_lambda=1.0,
            use_neuromod_keys=True, use_pop_centering=True, use_bounded_readout=True,
            readout_scale=8.0, alpha_spend=0.08, seq_len=seq_len,
        ).to(device)
        tf_no_white = TransformerMGDANClassifier(
            d_model=d_model, d_out=d_out, num_layers=2, num_heads=4,
            num_branches=20, d_branch=8, top_k_branches=4, tau_a_base=8.0,
            use_metabolic_gate=True, use_lateral_whitening=False,
            use_neuromod_keys=True, use_pop_centering=True, use_bounded_readout=True,
            readout_scale=8.0, alpha_spend=0.08, seq_len=seq_len,
        ).to(device)
        d_ffn = match_transformer_ffn_dim(
            tf_mgdan.memory_audit()["total_trainable"], d_model, d_out, num_layers=2
        )
        models = {
            "Transformer_DenseFFN": TransformerDenseFFNBaseline(
                d_model=d_model, d_ffn=d_ffn, d_out=d_out, num_layers=2, num_heads=4, seq_len=seq_len
            ).to(device),
            "Transformer_OnlineEWC": TransformerOnlineEWCBaseline(
                d_model=d_model, d_ffn=d_ffn, d_out=d_out, num_layers=2, num_heads=4, seq_len=seq_len
            ).to(device),
            "Transformer_MGDAN_NoMeta": tf_no_meta,
            "Transformer_MGDAN_NoWhite": tf_no_white,
            "Transformer_MGDAN": tf_mgdan,
        }
        model_items = list(models.items())
        for m_idx, (name, model) in enumerate(model_items, start=1):
            if name in completed[sk]:
                all_runs.setdefault(name, []).append(completed[sk][name])
                continue
            logger.model_header("text_20ng_transformer", seed + 1, num_seeds, m_idx, len(model_items), name)
            torch.manual_seed(seed + 100)

            def _cb(cur_t: int, tot_t: int, acc: float, el: float, _n=name, _m=model) -> None:
                e0 = float(_m.layers[0].metabolic_budget.mean().item()) if (hasattr(_m, "layers") and hasattr(_m.layers[0], "metabolic_budget")) else None
                logger.task_progress("text_20ng_transformer", seed + 1, num_seeds, _n, cur_t, tot_t, acc, e0, el)

            res = eval_split_class_il(
                model, X_tr, y_tr, X_te, y_te, num_tasks=num_tasks, classes_per_task=4,
                steps_per_task=steps_per_task, batch_size=128, lr=3e-3, device=device,
                progress_cb=_cb,
            )
            w_path = os.path.join(dirs["weights"], f"{mode}_text_20ng_seed{seed}_{name}.pt")
            torch.save(model.state_dict(), w_path)
            completed[sk][name] = res
            all_runs.setdefault(name, []).append(res)
            _save_progress(ckpt_path, completed)
            logger.log(
                f"[text_20ng_transformer | Seed {seed+1}/{num_seeds}] {name:<25} DONE -> "
                f"ClassIL={res['class_il_avg']*100:5.1f}% OldRet={res['old_tasks_ret']*100:5.1f}% ms={res['ms_per_step']:.2f}"
            )
        del models
        _cleanup_gpu()

    summary = _aggregate_suite(all_runs, primary_key="class_il_avg", mgdan_key="Transformer_MGDAN")
    out_path = os.path.join(dirs["results"], f"{mode}_text_20ng_transformer_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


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

    for s_idx, suite in enumerate(args.suites, start=1):
        if args.force:
            ckpt = os.path.join(dirs["logs"], f"{args.mode}_{suite}_progress.json")
            if os.path.exists(ckpt):
                os.remove(ckpt)
                logger.log(f"[force] Removed previous progress checkpoint: {ckpt}")
        t0 = time.perf_counter()
        logger.banner(s_idx, len(args.suites), suite)
        if suite == "asymmetric_revisiting":
            s = run_suite_asymmetric_revisiting(args.mode, dirs, device, logger)
            logger.suite_summary_table(suite, s, "all_tasks_avg", "long_task_acc", "AllAvg", "LongAvg")
            md_lines.append(f"## {suite}\n- `DeepMGDAN`: **{s['DeepMGDAN']['all_tasks_avg_mean']*100:.1f}%** | `DeepMGDAN_FlatTau`: **{s['DeepMGDAN_FlatTau']['all_tasks_avg_mean']*100:.1f}%** | `DeepFrozenSlot_MoE`: {s['DeepFrozenSlot_MoE']['all_tasks_avg_mean']*100:.1f}%\n")
        elif suite == "split_fmnist":
            s = run_suite_split_fmnist(args.mode, dirs, device, logger)
            logger.suite_summary_table(suite, s, "class_il_avg", "old_tasks_ret", "ClassIL", "OldRet")
            md_lines.append(f"## {suite}\n- `DeepMGDAN`: **{s['DeepMGDAN']['class_il_avg_mean']*100:.1f}%** | `DeepFrozenSlot_MoE`: {s['DeepFrozenSlot_MoE']['class_il_avg_mean']*100:.1f}% | `Cosine_NCM`: {s['Cosine_NCM']['class_il_avg_mean']*100:.1f}%\n")
        elif suite == "dohare_1000tasks":
            s = run_suite_dohare_1000tasks(args.mode, dirs, device, logger)
            logger.suite_summary_table(suite, s, "late_plasticity", "anchor_retention", "LateP", "Anchor")
            md_lines.append(f"## {suite}\n- `DeepMGDAN` Late P.: **{s['DeepMGDAN']['late_plasticity_mean']*100:.1f}%** | `Dense_MLP_Dohare`: {s['Dense_MLP_Dohare']['late_plasticity_mean']*100:.1f}% | `CBP_MLP_Dohare`: {s['CBP_MLP_Dohare']['late_plasticity_mean']*100:.1f}%\n")
        elif suite == "split_cifar100_resnet18":
            s = run_suite_split_cifar100_resnet18(args.mode, dirs, device, logger)
            logger.suite_summary_table(suite, s, "class_il_avg", "old_tasks_ret", "ClassIL", "OldRet")
            md_lines.append(f"## {suite}\n- `DeepMGDAN`: **{s['DeepMGDAN']['class_il_avg_mean']*100:.1f}%** | `RanPAC_2048`: {s['RanPAC_2048']['class_il_avg_mean']*100:.1f}% | `Cosine_NCM`: {s['Cosine_NCM']['class_il_avg_mean']*100:.1f}%\n")
        elif suite == "text_20ng_transformer":
            s = run_suite_text_20ng_transformer(args.mode, dirs, device, logger)
            logger.suite_summary_table(suite, s, "class_il_avg", "old_tasks_ret", "ClassIL", "OldRet")
            md_lines.append(f"## {suite}\n- `Transformer_MGDAN`: **{s['Transformer_MGDAN']['class_il_avg_mean']*100:.1f}%** | `Transformer_DenseFFN`: {s['Transformer_DenseFFN']['class_il_avg_mean']*100:.1f}% | `Transformer_OnlineEWC`: {s['Transformer_OnlineEWC']['class_il_avg_mean']*100:.1f}%\n")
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
