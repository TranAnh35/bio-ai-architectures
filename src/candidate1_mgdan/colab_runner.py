"""Google Colab T4 Multi-Domain Continual Learning Benchmark Runner for MGDAN.

Persists ALL artifacts cleanly to Google Drive (`--drive_root`):
  <drive_root>/datasets/   - Cached Vision, NLP (20NG), Bio-Signal (UCI HAR), and MNIST datasets
  <drive_root>/weights/    - Saved trained model checkpoints (.pt) per (suite, seed, model)
  <drive_root>/logs/       - Timestamped run logs + atomic crash-safe progress JSONs
  <drive_root>/results/    - Per-suite JSON summaries + compact Agent-ready `latest_summary.md`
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
    eval_asymmetric_revisiting,
    eval_plasticity_stress,
    eval_split_class_il,
    eval_static_iid,
    load_flat_dataset,
)
from .biosignal_backbone import load_or_build_uci_har_features
from .diagnostics import compute_ci95, welch_t_test_pvalue
from .mgdan_layer import DeepMGDANNet
from .published_baselines import (
    ActiveDendritesBaseline,
    L2PBaseline,
    NeuronAstrocyteBaseline,
    SynapticIntelligenceWrapper,
    TransformerActiveDendritesBaseline,
    XdGBaseline,
)
from .transformer_dropin import (
    TransformerDenseFFNBaseline,
    TransformerMGDANClassifier,
    TransformerOnlineEWCBaseline,
    load_20newsgroups_sequences,
    match_transformer_ffn_dim,
)
from .tripartite_syncytium import TransformerTripartiteMGDAN, TripartiteMGDANNet

ALL_SUITES = (
    "static_iid_parity",
    "vision_cifar100_class_il",
    "nlp_20ng_transformer_class_il",
    "biosignal_har_1dresnet_class_il",
    "permuted_mnist_plasticity",
    "split_fmnist_class_il",
    "asymmetric_revisiting",
    "scale_crossover",
)

CORE_4_DOMAINS = (
    "static_iid_parity",
    "vision_cifar100_class_il",
    "nlp_20ng_transformer_class_il",
    "biosignal_har_1dresnet_class_il",
    "permuted_mnist_plasticity",
)

SUITE_META = {
    "static_iid_parity": ("GATE 1: Static IID Parity (Vision + NLP + Bio-Signal)", "Verify >= Dense IID Accuracy & <= 2.5x Speed"),
    "vision_cifar100_class_il": ("Domain 1: Vision (Split CIFAR-100, ResNet-18)", "Replay-Free 10-Task 100-Class Class-IL"),
    "nlp_20ng_transformer_class_il": ("Domain 2: NLP Sequence (20 Newsgroups, Shared Transformer)", "Apples-to-Apples Drop-In FFN 5-Task Class-IL"),
    "biosignal_har_1dresnet_class_il": ("Domain 3: Bio-Signal Time-Series (UCI HAR, 1D-ResNet)", "Replay-Free 3-Task Wearable Activity Class-IL"),
    "permuted_mnist_plasticity": ("Domain 4: Long-Horizon Plasticity (Permuted MNIST, 3-Layer ReLU)", "200-Task Loss-of-Plasticity Stress Test"),
    "split_fmnist_class_il": ("Consolidation: Vision (Split Fashion-MNIST)", "Replay-Free 5-Task Class-IL (Shared Substrate)"),
    "asymmetric_revisiting": ("Consolidation: Revisitation (Permuted MNIST)", "Asymmetric Multi-Timescale Revisitation"),
    "scale_crossover": ("Systems: GPU Scaling (T4)", "Wall-Clock & SynOps Scaling Across Branch Count B"),
}

SUITE_REPORT_SPECS = (
    ("vision_cifar100_class_il", "class_il_avg", "old_tasks_ret", "ClassIL", "OldRet"),
    ("nlp_20ng_transformer_class_il", "class_il_avg", "old_tasks_ret", "ClassIL", "OldRet"),
    ("biosignal_har_1dresnet_class_il", "class_il_avg", "old_tasks_ret", "ClassIL", "OldRet"),
    ("permuted_mnist_plasticity", "late_plasticity", "anchor_retention", "LateP", "Anchor"),
    ("split_fmnist_class_il", "class_il_avg", "old_tasks_ret", "ClassIL", "OldRet"),
    ("asymmetric_revisiting", "all_tasks_avg", "long_task_acc", "AllAvg", "LongAvg"),
)

MGDAN_KEY = "MGDAN (Full)"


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
        bar = "=" * 84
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
            f"{'Model':<34} | {lbl1:>13} | {lbl2:>13} | {'p_vs_MGDAN':>10} | "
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
                f"{name:<34} | {m1:5.1f} +/- {s1:4.1f}% | {m2:5.1f} +/- {s2:4.1f}% | "
                f"{pv:10.2e} | {ms:6.2f} | {syn:10.0f} | {dorm:5.1f} | {rank:5.1f} | {eb:>14}"
            )
        self._emit("")


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _safe_fname(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


def _model_e0(model: nn.Module) -> float | None:
    if hasattr(model, "layers") and len(model.layers) > 0 and hasattr(model.layers[0], "metabolic_budget"):
        return float(model.layers[0].metabolic_budget.mean().item())
    return None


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
    all_runs: Dict[str, List[Dict[str, float]]], primary_key: str, mgdan_key: str = MGDAN_KEY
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


def export_compact_agent_summary(dirs: Dict[str, str], mode: str = "full") -> Tuple[str, str]:
    """Export a compact (~2-4 KB) Agent-ready Markdown + JSON summary of all completed suites on Drive.

    Avoids reading large .ipynb files (saves ~95% tokens during analysis).
    """
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    md_lines = [
        f"# MGDAN Multi-Domain Benchmark Summary (`mode={mode}`, updated `{ts}`)\n",
        "> Compact Agent-ready export. Contains 4-axis Pareto metrics & diagnostics across all completed suites.\n",
    ]
    compact_json: Dict[str, Dict[str, Dict[str, float]]] = {}

    for suite, k1, k2, lbl1, lbl2 in SUITE_REPORT_SPECS:
        p = os.path.join(dirs["results"], f"{mode}_{suite}_summary.json")
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        domain, goal = SUITE_META.get(suite, (suite, ""))
        md_lines.append(f"## {suite} — {domain}")
        md_lines.append(f"*{goal}*\n")
        md_lines.append(f"| Model | {lbl1} | {lbl2} | p vs MGDAN | ms/st | MemKB | EffSynOps | Dorm% | EffRk | E0/E1/E2 |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        suite_compact: Dict[str, Dict[str, float]] = {}
        for name, agg in data.items():
            m1, s1 = agg.get(f"{k1}_mean", 0.0) * 100, agg.get(f"{k1}_std", 0.0) * 100
            m2, s2 = agg.get(f"{k2}_mean", 0.0) * 100, agg.get(f"{k2}_std", 0.0) * 100
            pv = agg.get("p_vs_mgdan", 1.0)
            ms = agg.get("ms_per_step_mean", 0.0)
            mem = agg.get("total_mem_kb_mean", 0.0)
            syn = agg.get("eff_synops_mean", 0.0)
            dorm = agg.get("dormant_ratio_mean", 0.0) * 100
            rank = agg.get("effective_rank_mean", 0.0)
            eb = (
                f"{agg['budget_l0_mean']:.2f}/{agg.get('budget_l1_mean', 0.0):.2f}/{agg.get('budget_l2_mean', 0.0):.2f}"
                if "budget_l0_mean" in agg
                else "-"
            )
            md_lines.append(
                f"| {name} | {m1:.1f}±{s1:.1f}% | {m2:.1f}±{s2:.1f}% | {pv:.2e} | "
                f"{ms:.2f} | {mem:.0f} | {syn:.0f} | {dorm:.1f} | {rank:.1f} | {eb} |"
            )
            suite_compact[name] = {
                lbl1: round(m1, 2),
                f"{lbl1}_std": round(s1, 2),
                lbl2: round(m2, 2),
                "p_vs_mgdan": float(f"{pv:.3e}"),
                "ms_per_step": round(ms, 2),
                "mem_kb": round(mem, 1),
                "eff_synops": round(syn, 1),
                "dorm_pct": round(dorm, 1),
                "eff_rank": round(rank, 1),
            }
        md_lines.append("")
        compact_json[suite] = suite_compact

    iid_path = os.path.join(dirs["results"], f"{mode}_static_iid_parity_summary.json")
    if os.path.exists(iid_path):
        with open(iid_path, "r", encoding="utf-8") as f:
            iid_data = json.load(f)
        md_lines.append("## GATE 1: Static IID Parity & Efficiency")
        md_lines.append("| Domain | Model | IID Acc | ms/st | Speed vs Dense | EffSynOps |")
        md_lines.append("|---|---|---:|---:|---:|---:|")
        for dom, models_d in iid_data.items():
            dense_ms = max(1e-6, models_d.get("Dense (Static)", {}).get("ms_per_step_mean", 1.0))
            for m_name, agg in models_d.items():
                acc_m, acc_s = agg.get("iid_acc_mean", 0.0) * 100, agg.get("iid_acc_std", 0.0) * 100
                ms = agg.get("ms_per_step_mean", 0.0)
                syn = agg.get("eff_synops_mean", 0.0)
                md_lines.append(f"| {dom} | {m_name} | {acc_m:.1f}±{acc_s:.1f}% | {ms:.2f} | {ms/dense_ms:.2f}x | {syn:.0f} |")
        md_lines.append("")

    ko_path = os.path.join(dirs["results"], "insilico_knockouts_ip3r2.json")
    if os.path.exists(ko_path):
        with open(ko_path, "r", encoding="utf-8") as f:
            ko = json.load(f)
        md_lines.append("## Biological Knockouts (`KO4_IP3R2_Ca2Atten`)")
        md_lines.append("| Suite | Condition | Acc | p vs Intact |")
        md_lines.append("|---|---|---:|---:|")
        for s_name, conds in ko.items():
            for c_name, stats in conds.items():
                md_lines.append(
                    f"| {s_name} | {c_name} | {stats['mean']*100:.1f}±{stats['std']*100:.1f}% | {stats['p_vs_intact']:.2e} |"
                )
        md_lines.append("")

    import subprocess

    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        sha = "nogit"
    ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_md = os.path.join(dirs["results"], f"summary_{mode}_{ts_tag}_{sha}.md")
    archive_js = os.path.join(dirs["results"], f"summary_{mode}_{ts_tag}_{sha}.json")
    latest_md = os.path.join(dirs["results"], "latest_summary.md")
    latest_js = os.path.join(dirs["results"], "latest_summary.json")

    md_text = "\n".join(md_lines)
    for p in (archive_md, latest_md):
        with open(p, "w", encoding="utf-8") as f:
            f.write(md_text)
    for p in (archive_js, latest_js):
        with open(p, "w", encoding="utf-8") as f:
            json.dump(compact_json, f, indent=2)
    return archive_md, archive_js


def run_suite_static_iid_parity(
    mode: str, dirs: Dict[str, str], device: torch.device, logger: DriveLogger
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """GATE 1: Static IID Parity & Efficiency across Vision (CIFAR-100), NLP (20NG), and Bio-Signal (UCI HAR)."""
    num_seeds = 1 if mode == "smoke" else 3
    steps = 40 if mode == "smoke" else 300
    all_dom_summaries: Dict[str, Dict[str, Dict[str, float]]] = {}

    domain_specs = [
        ("NLP_20NG_IID", "nlp"),
        ("Vision_CIFAR100_IID", "vision"),
        ("BioSignal_HAR_IID", "biosignal"),
    ]
    if mode == "smoke":
        # In smoke mode, run NLP_20NG_IID fast; run Vision/HAR if cached
        domain_specs = [("NLP_20NG_IID", "nlp")]

    for dom_name, kind in domain_specs:
        logger.log(f"[static_iid_parity] Loading {dom_name}...")
        if kind == "vision":
            X_tr, y_tr, X_te, y_te = _extract_or_load_cifar100_resnet18(dirs["datasets"], device, logger)
            d_in, d_model, d_out, seq_len = 512, 256, 100, 1
        elif kind == "nlp":
            X_tr, y_tr, X_te, y_te = load_20newsgroups_sequences(dirs["datasets"], seq_len=16, d_model=128, device=device)
            d_in, d_model, d_out, seq_len = 128, 128, 20, 16
        else:
            X_tr, y_tr, X_te, y_te = load_or_build_uci_har_features(dirs["datasets"], device=device, out_dim=128)
            d_in, d_model, d_out, seq_len = 128, 128, 6, 1

        dom_runs: Dict[str, List[Dict[str, float]]] = {}
        for seed in range(num_seeds):
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            if seq_len > 1:
                models = {
                    "Dense (Static)": TransformerDenseFFNBaseline(d_model, d_model, d_out, num_layers=2, num_heads=4, seq_len=seq_len).to(device),
                    "NeuronAstrocyte (PNAS 2023)": NeuronAstrocyteBaseline(d_in, d_model, d_out, num_processes=32, num_layers=2, num_heads=4, seq_len=seq_len).to(device),
                    MGDAN_KEY: TransformerTripartiteMGDAN(
                        d_model, d_model, d_out, num_layers=2, num_heads=4, num_territories=d_out,
                        top_k=4, seq_len=seq_len, lock_trunk=False, use_shared_readout=True,
                    ).to(device),
                }
            else:
                models = {
                    "Dense (Static)": DeepDenseMLPBaseline(d_in, d_model, d_out, activation="silu").to(device),
                    "NeuronAstrocyte (PNAS 2023)": NeuronAstrocyteBaseline(d_in, d_model, d_out, num_processes=32, num_layers=2, seq_len=1).to(device),
                    MGDAN_KEY: TripartiteMGDANNet(
                        d_in, d_model, d_out, num_layers=2, num_territories=d_out, top_k=4,
                        lock_trunk=False, use_shared_readout=True,
                    ).to(device),
                }
            for name, m in models.items():
                torch.manual_seed(seed + 100)
                res = eval_static_iid(m, X_tr, y_tr, X_te, y_te, steps=steps, batch_size=128, lr=2e-3, device=device)
                dom_runs.setdefault(name, []).append(res)
                logger.log(
                    f"[static_iid_parity | {dom_name} | S{seed+1}/{num_seeds}] {name:<30} -> "
                    f"IID={res['iid_acc']*100:5.1f}% ms={res['ms_per_step']:.2f} synops={res['eff_synops']:.0f}"
                )
            del models
            _cleanup_gpu()
        all_dom_summaries[dom_name] = _aggregate_suite(dom_runs, primary_key="iid_acc")

    out_p = os.path.join(dirs["results"], f"{mode}_static_iid_parity_summary.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(all_dom_summaries, f, indent=2)
    return all_dom_summaries


def _extract_or_load_cifar100_resnet18(
    datasets_dir: str, device: torch.device, logger: DriveLogger
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cache_path = os.path.join(datasets_dir, "cifar100_resnet18_features.pt")
    if os.path.exists(cache_path):
        logger.log(f"[CIFAR-100] Loading cached ResNet-18 features from {cache_path}")
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        return blob["Z_tr"].to(device), blob["y_tr"].to(device), blob["Z_te"].to(device), blob["y_te"].to(device)

    logger.log("[CIFAR-100] Downloading CIFAR-100 and extracting frozen ImageNet ResNet-18 features...")
    tf = transforms.Compose(
        [
            transforms.Resize(224, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    ds_tr = datasets.CIFAR100(datasets_dir, train=True, download=True, transform=tf)
    ds_te = datasets.CIFAR100(datasets_dir, train=False, download=True, transform=tf)

    backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
    backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()

    @torch.no_grad()
    def _extract(ds) -> Tuple[torch.Tensor, torch.Tensor]:
        loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
        zs, ys = [], []
        for xb, yb in loader:
            zs.append(backbone(xb.to(device, non_blocking=True)).cpu())
            ys.append(yb)
        return torch.cat(zs, dim=0), torch.cat(ys, dim=0)

    Z_tr, y_tr = _extract(ds_tr)
    Z_te, y_te = _extract(ds_te)
    del backbone
    _cleanup_gpu()
    torch.save({"Z_tr": Z_tr, "y_tr": y_tr, "Z_te": Z_te, "y_te": y_te}, cache_path)
    return Z_tr.to(device), y_tr.to(device), Z_te.to(device), y_te.to(device)


def run_suite_vision_cifar100(
    mode: str, dirs: Dict[str, str], device: torch.device, logger: DriveLogger
) -> Dict[str, Dict[str, float]]:
    num_seeds = 1 if mode == "smoke" else 5
    num_tasks = 2 if mode == "smoke" else 10
    steps_per_task = 20 if mode == "smoke" else 120

    Z_tr, y_tr, Z_te, y_te = _extract_or_load_cifar100_resnet18(dirs["datasets"], device, logger)
    ckpt_path = os.path.join(dirs["logs"], f"{mode}_vision_cifar100_class_il_progress.json")
    completed = _load_progress(ckpt_path)
    all_runs: Dict[str, List[Dict[str, float]]] = {}

    for seed in range(num_seeds):
        sk = str(seed)
        completed.setdefault(sk, {})
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        mgdan = TripartiteMGDANNet(
            d_in=512, d_model=256, d_out=100, num_layers=2, num_territories=100, top_k=4,
            alpha_res=0.5, alpha_tri=0.8, activation="silu",
            use_astrocyte=True, use_forward_gain=True, use_metabolic_gate=True,
            use_lateral_whitening=True, use_neuromod_keys=True, lock_trunk=True,
        ).to(device)
        h_deep = match_deep_mlp_hidden(mgdan.memory_audit()["total_trainable"], 512, 100, num_layers=3)
        models = {
            "FineTuning": DeepDenseMLPBaseline(512, h_deep, 100, activation="silu").to(device),
            "Online-EWC": DeepOnlineEWCBaseline(512, h_deep, 100, ewc_lambda=250.0, activation="silu").to(device),
            "SI": SynapticIntelligenceWrapper(DeepDenseMLPBaseline(512, h_deep, 100, activation="silu"), si_c=1.0).to(device),
            "ActiveDendrites": ActiveDendritesBaseline(512, h_deep, 100, num_segments=8, kwta_frac=0.25).to(device),
            "L2P (Class-Masked)": L2PBaseline(512, 256, 100, pool_size=20, prompt_len=4, top_n=4, num_heads=4, seq_len=1, use_class_mask=True).to(device),
            "NeuronAstrocyte (PNAS 2023)": NeuronAstrocyteBaseline(512, 256, 100, num_processes=32, num_layers=2, seq_len=1).to(device),
            "XdG (PNAS 2018, Oracle)": SynapticIntelligenceWrapper(XdGBaseline(512, 256, 100, max_tasks=10, seq_len=1), si_c=1.0).to(device),
            "NCM": CosineNCMBaseline(512, 100).to(device),
            "RanPAC": RanPACBaseline(512, 100, d_proj=2048, ridge_lambda=100.0).to(device),
            "w/o Astrocyte (Shared Trunk)": TripartiteMGDANNet(
                512, 256, 100, num_layers=2, num_territories=100, top_k=4,
                use_astrocyte=False, lock_trunk=False,
            ).to(device),
            "w/o Forward Tripartite Gain": TripartiteMGDANNet(
                512, 256, 100, num_layers=2, num_territories=100, top_k=4,
                use_astrocyte=True, use_forward_gain=False, use_metabolic_gate=True, lock_trunk=True,
            ).to(device),
            "w/o Metabolic Consolidation": TripartiteMGDANNet(
                512, 256, 100, num_layers=2, num_territories=100, top_k=4,
                use_astrocyte=True, use_forward_gain=True, use_metabolic_gate=False, lock_trunk=False,
            ).to(device),
            MGDAN_KEY: mgdan,
        }
        items = list(models.items())
        for m_idx, (name, model) in enumerate(items, start=1):
            if name in completed[sk]:
                all_runs.setdefault(name, []).append(completed[sk][name])
                continue
            logger.model_header("vision_cifar100_class_il", seed + 1, num_seeds, m_idx, len(items), name)
            torch.manual_seed(seed + 100)

            def _cb(cur_t: int, tot_t: int, acc: float, el: float, _n=name, _m=model) -> None:
                logger.task_progress("vision_cifar100_class_il", seed + 1, num_seeds, _n, cur_t, tot_t, acc, _model_e0(_m), el)

            res = eval_split_class_il(
                model, Z_tr, y_tr, Z_te, y_te, num_tasks=num_tasks, classes_per_task=10,
                steps_per_task=steps_per_task, lr=2e-3, device=device, progress_cb=_cb,
            )
            torch.save(model.state_dict(), os.path.join(dirs["weights"], f"{mode}_vision_c100_s{seed}_{_safe_fname(name)}.pt"))
            completed[sk][name] = res
            all_runs.setdefault(name, []).append(res)
            _save_progress(ckpt_path, completed)
            logger.log(
                f"[vision_cifar100_class_il | S{seed+1}/{num_seeds}] {name:<34} DONE -> "
                f"ClassIL={res['class_il_avg']*100:5.1f}% OldRet={res['old_tasks_ret']*100:5.1f}% ms={res['ms_per_step']:.2f}"
            )
        del models
        _cleanup_gpu()

    summary = _aggregate_suite(all_runs, primary_key="class_il_avg")
    with open(os.path.join(dirs["results"], f"{mode}_vision_cifar100_class_il_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_suite_nlp_20ng_transformer(
    mode: str, dirs: Dict[str, str], device: torch.device, logger: DriveLogger
) -> Dict[str, Dict[str, float]]:
    num_seeds = 1 if mode == "smoke" else 3
    num_tasks = 2 if mode == "smoke" else 5
    steps_per_task = 20 if mode == "smoke" else 100
    seq_len, d_model, d_out = 16, 128, 20

    logger.log("[nlp_20ng_transformer_class_il] Loading or building 20 Newsgroups sequences (seq_len=16, d=128)...")
    X_tr, y_tr, X_te, y_te = load_20newsgroups_sequences(dirs["datasets"], seq_len=seq_len, d_model=d_model, device=device)
    ckpt_path = os.path.join(dirs["logs"], f"{mode}_nlp_20ng_transformer_class_il_progress.json")
    completed = _load_progress(ckpt_path)
    all_runs: Dict[str, List[Dict[str, float]]] = {}

    for seed in range(num_seeds):
        sk = str(seed)
        completed.setdefault(sk, {})
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        tf_mgdan = TransformerTripartiteMGDAN(
            d_model=d_model, d_ffn=d_model, d_out=d_out, num_layers=2, num_heads=4,
            num_territories=20, top_k=4, seq_len=seq_len,
            use_astrocyte=True, use_forward_gain=True, use_metabolic_gate=True,
            use_lateral_whitening=True, use_neuromod_keys=True, lock_trunk=True,
        ).to(device)
        d_ffn = match_transformer_ffn_dim(tf_mgdan.memory_audit()["total_trainable"], d_model, d_out, num_layers=2)
        models = {
            "FineTuning": TransformerDenseFFNBaseline(d_model, d_ffn, d_out, num_layers=2, num_heads=4, seq_len=seq_len).to(device),
            "Online-EWC": TransformerOnlineEWCBaseline(d_model, d_ffn, d_out, num_layers=2, num_heads=4, seq_len=seq_len).to(device),
            "SI": SynapticIntelligenceWrapper(
                TransformerDenseFFNBaseline(d_model, d_ffn, d_out, num_layers=2, num_heads=4, seq_len=seq_len), si_c=1.0
            ).to(device),
            "ActiveDendrites": TransformerActiveDendritesBaseline(
                d_model, max(64, d_ffn // 2), d_out, num_layers=2, num_heads=4, num_segments=8, kwta_frac=0.25, seq_len=seq_len
            ).to(device),
            "L2P (Class-Masked)": L2PBaseline(d_model, d_model, d_out, pool_size=20, prompt_len=4, top_n=4, num_heads=4, seq_len=seq_len, use_class_mask=True).to(device),
            "NeuronAstrocyte (PNAS 2023)": NeuronAstrocyteBaseline(d_model, d_model, d_out, num_processes=20, num_layers=2, num_heads=4, seq_len=seq_len).to(device),
            "XdG (PNAS 2018, Oracle)": SynapticIntelligenceWrapper(XdGBaseline(d_model, d_model, d_out, max_tasks=5, num_heads=4, seq_len=seq_len), si_c=1.0).to(device),
            "w/o Astrocyte (Shared Trunk)": TransformerTripartiteMGDAN(
                d_model, d_model, d_out, num_layers=2, num_heads=4, num_territories=20, top_k=4,
                seq_len=seq_len, use_astrocyte=False, lock_trunk=False,
            ).to(device),
            "w/o Forward Tripartite Gain": TransformerTripartiteMGDAN(
                d_model, d_model, d_out, num_layers=2, num_heads=4, num_territories=20, top_k=4,
                seq_len=seq_len, use_astrocyte=True, use_forward_gain=False, use_metabolic_gate=True, lock_trunk=True,
            ).to(device),
            "w/o Metabolic Consolidation": TransformerTripartiteMGDAN(
                d_model, d_model, d_out, num_layers=2, num_heads=4, num_territories=20, top_k=4,
                seq_len=seq_len, use_astrocyte=True, use_forward_gain=True, use_metabolic_gate=False, lock_trunk=False,
            ).to(device),
            MGDAN_KEY: tf_mgdan,
        }
        items = list(models.items())
        for m_idx, (name, model) in enumerate(items, start=1):
            if name in completed[sk]:
                all_runs.setdefault(name, []).append(completed[sk][name])
                continue
            logger.model_header("nlp_20ng_transformer_class_il", seed + 1, num_seeds, m_idx, len(items), name)
            torch.manual_seed(seed + 100)

            def _cb(cur_t: int, tot_t: int, acc: float, el: float, _n=name, _m=model) -> None:
                logger.task_progress("nlp_20ng_transformer_class_il", seed + 1, num_seeds, _n, cur_t, tot_t, acc, _model_e0(_m), el)

            res = eval_split_class_il(
                model, X_tr, y_tr, X_te, y_te, num_tasks=num_tasks, classes_per_task=4,
                steps_per_task=steps_per_task, batch_size=128, lr=3e-3, device=device, progress_cb=_cb,
            )
            torch.save(model.state_dict(), os.path.join(dirs["weights"], f"{mode}_nlp_20ng_s{seed}_{_safe_fname(name)}.pt"))
            completed[sk][name] = res
            all_runs.setdefault(name, []).append(res)
            _save_progress(ckpt_path, completed)
            logger.log(
                f"[nlp_20ng_transformer_class_il | S{seed+1}/{num_seeds}] {name:<34} DONE -> "
                f"ClassIL={res['class_il_avg']*100:5.1f}% OldRet={res['old_tasks_ret']*100:5.1f}% ms={res['ms_per_step']:.2f}"
            )
        del models
        _cleanup_gpu()

    summary = _aggregate_suite(all_runs, primary_key="class_il_avg")
    with open(os.path.join(dirs["results"], f"{mode}_nlp_20ng_transformer_class_il_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_suite_biosignal_har_1dresnet(
    mode: str, dirs: Dict[str, str], device: torch.device, logger: DriveLogger
) -> Dict[str, Dict[str, float]]:
    num_seeds = 1 if mode == "smoke" else 5
    num_tasks = 2 if mode == "smoke" else 3
    steps_per_task = 20 if mode == "smoke" else 100

    logger.log("[biosignal_har_1dresnet_class_il] Loading or building UCI HAR 1D-ResNet features (d=128)...")
    Z_tr, y_tr, Z_te, y_te = load_or_build_uci_har_features(dirs["datasets"], device=device, out_dim=128)
    ckpt_path = os.path.join(dirs["logs"], f"{mode}_biosignal_har_1dresnet_class_il_progress.json")
    completed = _load_progress(ckpt_path)
    all_runs: Dict[str, List[Dict[str, float]]] = {}

    for seed in range(num_seeds):
        sk = str(seed)
        completed.setdefault(sk, {})
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        mgdan = TripartiteMGDANNet(
            d_in=128, d_model=128, d_out=6, num_layers=2, num_territories=18, top_k=3,
            alpha_res=0.5, alpha_tri=0.8, activation="silu",
            use_astrocyte=True, use_forward_gain=True, use_metabolic_gate=True,
            use_lateral_whitening=True, use_neuromod_keys=True, lock_trunk=True,
        ).to(device)
        h_deep = match_deep_mlp_hidden(mgdan.memory_audit()["total_trainable"], 128, 6, num_layers=3)
        models = {
            "FineTuning": DeepDenseMLPBaseline(128, h_deep, 6, activation="silu").to(device),
            "Online-EWC": DeepOnlineEWCBaseline(128, h_deep, 6, ewc_lambda=250.0, activation="silu").to(device),
            "SI": SynapticIntelligenceWrapper(DeepDenseMLPBaseline(128, h_deep, 6, activation="silu"), si_c=1.0).to(device),
            "ActiveDendrites": ActiveDendritesBaseline(128, h_deep, 6, num_segments=8, kwta_frac=0.25).to(device),
            "L2P (Class-Masked)": L2PBaseline(128, 128, 6, pool_size=12, prompt_len=4, top_n=3, num_heads=4, seq_len=1, use_class_mask=True).to(device),
            "NeuronAstrocyte (PNAS 2023)": NeuronAstrocyteBaseline(128, 128, 6, num_processes=18, num_layers=2, seq_len=1).to(device),
            "XdG (PNAS 2018, Oracle)": SynapticIntelligenceWrapper(XdGBaseline(128, 128, 6, max_tasks=3, seq_len=1), si_c=1.0).to(device),
            "NCM": CosineNCMBaseline(128, 6).to(device),
            "RanPAC": RanPACBaseline(128, 6, d_proj=1024, ridge_lambda=50.0).to(device),
            "w/o Astrocyte (Shared Trunk)": TripartiteMGDANNet(
                128, 128, 6, num_layers=2, num_territories=18, top_k=3, use_astrocyte=False, lock_trunk=False
            ).to(device),
            "w/o Forward Tripartite Gain": TripartiteMGDANNet(
                128, 128, 6, num_layers=2, num_territories=18, top_k=3,
                use_astrocyte=True, use_forward_gain=False, use_metabolic_gate=True, lock_trunk=True,
            ).to(device),
            "w/o Metabolic Consolidation": TripartiteMGDANNet(
                128, 128, 6, num_layers=2, num_territories=18, top_k=3,
                use_astrocyte=True, use_forward_gain=True, use_metabolic_gate=False, lock_trunk=False,
            ).to(device),
            MGDAN_KEY: mgdan,
        }
        items = list(models.items())
        for m_idx, (name, model) in enumerate(items, start=1):
            if name in completed[sk]:
                all_runs.setdefault(name, []).append(completed[sk][name])
                continue
            logger.model_header("biosignal_har_1dresnet_class_il", seed + 1, num_seeds, m_idx, len(items), name)
            torch.manual_seed(seed + 100)

            def _cb(cur_t: int, tot_t: int, acc: float, el: float, _n=name, _m=model) -> None:
                logger.task_progress("biosignal_har_1dresnet_class_il", seed + 1, num_seeds, _n, cur_t, tot_t, acc, _model_e0(_m), el)

            res = eval_split_class_il(
                model, Z_tr, y_tr, Z_te, y_te, num_tasks=num_tasks, classes_per_task=2,
                steps_per_task=steps_per_task, batch_size=128, lr=2e-3, device=device, progress_cb=_cb,
            )
            torch.save(model.state_dict(), os.path.join(dirs["weights"], f"{mode}_har_1d_s{seed}_{_safe_fname(name)}.pt"))
            completed[sk][name] = res
            all_runs.setdefault(name, []).append(res)
            _save_progress(ckpt_path, completed)
            logger.log(
                f"[biosignal_har_1dresnet_class_il | S{seed+1}/{num_seeds}] {name:<34} DONE -> "
                f"ClassIL={res['class_il_avg']*100:5.1f}% OldRet={res['old_tasks_ret']*100:5.1f}% ms={res['ms_per_step']:.2f}"
            )
        del models
        _cleanup_gpu()

    summary = _aggregate_suite(all_runs, primary_key="class_il_avg")
    with open(os.path.join(dirs["results"], f"{mode}_biosignal_har_1dresnet_class_il_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_suite_permuted_mnist_plasticity(
    mode: str, dirs: Dict[str, str], device: torch.device, logger: DriveLogger
) -> Dict[str, Dict[str, float]]:
    num_seeds = 1 if mode == "smoke" else 3
    num_tasks = 10 if mode == "smoke" else 200
    steps_per_task = 10 if mode == "smoke" else 80

    X_tr, y_tr, X_te, y_te = load_flat_dataset("mnist", dirs["datasets"], device)
    ckpt_path = os.path.join(dirs["logs"], f"{mode}_permuted_mnist_plasticity_progress.json")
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
            "FineTuning": DeepDenseMLPBaseline(784, h_deep, 10, activation="relu", alpha_res=0.0, use_layernorm=False).to(device),
            "CBP": DeepCBPBaseline(784, h_deep, 10, replacement_rate=5e-3, maturity_threshold=50, activation="relu", alpha_res=0.0, use_layernorm=False).to(device),
            "SI": SynapticIntelligenceWrapper(
                DeepDenseMLPBaseline(784, h_deep, 10, activation="relu", alpha_res=0.0, use_layernorm=False), si_c=1.0
            ).to(device),
            "ActiveDendrites": ActiveDendritesBaseline(784, h_deep, 10, num_segments=8, kwta_frac=0.25).to(device),
            "MGDAN w/o Overflow": mgdan_no_overflow,
            MGDAN_KEY: mgdan,
        }
        items = list(models.items())
        for m_idx, (name, model) in enumerate(items, start=1):
            if name in completed[sk]:
                all_runs.setdefault(name, []).append(completed[sk][name])
                continue
            logger.model_header("permuted_mnist_plasticity", seed + 1, num_seeds, m_idx, len(items), name)
            torch.manual_seed(seed + 100)

            def _cb(cur_t: int, tot_t: int, acc: float, el: float, _n=name, _m=model) -> None:
                logger.task_progress("permuted_mnist_plasticity", seed + 1, num_seeds, _n, cur_t, tot_t, acc, _model_e0(_m), el)

            res = eval_plasticity_stress(
                model, X_tr, y_tr, X_te, y_te, perms,
                steps_per_task=steps_per_task, lr=1e-2, device=device, optimizer_type="adam",
                progress_cb=_cb,
            )
            torch.save(model.state_dict(), os.path.join(dirs["weights"], f"{mode}_pmnist_plast_s{seed}_{_safe_fname(name)}.pt"))
            completed[sk][name] = res
            all_runs.setdefault(name, []).append(res)
            _save_progress(ckpt_path, completed)
            logger.log(
                f"[permuted_mnist_plasticity | S{seed+1}/{num_seeds}] {name:<34} DONE -> "
                f"early={res['early_plasticity']*100:5.1f}% late={res['late_plasticity']*100:5.1f}% "
                f"drop={res['plasticity_drop']*100:+5.1f}% dorm={res['dormant_ratio']*100:4.1f}%"
            )
        del models
        _cleanup_gpu()

    summary = _aggregate_suite(all_runs, primary_key="late_plasticity")
    with open(os.path.join(dirs["results"], f"{mode}_permuted_mnist_plasticity_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_suite_split_fmnist(
    mode: str, dirs: Dict[str, str], device: torch.device, logger: DriveLogger
) -> Dict[str, Dict[str, float]]:
    num_seeds = 1 if mode == "smoke" else 5
    steps_per_task = 15 if mode == "smoke" else 120
    X_tr, y_tr, X_te, y_te = load_flat_dataset("fashion_mnist", dirs["datasets"], device)
    ckpt_path = os.path.join(dirs["logs"], f"{mode}_split_fmnist_class_il_progress.json")
    completed = _load_progress(ckpt_path)
    all_runs: Dict[str, List[Dict[str, float]]] = {}

    for seed in range(num_seeds):
        sk = str(seed)
        completed.setdefault(sk, {})
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        mgdan = DeepMGDANNet(
            784, 128, 10, num_layers=3, num_branches=32, d_branch=16, basis_rank=0, top_k_branches=4,
            tau_a_base=6.0, tau_a_growth=1.8, alpha_res=0.5, activation="silu", d_plastic=64,
            stability_triggered=True, stability_beta0=0.35, context_anchored_routing=True,
            committed_only_maturation=True, use_bio_divnorm=True, column_local_maturation=True,
        ).to(device)
        h_deep = match_deep_mlp_hidden(mgdan.memory_audit()["total_trainable"], 784, 10, num_layers=3)
        models = {
            "FineTuning": DeepDenseMLPBaseline(784, h_deep, 10, activation="silu").to(device),
            "Online-EWC": DeepOnlineEWCBaseline(784, h_deep, 10, ewc_lambda=250.0, activation="silu").to(device),
            "SI": SynapticIntelligenceWrapper(DeepDenseMLPBaseline(784, h_deep, 10, activation="silu"), si_c=1.0).to(device),
            "ActiveDendrites": ActiveDendritesBaseline(784, h_deep, 10, num_segments=8, kwta_frac=0.25).to(device),
            "NCM": CosineNCMBaseline(784, 10).to(device),
            "MGDAN w/o Metabolic Gate": DeepMGDANNet(
                784, 128, 10, num_layers=3, num_branches=32, d_branch=16, basis_rank=0, top_k_branches=4,
                use_metabolic_gate=False, alpha_res=0.5, activation="silu", d_plastic=64,
                context_anchored_routing=True, use_bio_divnorm=True,
            ).to(device),
            MGDAN_KEY: mgdan,
        }
        items = list(models.items())
        for m_idx, (name, model) in enumerate(items, start=1):
            if name in completed[sk]:
                all_runs.setdefault(name, []).append(completed[sk][name])
                continue
            logger.model_header("split_fmnist_class_il", seed + 1, num_seeds, m_idx, len(items), name)
            torch.manual_seed(seed + 100)

            def _cb(cur_t: int, tot_t: int, acc: float, el: float, _n=name, _m=model) -> None:
                logger.task_progress("split_fmnist_class_il", seed + 1, num_seeds, _n, cur_t, tot_t, acc, _model_e0(_m), el)

            res = eval_split_class_il(
                model, X_tr, y_tr, X_te, y_te, num_tasks=5, classes_per_task=2,
                steps_per_task=steps_per_task, lr=2e-3, device=device, progress_cb=_cb,
            )
            completed[sk][name] = res
            all_runs.setdefault(name, []).append(res)
            _save_progress(ckpt_path, completed)
        del models
        _cleanup_gpu()

    summary = _aggregate_suite(all_runs, primary_key="class_il_avg")
    with open(os.path.join(dirs["results"], f"{mode}_split_fmnist_class_il_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_suite_asymmetric_revisiting(
    mode: str, dirs: Dict[str, str], device: torch.device, logger: DriveLogger
) -> Dict[str, Dict[str, float]]:
    num_seeds = 1 if mode == "smoke" else 5
    task_steps = [20, 10, 20, 10] if mode == "smoke" else [120, 15, 120, 15, 120, 15, 120, 15, 120, 15]
    revisit_ids = [0, 2] if mode == "smoke" else [0, 2, 4, 6]
    revisit_steps = 10 if mode == "smoke" else 40

    X_tr, y_tr, X_te, y_te = load_flat_dataset("mnist", dirs["datasets"], device)
    ckpt_path = os.path.join(dirs["logs"], f"{mode}_asymmetric_revisiting_progress.json")
    completed = _load_progress(ckpt_path)
    all_runs: Dict[str, List[Dict[str, float]]] = {}

    for seed in range(num_seeds):
        sk = str(seed)
        completed.setdefault(sk, {})
        g = torch.Generator(device="cpu").manual_seed(seed + 5000)
        perms = [torch.randperm(784, generator=g).to(device) for _ in range(len(task_steps))]
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        mgdan = DeepMGDANNet(
            784, 128, 10, num_layers=3, num_branches=32, d_branch=16, basis_rank=0, top_k_branches=4,
            tau_a_base=6.0, tau_a_growth=1.8, alpha_res=0.5, activation="silu", d_plastic=64,
            stability_triggered=True, stability_beta0=0.35, context_anchored_routing=True,
            committed_only_maturation=True, use_bio_divnorm=True, column_local_maturation=True,
        ).to(device)
        h_deep = match_deep_mlp_hidden(mgdan.memory_audit()["total_trainable"], 784, 10, num_layers=3)
        models = {
            "FineTuning": DeepDenseMLPBaseline(784, h_deep, 10, activation="silu").to(device),
            "Online-EWC": DeepOnlineEWCBaseline(784, h_deep, 10, ewc_lambda=250.0, activation="silu").to(device),
            "SI": SynapticIntelligenceWrapper(DeepDenseMLPBaseline(784, h_deep, 10, activation="silu"), si_c=1.0).to(device),
            "MGDAN w/o Metabolic Gate": DeepMGDANNet(
                784, 128, 10, num_layers=3, num_branches=32, d_branch=16, basis_rank=0, top_k_branches=4,
                use_metabolic_gate=False, alpha_res=0.5, activation="silu", d_plastic=64,
                context_anchored_routing=True, use_bio_divnorm=True,
            ).to(device),
            MGDAN_KEY: mgdan,
        }
        items = list(models.items())
        for m_idx, (name, model) in enumerate(items, start=1):
            if name in completed[sk]:
                all_runs.setdefault(name, []).append(completed[sk][name])
                continue
            logger.model_header("asymmetric_revisiting", seed + 1, num_seeds, m_idx, len(items), name)
            torch.manual_seed(seed + 100)
            res = eval_asymmetric_revisiting(
                model, X_tr, y_tr, X_te, y_te, perms, task_steps, revisit_ids,
                revisit_steps=revisit_steps, lr=2e-3, device=device,
            )
            completed[sk][name] = res
            all_runs.setdefault(name, []).append(res)
            _save_progress(ckpt_path, completed)
        del models
        _cleanup_gpu()

    summary = _aggregate_suite(all_runs, primary_key="all_tasks_avg")
    with open(os.path.join(dirs["results"], f"{mode}_asymmetric_revisiting_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_suite_scale_crossover(
    mode: str, dirs: Dict[str, str], device: torch.device, logger: DriveLogger
) -> List[Dict[str, float]]:
    branch_counts = [32, 64] if mode == "smoke" else [32, 64, 128, 256]
    n_iters = 20 if mode == "smoke" else 100
    rows: List[Dict[str, float]] = []
    for B in branch_counts:
        x = torch.randn(128, 512, device=device)
        mgdan = DeepMGDANNet(
            512, 256, 100, num_layers=3, num_branches=B, d_branch=16, basis_rank=0, top_k_branches=4,
            alpha_res=0.5, context_anchored_routing=True, use_bio_divnorm=True,
        ).to(device).eval()
        h_d = match_deep_mlp_hidden(mgdan.memory_audit()["total_trainable"], 512, 100, num_layers=3)
        dense = DeepDenseMLPBaseline(512, h_d, 100).to(device).eval()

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

        t_dense, t_eager = _bench(dense), _bench(mgdan)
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
    with open(os.path.join(dirs["results"], f"{mode}_scale_crossover_summary.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Multi-Domain Continual Learning Benchmark Runner for MGDAN")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--drive_root", type=str, default="/content/drive/MyDrive/BioAI_MGDAN_v8")
    parser.add_argument("--suites", nargs="+", default=list(CORE_4_DOMAINS), choices=list(ALL_SUITES))
    parser.add_argument("--force", action="store_true", help="Clear existing progress JSON for selected suites before running")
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
    logger.log(f"=== MGDAN Multi-Domain Runner | mode={args.mode} | device={gpu_name} | drive_root={args.drive_root} ===")

    for s_idx, suite in enumerate(args.suites, start=1):
        if args.force:
            ckpt = os.path.join(dirs["logs"], f"{args.mode}_{suite}_progress.json")
            if os.path.exists(ckpt):
                os.remove(ckpt)
                logger.log(f"[force] Removed previous checkpoint: {ckpt}")
        t0 = time.perf_counter()
        logger.banner(s_idx, len(args.suites), suite)
        if suite == "static_iid_parity":
            run_suite_static_iid_parity(args.mode, dirs, device, logger)
        elif suite == "vision_cifar100_class_il":
            s = run_suite_vision_cifar100(args.mode, dirs, device, logger)
            logger.suite_summary_table(suite, s, "class_il_avg", "old_tasks_ret", "ClassIL", "OldRet")
        elif suite == "nlp_20ng_transformer_class_il":
            s = run_suite_nlp_20ng_transformer(args.mode, dirs, device, logger)
            logger.suite_summary_table(suite, s, "class_il_avg", "old_tasks_ret", "ClassIL", "OldRet")
        elif suite == "biosignal_har_1dresnet_class_il":
            s = run_suite_biosignal_har_1dresnet(args.mode, dirs, device, logger)
            logger.suite_summary_table(suite, s, "class_il_avg", "old_tasks_ret", "ClassIL", "OldRet")
        elif suite == "permuted_mnist_plasticity":
            s = run_suite_permuted_mnist_plasticity(args.mode, dirs, device, logger)
            logger.suite_summary_table(suite, s, "late_plasticity", "anchor_retention", "LateP", "Anchor")
        elif suite == "split_fmnist_class_il":
            s = run_suite_split_fmnist(args.mode, dirs, device, logger)
            logger.suite_summary_table(suite, s, "class_il_avg", "old_tasks_ret", "ClassIL", "OldRet")
        elif suite == "asymmetric_revisiting":
            s = run_suite_asymmetric_revisiting(args.mode, dirs, device, logger)
            logger.suite_summary_table(suite, s, "all_tasks_avg", "long_task_acc", "AllAvg", "LongAvg")
        elif suite == "scale_crossover":
            run_suite_scale_crossover(args.mode, dirs, device, logger)
        logger.log(f"--- Finished suite: {suite} in {time.perf_counter() - t0:.1f}s ---")

    md_path, js_path = export_compact_agent_summary(dirs, mode=args.mode)
    logger.log(f"=== ALL SUITES COMPLETE! Compact Agent report saved to {md_path} ({os.path.getsize(md_path)} bytes) ===")


if __name__ == "__main__":
    main()
