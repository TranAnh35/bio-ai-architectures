"""In-Silico Biological Knockouts (KO4_IP3R2) Directly on Unified TripartiteMGDANNet (Spec 03 & 05)."""

from __future__ import annotations

from typing import Dict, List

import torch

from .datasets import load_flat_dataset
from .diagnostics import compute_ci95, welch_t_test_pvalue
from .models_native import TripartiteMGDANNet
from .protocols import eval_split_class_il


def run_insilico_knockouts(
    data_dir: str = "data",
    num_seeds: int = 3,
    epochs_per_task: int = 5,
    device: torch.device | None = None,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Run falsifiable KO4_IP3R2 knockout suite directly on TripartiteMGDANNet (100% Fashion-MNIST)."""
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tr, y_tr, X_te, y_te = load_flat_dataset("fashion_mnist", data_dir, dev)

    conditions = {
        "Intact": dict(use_metabolic_gate=True, alpha_spend=0.06, tau_a=10.0),
        "KO4_IP3R2_Ca2Atten": dict(use_metabolic_gate=True, alpha_spend=0.012, tau_a=28.0),
        "KO_NoMeta": dict(use_metabolic_gate=False, alpha_spend=0.0, tau_a=10.0),
    }
    runs: Dict[str, List[float]] = {k: [] for k in conditions}

    for seed in range(num_seeds):
        for name, cfg in conditions.items():
            torch.manual_seed(seed)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            net = TripartiteMGDANNet(
                d_in=784, d_model=128, d_out=10, num_layers=2, num_territories=20, top_k=4,
                use_metabolic_gate=bool(cfg["use_metabolic_gate"]),
            ).to(dev)
            for blk in net.blocks:
                blk.alpha_spend = float(cfg["alpha_spend"])
                blk.tau_a = float(cfg["tau_a"])
            net.readout.alpha_spend = float(cfg["alpha_spend"])
            net.readout.tau_c = float(cfg["tau_a"])
            res = eval_split_class_il(
                net, X_tr, y_tr, X_te, y_te, num_tasks=5, classes_per_task=2,
                epochs_per_task=epochs_per_task, batch_size=128, lr=2e-3, device=dev,
            )
            runs[name].append(float(res["class_il_avg"]))

    out: Dict[str, Dict[str, float]] = {}
    intact_vals = runs["Intact"]
    for name, vals in runs.items():
        mean, std, ci95 = compute_ci95(vals)
        out[name] = {
            "mean": mean,
            "std": std,
            "ci95": ci95,
            "p_vs_intact": 1.0 if name == "Intact" else welch_t_test_pvalue(intact_vals, vals),
        }
    return {"split_fmnist_tripartite_ko": out}
