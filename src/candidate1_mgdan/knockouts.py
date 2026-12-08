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
    """Run falsifiable KO4_IP3R2 knockout suite directly on TripartiteMGDANNet (100% Fashion-MNIST).

    Conditions test the causal role of IP3R2-mediated astrocytic Ca2+ consolidation:
    - `Intact`: Full Ca2+ consolidation + metaplastic spine locking + astrocytic associative readout.
    - `KO4_IP3R2_Ca2Atten`: Severe IP3R2 Ca2+ attenuation (slow tau_a=60, alpha_spend=0.002 + weakened
      associative memory capture) preventing normal spine consolidation within a 5-epoch task window.
    - `KO_NoMeta`: Complete knockout of metaplastic gating & astrocytic associative consolidation.
    """
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tr, y_tr, X_te, y_te = load_flat_dataset("fashion_mnist", data_dir, dev)

    conditions = {
        "Intact": dict(use_metabolic_gate=True, use_associative_eval=True, alpha_spend=0.80, tau_a=3.0),
        "KO4_IP3R2_Ca2Atten": dict(use_metabolic_gate=True, use_associative_eval=False, alpha_spend=0.002, tau_a=60.0),
        "KO_NoMeta": dict(use_metabolic_gate=False, use_associative_eval=False, alpha_spend=0.0, tau_a=3.0),
    }
    runs: Dict[str, List[float]] = {k: [] for k in conditions}

    for seed in range(num_seeds):
        for name, cfg in conditions.items():
            torch.manual_seed(seed)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            net = TripartiteMGDANNet(
                d_in=784,
                d_model=128,
                d_out=10,
                num_layers=2,
                num_territories=20,
                num_spines=256,
                top_k=4,
                use_metabolic_gate=bool(cfg["use_metabolic_gate"]),
                use_associative_eval=bool(cfg["use_associative_eval"]),
            ).to(dev)
            for blk in net.blocks:
                blk.alpha_spend = float(cfg["alpha_spend"])
                blk.tau_a = float(cfg["tau_a"])
            res = eval_split_class_il(
                net,
                X_tr,
                y_tr,
                X_te,
                y_te,
                num_tasks=5,
                classes_per_task=2,
                epochs_per_task=epochs_per_task,
                batch_size=128,
                lr=2e-3,
                device=dev,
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
