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
    """Run unconfounded KO4_IP3R2 knockout suite directly on TripartiteMGDANNet (100% Fashion-MNIST).

    Conditions isolate IP3R2-mediated astrocytic Ca2+ consolidation WITHOUT confounding it with
    disabling `AstrocyticAssociativeReadout`:
    - `Intact`: Full Ca2+ consolidation + metaplastic spine locking + associative readout.
    - `KO4_IP3R2_Ca2Atten`: Severe IP3R2 Ca2+ attenuation (slow tau_a=60, alpha_spend=0.002)
      with associative readout kept ON (tests whether Ca2+ attenuation affects full model).
    - `KO_NoMeta`: Complete knockout of metaplastic gating with associative readout kept ON.
    - `Intact_BackboneOnly`: Intact Ca2+ consolidation with associative readout OFF (tests neural core).
    - `KO4_IP3R2_BackboneOnly`: IP3R2 Ca2+ attenuation with associative readout OFF (compare vs `Intact_BackboneOnly`).
    """
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tr, y_tr, X_te, y_te = load_flat_dataset("fashion_mnist", data_dir, dev)

    conditions = {
        "Intact": dict(use_metabolic_gate=True, use_associative_eval=True, alpha_spend=5.0, tau_a=3.0),
        "KO4_IP3R2_Ca2Atten": dict(use_metabolic_gate=True, use_associative_eval=True, alpha_spend=0.002, tau_a=60.0),
        "KO_NoMeta": dict(use_metabolic_gate=False, use_associative_eval=True, alpha_spend=0.0, tau_a=3.0),
        "Intact_BackboneOnly": dict(use_metabolic_gate=True, use_associative_eval=False, alpha_spend=5.0, tau_a=3.0),
        "KO4_IP3R2_BackboneOnly": dict(use_metabolic_gate=True, use_associative_eval=False, alpha_spend=0.002, tau_a=60.0),
    }
    runs: Dict[str, List[float]] = {k: [] for k in conditions}
    total_runs = num_seeds * len(conditions)
    done_runs = 0
    try:
        import sys
        from rich.console import Console
        from rich.table import Table
        _console = Console(force_terminal=True, force_interactive=sys.stdout.isatty())
    except Exception:
        _console = None

    for seed in range(num_seeds):
        for name, cfg in conditions.items():
            done_runs += 1
            if _console is not None:
                _console.print(
                    f"[bold cyan][KO4 {done_runs}/{total_runs}][/bold cyan] "
                    f"Seed {seed + 1}/{num_seeds} | [bold]{name}[/bold] ..."
                )
            else:
                print(f"[KO4 {done_runs}/{total_runs}] Seed {seed + 1}/{num_seeds} | {name} ...", flush=True)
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

            def _ko_cb(done_t: int, tot_t: int, acc_t: float, elapsed: float, _nm: str = name) -> None:
                eta = (elapsed / max(1, done_t)) * (tot_t - done_t)
                bar_w = 12
                filled = int(round(bar_w * done_t / max(1, tot_t)))
                bar = "#" * filled + "-" * (bar_w - filled)
                msg = f"  [{bar}] Task {done_t}/{tot_t} ({_nm}) | acc={acc_t*100:5.1f}% | {elapsed:5.1f}s | ETA {eta:4.1f}s"
                if _console is not None:
                    _console.print(f"[dim]{msg}[/dim]")
                else:
                    print(msg, flush=True)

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
                progress_cb=_ko_cb,
            )
            runs[name].append(float(res["class_il_avg"]))
            if _console is not None:
                _console.print(
                    f"  [green]Done[/green] {name} (S{seed+1}): "
                    f"ClassIL=[bold]{res['class_il_avg']*100:5.1f}%[/bold] | "
                    f"Old={res['old_tasks_ret']*100:5.1f}% | ms={res['ms_per_step']:.2f}"
                )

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
    if _console is not None:
        tbl = Table(title="In-Silico Knockout Summary (KO4_IP3R2 — Split FMNIST)")
        tbl.add_column("Condition", style="bold")
        tbl.add_column("Class-IL Mean", justify="right")
        tbl.add_column("95% CI", justify="right")
        tbl.add_column("p vs Intact", justify="right")
        for cond, st in out.items():
            tbl.add_row(cond, f"{st['mean']*100:.1f}±{st['std']*100:.1f}%", f"±{st['ci95']*100:.1f}%", f"{st['p_vs_intact']:.2e}")
        _console.print(tbl)
    return {"split_fmnist_tripartite_ko": out}
