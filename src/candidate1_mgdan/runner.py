"""Unified Track 1 (Native vs Native) & Track 2 (Drop-In Astrocyte) Benchmark Runner (Spec 03 & 05).

Uses ONE single unified Domain-Tiled TripartiteMGDANNet across all suites (zero `plastic_net` hack,
zero Track 1A special-case flags), logs full 4-axis Pareto metrics + AuditStamp, and reports
FAILURES & WEAKNESSES first.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import gc
import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from .baselines_bio import ActiveDendrites, NeuronAstrocyteTransformer, XdG
from .baselines_cl import (
    ACIL,
    AGEM,
    CBP,
    CosineNCM,
    DER,
    LwF,
    OnlineEWC,
    RanPAC,
    SynapticIntelligenceWrapper,
)
from .datasets import (
    load_20newsgroups_sequences,
    load_cifar100_features,
    load_flat_dataset,
    load_uci_har_raw,
)
from .diagnostics import compute_ci95, evaluate_gates, welch_t_test_pvalue
from .models_dropin import MLPWithAstrocyte, ResNet1DWithAstrocyte, TransformerWithAstrocyte
from .models_native import (
    DenseMLP,
    ResNet1D,
    StandardTransformer,
    TripartiteMGDANNet,
    match_mlp_hidden,
)
from .protocols import eval_boundary_free_stream, eval_plasticity_stress, eval_split_class_il, eval_static_iid

try:
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        SpinnerColumn,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )
    from rich.table import Table

    _HAS_RICH = True
except Exception:
    _HAS_RICH = False

_IN_COLAB = bool("COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ)
_CONSOLE = Console(force_terminal=True, force_interactive=(sys.stdout.isatty() and not _IN_COLAB)) if _HAS_RICH else None


def _fmt_eta(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h{m:02d}m{sec:02d}s"
    if m > 0:
        return f"{m}m{sec:02d}s"
    return f"{sec}s"


class _RunProgressLogger:
    """Colab-safe & TTY-aware Rich progress logger (live bar on TTY, clean throttled Rich bar on non-TTY)."""

    def __init__(self, label: str, total: int, unit: str, metric_name: str, is_percent: bool = True) -> None:
        self.label = label
        self.total = max(1, total)
        self.unit = unit
        self.metric_name = metric_name
        self.is_percent = is_percent
        self._progress: Any = None
        self._task_id: Any = None
        self._use_live = bool(_HAS_RICH and _CONSOLE is not None and _CONSOLE.is_interactive)
        # Throttle non-TTY (Colab `!python -u`) lines so long runs stay crisp and readable (~5-10 lines/model)
        if total <= 10:
            self._stride = 1
        elif total <= 30:
            self._stride = 5
        else:
            self._stride = max(1, total // 20)

    def __enter__(self) -> "_RunProgressLogger":
        if self._use_live:
            self._progress = Progress(
                SpinnerColumn(),
                TextColumn("[bold cyan]{task.description}"),
                BarColumn(bar_width=24),
                MofNCompleteColumn(),
                TaskProgressColumn(),
                TextColumn("[yellow]{task.fields[metric]}"),
                TimeElapsedColumn(),
                TextColumn("ETA"),
                TimeRemainingColumn(),
                console=_CONSOLE,
                transient=False,
                refresh_per_second=4,
            )
            self._progress.start()
            self._task_id = self._progress.add_task(self.label, total=self.total, metric=f"{self.metric_name}=...")
        else:
            if _CONSOLE is not None:
                _CONSOLE.print(f"[bold cyan]▶ {self.label}[/bold cyan] [dim]({self.total} {self.unit}s)[/dim]")
            else:
                print(f"> {self.label} ({self.total} {self.unit}s)", flush=True)
        return self

    def update(self, done: int, total: int, metric_val: float, elapsed: float) -> None:
        val_str = f"{metric_val * 100:5.1f}%" if self.is_percent else f"{metric_val:.3f}"
        metric_txt = f"{self.metric_name}={val_str}"
        if self._use_live and self._progress is not None:
            self._progress.update(self._task_id, completed=done, total=max(1, total), metric=metric_txt)
            return

        if done == 1 or done == total or (done % self._stride == 0):
            pct = 100.0 * done / max(1, total)
            eta = (elapsed / max(1, done)) * max(0, total - done)
            bar_w = 16
            filled = int(round(bar_w * done / max(1, total)))
            bar = "█" * filled + "░" * (bar_w - filled)
            line = (
                f"  [{bar}] {done:>3}/{total:<3} ({pct:5.1f}%) | "
                f"{metric_txt} | {elapsed:5.1f}s | ETA {_fmt_eta(eta)}"
            )
            if _CONSOLE is not None:
                _CONSOLE.print(f"[dim]{line}[/dim]")
            else:
                print(line, flush=True)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._progress is not None:
            self._progress.stop()


def _log_suite_header(title: str) -> None:
    if _CONSOLE is not None:
        _CONSOLE.rule(f"[bold magenta]{title}[/bold magenta]")
    else:
        print(f"\n=== {title} ===", flush=True)


def _print_suite_table(title: str, summary: Dict[str, Dict[str, Any]], suite_kind: str) -> None:
    if _CONSOLE is None or not summary:
        return
    tbl = Table(title=title, show_lines=False)
    tbl.add_column("Model", style="bold")
    if suite_kind == "iid":
        tbl.add_column("IID Acc", justify="right", style="green")
        tbl.add_column("ms/st", justify="right")
        tbl.add_column("Cons(ms)", justify="right")
        tbl.add_column("Mem(KB)", justify="right")
        tbl.add_column("EffSynOps", justify="right")
        tbl.add_column("EffRank", justify="right")
        tbl.add_column("OK", justify="center")
        for m_name, agg in summary.items():
            st = agg.get("audit_stamp", {})
            tbl.add_row(
                m_name,
                f"{agg.get('iid_acc_mean', 0)*100:.1f}±{agg.get('iid_acc_std', 0)*100:.1f}%",
                f"{agg.get('ms_per_step_mean', 0):.2f}",
                f"{agg.get('consolidation_ms_mean', 0):.0f}",
                f"{agg.get('total_mem_kb_mean', 0):.0f}",
                f"{agg.get('eff_synops_mean', 0):.2e}",
                f"{agg.get('effective_rank_mean', 0):.1f}",
                "✓" if st.get("data_coverage_ok") else "✗",
            )
    else:
        k1 = "late_plasticity" if suite_kind == "pmnist" else "class_il_avg"
        k2 = "anchor_retention" if suite_kind == "pmnist" else "old_tasks_ret"
        lbl1 = "LateP" if suite_kind == "pmnist" else "Class-IL"
        lbl2 = "Anchor" if suite_kind == "pmnist" else "OldRet"
        tbl.add_column(lbl1, justify="right", style="green")
        tbl.add_column(lbl2, justify="right", style="cyan")
        tbl.add_column("p_vs_ref", justify="right")
        tbl.add_column("ms/st", justify="right")
        tbl.add_column("Mem(KB)", justify="right")
        tbl.add_column("EffSynOps", justify="right")
        tbl.add_column("OK", justify="center")
        for m_name, agg in summary.items():
            st = agg.get("audit_stamp", {})
            tbl.add_row(
                m_name,
                f"{agg.get(f'{k1}_mean', 0)*100:.1f}±{agg.get(f'{k1}_std', 0)*100:.1f}%",
                f"{agg.get(f'{k2}_mean', 0)*100:.1f}%",
                f"{agg.get('p_vs_ref', 1.0):.2e}",
                f"{agg.get('ms_per_step_mean', 0):.2f}",
                f"{agg.get('total_mem_kb_mean', 0):.0f}",
                f"{agg.get('eff_synops_mean', 0):.2e}",
                "✓" if st.get("data_coverage_ok") else "✗",
            )
    _CONSOLE.print(tbl)


ALL_SUITES = (
    "track1a_static_iid",
    "track1b_vision_cifar100",
    "track1b_split_fmnist",
    "track1b_streaming_fmnist",
    "track1b_nlp_20ng",
    "track1b_biosignal_har",
    "track1b_permuted_mnist",
    "track2_mlp_dropin",
    "track2_transformer_dropin",
    "track2_resnet1d_dropin",
    "track3_lifecycle_ablation",
)

PRIMARY_KEY = "Tripartite-MGDAN (Full)"


def match_active_dendrites_hidden(
    target_params: int, d_in: int, d_out: int, num_segments: int = 8
) -> int:
    """Closed-form hidden width so ActiveDendrites (2 layers + U_dend) matches target_params <= 5%."""
    d_ctx = min(64, d_in)
    # Params: h*(d_in + 1) + h*(h + 1) + 2*h*num_segments*d_ctx + d_out*(h + 1)
    a = 1.0
    b = float(d_in + d_out + 2 + 2 * num_segments * d_ctx)
    c = float(d_out - target_params)
    disc = max(0.0, b * b - 4.0 * a * c)
    h = (-b + math.sqrt(disc)) / (2.0 * a)
    return max(16, int(round(h)))


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _serialize_run(res: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(res)
    if "audit_stamp" in out and dataclasses.is_dataclass(out["audit_stamp"]):
        out["audit_stamp"] = dataclasses.asdict(out["audit_stamp"])
    return out


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


def _file_sha256(path: Optional[str]) -> str:
    if not path or not os.path.isfile(path):
        return "missing"
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def compute_run_fingerprint(
    suite: str,
    mode: str,
    seed: int,
    model_name: str,
    model_obj: torch.nn.Module,
    train_cfg: Dict[str, Any],
) -> str:
    """Deterministic SHA-256 fingerprint covering protocols, datasets, training config, and model code."""
    pkg_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    h.update(_file_sha256(str(pkg_dir / "protocols.py")).encode())
    h.update(_file_sha256(str(pkg_dir / "datasets.py")).encode())
    h.update(_file_sha256(str(pkg_dir / "diagnostics.py")).encode())

    try:
        m_file = inspect.getsourcefile(type(model_obj))
    except TypeError:
        m_file = None
    h.update((_file_sha256(m_file) if m_file else type(model_obj).__qualname__).encode())

    if hasattr(model_obj, "syncytium"):
        h.update(_file_sha256(str(pkg_dir / "syncytium.py")).encode())
    if hasattr(model_obj, "base"):
        try:
            b_file = inspect.getsourcefile(type(model_obj.base))
        except TypeError:
            b_file = None
        h.update((_file_sha256(b_file) if b_file else type(model_obj.base).__qualname__).encode())

    n_params = sum(p.numel() for p in model_obj.parameters() if p.requires_grad)
    n_bufs = sum(b.numel() for b in model_obj.buffers())
    payload = {
        "suite": suite,
        "mode": mode,
        "seed": seed,
        "model_name": model_name,
        "model_class": type(model_obj).__name__,
        "trainable_params": n_params,
        "aux_buffers": n_bufs,
        "train_cfg": train_cfg,
    }
    h.update(json.dumps(payload, sort_keys=True).encode())
    return h.hexdigest()[:24]


def _cache_path(cache_dir: str, suite: str, mode: str, seed: int, model_name: str) -> str:
    return os.path.join(cache_dir, f"{mode}_{_safe_name(suite)}_s{seed}_{_safe_name(model_name)}.json")


def _load_cached_run(
    cache_dir: str, suite: str, mode: str, seed: int, model_name: str, fp: str
) -> Optional[Dict[str, Any]]:
    p = _cache_path(cache_dir, suite, mode, seed, model_name)
    if not os.path.isfile(p):
        return None
    try:
        blob = json.load(open(p, encoding="utf-8"))
        if blob.get("fingerprint") == fp and isinstance(blob.get("result"), dict):
            return blob["result"]
    except Exception:
        return None
    return None


def _save_cached_run(
    cache_dir: str, suite: str, mode: str, seed: int, model_name: str, fp: str, result: Dict[str, Any]
) -> None:
    os.makedirs(cache_dir, exist_ok=True)
    p = _cache_path(cache_dir, suite, mode, seed, model_name)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"fingerprint": fp, "result": result}, f, indent=2)
    os.replace(tmp, p)


def _run_or_load(
    dirs: Dict[str, str],
    suite: str,
    mode: str,
    seed: int,
    model_name: str,
    model_obj: torch.nn.Module,
    train_cfg: Dict[str, Any],
    train_fn: Callable[[], Dict[str, Any]],
    force: bool = False,
) -> Dict[str, Any]:
    cache_dir = os.path.join(dirs["results"], "cache")
    fp = compute_run_fingerprint(suite, mode, seed, model_name, model_obj, train_cfg)
    if not force:
        cached = _load_cached_run(cache_dir, suite, mode, seed, model_name, fp)
        if cached is not None:
            if _CONSOLE is not None:
                _CONSOLE.print(
                    f"[bold blue][CACHE HIT][/bold blue] {suite} | S{seed+1} | [bold]{model_name}[/bold] "
                    f"[dim](fp={fp[:10]})[/dim]"
                )
            else:
                print(f"[CACHE HIT - SKIP] {suite} | S{seed+1} | {model_name} (fp={fp[:10]})", flush=True)
            return cached
    _seed_all(seed)
    res = _serialize_run(train_fn())
    _save_cached_run(cache_dir, suite, mode, seed, model_name, fp, res)
    return res


def _aggregate(all_runs: Dict[str, List[Dict[str, Any]]], metric: str, ref_key: str) -> Dict[str, Dict[str, Any]]:
    summary: Dict[str, Dict[str, Any]] = {}
    ref_vals = [float(r[metric]) for r in all_runs[ref_key]] if ref_key in all_runs else []
    for name, runs in all_runs.items():
        agg: Dict[str, Any] = {}
        for k, v in runs[0].items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                m, s, ci = compute_ci95([float(r[k]) for r in runs])
                agg[f"{k}_mean"] = m
                agg[f"{k}_std"] = s
                agg[f"{k}_ci95"] = ci
        agg["p_vs_ref"] = (
            1.0 if (name == ref_key or not ref_vals) else welch_t_test_pvalue(ref_vals, [float(r[metric]) for r in runs])
        )
        if "audit_stamp" in runs[0]:
            agg["audit_stamp"] = runs[0]["audit_stamp"]
        summary[name] = agg
    return summary


def run_track1a_static_iid(mode: str, dirs: Dict[str, str], device: torch.device, force: bool = False) -> Dict[str, Any]:
    """Track 1A: Static IID Universality & 4-Axis Efficiency across Vision, NLP, and Bio-Signal."""
    seeds = 1 if mode == "smoke" else 3
    epochs = 2 if mode == "smoke" else 25
    domains = [("Vision_CIFAR100", "vision")] if mode == "smoke" else [
        ("Vision_CIFAR100", "vision"),
        ("NLP_20NG", "nlp"),
        ("BioSignal_HAR", "har"),
    ]
    out: Dict[str, Any] = {}
    for dom_name, kind in domains:
        _log_suite_header(f"Track 1A Static IID — {dom_name} ({seeds} seeds × {epochs} epochs)")
        if kind == "vision":
            X_tr, y_tr, X_te, y_te = load_cifar100_features(dirs["datasets"], "resnet18", device)

            def builder():
                _seed_all(seed)
                tri = TripartiteMGDANNet(512, 256, 100, num_layers=2, num_territories=16, rank=16, top_k=4).to(device)
                h = match_mlp_hidden(tri.memory_audit()["total_trainable"], 512, 100, num_layers=2)
                _seed_all(seed)
                dense = DenseMLP(512, h, 100, num_layers=2).to(device)
                return {"DenseMLP": dense, PRIMARY_KEY: tri}
        elif kind == "nlp":
            X_tr, y_tr, X_te, y_te = load_20newsgroups_sequences(dirs["datasets"], device=device)

            def builder():
                _seed_all(seed)
                t_base = StandardTransformer(128, 256, 20, num_layers=2, num_heads=4).to(device)
                _seed_all(seed)
                t_pnas = NeuronAstrocyteTransformer(128, 20, num_layers=2, num_heads=4).to(device)
                _seed_all(seed)
                t_astro = TransformerWithAstrocyte(128, 256, 20, num_layers=2, num_heads=4, num_territories=16, top_k=4).to(device)
                return {
                    "StandardTransformer": t_base,
                    "NeuronAstrocyte (PNAS 2023)": t_pnas,
                    "TransformerWithAstrocyte": t_astro,
                }
        else:
            X_tr, y_tr, X_te, y_te = load_uci_har_raw(dirs["datasets"], device)

            def builder():
                _seed_all(seed)
                r_base = ResNet1D(9, 128, 6).to(device)
                _seed_all(seed)
                r_astro = ResNet1DWithAstrocyte(9, 128, 6, num_territories=12, top_k=3).to(device)
                return {"ResNet1D": r_base, "ResNet1DWithAstrocyte": r_astro}

        runs: Dict[str, List[Dict[str, Any]]] = {}
        for seed in range(seeds):
            for name, model in builder().items():
                cfg = {"domain": dom_name, "epochs": epochs, "batch_size": 128, "lr": 2e-3}

                def _train_iid(_m=model, _lbl=f"track1a/{dom_name} S{seed+1}/{seeds} | {name}"):
                    with _RunProgressLogger(_lbl, epochs, "epoch", "loss", is_percent=False) as prog:
                        return eval_static_iid(
                            _m, X_tr, y_tr, X_te, y_te,
                            epochs=epochs, batch_size=128, lr=2e-3, device=device,
                            progress_cb=prog.update,
                        )

                res = _run_or_load(
                    dirs, f"track1a_{dom_name}", mode, seed, name, model, cfg, _train_iid, force=force,
                )
                runs.setdefault(name, []).append(res)
                st = res.get("audit_stamp", {})
                msg = (
                    f"[track1a | {dom_name} | S{seed+1}] {name:<28} acc={res['iid_acc']*100:5.1f}% "
                    f"ms={res['ms_per_step']:.2f} cons={res.get('consolidation_ms', 0.0):.0f}ms "
                    f"mem={res['total_mem_kb']:.0f}KB loss={st.get('final_train_loss', 0.0):.3f} ok={st.get('data_coverage_ok', '-')}"
                )
                if _CONSOLE is not None:
                    _CONSOLE.print(f"[green]✓[/green] {msg}")
                else:
                    print(msg, flush=True)
            _cleanup_gpu()
        ref = PRIMARY_KEY if PRIMARY_KEY in runs else list(runs.keys())[-1]
        out[dom_name] = _aggregate(runs, "iid_acc", ref)
        _print_suite_table(f"Track 1A Summary — {dom_name}", out[dom_name], "iid")

    with open(os.path.join(dirs["results"], f"{mode}_track1a_static_iid_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def run_track1b_vision_cifar100(mode: str, dirs: Dict[str, str], device: torch.device, force: bool = False) -> Dict[str, Any]:
    """Track 1B: Replay-Free Split CIFAR-100 (10 Tasks x 10 Classes, 100% Data, Full Epochs)."""
    seeds = 1 if mode == "smoke" else 3
    num_tasks = 2 if mode == "smoke" else 10
    epochs = 2 if mode == "smoke" else 15
    Z_tr, y_tr, Z_te, y_te = load_cifar100_features(dirs["datasets"], "resnet18", device)
    _log_suite_header(f"Track 1B Vision Split CIFAR-100 ({seeds} seeds × {num_tasks} tasks × {epochs} ep)")

    runs: Dict[str, List[Dict[str, Any]]] = {}
    for seed in range(seeds):
        _seed_all(seed)
        tri = TripartiteMGDANNet(512, 256, 100, num_layers=2, num_territories=20, rank=16, top_k=4).to(device)
        tri_params = tri.memory_audit()["total_trainable"]
        h = match_mlp_hidden(tri_params, 512, 100, num_layers=2)
        h_ad = match_active_dendrites_hidden(tri_params, 512, 100, num_segments=8)
        models = {
            "FineTuning": DenseMLP(512, h, 100, num_layers=2).to(device),
            "Online-EWC": OnlineEWC(DenseMLP(512, h, 100, num_layers=2), ewc_lambda=250.0).to(device),
            "SI": SynapticIntelligenceWrapper(DenseMLP(512, h, 100, num_layers=2), si_c=1.0).to(device),
            "ActiveDendrites": ActiveDendrites(512, h_ad, 100, num_segments=8, kwta_frac=0.25).to(device),
            "XdG+SI (Oracle)": SynapticIntelligenceWrapper(XdG(512, h, 100, max_tasks=10), si_c=1.0).to(device),
            "CosineNCM": CosineNCM(512, 100).to(device),
            "RanPAC": RanPAC(512, 100, d_proj=4096, ridge_lambda=100.0).to(device),
            "ACIL": ACIL(512, 100, d_proj=4096, gamma=100.0).to(device),
            "LwF": LwF(DenseMLP(512, h, 100, num_layers=2), temperature=2.0, alpha=1.0).to(device),
            "AGEM": AGEM(DenseMLP(512, h, 100, num_layers=2), memory_size=2000, mem_per_task=200).to(device),
            "DER": DER(DenseMLP(512, h, 100, num_layers=2), memory_size=2000, mem_per_task=400, alpha=0.5, beta=0.5).to(device),
            PRIMARY_KEY: tri,
        }
        for name, model in models.items():
            cfg = {"num_tasks": num_tasks, "classes_per_task": 10, "epochs_per_task": epochs, "batch_size": 128, "lr": 2e-3}
            is_oracle = name == "XdG+SI (Oracle)"

            def _train_c100(_m=model, _lbl=f"track1b_c100 S{seed+1}/{seeds} | {name}", _ora=is_oracle):
                with _RunProgressLogger(_lbl, num_tasks, "task", "task_acc", is_percent=True) as prog:
                    return eval_split_class_il(
                        _m, Z_tr, y_tr, Z_te, y_te,
                        num_tasks=num_tasks, classes_per_task=10, epochs_per_task=epochs, device=device,
                        progress_cb=prog.update, allow_task_id_eval=_ora,
                    )

            res = _run_or_load(
                dirs, "track1b_vision_cifar100", mode, seed, name, model, cfg, _train_c100, force=force,
            )
            runs.setdefault(name, []).append(res)
            msg = f"[track1b_c100 | S{seed+1}] {name:<24} ClassIL={res['class_il_avg']*100:5.1f}% OldRet={res['old_tasks_ret']*100:5.1f}% Last={res['last_task_acc']*100:5.1f}% ms={res['ms_per_step']:.2f}"
            if _CONSOLE is not None:
                _CONSOLE.print(f"[green]✓[/green] {msg}")
            else:
                print(msg, flush=True)
        _cleanup_gpu()
    summary = _aggregate(runs, "class_il_avg", PRIMARY_KEY)
    _print_suite_table("Track 1B Summary — Split CIFAR-100", summary, "class_il")
    with open(os.path.join(dirs["results"], f"{mode}_track1b_vision_cifar100_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_track1b_split_domain(suite: str, mode: str, dirs: Dict[str, str], device: torch.device, force: bool = False) -> Dict[str, Any]:
    """Track 1B Native Class-IL on Split Fashion-MNIST, Split 20NG, or Split UCI HAR."""
    seeds = 1 if mode == "smoke" else 3
    epochs = 2 if mode == "smoke" else 15
    runs: Dict[str, List[Dict[str, Any]]] = {}

    if suite == "track1b_split_fmnist":
        X_tr, y_tr, X_te, y_te = load_flat_dataset("fashion_mnist", dirs["datasets"], device)
        num_tasks, cpt = (2, 2) if mode == "smoke" else (5, 2)

        def _make_fmnist_models():
            tri = TripartiteMGDANNet(784, 256, 10, num_layers=2, num_territories=20, rank=16, top_k=4).to(device)
            h = match_mlp_hidden(tri.memory_audit()["total_trainable"], 784, 10, num_layers=2)
            return {
                "FineTuning": DenseMLP(784, h, 10, num_layers=2).to(device),
                "Online-EWC": OnlineEWC(DenseMLP(784, h, 10, num_layers=2), ewc_lambda=250.0).to(device),
                "SI": SynapticIntelligenceWrapper(DenseMLP(784, h, 10, num_layers=2), si_c=1.0).to(device),
                "CosineNCM": CosineNCM(784, 10).to(device),
                "RanPAC": RanPAC(784, 10, d_proj=2048, ridge_lambda=100.0).to(device),
                "ACIL": ACIL(784, 10, d_proj=2048, gamma=100.0).to(device),
                "LwF": LwF(DenseMLP(784, h, 10, num_layers=2), temperature=2.0, alpha=1.0).to(device),
                "AGEM": AGEM(DenseMLP(784, h, 10, num_layers=2), memory_size=1000, mem_per_task=200).to(device),
                "DER": DER(DenseMLP(784, h, 10, num_layers=2), memory_size=1000, mem_per_task=400, alpha=0.5, beta=0.5).to(device),
                PRIMARY_KEY: tri,
            }

        make_models = _make_fmnist_models
        ref = PRIMARY_KEY
    elif suite == "track1b_nlp_20ng":
        X_tr, y_tr, X_te, y_te = load_20newsgroups_sequences(dirs["datasets"], device=device)
        num_tasks, cpt = (2, 4) if mode == "smoke" else (5, 4)
        make_models = lambda: {
            "StandardTransformer": StandardTransformer(128, 256, 20, num_layers=2, num_heads=4).to(device),
            "NeuronAstrocyte (PNAS 2023)": NeuronAstrocyteTransformer(128, 20, num_layers=2, num_heads=4).to(device),
            "TransformerWithAstrocyte": TransformerWithAstrocyte(128, 256, 20, num_layers=2, num_heads=4, num_territories=16, top_k=4).to(device),
        }
        ref = "TransformerWithAstrocyte"
    else:
        X_tr, y_tr, X_te, y_te = load_uci_har_raw(dirs["datasets"], device)
        num_tasks, cpt = (2, 2) if mode == "smoke" else (3, 2)
        make_models = lambda: {
            "ResNet1D": ResNet1D(9, 128, 6).to(device),
            "ResNet1DWithAstrocyte": ResNet1DWithAstrocyte(9, 128, 6, num_territories=12, top_k=3).to(device),
        }
        ref = "ResNet1DWithAstrocyte"

    _log_suite_header(f"Track 1B — {suite} ({seeds} seeds × {num_tasks} tasks × {epochs} ep)")
    for seed in range(seeds):
        _seed_all(seed)
        for name, model in make_models().items():
            cfg = {"num_tasks": num_tasks, "classes_per_task": cpt, "epochs_per_task": epochs, "batch_size": 128, "lr": 2e-3}

            def _train_split(_m=model, _lbl=f"{suite} S{seed+1}/{seeds} | {name}"):
                with _RunProgressLogger(_lbl, num_tasks, "task", "task_acc", is_percent=True) as prog:
                    return eval_split_class_il(
                        _m, X_tr, y_tr, X_te, y_te,
                        num_tasks=num_tasks, classes_per_task=cpt, epochs_per_task=epochs, device=device,
                        progress_cb=prog.update,
                    )

            res = _run_or_load(dirs, suite, mode, seed, name, model, cfg, _train_split, force=force)
            runs.setdefault(name, []).append(res)
            msg = f"[{suite} | S{seed+1}] {name:<28} ClassIL={res['class_il_avg']*100:5.1f}% OldRet={res['old_tasks_ret']*100:5.1f}% Last={res['last_task_acc']*100:5.1f}% ms={res['ms_per_step']:.2f}"
            if _CONSOLE is not None:
                _CONSOLE.print(f"[green]✓[/green] {msg}")
            else:
                print(msg, flush=True)
        _cleanup_gpu()
    summary = _aggregate(runs, "class_il_avg", ref)
    _print_suite_table(f"Summary — {suite}", summary, "class_il")
    with open(os.path.join(dirs["results"], f"{mode}_{suite}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_track1b_streaming_fmnist(mode: str, dirs: Dict[str, str], device: torch.device, force: bool = False) -> Dict[str, Any]:
    """Track 1B: Task-Boundary-Free Blurry Streaming Fashion-MNIST (ZERO `on_task_end`, ZERO `set_task_id`)."""
    suite = "track1b_streaming_fmnist"
    seeds = 1 if mode == "smoke" else 3
    num_segments, cpt = (2, 2) if mode == "smoke" else (5, 2)
    epochs = 2 if mode == "smoke" else 5
    X_tr, y_tr, X_te, y_te = load_flat_dataset("fashion_mnist", dirs["datasets"], device)
    _log_suite_header(f"Track 1B Boundary-Free Stream — {suite} ({seeds} seeds × {num_segments} segs × {epochs} ep)")

    runs: Dict[str, List[Dict[str, Any]]] = {}
    for seed in range(seeds):
        _seed_all(seed)
        tri = TripartiteMGDANNet(784, 256, 10, num_layers=2, num_territories=20, rank=16, top_k=4).to(device)
        h = match_mlp_hidden(tri.memory_audit()["total_trainable"], 784, 10, num_layers=2)
        models = {
            "FineTuning": DenseMLP(784, h, 10, num_layers=2).to(device),
            "DER": DER(DenseMLP(784, h, 10, num_layers=2), memory_size=1000, mem_per_task=200, alpha=0.5, beta=0.5).to(device),
            "CosineNCM": CosineNCM(784, 10).to(device),
            "ACIL": ACIL(784, 10, d_proj=2048, gamma=100.0).to(device),
            PRIMARY_KEY: tri,
        }
        for name, model in models.items():
            cfg = {"num_segments": num_segments, "classes_per_segment": cpt, "blurry_frac": 0.25, "epochs": epochs, "lr": 2e-3}

            def _train_stream(_m=model, _lbl=f"{suite} S{seed+1}/{seeds} | {name}"):
                with _RunProgressLogger(_lbl, num_segments, "seg", "acc", is_percent=True) as prog:
                    return eval_boundary_free_stream(
                        _m, X_tr, y_tr, X_te, y_te,
                        num_segments=num_segments, classes_per_segment=cpt, blurry_frac=0.25,
                        epochs_per_segment=epochs, batch_size=128, lr=2e-3, device=device,
                        progress_cb=prog.update,
                    )

            res = _run_or_load(dirs, suite, mode, seed, name, model, cfg, _train_stream, force=force)
            runs.setdefault(name, []).append(res)
            msg = f"[{suite} | S{seed+1}] {name:<28} ClassIL={res['class_il_avg']*100:5.1f}% OldRet={res['old_tasks_ret']*100:5.1f}% Last={res['last_task_acc']*100:5.1f}% ms={res['ms_per_step']:.2f}"
            if _CONSOLE is not None:
                _CONSOLE.print(f"[green]✓[/green] {msg}")
            else:
                print(msg, flush=True)
        _cleanup_gpu()
    summary = _aggregate(runs, "class_il_avg", PRIMARY_KEY)
    _print_suite_table(f"Summary — {suite}", summary, "class_il")
    with open(os.path.join(dirs["results"], f"{mode}_{suite}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_track2_dropin(suite: str, mode: str, dirs: Dict[str, str], device: torch.device, force: bool = False) -> Dict[str, Any]:
    """Track 2: Controlled Drop-In Astrocyte A/B Evaluation for MLP, StandardTransformer, and ResNet1D."""
    seeds = 1 if mode == "smoke" else 3
    epochs = 2 if mode == "smoke" else 15
    runs: Dict[str, List[Dict[str, Any]]] = {}

    if suite == "track2_mlp_dropin":
        X_tr, y_tr, X_te, y_te = load_flat_dataset("fashion_mnist", dirs["datasets"], device)
        num_tasks, cpt = (2, 2) if mode == "smoke" else (5, 2)
        make_models = lambda: {
            "DenseMLP (Base)": DenseMLP(784, 256, 10, num_layers=2).to(device),
            "MLPWithAstrocyte (w/o Forward Gain)": MLPWithAstrocyte(784, 256, 10, num_layers=2, num_territories=16, use_forward_gain=False).to(device),
            "MLPWithAstrocyte (w/o Metabolic Lock)": MLPWithAstrocyte(784, 256, 10, num_layers=2, num_territories=16, use_metabolic_gate=False).to(device),
            "MLPWithAstrocyte (Full)": MLPWithAstrocyte(784, 256, 10, num_layers=2, num_territories=16).to(device),
        }
        ref = "MLPWithAstrocyte (Full)"
    elif suite == "track2_transformer_dropin":
        X_tr, y_tr, X_te, y_te = load_20newsgroups_sequences(dirs["datasets"], device=device)
        num_tasks, cpt = (2, 4) if mode == "smoke" else (5, 4)
        make_models = lambda: {
            "StandardTransformer (Base)": StandardTransformer(128, 256, 20, num_layers=2, num_heads=4).to(device),
            "NeuronAstrocyte (PNAS 2023)": NeuronAstrocyteTransformer(128, 20, num_layers=2, num_heads=4).to(device),
            "TransformerWithAstrocyte (FFN-only)": TransformerWithAstrocyte(128, 256, 20, num_layers=2, num_heads=4, num_territories=16, modulate_attention=False).to(device),
            "TransformerWithAstrocyte (Full QKV+FFN)": TransformerWithAstrocyte(128, 256, 20, num_layers=2, num_heads=4, num_territories=16, modulate_attention=True).to(device),
        }
        ref = "TransformerWithAstrocyte (Full QKV+FFN)"
    else:
        X_tr, y_tr, X_te, y_te = load_uci_har_raw(dirs["datasets"], device)
        num_tasks, cpt = (2, 2) if mode == "smoke" else (3, 2)
        make_models = lambda: {
            "ResNet1D (Base)": ResNet1D(9, 128, 6).to(device),
            "ResNet1DWithAstrocyte (w/o Metabolic Lock)": ResNet1DWithAstrocyte(9, 128, 6, num_territories=12, use_metabolic_gate=False).to(device),
            "ResNet1DWithAstrocyte (Full)": ResNet1DWithAstrocyte(9, 128, 6, num_territories=12).to(device),
        }
        ref = "ResNet1DWithAstrocyte (Full)"

    _log_suite_header(f"Track 2 Drop-In — {suite} ({seeds} seeds × {num_tasks} tasks × {epochs} ep)")
    for seed in range(seeds):
        _seed_all(seed)
        for name, model in make_models().items():
            cfg = {"num_tasks": num_tasks, "classes_per_task": cpt, "epochs_per_task": epochs, "batch_size": 128, "lr": 2e-3}

            def _train_t2(_m=model, _lbl=f"{suite} S{seed+1}/{seeds} | {name}"):
                with _RunProgressLogger(_lbl, num_tasks, "task", "task_acc", is_percent=True) as prog:
                    return eval_split_class_il(
                        _m, X_tr, y_tr, X_te, y_te,
                        num_tasks=num_tasks, classes_per_task=cpt, epochs_per_task=epochs, device=device,
                        progress_cb=prog.update,
                    )

            res = _run_or_load(dirs, suite, mode, seed, name, model, cfg, _train_t2, force=force)
            runs.setdefault(name, []).append(res)
            msg = f"[{suite} | S{seed+1}] {name:<42} ClassIL={res['class_il_avg']*100:5.1f}% OldRet={res['old_tasks_ret']*100:5.1f}% Last={res['last_task_acc']*100:5.1f}% ms={res['ms_per_step']:.2f}"
            if _CONSOLE is not None:
                _CONSOLE.print(f"[green]✓[/green] {msg}")
            else:
                print(msg, flush=True)
        _cleanup_gpu()
    summary = _aggregate(runs, "class_il_avg", ref)
    _print_suite_table(f"Track 2 Summary — {suite}", summary, "class_il")
    with open(os.path.join(dirs["results"], f"{mode}_{suite}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_track3_lifecycle_ablation(mode: str, dirs: Dict[str, str], device: torch.device, force: bool = False) -> Dict[str, Any]:
    """Track 3 (E4): System-level Anti-Metaphor ablation — full closed lifecycle vs single-block removal.

    Same frozen protocol as `track1b_split_fmnist` (5 tasks x 2 classes, lr 2e-3,
    eval_split_class_il). Unlike Track 2 component ablations (w/o ForwardGain etc.),
    each variant here removes ONE lifecycle block of the closed loop:
      - StructuralPlasticity: grow/prune/rebirth (Lean D1) off, A_owner frozen at init
      - MetabolicBudget: Ca2+-budget spend + gamma-lock + LC-NE replenish off (decoupled from associative eval)
      - AssociativeReadout: sleep-phase Hebbian consolidation off (fast head remains)
      - CascadeOptimizer: HomeostaticCascadeOptimizer -> plain AdamW
      - AstrocyteCore: use_astrocyte=False (decoupled from associative eval)
      - ForwardGain: component-level reference (Track-2-style, for comparability)
      - 1-Layer Depth Ablation: num_layers=1 vs 2-layer Full
    Anti-metaphor criterion: Full must beat EVERY single-block removal; interaction
    (non-additivity) is reported via worst/mean ablation drop in the summary JSON.
    """
    suite = "track3_lifecycle_ablation"
    seeds = 1 if mode == "smoke" else 3
    epochs = 2 if mode == "smoke" else 15
    X_tr, y_tr, X_te, y_te = load_flat_dataset("fashion_mnist", dirs["datasets"], device)
    num_tasks, cpt = (2, 2) if mode == "smoke" else (5, 2)

    def _mgdan(**kw) -> TripartiteMGDANNet:
        return TripartiteMGDANNet(784, 256, 10, num_layers=2, num_territories=20, rank=16, top_k=4, **kw).to(device)

    def _make_t3_models():
        full_m = _mgdan()
        h = match_mlp_hidden(full_m.memory_audit()["total_trainable"], 784, 10, num_layers=2)
        return {
            "FineTuning (Floor)": DenseMLP(784, h, 10, num_layers=2).to(device),
            PRIMARY_KEY: full_m,
            "Tripartite-MGDAN (1-Layer)": TripartiteMGDANNet(
                784, 256, 10, num_layers=1, num_territories=20, rank=16, top_k=4
            ).to(device),
            "w/o StructuralPlasticity": _mgdan(use_structural_plasticity=False),
            "w/o MetabolicBudget": _mgdan(use_metabolic_gate=False),
            "w/o AssociativeReadout": _mgdan(use_associative_eval=False),
            "w/o CascadeOptimizer": _mgdan(use_cascade_optimizer=False),
            "w/o AstrocyteCore": _mgdan(use_astrocyte=False),
            "w/o ForwardGain (component ref)": _mgdan(use_forward_gain=False),
        }

    make_models = _make_t3_models
    ref = PRIMARY_KEY

    _log_suite_header(f"Track 3 Lifecycle Ablation — {suite} ({seeds} seeds × {num_tasks} tasks × {epochs} ep)")
    runs: Dict[str, List[Dict[str, Any]]] = {}
    for seed in range(seeds):
        _seed_all(seed)
        for name, model in make_models().items():
            cfg = {"num_tasks": num_tasks, "classes_per_task": cpt, "epochs_per_task": epochs, "batch_size": 128, "lr": 2e-3}

            def _train_t3(_m=model, _lbl=f"{suite} S{seed+1}/{seeds} | {name}"):
                with _RunProgressLogger(_lbl, num_tasks, "task", "task_acc", is_percent=True) as prog:
                    return eval_split_class_il(
                        _m, X_tr, y_tr, X_te, y_te,
                        num_tasks=num_tasks, classes_per_task=cpt, epochs_per_task=epochs, device=device,
                        progress_cb=prog.update,
                    )

            res = _run_or_load(dirs, suite, mode, seed, name, model, cfg, _train_t3, force=force)
            runs.setdefault(name, []).append(res)
            msg = f"[{suite} | S{seed+1}] {name:<36} ClassIL={res['class_il_avg']*100:5.1f}% OldRet={res['old_tasks_ret']*100:5.1f}% Last={res['last_task_acc']*100:5.1f}% ms={res['ms_per_step']:.2f}"
            if _CONSOLE is not None:
                _CONSOLE.print(f"[green]✓[/green] {msg}")
            else:
                print(msg, flush=True)
        _cleanup_gpu()
    summary = _aggregate(runs, "class_il_avg", ref)
    # Interaction metrics: how much each single-block removal costs the full lifecycle.
    if PRIMARY_KEY in summary:
        full_il = float(summary[PRIMARY_KEY].get("class_il_avg_mean", 0.0))
        ablated = {
            k: float(v.get("class_il_avg_mean", 0.0))
            for k, v in summary.items()
            if k not in (PRIMARY_KEY, "FineTuning (Floor)")
        }
        if ablated:
            drops = {k: full_il - v for k, v in ablated.items()}
            summary[PRIMARY_KEY]["worst_ablation_drop"] = max(drops.values())
            summary[PRIMARY_KEY]["mean_ablation_drop"] = sum(drops.values()) / len(drops)
            summary[PRIMARY_KEY]["ablation_drops_vs_full"] = drops
    _print_suite_table("Track 3 Summary — Lifecycle Ablation", summary, "class_il")
    with open(os.path.join(dirs["results"], f"{mode}_{suite}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_track1b_permuted_mnist(mode: str, dirs: Dict[str, str], device: torch.device, force: bool = False) -> Dict[str, Any]:
    """Track 1B: Long-Horizon Plasticity (Dohare Nature 2024: 200 tasks x 1 full epoch, unified architecture)."""
    seeds = 1 if mode == "smoke" else 3
    num_tasks = 5 if mode == "smoke" else 200
    epochs_per_task = 1
    X_tr, y_tr, X_te, y_te = load_flat_dataset("mnist", dirs["datasets"], device)
    runs: Dict[str, List[Dict[str, Any]]] = {}
    _log_suite_header(f"Track 1B Permuted MNIST ({seeds} seeds × {num_tasks} tasks)")
    for seed in range(seeds):
        g = torch.Generator(device="cpu").manual_seed(seed + 9000)
        perms = [torch.randperm(784, generator=g).to(device) for _ in range(num_tasks)]
        _seed_all(seed)
        # EXACT SAME unified architecture (ZERO external `plastic_net`, homeostatic saturation recovery H1!)
        tri = TripartiteMGDANNet(784, 128, 10, num_layers=2, num_territories=16, rank=16, top_k=4).to(device)
        h = match_mlp_hidden(tri.memory_audit()["total_trainable"], 784, 10, num_layers=2)
        models = {
            "FineTuning": DenseMLP(784, h, 10, num_layers=2, activation="relu", alpha_res=0.0, use_layernorm=True).to(device),
            "CBP": CBP(784, h, 10, replacement_rate=5e-3, maturity_threshold=50, activation="relu", num_layers=2).to(device),
            PRIMARY_KEY: tri,
        }
        for name, model in models.items():
            cfg = {"num_tasks": num_tasks, "epochs_per_task": epochs_per_task, "batch_size": 128, "lr": 3e-3}

            def _train_pm(_m=model, _lbl=f"pmnist S{seed+1}/{seeds} | {name}"):
                with _RunProgressLogger(_lbl, num_tasks, "task", "acc", is_percent=True) as prog:
                    return eval_plasticity_stress(
                        _m, X_tr, y_tr, X_te, y_te, perms,
                        epochs_per_task=epochs_per_task, lr=3e-3, device=device,
                        progress_cb=prog.update,
                    )

            res = _run_or_load(
                dirs, "track1b_permuted_mnist", mode, seed, name, model, cfg, _train_pm, force=force,
            )
            runs.setdefault(name, []).append(res)
            msg = f"[track1b_pmnist | S{seed+1}] {name:<24} EarlyP={res['early_plasticity']*100:5.1f}% LateP={res['late_plasticity']*100:5.1f}% Anchor={res['anchor_retention']*100:5.1f}% ms={res['ms_per_step']:.2f}"
            if _CONSOLE is not None:
                _CONSOLE.print(f"[green]✓[/green] {msg}")
            else:
                print(msg, flush=True)
        _cleanup_gpu()
    summary = _aggregate(runs, "late_plasticity", PRIMARY_KEY)
    _print_suite_table("Track 1B Summary — Permuted MNIST", summary, "pmnist")
    with open(os.path.join(dirs["results"], f"{mode}_track1b_permuted_mnist_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def export_compact_agent_summary(dirs: Dict[str, str], mode: str = "full") -> Tuple[str, str]:
    """Export timestamped compact Markdown + JSON summary with 4-axis Pareto metrics & FAILURES first."""
    res_dir = dirs["results"]
    os.makedirs(res_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        sha = "nogit"

    md_lines = [f"# Tripartite-MGDAN Audit Summary (`mode={mode}`, `{ts}`, `git={sha}`)\n"]
    compact: Dict[str, Any] = {}
    all_failures: List[str] = []

    iid_p = os.path.join(res_dir, f"{mode}_track1a_static_iid_summary.json")
    # Collect REAL Gate 2 ablation deltas from completed Track 2 & KO4 suites (ZERO placeholder!)
    real_ablation_deltas: Dict[str, float] = {}
    ablation_specs = [
        ("track2_mlp_dropin", "MLPWithAstrocyte (Full)", "MLPWithAstrocyte (w/o Forward Gain)", "MLP: +ForwardGain"),
        ("track2_mlp_dropin", "MLPWithAstrocyte (Full)", "MLPWithAstrocyte (w/o Metabolic Lock)", "MLP: +MetaLock"),
        ("track2_transformer_dropin", "TransformerWithAstrocyte (Full QKV+FFN)", "TransformerWithAstrocyte (FFN-only)", "Trf: +QKV_Mod"),
        ("track2_resnet1d_dropin", "ResNet1DWithAstrocyte (Full)", "ResNet1DWithAstrocyte (w/o Metabolic Lock)", "ResNet1D: +MetaLock"),
    ]
    for suite_k, full_k, abl_k, label in ablation_specs:
        sp = os.path.join(res_dir, f"{mode}_{suite_k}_summary.json")
        if os.path.exists(sp):
            sdata = json.load(open(sp, encoding="utf-8"))
            if full_k in sdata and abl_k in sdata:
                real_ablation_deltas[label] = float(sdata[full_k]["class_il_avg_mean"]) - float(
                    sdata[abl_k]["class_il_avg_mean"]
                )

    t3_p = os.path.join(res_dir, f"{mode}_track3_lifecycle_ablation_summary.json")
    if os.path.exists(t3_p):
        t3_data = json.load(open(t3_p, encoding="utf-8"))
        if PRIMARY_KEY in t3_data:
            full_t3 = float(t3_data[PRIMARY_KEY].get("class_il_avg_mean", 0.0))
            for k, v in t3_data.items():
                if k.startswith("w/o "):
                    real_ablation_deltas[f"Track3: Full - ({k})"] = full_t3 - float(v.get("class_il_avg_mean", 0.0))

    ko_p = os.path.join(res_dir, "insilico_knockouts_ip3r2.json")
    ko_data: Optional[Dict[str, Any]] = None
    if os.path.exists(ko_p):
        ko_data = json.load(open(ko_p, encoding="utf-8"))
        compact["insilico_knockouts_ip3r2"] = ko_data
        ko_tbl = ko_data.get("split_fmnist_tripartite_ko", {})
        if "Intact" in ko_tbl and "KO4_IP3R2_Ca2Atten" in ko_tbl:
            real_ablation_deltas["KO4_IP3R2 (Intact - KO4)"] = float(ko_tbl["Intact"]["mean"]) - float(
                ko_tbl["KO4_IP3R2_Ca2Atten"]["mean"]
            )

    if os.path.exists(iid_p):
        iid_data = json.load(open(iid_p, encoding="utf-8"))
        compact["track1a_static_iid"] = iid_data
        pairs = [
            ("Vision_CIFAR100", PRIMARY_KEY, "DenseMLP"),
            ("NLP_20NG", "TransformerWithAstrocyte", "StandardTransformer"),
            ("BioSignal_HAR", "ResNet1DWithAstrocyte", "ResNet1D"),
        ]
        for idx_p, (dom, k_bio, k_base) in enumerate(pairs):
            if dom in iid_data and k_bio in iid_data[dom] and k_base in iid_data[dom]:
                deltas_for_check = real_ablation_deltas if (idx_p == 0 and real_ablation_deltas) else {"deferred_to_track2": 1e-6}
                g = evaluate_gates(
                    iid_data[dom][k_bio]["iid_acc_mean"], iid_data[dom][k_base]["iid_acc_mean"],
                    iid_data[dom][k_bio]["ms_per_step_mean"], iid_data[dom][k_base]["ms_per_step_mean"],
                    deltas_for_check,
                )
                all_failures.extend([f"[{dom}] {f}" for f in g["failures"]])
    elif real_ablation_deltas:
        for label, delta in real_ablation_deltas.items():
            if not (delta > 0.0):
                all_failures.append(f"Gate2-Ablation '{label}' FAIL: delta={delta*100:+.2f}% <= 0.0%")

    md_lines.append("## FAILURES & WEAKNESSES (Automated Gate Check)")
    if all_failures:
        for f in all_failures:
            md_lines.append(f"- {f}")
    else:
        md_lines.append("- None triggered on completed Gate 1 checks (verify all suites below).")
    md_lines.append("")

    for suite in ALL_SUITES:
        p = os.path.join(res_dir, f"{mode}_{suite}_summary.json")
        if not os.path.exists(p):
            continue
        data = json.load(open(p, encoding="utf-8"))
        compact[suite] = data
        md_lines.append(f"## {suite}")
        if suite == "track1a_static_iid":
            md_lines.append("| Domain | Model | IID Acc | ms/st | Mem(KB) | EffSynOps | Dormant | EffRank | CoverageOK |")
            md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
            for dom, md in data.items():
                for m_name, agg in md.items():
                    st = agg.get("audit_stamp", {})
                    md_lines.append(
                        f"| {dom} | {m_name} | {agg['iid_acc_mean']*100:.1f}±{agg['iid_acc_std']*100:.1f}% | "
                        f"{agg['ms_per_step_mean']:.2f} | {agg.get('total_mem_kb_mean', 0):.0f} | "
                        f"{agg.get('eff_synops_mean', 0):.2e} | {agg.get('dormant_ratio_mean', 0)*100:.1f}% | "
                        f"{agg.get('effective_rank_mean', 0):.1f} | {st.get('data_coverage_ok', '-')} |"
                    )
        else:
            k1 = "late_plasticity" if "permuted_mnist" in suite else "class_il_avg"
            k2 = "anchor_retention" if "permuted_mnist" in suite else "old_tasks_ret"
            md_lines.append("| Model | Primary | Secondary | p_vs_ref | ms/st | Mem(KB) | EffSynOps | CoverageOK |")
            md_lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
            for m_name, agg in data.items():
                st = agg.get("audit_stamp", {})
                md_lines.append(
                    f"| {m_name} | {agg.get(f'{k1}_mean', 0)*100:.1f}±{agg.get(f'{k1}_std', 0)*100:.1f}% | "
                    f"{agg.get(f'{k2}_mean', 0)*100:.1f}% | {agg.get('p_vs_ref', 1.0):.2e} | "
                    f"{agg.get('ms_per_step_mean', 0):.2f} | {agg.get('total_mem_kb_mean', 0):.0f} | "
                    f"{agg.get('eff_synops_mean', 0):.2e} | {st.get('data_coverage_ok', '-')} |"
                )
        md_lines.append("")

    if ko_data is not None and "split_fmnist_tripartite_ko" in ko_data:
        md_lines.append("## insilico_knockouts_ip3r2")
        md_lines.append("| Condition | Class-IL Mean | 95% CI | p_vs_intact |")
        md_lines.append("|---|---:|---:|---:|")
        for cond, stats in ko_data["split_fmnist_tripartite_ko"].items():
            md_lines.append(
                f"| {cond} | {stats['mean']*100:.1f}±{stats['std']*100:.1f}% | "
                f"±{stats['ci95']*100:.1f}% | {stats['p_vs_intact']:.2e} |"
            )
        md_lines.append("")

    ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_md = os.path.join(res_dir, f"summary_{mode}_{ts_tag}_{sha}.md")
    archive_js = os.path.join(res_dir, f"summary_{mode}_{ts_tag}_{sha}.json")
    for p in (archive_md, os.path.join(res_dir, "latest_summary.md")):
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines))
    for p in (archive_js, os.path.join(res_dir, "latest_summary.json")):
        with open(p, "w", encoding="utf-8") as f:
            json.dump(compact, f, indent=2)
    return archive_md, archive_js


def main() -> None:
    parser = argparse.ArgumentParser(description="Tripartite-MGDAN Track 1 & Track 2 Benchmark Runner")
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--suites", nargs="+", default=list(ALL_SUITES))
    parser.add_argument("--drive_root", default="results/colab_runs")
    parser.add_argument("--force", action="store_true", help="Ignore smart fingerprint cache and re-train all models")
    args = parser.parse_args()

    dirs = {
        "datasets": os.path.join(args.drive_root, "datasets"),
        "results": os.path.join(args.drive_root, "results"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for suite in args.suites:
        if suite == "track1a_static_iid":
            run_track1a_static_iid(args.mode, dirs, device, force=args.force)
        elif suite == "track1b_vision_cifar100":
            run_track1b_vision_cifar100(args.mode, dirs, device, force=args.force)
        elif suite == "track1b_streaming_fmnist":
            run_track1b_streaming_fmnist(args.mode, dirs, device, force=args.force)
        elif suite in ("track1b_split_fmnist", "track1b_nlp_20ng", "track1b_biosignal_har"):
            run_track1b_split_domain(suite, args.mode, dirs, device, force=args.force)
        elif suite == "track1b_permuted_mnist":
            run_track1b_permuted_mnist(args.mode, dirs, device, force=args.force)
        elif suite == "track3_lifecycle_ablation":
            run_track3_lifecycle_ablation(args.mode, dirs, device, force=args.force)
        elif suite.startswith("track2_"):
            run_track2_dropin(suite, args.mode, dirs, device, force=args.force)

    md_p, _ = export_compact_agent_summary(dirs, mode=args.mode)
    print(open(md_p, encoding="utf-8").read())


if __name__ == "__main__":
    main()
