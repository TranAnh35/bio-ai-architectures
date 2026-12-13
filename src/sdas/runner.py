"""Unified Hardened Benchmark Runner for SDAS (Superposed Dendrite-Astrocyte Syncytium).

Single unified SDAS configuration across ALL suites (ZERO per-suite hyperparameter tweaking):
  `SDAS_M = 32`, `SDAS_TAU = 50.0`, `SDAS_ALPHA = 25.0`.

9 Hardened Multi-Domain Suites (ZERO `x_hat`, ZERO dataset truncation, frozen AuditStamp, param-matched):
  1. `static_iid`: 3-Domain Static IID (CIFAR-100 Vision, 20NG NLP, PTB-XL 12-lead ECG)
  2. `split_fmnist`: Replay-Free Split Fashion-MNIST (5x2, fast sanity/reference, 12 baselines in full)
  3. `split_cifar100`: Replay-Free Split CIFAR-100 (10x10 or 20x5 via --cifar100_tasks, 12 baselines in full)
  4. `nlp_20ng`: Replay-Free Split 20 Newsgroups (5x4, 3D sequences)
  5. `biosignal_ptbxl`: Replay-Free Split PTB-XL 12-Lead Clinical ECG (5x2, zero patient leakage, Macro-F1)
  6. `streaming_cifar100`: Boundary-Free Blurry-5% Streaming CIFAR-100 (10x10, zero on_task_end)
  7. `permuted_fmnist`: Long-Horizon Loss of Plasticity on Fashion-MNIST (200T in full, ReLU & SiLU controls)
  8. `ablation_suite`: Anti-Metaphor Ablation on Split FMNIST & Split CIFAR-100
  9. `bio_rupprecht2024`: Stage 5 Real 2-Photon Bio Validation (14 recordings, Intact a=25 vs KO4 a=2.5)
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from . import datasets, diagnostics, protocols
from .baselines_bio import ActiveDendrites, NeuronAstrocyteTransformer, XdG
from .baselines_cl import (
    ACIL,
    AGEM,
    CBP,
    DER,
    CosineNCM,
    LwF,
    OnlineEWC,
    RanPAC,
    SynapticIntelligenceWrapper,
)
from .bio_validation import run_rupprecht2024_validation
from .models_baselines import (
    DenseMLP,
    DenseMLPWithTP,
    FlattenWrapper,
    MeanPoolWrapper,
    ResNet1D,
    StandardTransformer,
    match_active_dendrites_hidden,
    match_mlp_hidden,
)
from .syncytium import SDASNet

try:
    from rich.console import Console
    from rich.panel import Panel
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
    _CONSOLE: Optional[Console] = Console(force_terminal=True)
except ImportError:
    _HAS_RICH = False
    _CONSOLE = None

# Single unified SDAS configuration across ALL suites (matches Stage 5 bio_validation Intact alpha=25.0)
SDAS_M = 32
SDAS_TAU = 50.0
SDAS_ALPHA = 25.0

ALL_SUITES = [
    "static_iid",
    "split_fmnist",
    "split_cifar100",
    "nlp_20ng",
    "biosignal_ptbxl",
    "streaming_cifar100",
    "permuted_fmnist",
    "ablation_suite",
    "bio_rupprecht2024",
]


class _RunProgressLogger:
    """Colab-safe & TTY-aware Rich progress tracker (live bar on TTY, throttled Rich lines on non-TTY)."""

    def __init__(self, label: str, total: int, unit: str, metric_name: str, is_percent: bool = True) -> None:
        self.label = label
        self.total = max(1, int(total))
        self.unit = unit
        self.metric_name = metric_name
        self.is_percent = is_percent
        self._progress: Any = None
        self._task_id: Any = None
        self._use_live = bool(_HAS_RICH and _CONSOLE is not None and sys.stdout.isatty())
        if self.total <= 10:
            self._stride = 1
        elif self.total <= 30:
            self._stride = 5
        else:
            self._stride = max(1, self.total // 20)

    def _fmt_metric(self, val: float) -> str:
        if self.is_percent:
            return f"{self.metric_name}={val * 100.0:5.1f}%"
        return f"{self.metric_name}={val:.4f}"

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
            self._progress.__enter__()
            self._task_id = self._progress.add_task(self.label, total=self.total, metric=f"{self.metric_name}=...")
        return self

    def update(self, step: int, total: int, metric_val: float, elapsed_s: float) -> None:
        metric_str = self._fmt_metric(metric_val)
        if self._use_live and self._progress is not None:
            self._progress.update(self._task_id, completed=step, total=total, metric=metric_str)
            return
        if step == 1 or step == total or (step % self._stride == 0):
            pct = 100.0 * step / max(1, total)
            filled = int(round(16 * step / max(1, total)))
            bar = "#" * filled + "-" * (16 - filled)
            eta = (elapsed_s / max(1, step)) * max(0, total - step)
            line = (
                f"  [cyan]{self.label}[/cyan] [{bar}] {step}/{total} {self.unit} ({pct:5.1f}%) | "
                f"[yellow]{metric_str}[/yellow] | {elapsed_s:5.1f}s (ETA {eta:4.1f}s)"
            )
            if _CONSOLE is not None:
                _CONSOLE.print(line)
            else:
                print(
                    f"  {self.label} [{bar}] {step}/{total} {self.unit} ({pct:5.1f}%) | "
                    f"{metric_str} | {elapsed_s:5.1f}s (ETA {eta:4.1f}s)",
                    flush=True,
                )

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._use_live and self._progress is not None:
            self._progress.__exit__(exc_type, exc, tb)


def _log_suite_header(title: str) -> None:
    if _CONSOLE is not None:
        _CONSOLE.rule(f"[bold magenta]{title}[/bold magenta]")
    else:
        print(f"\n=== {title} ===", flush=True)


def _print_suite_table(title: str, summary: Dict[str, Dict[str, Any]], metric_keys: List[str]) -> None:
    primary = metric_keys[0]
    has_f1 = "macro_f1" in metric_keys
    has_forget = "forgetting" in metric_keys
    has_wptp = "task_il_avg" in metric_keys and "tp_acc" in metric_keys
    sdas_key = next((k for k in summary if k.startswith("SDAS_Full")), None)
    sdas_seeds = summary[sdas_key].get("primary_seeds", []) if sdas_key else []

    if _CONSOLE is None:
        for name, agg in summary.items():
            print(
                f"  {name:24s} | {primary}={agg[f'{primary}_mean']*100:5.2f}±{agg[f'{primary}_std']*100:4.2f}% | "
                f"ms={agg['ms_per_step_mean']:5.2f} | mem={agg['total_mem_kb_mean']:7.0f}KB | "
                f"rank={agg['effective_rank_mean']:5.1f}",
                flush=True,
            )
        return

    tbl = Table(title=title, show_lines=False)
    tbl.add_column("Model", style="bold")
    tbl.add_column(primary, justify="right", style="green")
    if has_f1:
        tbl.add_column("MacroF1", justify="right", style="cyan")
    if has_forget:
        tbl.add_column("Forget", justify="right", style="yellow")
    if has_wptp:
        tbl.add_column("WP/TP", justify="right")
    if len(sdas_seeds) >= 2:
        tbl.add_column("p_vs_SDAS", justify="right")
    tbl.add_column("ms/st", justify="right")
    tbl.add_column("Mem(KB)", justify="right")
    tbl.add_column("Rank", justify="right")
    tbl.add_column("OK", justify="center")

    for name, agg in summary.items():
        row = [
            name,
            f"{agg[f'{primary}_mean']*100:5.2f}±{agg[f'{primary}_std']*100:4.2f}%",
        ]
        if has_f1:
            row.append(f"{agg['macro_f1_mean']*100:5.2f}%")
        if has_forget:
            row.append(f"{agg['forgetting_mean']*100:5.2f}%")
        if has_wptp:
            row.append(f"{agg['task_il_avg_mean']*100:4.1f}/{agg['tp_acc_mean']*100:4.1f}")
        if len(sdas_seeds) >= 2:
            if name == sdas_key:
                row.append("ref")
            else:
                pval = diagnostics.welch_t_test_pvalue(sdas_seeds, agg.get("primary_seeds", []))
                row.append(f"{pval:.2e}" if pval < 0.01 else f"{pval:.3f}")
        row.extend(
            [
                f"{agg['ms_per_step_mean']:5.2f}",
                f"{agg['total_mem_kb_mean']:6.0f}",
                f"{agg['effective_rank_mean']:5.1f}",
                "[green]OK[/green]" if (agg.get("coverage_ok") and agg.get("finite_ok")) else "[red]FAIL[/red]",
            ]
        )
        tbl.add_row(*row)
    _CONSOLE.print(tbl)


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _param_matched_h(
    sdas_fn: Callable[[], torch.nn.Module], d_in: int, d_out: int, num_layers: int = 2
) -> Tuple[int, int]:
    """Return (h_mlp, h_active_dendrites) matching SDAS trainable parameter count within <=5%."""
    p = sdas_fn().memory_audit()["total_trainable"]
    h_mlp = match_mlp_hidden(p, d_in, d_out, num_layers=num_layers, use_layernorm=True)
    h_ad = match_active_dendrites_hidden(p, d_in, d_out, num_segments=8)
    return h_mlp, h_ad


def _agg(rows: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_seeds": len(rows)}
    for k in keys:
        vals = [float(r[k]) for r in rows]
        mean = sum(vals) / max(1, len(vals))
        var = sum((v - mean) ** 2 for v in vals) / max(1, len(vals) - 1) if len(vals) > 1 else 0.0
        out[f"{k}_mean"] = mean
        out[f"{k}_std"] = math.sqrt(var)
    out["primary_seeds"] = [float(r[keys[0]]) for r in rows]
    st = rows[0]["audit_stamp"]
    out["trainable_params"] = int(st.trainable_params)
    out["aux_buffers"] = int(st.aux_buffers)
    out["coverage_ok"] = all(bool(r["audit_stamp"].data_coverage_ok) for r in rows)
    out["finite_ok"] = all(bool(r["audit_stamp"].finite_ok) for r in rows)
    return out


def _run_models(
    suite_name: str,
    factories: Dict[str, Callable[[], torch.nn.Module]],
    eval_fn: Callable[[torch.nn.Module, int, str, Callable[[int, int, float, float], None]], Dict[str, Any]],
    metric_keys: List[str],
    seeds: List[int],
    device: torch.device,
    total_steps: int,
    unit: str,
    metric_name: str,
    is_percent: bool = True,
) -> Dict[str, Any]:
    _log_suite_header(f"{suite_name} | seeds={seeds} | device={device}")
    suite_out: Dict[str, Any] = {}
    n_seeds = len(seeds)
    for name, fn in factories.items():
        t0 = time.perf_counter()
        rows: List[Dict[str, Any]] = []
        for idx_s, s in enumerate(seeds):
            torch.manual_seed(s)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(s)
            model = fn().to(device)
            label = f"{name} (S{idx_s + 1}/{n_seeds})"
            with _RunProgressLogger(label, total_steps, unit, metric_name, is_percent=is_percent) as prog:
                res = eval_fn(model, s, name, prog.update)
            st = res["audit_stamp"]
            assert st.data_coverage_ok, f"{suite_name}/{name} seed={s} failed data_coverage_ok"
            assert st.finite_ok, f"{suite_name}/{name} seed={s} produced NaN/Inf"
            rows.append(res)
        agg = _agg(rows, metric_keys)
        suite_out[name] = agg
        dt = time.perf_counter() - t0
        primary = metric_keys[0]
        if _CONSOLE is not None:
            _CONSOLE.print(
                f"  [green]DONE[/green] [bold]{name:24s}[/bold] | "
                f"{primary}={agg[f'{primary}_mean']*100:5.2f}±{agg[f'{primary}_std']*100:4.2f}% | "
                f"ms={agg['ms_per_step_mean']:5.2f} | mem={agg['total_mem_kb_mean']:6.0f}KB | ({dt:.1f}s)"
            )
    _print_suite_table(f"Summary — {suite_name}", suite_out, metric_keys)
    return suite_out


def _merge_and_save_results(out_dir: Path, mode: str, results: Dict[str, Any]) -> Path:
    """Save per-suite JSONs and merge into `sdas_{mode}_results.json` without overwriting prior suites."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for suite_name, suite_data in results["suites"].items():
        suite_path = out_dir / f"sdas_{mode}_{suite_name}.json"
        suite_payload = {
            "architecture": results["architecture"],
            "mode": mode,
            "commit": results["commit"],
            "device": results["device"],
            "seeds": results["seeds"],
            "suite": suite_name,
            "results": suite_data,
        }
        suite_path.write_text(json.dumps(suite_payload, indent=2), encoding="utf-8")

    merged_path = out_dir / f"sdas_{mode}_results.json"
    merged: Dict[str, Any]
    if merged_path.is_file():
        try:
            merged = json.loads(merged_path.read_text(encoding="utf-8"))
        except Exception:
            merged = {"suites": {}}
    else:
        merged = {"suites": {}}
    merged.setdefault("suites", {}).update(results["suites"])
    merged["architecture"] = results["architecture"]
    merged["mode"] = mode
    merged["commit"] = results["commit"]
    merged["device"] = results["device"]
    merged["seeds"] = results["seeds"]
    merged_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged_path


def _make_sdas(
    d_in: int,
    d_out: int,
    d_model: int = 256,
    use_modulation: bool = True,
    use_interlaminar: bool = True,
    use_tp_readout: bool = True,
    alpha: float = SDAS_ALPHA,
) -> SDASNet:
    return SDASNet(
        d_in=d_in,
        d_model=d_model,
        d_out=d_out,
        num_layers=2,
        num_astrocytes=SDAS_M,
        tau=SDAS_TAU,
        alpha=alpha,
        use_modulation=use_modulation,
        use_interlaminar=use_interlaminar,
        use_tp_readout=use_tp_readout,
    )


def _build_split_class_il_factories(
    d_in: int, d_out: int, num_tasks: int, mode: str, d_model: int = 256
) -> Dict[str, Callable[[], torch.nn.Module]]:
    """Build param-matched Replay-Free Split Class-IL baselines + unified SDASNet."""
    sdas_fn = lambda: _make_sdas(d_in, d_out, d_model=d_model)
    h_mlp, h_ad = _param_matched_h(sdas_fn, d_in, d_out, num_layers=2)
    factories: Dict[str, Callable[[], torch.nn.Module]] = {
        "DenseMLP": lambda: DenseMLP(d_in, h_mlp, d_out, num_layers=2),
        "DenseMLP_TP": lambda: DenseMLPWithTP(d_in, h_mlp, d_out, num_layers=2, tau=SDAS_TAU),
        "OnlineEWC": lambda: OnlineEWC(DenseMLP(d_in, h_mlp, d_out, num_layers=2), ewc_lambda=250.0),
        "ACIL(2048)": lambda: ACIL(d_in, d_out, d_proj=2048),
        "SDAS_Full": sdas_fn,
    }
    if mode == "full":
        factories.update(
            {
                "SI": lambda: SynapticIntelligenceWrapper(DenseMLP(d_in, h_mlp, d_out, num_layers=2)),
                "LwF": lambda: LwF(DenseMLP(d_in, h_mlp, d_out, num_layers=2)),
                "AGEM": lambda: AGEM(DenseMLP(d_in, h_mlp, d_out, num_layers=2)),
                "DER": lambda: DER(DenseMLP(d_in, h_mlp, d_out, num_layers=2)),
                "RanPAC(2048)": lambda: RanPAC(d_in, d_out, d_proj=2048),
                "ActiveDendrites": lambda: ActiveDendrites(d_in, h_ad, d_out, num_segments=8),
                "XdG(Oracle)": lambda: XdG(d_in, h_mlp, d_out, max_tasks=num_tasks),
            }
        )
    return factories


def _resolve_device(req: str) -> Tuple[torch.device, str]:
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested (--device cuda) but no GPU is available.")
        dev = torch.device("cuda")
    elif req == "cpu":
        dev = torch.device("cpu")
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024.0 ** 3)
        return dev, f"CUDA: {props.name} ({vram_gb:.1f} GB VRAM)"
    return dev, "CPU (no CUDA GPU detected)"


def main() -> int:
    parser = argparse.ArgumentParser(description="SDAS Unified Hardened 9-Suite Benchmark Runner.")
    parser.add_argument("--mode", choices=["smoke", "quick", "full"], default="quick")
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--suites", nargs="+", default=ALL_SUITES)
    parser.add_argument("--cifar100_tasks", type=int, choices=[10, 20], default=10)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=str, default="research/sdas")
    args = parser.parse_args()

    n_seeds = args.seeds if args.seeds is not None else (1 if args.mode == "smoke" else 3)
    seeds = list(range(n_seeds))
    device, dev_label = _resolve_device(args.device)
    ep_iid = 2 if args.mode == "smoke" else (10 if args.mode == "quick" else 25)
    ep_split = 1 if args.mode == "smoke" else (4 if args.mode == "quick" else 15)
    ep_stream = 1 if args.mode == "smoke" else (3 if args.mode == "quick" else 5)

    split_keys = [
        "class_il_avg", "macro_f1", "forgetting", "bwt", "task_il_avg", "tp_acc",
        "old_tasks_ret", "last_task_acc", "aia", "ms_per_step", "total_mem_kb",
        "eff_synops", "dormant_ratio", "effective_rank",
    ]
    iid_keys = ["iid_acc", "macro_f1", "ms_per_step", "total_mem_kb", "eff_synops", "dormant_ratio", "effective_rank"]

    results: Dict[str, Any] = {
        "architecture": "SDAS",
        "sdas_config": {"M": SDAS_M, "tau": SDAS_TAU, "alpha": SDAS_ALPHA},
        "mode": args.mode,
        "commit": _git_short_sha(),
        "device": dev_label,
        "seeds": seeds,
        "suites": {},
    }
    if _CONSOLE is not None:
        dev_style = "bold green" if device.type == "cuda" else "bold yellow"
        _CONSOLE.print(
            Panel.fit(
                f"[bold]Architecture:[/bold] SDAS (Unified M={SDAS_M}, tau={SDAS_TAU:.0f}, alpha={SDAS_ALPHA:.0f})\n"
                f"[bold]Device:[/bold] [{dev_style}]{dev_label}[/{dev_style}]\n"
                f"[bold]Mode:[/bold] {args.mode} (IID={ep_iid}ep, Split={ep_split}ep/T, Stream={ep_stream}ep/seg) | "
                f"[bold]Seeds:[/bold] {seeds} | [bold]Commit:[/bold] {results['commit']}\n"
                f"[bold]Suites:[/bold] {', '.join(args.suites)}",
                title="[bold magenta]SDAS Hardened Benchmark Runner[/bold magenta]",
            )
        )
    else:
        print(f"SDAS Runner | mode={args.mode} | commit={results['commit']} | device={dev_label} | seeds={seeds}", flush=True)

    # 1. Static IID (3 domains: Vision CIFAR-100, NLP 20NG, Bio-Signal PTB-XL 12-lead ECG)
    if "static_iid" in args.suites:
        iid_out: Dict[str, Any] = {}

        # 1a. Vision CIFAR-100
        Z_tr, y_tr, Z_te, y_te = datasets.load_cifar100_features(args.data_dir, "resnet18", device)
        sdas_c100 = lambda: _make_sdas(512, 100)
        h_c100, _ = _param_matched_h(sdas_c100, 512, 100, num_layers=2)
        iid_out["vision_cifar100"] = _run_models(
            "static_iid/vision_cifar100",
            {
                "DenseMLP": lambda: DenseMLP(512, h_c100, 100, num_layers=2),
                "SDAS_Full": sdas_c100,
                "SDAS_wo_Mod": lambda: _make_sdas(512, 100, use_modulation=False),
                "SDAS_wo_Cons": lambda: _make_sdas(512, 100, alpha=0.0),
            },
            lambda m, _s, _n, cb: protocols.eval_static_iid(
                m, Z_tr, y_tr, Z_te, y_te, epochs=ep_iid, batch_size=128, lr=2e-3, device=device, progress_cb=cb
            ),
            iid_keys,
            seeds,
            device,
            total_steps=ep_iid,
            unit="ep",
            metric_name="loss",
            is_percent=False,
        )

        # 1b. NLP 20 Newsgroups
        Xn_tr, yn_tr, Xn_te, yn_te = datasets.load_20newsgroups_sequences(args.data_dir, device=device)
        sdas_nlp = lambda: _make_sdas(128, 20)
        h_nlp, _ = _param_matched_h(sdas_nlp, 128, 20, num_layers=2)
        iid_out["nlp_20ng"] = _run_models(
            "static_iid/nlp_20ng",
            {
                "StandardTransformer": lambda: StandardTransformer(128, 256, 20, num_layers=2, num_heads=4),
                "NeuronAstrocyte(PNAS2023)": lambda: NeuronAstrocyteTransformer(128, 20, num_layers=2, num_heads=4),
                "DenseMLP(Pool)": lambda: MeanPoolWrapper(DenseMLP(128, h_nlp, 20, num_layers=2)),
                "SDAS_Full(Pool)": lambda: MeanPoolWrapper(sdas_nlp()),
            },
            lambda m, _s, _n, cb: protocols.eval_static_iid(
                m, Xn_tr, yn_tr, Xn_te, yn_te, epochs=ep_iid, batch_size=128, lr=2e-3, device=device, progress_cb=cb
            ),
            iid_keys,
            seeds,
            device,
            total_steps=ep_iid,
            unit="ep",
            metric_name="loss",
            is_percent=False,
        )

        # 1c. Bio-Signal PTB-XL 12-Lead Clinical ECG
        Xp_tr, yp_tr, Xp_te, yp_te = datasets.load_ptbxl_ecg(args.data_dir, device=device)
        sdas_ecg = lambda: _make_sdas(12 * 125, 10)
        h_ecg, _ = _param_matched_h(sdas_ecg, 12 * 125, 10, num_layers=2)
        iid_out["biosignal_ptbxl"] = _run_models(
            "static_iid/biosignal_ptbxl",
            {
                "ResNet1D(12-lead)": lambda: ResNet1D(12, 128, 10),
                "DenseMLP(Flat)": lambda: FlattenWrapper(DenseMLP(12 * 125, h_ecg, 10, num_layers=2)),
                "SDAS_Full": sdas_ecg,
            },
            lambda m, _s, _n, cb: protocols.eval_static_iid(
                m, Xp_tr, yp_tr, Xp_te, yp_te, epochs=ep_iid, batch_size=128, lr=2e-3, device=device, progress_cb=cb
            ),
            iid_keys,
            seeds,
            device,
            total_steps=ep_iid,
            unit="ep",
            metric_name="loss",
            is_percent=False,
        )
        results["suites"]["static_iid"] = iid_out

    # 2, 7, 8. Fashion-MNIST suites (Split FMNIST, Permuted FMNIST, Ablation FMNIST)
    need_fmnist = any(s in args.suites for s in ("split_fmnist", "permuted_fmnist", "ablation_suite"))
    if need_fmnist:
        Xf_tr, yf_tr, Xf_te, yf_te = datasets.load_flat_dataset("fmnist", args.data_dir, device)

        if "split_fmnist" in args.suites:
            factories = _build_split_class_il_factories(784, 10, num_tasks=5, mode=args.mode)
            results["suites"]["split_fmnist"] = _run_models(
                "split_fmnist (5x2)",
                factories,
                lambda m, _s, n, cb: protocols.eval_split_class_il(
                    m, Xf_tr, yf_tr, Xf_te, yf_te, num_tasks=5, classes_per_task=2,
                    epochs_per_task=ep_split, batch_size=128, lr=2e-3, device=device,
                    progress_cb=cb, allow_task_id_eval=("XdG" in n),
                ),
                split_keys,
                seeds,
                device,
                total_steps=5,
                unit="task",
                metric_name="task_acc",
                is_percent=True,
            )

        if "permuted_fmnist" in args.suites:
            n_tasks = 5 if args.mode == "smoke" else (20 if args.mode == "quick" else 200)
            perms_by_seed = {
                s: [torch.randperm(784, generator=torch.Generator(device="cpu").manual_seed(1000 + s)).to(device) for _ in range(n_tasks)]
                for s in seeds
            }
            sdas_pm = lambda: _make_sdas(784, 10)
            h_pm_ln, _ = _param_matched_h(sdas_pm, 784, 10, num_layers=2)
            h_pm_noln = match_mlp_hidden(sdas_pm().memory_audit()["total_trainable"], 784, 10, num_layers=2, use_layernorm=False)
            factories = {
                "DenseMLP(ReLU,noLN)": lambda: DenseMLP(784, h_pm_noln, 10, num_layers=2, activation="relu", use_layernorm=False),
                "DenseMLP(SiLU+LN)": lambda: DenseMLP(784, h_pm_ln, 10, num_layers=2),
                "CBP(ReLU,2-layer)": lambda: CBP(784, h_pm_noln, 10, num_layers=2),
                "SDAS_Full": sdas_pm,
            }
            results["suites"]["permuted_fmnist"] = _run_models(
                f"permuted_fmnist ({n_tasks}T, Dohare Nature 2024)",
                factories,
                lambda m, s, _n, cb: protocols.eval_plasticity_stress(
                    m, Xf_tr, yf_tr, Xf_te, yf_te, perms=perms_by_seed[s], epochs_per_task=1,
                    batch_size=128, lr=1e-2, device=device, optimizer_type="adam", progress_cb=cb,
                ),
                ["late_plasticity", "early_plasticity", "plasticity_drop", "ms_per_step", "total_mem_kb", "effective_rank"],
                seeds,
                device,
                total_steps=n_tasks,
                unit="task",
                metric_name="task_acc",
                is_percent=True,
            )

    # 3, 6, 8. CIFAR-100 suites (Split CIFAR-100, Blurry-5% Streaming CIFAR-100, Ablation CIFAR-100)
    need_c100 = any(s in args.suites for s in ("split_cifar100", "streaming_cifar100", "ablation_suite"))
    if need_c100:
        Z_tr, y_tr, Z_te, y_te = datasets.load_cifar100_features(args.data_dir, "resnet18", device)

        if "split_cifar100" in args.suites:
            n_t = int(args.cifar100_tasks)
            cpt = 100 // n_t
            factories = _build_split_class_il_factories(512, 100, num_tasks=n_t, mode=args.mode)
            results["suites"]["split_cifar100"] = _run_models(
                f"split_cifar100 ({n_t}x{cpt})",
                factories,
                lambda m, _s, n, cb: protocols.eval_split_class_il(
                    m, Z_tr, y_tr, Z_te, y_te, num_tasks=n_t, classes_per_task=cpt,
                    epochs_per_task=ep_split, batch_size=128, lr=2e-3, device=device,
                    progress_cb=cb, allow_task_id_eval=("XdG" in n),
                ),
                split_keys,
                seeds,
                device,
                total_steps=n_t,
                unit="task",
                metric_name="task_acc",
                is_percent=True,
            )

        if "streaming_cifar100" in args.suites:
            sdas_st = lambda: _make_sdas(512, 100)
            h_st, _ = _param_matched_h(sdas_st, 512, 100, num_layers=2)
            factories = {
                "DenseMLP": lambda: DenseMLP(512, h_st, 100, num_layers=2),
                "DenseMLP_TP": lambda: DenseMLPWithTP(512, h_st, 100, num_layers=2, tau=SDAS_TAU),
                "OnlineEWC": lambda: OnlineEWC(DenseMLP(512, h_st, 100, num_layers=2), ewc_lambda=250.0),
                "DER": lambda: DER(DenseMLP(512, h_st, 100, num_layers=2)),
                "ACIL(2048)": lambda: ACIL(512, 100, d_proj=2048),
                "CosineNCM": lambda: CosineNCM(512, 100),
                "SDAS_Full": sdas_st,
            }
            results["suites"]["streaming_cifar100"] = _run_models(
                "streaming_cifar100 (Blurry-5%, 10x10)",
                factories,
                lambda m, _s, _n, cb: protocols.eval_boundary_free_stream(
                    m, Z_tr, y_tr, Z_te, y_te, num_segments=10, classes_per_segment=10,
                    blurry_frac=0.05, epochs_per_segment=ep_stream, batch_size=128, lr=2e-3, device=device, progress_cb=cb,
                ),
                [
                    "class_il_avg", "macro_f1", "old_tasks_ret", "last_task_acc",
                    "ms_per_step", "total_mem_kb", "eff_synops", "dormant_ratio", "effective_rank",
                ],
                seeds,
                device,
                total_steps=10,
                unit="seg",
                metric_name="acc",
                is_percent=True,
            )

    # 8. Anti-Metaphor Ablation (both Split FMNIST & Split CIFAR-100)
    if "ablation_suite" in args.suites:
        abl_out: Dict[str, Any] = {}
        abl_fmnist = {
            "SDAS_Full": lambda: _make_sdas(784, 10),
            "SDAS_wo_TP": lambda: _make_sdas(784, 10, use_tp_readout=False),
            "SDAS_wo_Mod": lambda: _make_sdas(784, 10, use_modulation=False),
            "SDAS_wo_Cons": lambda: _make_sdas(784, 10, alpha=0.0),
            "SDAS_wo_InterLam": lambda: _make_sdas(784, 10, use_interlaminar=False),
        }
        abl_out["split_fmnist"] = _run_models(
            "ablation_suite/split_fmnist",
            abl_fmnist,
            lambda m, _s, _n, cb: protocols.eval_split_class_il(
                m, Xf_tr, yf_tr, Xf_te, yf_te, num_tasks=5, classes_per_task=2,
                epochs_per_task=ep_split, batch_size=128, lr=2e-3, device=device, progress_cb=cb,
            ),
            split_keys,
            seeds,
            device,
            total_steps=5,
            unit="task",
            metric_name="task_acc",
            is_percent=True,
        )
        abl_c100 = {
            "SDAS_Full": lambda: _make_sdas(512, 100),
            "SDAS_wo_TP": lambda: _make_sdas(512, 100, use_tp_readout=False),
            "SDAS_wo_Mod": lambda: _make_sdas(512, 100, use_modulation=False),
            "SDAS_wo_Cons": lambda: _make_sdas(512, 100, alpha=0.0),
            "SDAS_wo_InterLam": lambda: _make_sdas(512, 100, use_interlaminar=False),
        }
        abl_out["split_cifar100"] = _run_models(
            "ablation_suite/split_cifar100",
            abl_c100,
            lambda m, _s, _n, cb: protocols.eval_split_class_il(
                m, Z_tr, y_tr, Z_te, y_te, num_tasks=10, classes_per_task=10,
                epochs_per_task=ep_split, batch_size=128, lr=2e-3, device=device, progress_cb=cb,
            ),
            split_keys,
            seeds,
            device,
            total_steps=10,
            unit="task",
            metric_name="task_acc",
            is_percent=True,
        )
        results["suites"]["ablation_suite"] = abl_out

    # 4. Split 20 Newsgroups (5 x 4, 3D sequences)
    if "nlp_20ng" in args.suites:
        Xn_tr, yn_tr, Xn_te, yn_te = datasets.load_20newsgroups_sequences(args.data_dir, device=device)
        sdas_nlp = lambda: _make_sdas(128, 20)
        h_nlp, _ = _param_matched_h(sdas_nlp, 128, 20, num_layers=2)
        factories = {
            "StandardTransformer": lambda: StandardTransformer(128, 256, 20, num_layers=2, num_heads=4),
            "NeuronAstrocyte(PNAS2023)": lambda: NeuronAstrocyteTransformer(128, 20, num_layers=2, num_heads=4),
            "DenseMLP(Pool)": lambda: MeanPoolWrapper(DenseMLP(128, h_nlp, 20, num_layers=2)),
            "DenseMLP_TP(Pool)": lambda: MeanPoolWrapper(DenseMLPWithTP(128, h_nlp, 20, num_layers=2, tau=SDAS_TAU)),
            "OnlineEWC(Pool)": lambda: OnlineEWC(MeanPoolWrapper(DenseMLP(128, h_nlp, 20, num_layers=2)), ewc_lambda=250.0),
            "ACIL(Pool,1024)": lambda: MeanPoolWrapper(ACIL(128, 20, d_proj=1024)),
            "SDAS_Full(Pool)": lambda: MeanPoolWrapper(sdas_nlp()),
        }
        results["suites"]["nlp_20ng"] = _run_models(
            "nlp_20ng (5x4)",
            factories,
            lambda m, _s, _n, cb: protocols.eval_split_class_il(
                m, Xn_tr, yn_tr, Xn_te, yn_te, num_tasks=5, classes_per_task=4,
                epochs_per_task=ep_split, batch_size=128, lr=2e-3, device=device, progress_cb=cb,
            ),
            split_keys,
            seeds,
            device,
            total_steps=5,
            unit="task",
            metric_name="task_acc",
            is_percent=True,
        )

    # 5. Split PTB-XL 12-Lead Clinical ECG (5 x 2, zero patient leakage)
    if "biosignal_ptbxl" in args.suites:
        Xp_tr, yp_tr, Xp_te, yp_te = datasets.load_ptbxl_ecg(args.data_dir, device=device)
        sdas_ecg = lambda: _make_sdas(12 * 125, 10)
        h_ecg, _ = _param_matched_h(sdas_ecg, 12 * 125, 10, num_layers=2)
        factories = {
            "ResNet1D(12-lead)": lambda: ResNet1D(12, 128, 10),
            "DenseMLP(Flat)": lambda: FlattenWrapper(DenseMLP(12 * 125, h_ecg, 10, num_layers=2)),
            "DenseMLP_TP(Flat)": lambda: FlattenWrapper(DenseMLPWithTP(12 * 125, h_ecg, 10, num_layers=2, tau=SDAS_TAU)),
            "OnlineEWC(Flat)": lambda: OnlineEWC(FlattenWrapper(DenseMLP(12 * 125, h_ecg, 10, num_layers=2)), ewc_lambda=250.0),
            "DER(Flat)": lambda: DER(FlattenWrapper(DenseMLP(12 * 125, h_ecg, 10, num_layers=2))),
            "ACIL(Flat,1024)": lambda: FlattenWrapper(ACIL(12 * 125, 10, d_proj=1024)),
            "SDAS_Full": sdas_ecg,
        }
        results["suites"]["biosignal_ptbxl"] = _run_models(
            "biosignal_ptbxl (5x2, 12-lead ECG)",
            factories,
            lambda m, _s, _n, cb: protocols.eval_split_class_il(
                m, Xp_tr, yp_tr, Xp_te, yp_te, num_tasks=5, classes_per_task=2,
                epochs_per_task=ep_split, batch_size=128, lr=2e-3, device=device, progress_cb=cb,
            ),
            split_keys,
            seeds,
            device,
            total_steps=5,
            unit="task",
            metric_name="task_acc",
            is_percent=True,
        )

    # 9. Stage 5 Bio Validation (Rupprecht 2024 — auto-downloads 14 TIFFs if missing)
    if "bio_rupprecht2024" in args.suites:
        _log_suite_header("bio_rupprecht2024 | Stage 5 Real 2-Photon Bio Validation")
        bio_dir = Path(args.data_dir) / "rupprecht2024"
        if not bio_dir.is_dir() or not list(bio_dir.glob("*.tif")):
            datasets.download_rupprecht2024_recordings(str(bio_dir))
        bio_res = run_rupprecht2024_validation(data_dir=str(bio_dir), max_files=(2 if args.mode == "smoke" else None))
        results["suites"]["bio_rupprecht2024"] = {k: v for k, v in bio_res.items() if k != "recordings"}
        summary_msg = (
            f"Recordings: {bio_res['num_recordings']} | "
            f"Intact (a=25): {bio_res['locked_frac_intact_mean']*100:.1f}% vs "
            f"IP3R2-KO (a=2.5): {bio_res['locked_frac_ko4_mean']*100:.1f}% "
            f"(p = {bio_res['p_ko4_vs_intact']:.2e})"
        )
        if _CONSOLE is not None:
            _CONSOLE.print(Panel.fit(summary_msg, title="[bold green]Stage 5 Bio Validation[/bold green]"))
        else:
            print(f"\n=== [bio_rupprecht2024] {summary_msg} ===", flush=True)

    out_json = _merge_and_save_results(Path(args.out_dir), args.mode, results)
    if _CONSOLE is not None:
        _CONSOLE.print(f"\n[bold green]Saved & merged SDAS results -> {out_json}[/bold green]")
    else:
        print(f"\nSaved & merged SDAS results to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
