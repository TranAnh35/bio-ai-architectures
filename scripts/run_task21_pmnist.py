"""Task 21 Runner: Permuted Row-Sequential MNIST (`~130k` params, 3 Hidden Layers, 5 Seeds).

Runs the anti-cherry-picking non-biological stress test on Colab Pro Tesla T4 (or local GPU/CPU),
comparing 3-hidden-layer `TDANCore` (Single Universal Default `ADR-010`) and its ablations against
parameter-matched (`<= 5%`) `DenseMLP`, `EPropRSNN`, and `SmallGRU` (BPTT).

Saves standardized outputs (`manifest.json`, `telemetry.jsonl`, `summary.md`, `best_weights/*.pt`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.tdan.baselines.scaled_models import (  # noqa: E402
    ScaledDenseMLP,
    ScaledEPropRSNN,
    ScaledGRU,
    match_scaled_width,
)
from src.tdan.core import TDANCore  # noqa: E402
from src.tdan.pmnist_benchmark import (  # noqa: E402
    PMNISTDataset,
    compute_multiclass_acc_f1,
    load_pmnist_dataset,
    train_eval_tdan_pmnist,
)


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT_DIR)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _paired_ttest_p(a: List[float], b: List[float]) -> float:
    n = len(a)
    if n < 2:
        return 1.0
    diffs = [x - y for x, y in zip(a, b)]
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
    if var_d <= 1e-18:
        return 1.0 if abs(mean_d) <= 1e-12 else 0.0
    t_stat = abs(mean_d) / math.sqrt(var_d / n)
    try:
        from scipy import stats  # type: ignore

        return float(stats.t.sf(t_stat, df=n - 1) * 2.0)
    except Exception:
        return float(math.erfc(t_stat / math.sqrt(2.0)))


def _train_eval_mlp(
    ds: PMNISTDataset,
    d_hidden: int,
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
    save_path: str,
) -> Dict[str, object]:
    model = ScaledDenseMLP(28, d_hidden, 10, lr=1e-3, seed=seed).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        base_alloc = torch.cuda.memory_allocated(device)
        base_res = torch.cuda.memory_reserved(device)
    else:
        base_alloc = base_res = 0

    best_val = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    step_ms: List[float] = []
    n_train = int(ds.train_x.shape[0])

    for ep in range(epochs):
        g = torch.Generator().manual_seed(seed * 1000 + ep)
        perm = torch.randperm(n_train, generator=g)
        for s in range(0, n_train - batch_size + 1, batch_size):
            idx = perm[s : s + batch_size]
            xb = ds.train_x[idx].to(device)
            yb = ds.train_y[idx].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            model.opt.zero_grad(set_to_none=True)
            logits = model(xb[:, 14:, :].reshape(-1, 28)).reshape(batch_size, 14, 10).mean(dim=1)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            model.opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if ep == 0 and len(step_ms) < 50:
                step_ms.append((time.perf_counter() - t0) * 1000.0 / 28.0)

        with torch.no_grad():
            preds = []
            for s in range(0, int(ds.val_x.shape[0]), 256):
                xb = ds.val_x[s : s + 256].to(device)
                bsz = xb.shape[0]
                logits = model(xb[:, 14:, :].reshape(-1, 28)).reshape(bsz, 14, 10).mean(dim=1)
                preds.append(logits.argmax(dim=-1))
            val_acc, _ = compute_multiclass_acc_f1(torch.cat(preds), ds.val_y.to(device), 10)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    dalloc = float(max(0, torch.cuda.max_memory_allocated(device) - base_alloc)) / (1024.0 ** 2) if device.type == "cuda" else 0.0
    dres = float(max(0, torch.cuda.max_memory_reserved(device) - base_res)) / (1024.0 ** 2) if device.type == "cuda" else 0.0
    if best_state is not None:
        model.load_state_dict(best_state)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(best_state, save_path)

    with torch.no_grad():
        preds = []
        for s in range(0, int(ds.test_x.shape[0]), 256):
            xb = ds.test_x[s : s + 256].to(device)
            bsz = xb.shape[0]
            logits = model(xb[:, 14:, :].reshape(-1, 28)).reshape(bsz, 14, 10).mean(dim=1)
            preds.append(logits.argmax(dim=-1))
        test_acc, test_f1 = compute_multiclass_acc_f1(torch.cat(preds), ds.test_y.to(device), 10)

    return {
        "model": "DenseMLP",
        "params": model.count_learnable_params(),
        "val_acc": best_val,
        "test_acc": test_acc,
        "macro_f1": test_f1,
        "wall_ms_per_step": sum(step_ms) / max(1, len(step_ms)),
        "dalloc_mb": dalloc,
        "dres_mb": dres,
    }


def _train_eval_gru(
    ds: PMNISTDataset,
    d_hidden: int,
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
    save_path: str,
) -> Dict[str, object]:
    model = ScaledGRU(28, d_hidden, 10, lr=1e-3, seed=seed).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        base_alloc = torch.cuda.memory_allocated(device)
        base_res = torch.cuda.memory_reserved(device)
    else:
        base_alloc = base_res = 0

    best_val = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    step_ms: List[float] = []
    n_train = int(ds.train_x.shape[0])

    for ep in range(epochs):
        g = torch.Generator().manual_seed(seed * 1000 + ep)
        perm = torch.randperm(n_train, generator=g)
        for s in range(0, n_train - batch_size + 1, batch_size):
            idx = perm[s : s + batch_size]
            xb = ds.train_x[idx].to(device)
            yb = ds.train_y[idx].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            model.opt.zero_grad(set_to_none=True)
            out_seq, _ = model(xb)
            logits = out_seq[:, 14:, :].mean(dim=1)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            model.opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if ep == 0 and len(step_ms) < 50:
                step_ms.append((time.perf_counter() - t0) * 1000.0 / 28.0)

        with torch.no_grad():
            preds = []
            for s in range(0, int(ds.val_x.shape[0]), 256):
                xb = ds.val_x[s : s + 256].to(device)
                out_seq, _ = model(xb)
                preds.append(out_seq[:, 14:, :].mean(dim=1).argmax(dim=-1))
            val_acc, _ = compute_multiclass_acc_f1(torch.cat(preds), ds.val_y.to(device), 10)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    dalloc = float(max(0, torch.cuda.max_memory_allocated(device) - base_alloc)) / (1024.0 ** 2) if device.type == "cuda" else 0.0
    dres = float(max(0, torch.cuda.max_memory_reserved(device) - base_res)) / (1024.0 ** 2) if device.type == "cuda" else 0.0
    if best_state is not None:
        model.load_state_dict(best_state)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(best_state, save_path)

    with torch.no_grad():
        preds = []
        for s in range(0, int(ds.test_x.shape[0]), 256):
            xb = ds.test_x[s : s + 256].to(device)
            out_seq, _ = model(xb)
            preds.append(out_seq[:, 14:, :].mean(dim=1).argmax(dim=-1))
        test_acc, test_f1 = compute_multiclass_acc_f1(torch.cat(preds), ds.test_y.to(device), 10)

    return {
        "model": "SmallGRU",
        "params": model.count_learnable_params(),
        "val_acc": best_val,
        "test_acc": test_acc,
        "macro_f1": test_f1,
        "wall_ms_per_step": sum(step_ms) / max(1, len(step_ms)),
        "dalloc_mb": dalloc,
        "dres_mb": dres,
    }


def _train_eval_eprop(
    ds: PMNISTDataset,
    d_hidden: int,
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
    save_path: str,
) -> Dict[str, object]:
    model = ScaledEPropRSNN(28, d_hidden, 10, lr=1.5e-2, seed=seed).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        base_alloc = torch.cuda.memory_allocated(device)
        base_res = torch.cuda.memory_reserved(device)
    else:
        base_alloc = base_res = 0

    best_val = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    step_ms: List[float] = []
    n_train = int(ds.train_x.shape[0])

    for ep in range(epochs):
        g = torch.Generator().manual_seed(seed * 1000 + ep)
        perm = torch.randperm(n_train, generator=g)
        for s in range(0, n_train - batch_size + 1, batch_size):
            idx = perm[s : s + batch_size]
            xb = ds.train_x[idx].to(device)
            yb = ds.train_y[idx].to(device)
            y_oh = F.one_hot(yb, num_classes=10).float()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            model.reset_state(batch_size=batch_size)
            for t in range(28):
                if t < 14:
                    model.forward_step(xb[:, t, :])
                else:
                    model.learn_step(xb[:, t, :], y_oh)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if ep == 0 and len(step_ms) < 50:
                step_ms.append((time.perf_counter() - t0) * 1000.0 / 28.0)

        with torch.no_grad():
            preds = []
            for s in range(0, int(ds.val_x.shape[0]), 256):
                xb = ds.val_x[s : s + 256].to(device)
                bsz = xb.shape[0]
                model.reset_state(batch_size=bsz)
                out_acc = torch.zeros(bsz, 10, device=device)
                for t in range(28):
                    logits_t, _ = model.forward_step(xb[:, t, :])
                    if t >= 14:
                        out_acc = out_acc + logits_t
                preds.append(out_acc.argmax(dim=-1))
            val_acc, _ = compute_multiclass_acc_f1(torch.cat(preds), ds.val_y.to(device), 10)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    dalloc = float(max(0, torch.cuda.max_memory_allocated(device) - base_alloc)) / (1024.0 ** 2) if device.type == "cuda" else 0.0
    dres = float(max(0, torch.cuda.max_memory_reserved(device) - base_res)) / (1024.0 ** 2) if device.type == "cuda" else 0.0
    if best_state is not None:
        model.load_state_dict(best_state)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(best_state, save_path)

    with torch.no_grad():
        preds = []
        for s in range(0, int(ds.test_x.shape[0]), 256):
            xb = ds.test_x[s : s + 256].to(device)
            bsz = xb.shape[0]
            model.reset_state(batch_size=bsz)
            out_acc = torch.zeros(bsz, 10, device=device)
            for t in range(28):
                logits_t, _ = model.forward_step(xb[:, t, :])
                if t >= 14:
                    out_acc = out_acc + logits_t
            preds.append(out_acc.argmax(dim=-1))
        test_acc, test_f1 = compute_multiclass_acc_f1(torch.cat(preds), ds.test_y.to(device), 10)

    return {
        "model": "EPropRSNN",
        "params": model.count_learnable_params(),
        "val_acc": best_val,
        "test_acc": test_acc,
        "macro_f1": test_f1,
        "wall_ms_per_step": sum(step_ms) / max(1, len(step_ms)),
        "dalloc_mb": dalloc,
        "dres_mb": dres,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 21: Permuted Row-Sequential MNIST (~130k, 3 hidden layers)")
    parser.add_argument("--data-dir", type=str, default="data/mnist")
    parser.add_argument("--output-dir", "--out_dir", dest="output_dir", type=str, default="outputs/task21_pmnist_130k")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    bw_dir = os.path.join(args.output_dir, "best_weights")
    os.makedirs(bw_dir, exist_ok=True)
    telemetry_path = os.path.join(args.output_dir, "telemetry.jsonl")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dims = (28, 160, 128, 96, 10)
    dims_wo_dend = (28, 336, 268, 200, 10)
    target_params = TDANCore(dims=dims, seed=0).count_learnable_params()
    w_mlp = match_scaled_width(target_params, lambda w: ScaledDenseMLP(28, w, 10), max_w=8192)
    w_gru = match_scaled_width(target_params, lambda w: ScaledGRU(28, w, 10))
    w_eprop = match_scaled_width(target_params, lambda w: ScaledEPropRSNN(28, w, 10))

    print(f"[Task 21] Device={dev}, TargetParams={target_params}, widths=(MLP:{w_mlp}, GRU:{w_gru}, EProp:{w_eprop})", flush=True)
    ds = load_pmnist_dataset(args.data_dir)
    print(f"[Task 21] Loaded Permuted Row-Sequential MNIST: Train={len(ds.train_x)} Val={len(ds.val_x)} Test={len(ds.test_x)}", flush=True)

    models_order = [
        "TDANCore_Full",
        "TDANCore_wo_EvalCa",
        "TDANCore_wo_ExcitableCa",
        "TDANCore_wo_Dendrite",
        "DenseMLP",
        "EPropRSNN",
        "SmallGRU",
    ]
    all_runs: Dict[str, List[Dict[str, object]]] = {m: [] for m in models_order}

    for seed in range(args.seeds):
        for abl, mname, m_dims in [
            ("none", "TDANCore_Full", dims),
            ("wo_eval_ca", "TDANCore_wo_EvalCa", dims),
            ("wo_excitable_ca", "TDANCore_wo_ExcitableCa", dims),
            ("wo_dendrite", "TDANCore_wo_Dendrite", dims_wo_dend),
        ]:
            res = train_eval_tdan_pmnist(
                ds,
                dims=m_dims,
                ablation=abl,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                device=dev,
                save_best_path=os.path.join(bw_dir, f"{mname}_seed{seed}.pt"),
            )
            res["seed"] = seed
            all_runs[mname].append(res)
            with open(telemetry_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(res) + "\n")
            print(f"  [seed {seed}] {mname}: acc={res['test_acc']:.4f} f1={res['macro_f1']:.4f} ms={res['wall_ms_per_step']:.3f} kp={res['kp_cos_layers']}", flush=True)

        for mname, fn, w in [
            ("DenseMLP", _train_eval_mlp, w_mlp),
            ("EPropRSNN", _train_eval_eprop, w_eprop),
            ("SmallGRU", _train_eval_gru, w_gru),
        ]:
            res = fn(ds, w, seed, args.epochs, args.batch_size, dev, os.path.join(bw_dir, f"{mname}_seed{seed}.pt"))
            res["seed"] = seed
            all_runs[mname].append(res)
            with open(telemetry_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(res) + "\n")
            print(f"  [seed {seed}] {mname}: acc={res['test_acc']:.4f} f1={res['macro_f1']:.4f} ms={res['wall_ms_per_step']:.3f}", flush=True)

    def _agg(vals: List[float]) -> Tuple[float, float]:
        mean = sum(vals) / len(vals)
        std = math.sqrt(sum((v - mean) ** 2 for v in vals) / max(1, len(vals) - 1)) if len(vals) > 1 else 0.0
        return mean, std

    full_accs = [float(r["test_acc"]) for r in all_runs["TDANCore_Full"]]
    summary_rows: Dict[str, Dict[str, object]] = {}
    md_lines = [
        "# Task 21 — Permuted Row-Sequential MNIST (`~130k`, 3 Hidden Layers, 5 Seeds)",
        "",
        f"- **Git SHA:** `{_git_sha()}` | **Device:** `{torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}`",
        f"- **Dataset:** `Train {len(ds.train_x)} / Val {len(ds.val_x)} / Test {len(ds.test_x)}`, `T=28, D=28`, `perm_seed={ds.perm_seed}`",
        f"- **TDANCore Architecture:** `dims={dims}` (3 hidden layers, Single Universal Default `ADR-010`: `lr=0.02, K=4, A=6`)",
        "",
        "| Model | Params | Test Acc (mean±std) | Macro-F1 (mean±std) | Wall ms/step | dAlloc MB | dRes MB | p vs Full |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in models_order:
        runs = all_runs[m]
        accs = [float(r["test_acc"]) for r in runs]
        f1s = [float(r["macro_f1"]) for r in runs]
        ms_vals = [float(r["wall_ms_per_step"]) for r in runs]
        da_vals = [float(r["dalloc_mb"]) for r in runs]
        dr_vals = [float(r["dres_mb"]) for r in runs]
        acc_m, acc_s = _agg(accs)
        f1_m, f1_s = _agg(f1s)
        ms_m, _ = _agg(ms_vals)
        da_m, _ = _agg(da_vals)
        dr_m, _ = _agg(dr_vals)
        p_val = 1.0 if m == "TDANCore_Full" else _paired_ttest_p(full_accs, accs)
        params = int(runs[0]["params"])
        summary_rows[m] = {
            "params": params,
            "test_acc_mean": acc_m,
            "test_acc_std": acc_s,
            "macro_f1_mean": f1_m,
            "macro_f1_std": f1_s,
            "wall_ms_per_step": ms_m,
            "dalloc_mb": da_m,
            "dres_mb": dr_m,
            "p_vs_full": p_val,
        }
        p_str = "—" if m == "TDANCore_Full" else f"{p_val:.4f}"
        md_lines.append(
            f"| `{m}` | {params:,} | `{acc_m:.4f} ± {acc_s:.4f}` | `{f1_m:.4f} ± {f1_s:.4f}` | {ms_m:.3f} | {da_m:.1f} | {dr_m:.1f} | {p_str} |"
        )

    kp_mean = [
        sum(float(r["kp_cos_layers"][i]) for r in all_runs["TDANCore_Full"]) / len(all_runs["TDANCore_Full"])  # type: ignore[index]
        for i in range(4)
    ]
    md_lines.extend([
        "",
        f"- **TDANCore_Full Kolen-Pollack Layer Cosine Alignment (L0..L3):** `{[round(v, 4) for v in kp_mean]}`",
    ])

    with open(os.path.join(args.output_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    manifest = {
        "task": "task21_pmnist_130k",
        "git_sha": _git_sha(),
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "dims": list(dims),
        "seeds": args.seeds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "summary": summary_rows,
        "kp_cos_layers_mean": kp_mean,
    }
    with open(os.path.join(args.output_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[Task 21] DONE -> {args.output_dir}")


if __name__ == "__main__":
    main()
