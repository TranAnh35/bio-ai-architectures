"""Task 20 Arena #1 Runner — SHD (Spiking Heidelberg Digits, 700 Sparse Channels, ~109k Params).

Runs 5-seed parameter-matched (`<= 5%`) Pareto benchmarks on Google Colab Pro T4 (16 GB VRAM)
comparing `TDANCore` (Single Universal Default `ADR-010` + 7 Triton kernels) against matched
ablations (`wo_EvalCa`, `wo_ExcitableCa`, `wo_Dendrite`) and non-strawman baselines (`EPropRSNN`,
`SmallGRU_BPTT`, `DenseMLP`), saving timestamped `best_weights/`, `checkpoints/`, `telemetry.jsonl`,
`manifest.json`, and `summary.md` per `.agents/skills/colab-t4-experiment/SKILL.md`.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tdan.baselines.scaled_models import (  # noqa: E402
    ScaledDenseMLP,
    ScaledEPropRSNN,
    ScaledGRU,
    build_matched_scaled_baselines,
)
from src.tdan.benchmarks import welch_t_pvalue  # noqa: E402
from src.tdan.bio_validation import paired_t_pvalue  # noqa: E402
from src.tdan.continual_and_ecg import macro_f1_score  # noqa: E402
from src.tdan.core import TDANCore, TDANCoreGraphRunner  # noqa: E402
from src.tdan.shd_benchmark import (  # noqa: E402
    SHD_DEFAULT_STEPS,
    SHD_NUM_CHANNELS,
    SHD_NUM_CLASSES,
    build_shd_tdan_variants,
    load_shd_dataset,
    make_synthetic_shd_dataset,
    tdan_core_flops_and_synops,
)
from src.tdan.triton_kernels import TRITON_AVAILABLE  # noqa: E402


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "unknown"


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    n = float(len(vals))
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    if len(vals) == 1:
        return m, 0.0
    return m, math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1.0))


def _reset_vram(dev: torch.device) -> Tuple[int, int]:
    if dev.type != "cuda":
        return 0, 0
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    base_alloc = int(torch.cuda.memory_allocated(dev))
    base_res = int(torch.cuda.memory_reserved(dev))
    torch.cuda.reset_peak_memory_stats(dev)
    return base_alloc, base_res


def _measure_vram_mb(dev: torch.device, base_alloc: int, base_res: int) -> Tuple[float, float]:
    if dev.type != "cuda":
        return 0.0, 0.0
    torch.cuda.synchronize(dev)
    da = max(0, int(torch.cuda.max_memory_allocated(dev)) - base_alloc) / (1024.0 * 1024.0)
    dr = max(0, int(torch.cuda.max_memory_reserved(dev)) - base_res) / (1024.0 * 1024.0)
    return da, dr


def _save_best_checkpoint(
    out_dir: Path,
    model_name: str,
    seed: int,
    state_dict: Dict[str, Any],
    best_epoch: int,
    val_metric: float,
    commit_sha: str,
) -> None:
    bw_dir = out_dir / "best_weights"
    bw_dir.mkdir(parents=True, exist_ok=True)
    pt_path = bw_dir / f"{model_name}_seed{seed}_best.pt"
    meta_path = bw_dir / f"{model_name}_seed{seed}_best_meta.json"
    torch.save(state_dict, str(pt_path))
    meta = {
        "model": model_name,
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "val_metric": float(val_metric),
        "val_metric_name": "val_accuracy",
        "commit_sha": commit_sha,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


@torch.no_grad()
def _eval_tdan_shd(
    net: TDANCore,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    batch_size: int,
    dev: torch.device,
    force_wo_eval_ca: bool = False,
) -> Dict[str, float]:
    saved_ab = [lyr.ablation for lyr in net.layers]
    if force_wo_eval_ca:
        for lyr in net.layers:
            lyr.ablation = "wo_eval_ca"

    net.eval()
    n_samples, t_len, _ = x_all.shape
    t_readout_start = t_len // 2
    preds_list: List[torch.Tensor] = []
    dorm_acc = 0.0
    dorm_cnt = 0
    ca_acc = 0.0
    r_acc = 0.0
    state_cnt = 0

    for s0 in range(0, n_samples, batch_size):
        s1 = min(n_samples, s0 + batch_size)
        xb = x_all[s0:s1].to(dev, non_blocking=True)
        bsz = int(xb.shape[0])
        net.reset_state(batch_size=bsz, reset_traces=False, device=dev, dtype=xb.dtype)
        prob_sum = torch.zeros((bsz, SHD_NUM_CLASSES), device=dev, dtype=xb.dtype)
        for t in range(t_len):
            out_t, sts_t = net.forward_step(xb[:, t, :], update_astrocytes=True)
            if t >= t_readout_start:
                prob_sum.add_(out_t)
            if s0 == 0 and t == t_len - 1:
                dc = sum(float((st.d_prime.abs().mean(dim=0) < 0.05).float().sum()) for st in sts_t)
                bt = sum(float(st.d_prime.shape[1] * st.d_prime.shape[2]) for st in sts_t)
                dorm_acc += dc / max(1.0, bt)
                dorm_cnt += 1
                ca_acc += sum(float(lyr.astrocyte.ca.mean()) for lyr in net.layers) / float(len(net.layers))
                r_acc += sum(float(lyr.astrocyte.ref.mean()) for lyr in net.layers) / float(len(net.layers))
                state_cnt += 1
        preds_list.append(prob_sum.argmax(dim=-1).cpu())

    if force_wo_eval_ca:
        for lyr, ab in zip(net.layers, saved_ab):
            lyr.ablation = ab

    preds = torch.cat(preds_list, dim=0)
    acc = float((preds == y_all).float().mean())
    mf1 = macro_f1_score(y_all, preds, num_classes=SHD_NUM_CLASSES)
    return {
        "accuracy": acc,
        "macro_f1": mf1,
        "dormant_ratio": dorm_acc / float(max(1, dorm_cnt)),
        "ca_mean": ca_acc / float(max(1, state_cnt)),
        "r_mean": r_acc / float(max(1, state_cnt)),
    }


def _train_and_eval_tdan_variant(
    name: str,
    net: TDANCore,
    ds: Dict[str, Any],
    seed: int,
    epochs: int,
    batch_size: int,
    dev: torch.device,
    out_dir: Path,
    save_best_weights: bool,
    commit_sha: str,
    telemetry_fp: Any,
) -> Dict[str, Any]:
    base_alloc, base_res = _reset_vram(dev)
    net = net.to(dev)
    n_params = net.count_learnable_params()
    flops_step, synops_step = tdan_core_flops_and_synops(net)
    runner = TDANCoreGraphRunner(net, use_cuda_graph=(dev.type == "cuda"), warmup_steps=2)

    tr_x: torch.Tensor = ds["train_x"]
    tr_y: torch.Tensor = ds["train_y"]
    va_x: torch.Tensor = ds["val_x"]
    va_y: torch.Tensor = ds["val_y"]
    te_x: torch.Tensor = ds["test_x"]
    te_y: torch.Tensor = ds["test_y"]

    n_tr, t_len, _ = tr_x.shape
    chunk_len = 10 if (t_len % 10 == 0) else (5 if t_len % 5 == 0 else 1)
    t_sup_start = t_len // 2

    gen = torch.Generator().manual_seed(seed * 101 + 7)
    best_val = -1.0
    best_epoch = 0
    best_state: Dict[str, Any] = {}

    total_train_steps = 0
    t_train_ms = 0.0

    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_tr, generator=gen)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        for s0 in range(0, n_tr, batch_size):
            idx_b = perm[s0 : s0 + batch_size]
            bsz = int(idx_b.shape[0])
            if bsz < batch_size and n_tr >= batch_size:
                # Keep static batch size for single CUDA Graph capture (no tail recapture churn)
                continue
            xb = tr_x[idx_b].to(dev, non_blocking=True)
            yb = tr_y[idx_b].to(dev, non_blocking=True)
            y_oh = F.one_hot(yb, num_classes=SHD_NUM_CLASSES).float()
            y_seq = y_oh.unsqueeze(1).expand(bsz, t_len, SHD_NUM_CLASSES)

            net.reset_state(batch_size=bsz, reset_traces=True, device=dev, dtype=xb.dtype)
            # First half: causal forward + live astrocyte integration without premature label supervision
            for t in range(t_sup_start):
                net.forward_step(xb[:, t, :], update_astrocytes=True)
            # Second half: online 3-factor local learning (Triton + time-major chunked CUDA Graph)
            t_cur = t_sup_start
            while t_cur < t_len:
                if t_cur + chunk_len <= t_len and chunk_len > 1:
                    runner.step_train_chunk(xb[:, t_cur : t_cur + chunk_len, :], y_seq[:, t_cur : t_cur + chunk_len, :])
                    t_cur += chunk_len
                else:
                    runner.step_train(xb[:, t_cur, :], y_oh)
                    t_cur += 1
            total_train_steps += t_len

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_train_ms += (time.perf_counter() - t0) * 1000.0

        val_m = _eval_tdan_shd(net, va_x, va_y, batch_size=batch_size, dev=dev)
        rec = {
            "model": name,
            "seed": seed,
            "epoch": ep,
            "val_acc": val_m["accuracy"],
            "val_macro_f1": val_m["macro_f1"],
            "dormant_ratio": val_m["dormant_ratio"],
            "ca_mean": val_m["ca_mean"],
            "r_mean": val_m["r_mean"],
        }
        telemetry_fp.write(json.dumps(rec) + "\n")
        telemetry_fp.flush()

        if val_m["accuracy"] > best_val:
            best_val = val_m["accuracy"]
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    d_alloc, d_res = _measure_vram_mb(dev, base_alloc, base_res)
    ms_per_step = t_train_ms / float(max(1, total_train_steps))

    if save_best_weights and best_state:
        _save_best_checkpoint(out_dir, name, seed, best_state, best_epoch, best_val, commit_sha)

    net.load_state_dict(best_state, strict=True)
    test_m = _eval_tdan_shd(net, te_x, te_y, batch_size=batch_size, dev=dev, force_wo_eval_ca=False)
    out: Dict[str, Any] = {
        "model": name,
        "seed": seed,
        "params": n_params,
        "best_epoch": best_epoch,
        "val_acc": best_val,
        "test_acc": test_m["accuracy"],
        "test_macro_f1": test_m["macro_f1"],
        "dormant_ratio": test_m["dormant_ratio"],
        "ca_mean": test_m["ca_mean"],
        "r_mean": test_m["r_mean"],
        "ms_per_step": ms_per_step,
        "d_alloc_mb": d_alloc,
        "d_res_mb": d_res,
        "flops_per_step": flops_step,
        "synops_per_step": synops_step,
        "triton_active": bool(runner.backend_info()["triton_active"]),
        "capture_count": runner.capture_count,
    }
    if name == "TDANCore_Full":
        wo_eval_m = _eval_tdan_shd(net, te_x, te_y, batch_size=batch_size, dev=dev, force_wo_eval_ca=True)
        out["wo_eval_ca_test_acc"] = wo_eval_m["accuracy"]
        out["wo_eval_ca_test_macro_f1"] = wo_eval_m["macro_f1"]
    return out


@torch.no_grad()
def _eval_baseline_shd(
    name: str,
    model: nn.Module,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    batch_size: int,
    dev: torch.device,
) -> Dict[str, float]:
    model.eval()
    n_samples, t_len, _ = x_all.shape
    t_readout_start = t_len // 2
    preds_list: List[torch.Tensor] = []

    for s0 in range(0, n_samples, batch_size):
        s1 = min(n_samples, s0 + batch_size)
        xb = x_all[s0:s1].to(dev, non_blocking=True)
        bsz = int(xb.shape[0])
        if isinstance(model, ScaledGRU):
            logits_seq, _ = model(xb)
            logits_avg = logits_seq[:, t_readout_start:, :].mean(dim=1)
        elif isinstance(model, ScaledDenseMLP):
            logits_seq = model(xb.reshape(bsz * t_len, -1)).view(bsz, t_len, SHD_NUM_CLASSES)
            logits_avg = logits_seq[:, t_readout_start:, :].mean(dim=1)
        elif isinstance(model, ScaledEPropRSNN):
            model.reset_state(batch_size=bsz)
            l_sum = torch.zeros((bsz, SHD_NUM_CLASSES), device=dev, dtype=xb.dtype)
            for t in range(t_len):
                l_t, _ = model.forward_step(xb[:, t, :])
                if t >= t_readout_start:
                    l_sum.add_(l_t)
            logits_avg = l_sum / float(max(1, t_len - t_readout_start))
        else:
            raise TypeError(f"Unsupported baseline model: {name}")
        preds_list.append(logits_avg.argmax(dim=-1).cpu())

    preds = torch.cat(preds_list, dim=0)
    return {
        "accuracy": float((preds == y_all).float().mean()),
        "macro_f1": macro_f1_score(y_all, preds, num_classes=SHD_NUM_CLASSES),
    }


def _train_and_eval_baseline(
    name: str,
    model: nn.Module,
    ds: Dict[str, Any],
    seed: int,
    epochs: int,
    batch_size: int,
    dev: torch.device,
    out_dir: Path,
    save_best_weights: bool,
    commit_sha: str,
    telemetry_fp: Any,
) -> Dict[str, Any]:
    base_alloc, base_res = _reset_vram(dev)
    model = model.to(dev)
    n_params = int(model.count_learnable_params())  # type: ignore[operator]
    flops_step = int(model.flops_per_step())  # type: ignore[operator]
    synops_step = int(model.synops_per_step())  # type: ignore[operator]

    tr_x: torch.Tensor = ds["train_x"]
    tr_y: torch.Tensor = ds["train_y"]
    va_x: torch.Tensor = ds["val_x"]
    va_y: torch.Tensor = ds["val_y"]
    te_x: torch.Tensor = ds["test_x"]
    te_y: torch.Tensor = ds["test_y"]
    n_tr, t_len, _ = tr_x.shape
    t_sup_start = t_len // 2

    gen = torch.Generator().manual_seed(seed * 101 + 7)
    best_val = -1.0
    best_epoch = 0
    best_state: Dict[str, Any] = {}
    total_train_steps = 0
    t_train_ms = 0.0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        for s0 in range(0, n_tr, batch_size):
            idx_b = perm[s0 : s0 + batch_size]
            bsz = int(idx_b.shape[0])
            if bsz < batch_size and n_tr >= batch_size:
                continue
            xb = tr_x[idx_b].to(dev, non_blocking=True)
            yb = tr_y[idx_b].to(dev, non_blocking=True)

            if isinstance(model, ScaledGRU):
                model.opt.zero_grad(set_to_none=True)
                logits_seq, _ = model(xb)
                logits_avg = logits_seq[:, t_sup_start:, :].mean(dim=1)
                loss = F.cross_entropy(logits_avg, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                model.opt.step()
            elif isinstance(model, ScaledDenseMLP):
                model.opt.zero_grad(set_to_none=True)
                logits_seq = model(xb.reshape(bsz * t_len, -1)).view(bsz, t_len, SHD_NUM_CLASSES)
                logits_avg = logits_seq[:, t_sup_start:, :].mean(dim=1)
                loss = F.cross_entropy(logits_avg, yb)
                loss.backward()
                model.opt.step()
            elif isinstance(model, ScaledEPropRSNN):
                y_oh = F.one_hot(yb, num_classes=SHD_NUM_CLASSES).float()
                model.reset_state(batch_size=bsz)
                for t in range(t_sup_start):
                    model.forward_step(xb[:, t, :])
                for t in range(t_sup_start, t_len):
                    model.learn_step(xb[:, t, :], y_oh)
            total_train_steps += t_len

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_train_ms += (time.perf_counter() - t0) * 1000.0

        val_m = _eval_baseline_shd(name, model, va_x, va_y, batch_size=batch_size, dev=dev)
        telemetry_fp.write(
            json.dumps({"model": name, "seed": seed, "epoch": ep, "val_acc": val_m["accuracy"], "val_macro_f1": val_m["macro_f1"]})
            + "\n"
        )
        telemetry_fp.flush()

        if val_m["accuracy"] > best_val:
            best_val = val_m["accuracy"]
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    d_alloc, d_res = _measure_vram_mb(dev, base_alloc, base_res)
    ms_per_step = t_train_ms / float(max(1, total_train_steps))
    if save_best_weights and best_state:
        _save_best_checkpoint(out_dir, name, seed, best_state, best_epoch, best_val, commit_sha)

    model.load_state_dict(best_state, strict=True)
    test_m = _eval_baseline_shd(name, model, te_x, te_y, batch_size=batch_size, dev=dev)
    return {
        "model": name,
        "seed": seed,
        "params": n_params,
        "best_epoch": best_epoch,
        "val_acc": best_val,
        "test_acc": test_m["accuracy"],
        "test_macro_f1": test_m["macro_f1"],
        "dormant_ratio": 0.0,
        "ms_per_step": ms_per_step,
        "d_alloc_mb": d_alloc,
        "d_res_mb": d_res,
        "flops_per_step": flops_step,
        "synops_per_step": synops_step,
    }


def _aggregate_manifest(
    per_model_runs: Dict[str, List[Dict[str, Any]]],
    ds: Dict[str, Any],
    args: argparse.Namespace,
    gpu_name: str,
    commit_sha: str,
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    full_accs = [r["test_acc"] for r in per_model_runs.get("TDANCore_Full", [])]
    for m_name, runs in per_model_runs.items():
        if not runs:
            continue
        accs = [r["test_acc"] for r in runs]
        f1s = [r["test_macro_f1"] for r in runs]
        ms_vals = [r["ms_per_step"] for r in runs]
        da_vals = [r["d_alloc_mb"] for r in runs]
        dr_vals = [r["d_res_mb"] for r in runs]
        acc_m, acc_s = _mean_std(accs)
        f1_m, f1_s = _mean_std(f1s)
        ms_m, _ = _mean_std(ms_vals)
        da_m, _ = _mean_std(da_vals)
        dr_m, _ = _mean_std(dr_vals)
        p_paired = paired_t_pvalue(full_accs, accs) if (len(full_accs) == len(accs) and len(accs) >= 2 and m_name != "TDANCore_Full") else 1.0
        p_welch = welch_t_pvalue(full_accs, accs) if (len(full_accs) >= 2 and len(accs) >= 2 and m_name != "TDANCore_Full") else 1.0
        summary[m_name] = {
            "params": int(runs[0]["params"]),
            "n_seeds": len(runs),
            "test_acc_mean": acc_m,
            "test_acc_std": acc_s,
            "test_macro_f1_mean": f1_m,
            "test_macro_f1_std": f1_s,
            "ms_per_step_mean": ms_m,
            "d_alloc_mb_mean": da_m,
            "d_res_mb_mean": dr_m,
            "flops_per_step": int(runs[0]["flops_per_step"]),
            "synops_per_step": int(runs[0]["synops_per_step"]),
            "paired_p_vs_full": float(p_paired),
            "welch_p_vs_full": float(p_welch),
        }

    # Add matched-weight wo_EvalCa row from TDANCore_Full
    full_runs = per_model_runs.get("TDANCore_Full", [])
    if full_runs and "wo_eval_ca_test_acc" in full_runs[0]:
        wo_accs = [r["wo_eval_ca_test_acc"] for r in full_runs]
        wo_f1s = [r["wo_eval_ca_test_macro_f1"] for r in full_runs]
        am, astd = _mean_std(wo_accs)
        fm, fstd = _mean_std(wo_f1s)
        summary["TDANCore_wo_EvalCa"] = {
            "params": int(full_runs[0]["params"]),
            "n_seeds": len(full_runs),
            "test_acc_mean": am,
            "test_acc_std": astd,
            "test_macro_f1_mean": fm,
            "test_macro_f1_std": fstd,
            "ms_per_step_mean": summary["TDANCore_Full"]["ms_per_step_mean"],
            "d_alloc_mb_mean": summary["TDANCore_Full"]["d_alloc_mb_mean"],
            "d_res_mb_mean": summary["TDANCore_Full"]["d_res_mb_mean"],
            "flops_per_step": summary["TDANCore_Full"]["flops_per_step"],
            "synops_per_step": summary["TDANCore_Full"]["synops_per_step"],
            "paired_p_vs_full": float(paired_t_pvalue(full_accs, wo_accs)) if len(wo_accs) >= 2 else 1.0,
            "welch_p_vs_full": float(welch_t_pvalue(full_accs, wo_accs)) if len(wo_accs) >= 2 else 1.0,
        }

    return {
        "task": "Task 20 Arena #1 — SHD 700-Channel Sparse Spiking Digits (~109k Params)",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "commit_sha": commit_sha,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "triton_available": bool(TRITON_AVAILABLE),
        "config": {
            "seeds": list(args.seeds),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "num_steps": int(ds["num_steps"]),
            "synthetic": bool(args.synthetic),
        },
        "dataset_audit": {
            "train_samples": int(ds["train_x"].shape[0]),
            "val_samples": int(ds["val_x"].shape[0]),
            "test_samples": int(ds["test_x"].shape[0]),
            "train_speakers": ds["train_speakers"],
            "val_speakers": ds["val_speakers"],
            "speaker_overlap_train_val": int(ds["speaker_overlap_train_val"]),
            "train_sparsity": float(ds["train_sparsity"]),
            "test_sparsity": float(ds["test_sparsity"]),
        },
        "summary": summary,
        "per_model_runs": per_model_runs,
    }


def _render_summary_md(manifest: Dict[str, Any]) -> str:
    da = manifest["dataset_audit"]
    lines = [
        "# Task 20 Arena #1 — SHD 700-Ch Spiking Digits (~109k Params) Summary",
        "",
        f"- **GPU:** `{manifest['gpu_name']}` | **Triton:** `{manifest['triton_available']}` | **SHA:** `{manifest['commit_sha']}`",
        f"- **Data:** Train `{da['train_samples']}` / Val `{da['val_samples']}` / Test `{da['test_samples']}` | `speaker_overlap={da['speaker_overlap_train_val']}` | Sparsity `{da['train_sparsity']*100:.1f}%`",
        "",
        "| Model | Params | Test Acc | Test Macro-F1 | ms/step | dAlloc MB | SynOps/step | paired p vs Full |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    order = [
        "TDANCore_Full",
        "TDANCore_wo_EvalCa",
        "TDANCore_wo_ExcitableCa",
        "TDANCore_wo_Dendrite",
        "EPropRSNN",
        "SmallGRU",
        "DenseMLP",
    ]
    for k in order:
        if k not in manifest["summary"]:
            continue
        s = manifest["summary"][k]
        lines.append(
            f"| {k} | {s['params']:,} | {s['test_acc_mean']:.4f} ± {s['test_acc_std']:.4f} | "
            f"{s['test_macro_f1_mean']:.4f} ± {s['test_macro_f1_std']:.4f} | "
            f"{s['ms_per_step_mean']:.3f} | {s['d_alloc_mb_mean']:.1f} | {s['synops_per_step']:,} | {s['paired_p_vs_full']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Task 20 Arena #1: SHD 700-ch ~109k params 5-seed benchmark.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_steps", type=int, default=SHD_DEFAULT_STEPS)
    parser.add_argument("--cache_dir", type=str, default="/content/drive/MyDrive/tdan_datasets/shd")
    parser.add_argument("--out_dir", type=str, default="outputs/task20_shd")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints/progress.json inside --out_dir.")
    parser.add_argument("--save_best_weights", action="store_true", default=True)
    parser.add_argument("--synthetic", action="store_true", help="Use fast synthetic SHD dataset for CI/local testing.")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "best_weights").mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    commit_sha = _git_short_sha()
    print(f"[Task 20 SHD] Device={dev} ({gpu_name}) | triton={TRITON_AVAILABLE} | sha={commit_sha}", flush=True)

    if args.synthetic:
        ds = make_synthetic_shd_dataset(n_train=64, n_val=24, n_test=32, num_steps=min(20, int(args.num_steps)), seed=0)
    else:
        ds = load_shd_dataset(cache_dir=args.cache_dir, num_steps=int(args.num_steps))
    print(
        f"[Task 20 SHD] Train={ds['train_x'].shape[0]}, Val={ds['val_x'].shape[0]}, Test={ds['test_x'].shape[0]} "
        f"| speaker_overlap={ds['speaker_overlap_train_val']} | sparsity={ds['train_sparsity']*100:.1f}%",
        flush=True,
    )

    progress_path = out_dir / "checkpoints" / "progress.json"
    if args.resume and progress_path.is_file():
        per_model_runs: Dict[str, List[Dict[str, Any]]] = json.loads(progress_path.read_text(encoding="utf-8"))
    else:
        per_model_runs = {}

    model_names = ["TDANCore_Full", "TDANCore_wo_ExcitableCa", "TDANCore_wo_Dendrite", "EPropRSNN", "SmallGRU", "DenseMLP"]
    for mn in model_names:
        per_model_runs.setdefault(mn, [])

    telemetry_path = out_dir / "telemetry.jsonl"
    with telemetry_path.open("a" if args.resume else "w", encoding="utf-8") as tel_fp:
        for seed in args.seeds:
            tdan_variants = build_shd_tdan_variants(seed=seed)
            target_params = tdan_variants["TDANCore_Full"].count_learnable_params()
            baselines = build_matched_scaled_baselines(
                d_in=SHD_NUM_CHANNELS,
                d_out=SHD_NUM_CLASSES,
                target_params=target_params,
                seed=seed,
                lr_adam=1e-3,
                lr_eprop=1.5e-2,
            )

            for m_name in model_names:
                done_seeds = {int(r["seed"]) for r in per_model_runs[m_name]}
                if int(seed) in done_seeds:
                    print(f"  [RESUME SKIP] {m_name} seed={seed}", flush=True)
                    continue

                if m_name in tdan_variants:
                    res = _train_and_eval_tdan_variant(
                        m_name,
                        tdan_variants[m_name],
                        ds,
                        seed=int(seed),
                        epochs=int(args.epochs),
                        batch_size=int(args.batch_size),
                        dev=dev,
                        out_dir=out_dir,
                        save_best_weights=bool(args.save_best_weights),
                        commit_sha=commit_sha,
                        telemetry_fp=tel_fp,
                    )
                else:
                    res = _train_and_eval_baseline(
                        m_name,
                        baselines[m_name],
                        ds,
                        seed=int(seed),
                        epochs=int(args.epochs),
                        batch_size=int(args.batch_size),
                        dev=dev,
                        out_dir=out_dir,
                        save_best_weights=bool(args.save_best_weights),
                        commit_sha=commit_sha,
                        telemetry_fp=tel_fp,
                    )
                per_model_runs[m_name].append(res)
                progress_path.write_text(json.dumps(per_model_runs, indent=2), encoding="utf-8")
                extra = f" | wo_EvalCa={res['wo_eval_ca_test_acc']:.4f}" if "wo_eval_ca_test_acc" in res else ""
                print(
                    f"  [DONE] {m_name:24s} seed={seed} | params={res['params']:,} | "
                    f"val={res['val_acc']:.4f} | test_acc={res['test_acc']:.4f} | F1={res['test_macro_f1']:.4f} | "
                    f"{res['ms_per_step']:.3f}ms | dAlloc={res['d_alloc_mb']:.1f}MB{extra}",
                    flush=True,
                )

    manifest = _aggregate_manifest(per_model_runs, ds, args, gpu_name, commit_sha)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summary_md = _render_summary_md(manifest)
    (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    print("\n" + summary_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
