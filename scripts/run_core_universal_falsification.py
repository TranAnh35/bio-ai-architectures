"""Single Universal Default Cross-Domain Falsification for Minimal `TDANCore` (`src/tdan/core.py`).

Tests ONE SINGLE UNIVERSAL DEFAULT configuration (`lr=0.02, num_branches=4, num_astrocytes=6` —
ZERO per-dataset biological constant tuning, ZERO `W_mod`, ZERO `MEGF10`, ZERO `micro` 3rd state!)
across 3 distinct real-world arenas on RTX 3050 CUDA GPU:
  1. Sleep-EDF-20 Part A (`SC414..SC419`, 5 seeds):
     - `TDANCore_Slim` (`H=48`, 5,937 params — nearly 2x smaller than `tdan-phase3`!)
     - `TDANCore_Matched` (`H=80`, 9,985 params — param-matched to `tdan-phase3` 10,761!)
     - Matched-weight `wo_EvalCa` & universal `wo_ExcitableCa` (6-scale linear EMA) controls
  2. Sleep-EDF-20 Part B Continual 4-Block Spectral-Shift (`19` subjects, 0 replay, 5 seeds)
  3. PTB-XL 12-Lead Clinical ECG (`2,675` records, 5 seeds) — IDENTICAL universal default!

Saves complete manifest to `outputs/core_universal_falsification.json`.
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tdan.benchmarks import welch_t_pvalue  # noqa: E402
from src.tdan.bio_validation import paired_t_pvalue  # noqa: E402
from src.tdan.continual_and_ecg import (  # noqa: E402
    _build_online_patient_index_blocks,
    _make_one_hot_targets,
    load_ptbxl_streaming_cohort,
    macro_f1_score,
)
from src.tdan.core import TDANCore, TDANCoreGraphRunner  # noqa: E402
from src.tdan.sleep_staging import (  # noqa: E402
    SLEEP_STAGES,
    _pack_nights_tensor,
    load_sleep_edf_cohort,
    load_sleep_spectral_shift_blocks,
)

# SINGLE UNIVERSAL DEFAULT — NEVER CHANGED ACROSS DATASETS
UNIVERSAL_LR: float = 0.02
UNIVERSAL_BRANCHES: int = 4
UNIVERSAL_ASTROCYTES: int = 6


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    n = float(len(vals))
    m = sum(vals) / max(1.0, n)
    if len(vals) <= 1:
        return m, 0.0
    return m, math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1.0))


@torch.no_grad()
def _eval_core_nights(
    net: TDANCore,
    x_pad: torch.Tensor,
    y_pad: torch.Tensor,
    m_pad: torch.Tensor,
    n_cls: int,
    force_zero_eval_ca: bool = False,
) -> Dict[str, Any]:
    saved_ab = [lyr.ablation for lyr in net.layers]
    if force_zero_eval_ca:
        for lyr in net.layers:
            lyr.ablation = "wo_eval_ca"

    net.eval()
    n_nights, t_max, _ = x_pad.shape
    dev = x_pad.device
    net.reset_state(batch_size=n_nights, reset_traces=False, device=dev, dtype=x_pad.dtype)
    preds = torch.empty((n_nights, t_max), dtype=torch.long, device=dev)
    dorm_acc = 0.0
    dorm_cnt = 0
    for t in range(t_max):
        out_t, sts_t = net.forward_step(x_pad[:, t, :], update_astrocytes=True)
        preds[:, t] = out_t.argmax(dim=-1)
        mt = m_pad[:, t]
        if t % 10 == 0 and bool(mt.any()):
            dc = sum(float((st.d_prime[mt].abs().mean(dim=0) < 0.05).float().sum()) for st in sts_t)
            bt = sum(float(st.d_prime.shape[1] * st.d_prime.shape[2]) for st in sts_t)
            dorm_acc += dc / max(1.0, bt)
            dorm_cnt += 1

    if force_zero_eval_ca:
        for lyr, ab in zip(net.layers, saved_ab):
            lyr.ablation = ab

    valid_y = y_pad[m_pad]
    valid_p = preds[m_pad]
    mf1 = macro_f1_score(valid_y, valid_p, num_classes=n_cls)
    acc = float((valid_p == valid_y).float().mean())
    per_cls: Dict[str, float] = {}
    for c_idx, c_name in enumerate(SLEEP_STAGES):
        tp = float(((valid_p == c_idx) & (valid_y == c_idx)).sum())
        fp = float(((valid_p == c_idx) & (valid_y != c_idx)).sum())
        fn = float(((valid_p != c_idx) & (valid_y == c_idx)).sum())
        denom = 2.0 * tp + fp + fn
        per_cls[c_name] = (2.0 * tp / denom) if denom > 0.0 else 0.0

    return {
        "macro_f1": mf1,
        "accuracy": acc,
        "per_class_f1": per_cls,
        "dormant_ratio": dorm_acc / float(max(1, dorm_cnt)),
    }


def _run_sleep_part_a(cohort: Dict[str, Any], seeds: Sequence[int], dev: torch.device) -> Dict[str, Any]:
    x_tr, y_tr, m_tr = _pack_nights_tensor(cohort["train_nights"], device=dev)
    x_te, y_te, m_te = _pack_nights_tensor(cohort["test_nights"], device=dev)
    d_in = int(cohort["d_in"])
    n_cls = len(SLEEP_STAGES)
    n_tr, t_tr, _ = x_tr.shape

    specs = [
        ("TDANCore_Slim_H48", 48, (24, 32), "none"),
        ("TDANCore_Matched_H80", 80, (24, 60), "none"),
        ("TDANCore_Matched_wo_ExcitableCa", 80, (24, 60), "wo_excitable_ca"),
    ]
    per_seed: Dict[str, List[Dict[str, Any]]] = {}
    params_map: Dict[str, int] = {}
    mem_map: Dict[str, Dict[str, float]] = {}

    for name, h_dim, fan_in, ab in specs:
        per_seed[name] = []
        per_seed[f"{name}_wo_EvalCa"] = []

    for seed in seeds:
        for name, h_dim, fan_in, ab in specs:
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize(dev)
                base_b = int(torch.cuda.memory_allocated(dev))
                torch.cuda.reset_peak_memory_stats(dev)
            else:
                base_b = 0

            net = TDANCore(
                dims=[d_in, h_dim, n_cls],
                lr=UNIVERSAL_LR,
                num_branches=UNIVERSAL_BRANCHES,
                num_astrocytes=UNIVERSAL_ASTROCYTES,
                seed=seed,
                branch_fan_in=fan_in,
                ablation=ab,
            ).to(dev)
            params_map[name] = net.count_learnable_params()
            params_map[f"{name}_wo_EvalCa"] = net.count_learnable_params()
            mem_map[name] = net.memory_audit(batch_size=n_tr)

            runner = TDANCoreGraphRunner(net, use_cuda_graph=True)
            net.train()
            t0 = time.perf_counter()
            steps = 0
            for _ in range(6):
                net.reset_state(batch_size=n_tr, reset_traces=True, device=dev)
                for t in range(t_tr):
                    yv = _make_one_hot_targets(y_tr[:, t], n_cls=n_cls, dtype=x_tr.dtype)
                    runner.step_train(x_tr[:, t, :], yv, valid_mask=m_tr[:, t])
                    steps += 1
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                d_vram = float(max(0, int(torch.cuda.max_memory_allocated(dev)) - base_b)) / (1024.0 * 1024.0)
            else:
                d_vram = 0.0
            ms_step = ((time.perf_counter() - t0) * 1000.0) / float(max(1, steps))

            ev = _eval_core_nights(net, x_te, y_te, m_te, n_cls=n_cls, force_zero_eval_ca=False)
            ev["wall_ms_per_step"] = ms_step
            ev["delta_peak_vram_mb"] = d_vram
            per_seed[name].append(ev)

            ev_wo = _eval_core_nights(net, x_te, y_te, m_te, n_cls=n_cls, force_zero_eval_ca=True)
            ev_wo["wall_ms_per_step"] = ms_step
            ev_wo["delta_peak_vram_mb"] = d_vram
            per_seed[f"{name}_wo_EvalCa"].append(ev_wo)

            del runner, net
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()

    summary: Dict[str, Any] = {}
    for m, rows in per_seed.items():
        mf, sd = _mean_std([r["macro_f1"] for r in rows])
        acc, _ = _mean_std([r["accuracy"] for r in rows])
        n1, _ = _mean_std([r["per_class_f1"]["N1"] for r in rows])
        rem, _ = _mean_std([r["per_class_f1"]["REM"] for r in rows])
        dorm, _ = _mean_std([r["dormant_ratio"] for r in rows])
        ms, _ = _mean_std([r["wall_ms_per_step"] for r in rows])
        dv, _ = _mean_std([r["delta_peak_vram_mb"] for r in rows])
        summary[m] = {
            "learnable_params": params_map[m],
            "macro_f1": mf,
            "macro_f1_std": sd,
            "accuracy": acc,
            "n1_f1": n1,
            "rem_f1": rem,
            "dormant_ratio": dorm,
            "wall_ms_per_step": ms,
            "delta_peak_vram_mb": dv,
        }

    pvals = {
        "Matched_vs_wo_EvalCa_paired": paired_t_pvalue(
            [r["macro_f1"] for r in per_seed["TDANCore_Matched_H80"]],
            [r["macro_f1"] for r in per_seed["TDANCore_Matched_H80_wo_EvalCa"]],
        ),
        "Matched_vs_wo_ExcitableCa_paired": paired_t_pvalue(
            [r["macro_f1"] for r in per_seed["TDANCore_Matched_H80"]],
            [r["macro_f1"] for r in per_seed["TDANCore_Matched_wo_ExcitableCa"]],
        ),
        "Slim_vs_wo_EvalCa_paired": paired_t_pvalue(
            [r["macro_f1"] for r in per_seed["TDANCore_Slim_H48"]],
            [r["macro_f1"] for r in per_seed["TDANCore_Slim_H48_wo_EvalCa"]],
        ),
    }
    return {"summary": summary, "memory_audit": mem_map, "p_values": pvals, "per_seed": per_seed}


def _run_sleep_part_b(blocks_bundle: Dict[str, Any], seeds: Sequence[int], dev: torch.device) -> Dict[str, Any]:
    blocks = blocks_bundle["blocks"]
    num_blocks = len(blocks)
    d_in = int(blocks_bundle["d_in"])
    n_cls = len(SLEEP_STAGES)
    n1_packs = [_pack_nights_tensor(blk["night1_list"], device=dev) for blk in blocks]
    n2_packs = [_pack_nights_tensor(blk["night2_list"], device=dev) for blk in blocks]

    specs = [
        ("TDANCore_Matched_H80", "none"),
        ("TDANCore_Matched_wo_ExcitableCa", "wo_excitable_ca"),
    ]
    per_seed: Dict[str, List[Dict[str, Any]]] = {}
    for name, _ in specs:
        per_seed[name] = []
        per_seed[f"{name}_wo_EvalCa"] = []

    for seed in seeds:
        for name, ab in specs:
            net = TDANCore(
                dims=[d_in, 80, n_cls],
                lr=UNIVERSAL_LR,
                num_branches=UNIVERSAL_BRANCHES,
                num_astrocytes=UNIVERSAL_ASTROCYTES,
                seed=seed,
                branch_fan_in=(24, 60),
                ablation=ab,
            ).to(dev)
            runner = TDANCoreGraphRunner(net, use_cuda_graph=True)

            r_mat: List[List[float]] = []
            r_mat_wo: List[List[float]] = []
            for b_idx in range(num_blocks):
                xb, yb, mb = n1_packs[b_idx]
                bsz, t_eff, _ = xb.shape
                net.train()
                for _ in range(2):
                    net.reset_state(batch_size=bsz, reset_traces=True, device=dev)
                    for t in range(t_eff):
                        yv = _make_one_hot_targets(yb[:, t], n_cls=n_cls, dtype=xb.dtype)
                        runner.step_train(xb[:, t, :], yv, valid_mask=mb[:, t])

                row: List[float] = []
                row_wo: List[float] = []
                for j in range(num_blocks):
                    x2, y2, m2 = n2_packs[j]
                    row.append(float(_eval_core_nights(net, x2, y2, m2, n_cls=n_cls, force_zero_eval_ca=False)["macro_f1"]))
                    row_wo.append(float(_eval_core_nights(net, x2, y2, m2, n_cls=n_cls, force_zero_eval_ca=True)["macro_f1"]))
                r_mat.append(row)
                r_mat_wo.append(row_wo)

            for key, mat in ((name, r_mat), (f"{name}_wo_EvalCa", r_mat_wo)):
                f_row = mat[-1]
                favg = sum(f_row) / float(num_blocks)
                bwt = sum(f_row[j] - mat[j][j] for j in range(num_blocks - 1)) / float(num_blocks - 1)
                forg = sum(
                    max(0.0, max(mat[k][j] for k in range(j, num_blocks - 1)) - f_row[j])
                    for j in range(num_blocks - 1)
                ) / float(num_blocks - 1)
                per_seed[key].append(
                    {"final_avg_macro_f1": favg, "bwt": bwt, "forgetting": forg, "blk4_f1": f_row[-1]}
                )
            del runner, net
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()

    summary: Dict[str, Any] = {}
    for m, rows in per_seed.items():
        mf, sd = _mean_std([r["final_avg_macro_f1"] for r in rows])
        bwt, _ = _mean_std([r["bwt"] for r in rows])
        fg, _ = _mean_std([r["forgetting"] for r in rows])
        b4, _ = _mean_std([r["blk4_f1"] for r in rows])
        summary[m] = {
            "final_avg_macro_f1": mf,
            "final_avg_macro_f1_std": sd,
            "bwt": bwt,
            "forgetting": fg,
            "blk4_f1": b4,
        }
    pvals = {
        "Matched_vs_wo_EvalCa_paired": paired_t_pvalue(
            [r["final_avg_macro_f1"] for r in per_seed["TDANCore_Matched_H80"]],
            [r["final_avg_macro_f1"] for r in per_seed["TDANCore_Matched_H80_wo_EvalCa"]],
        ),
        "Matched_vs_wo_ExcitableCa_paired": paired_t_pvalue(
            [r["final_avg_macro_f1"] for r in per_seed["TDANCore_Matched_H80"]],
            [r["final_avg_macro_f1"] for r in per_seed["TDANCore_Matched_wo_ExcitableCa"]],
        ),
    }
    return {"summary": summary, "p_values": pvals, "per_seed": per_seed}


def _run_ptbxl(ptbxl_dir: Path, seeds: Sequence[int], dev: torch.device) -> Dict[str, Any]:
    cohort = load_ptbxl_streaming_cohort(ptbxl_dir, manifest_name="scaled_cohort_manifest.csv")
    x_tr = cohort["x_train"].to(dev)
    y_tr = cohort["y_train"].to(dev)
    x_te = cohort["x_test"].to(dev)
    y_te = cohort["y_test"].to(dev)
    n_tr, t_win, d_in = x_tr.shape
    n_te = int(x_te.shape[0])
    n_cls = len(cohort["classes"])

    specs = [
        ("TDANCore_Matched_H80", "none"),
        ("TDANCore_Matched_wo_ExcitableCa", "wo_excitable_ca"),
    ]
    per_seed: Dict[str, List[Dict[str, Any]]] = {}
    params_map: Dict[str, int] = {}
    for name, _ in specs:
        per_seed[name] = []
        per_seed[f"{name}_wo_EvalCa"] = []

    for seed in seeds:
        idx_blocks = _build_online_patient_index_blocks(n_train=n_tr, seed=seed, num_epochs=8, batch_size=64)
        dev_blocks = [[sl.to(dev) for sl in blk] for blk in idx_blocks]

        for name, ab in specs:
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize(dev)
                base_b = int(torch.cuda.memory_allocated(dev))
                torch.cuda.reset_peak_memory_stats(dev)
            else:
                base_b = 0

            # IDENTICAL UNIVERSAL DEFAULT TO SLEEP-EDF (ZERO PER-DATASET TUNING!)
            net = TDANCore(
                dims=[d_in, 80, n_cls],
                lr=UNIVERSAL_LR,
                num_branches=UNIVERSAL_BRANCHES,
                num_astrocytes=UNIVERSAL_ASTROCYTES,
                seed=seed,
                branch_fan_in=(24, 60),
                ablation=ab,
            ).to(dev)
            params_map[name] = net.count_learnable_params()
            params_map[f"{name}_wo_EvalCa"] = net.count_learnable_params()
            runner = TDANCoreGraphRunner(net, use_cuda_graph=True)

            net.train()
            t0 = time.perf_counter()
            steps = 0
            for blk in dev_blocks:
                for sl in blk:
                    xb = x_tr.index_select(0, sl)
                    yb = y_tr.index_select(0, sl)
                    bsz = int(xb.shape[0])
                    yv = _make_one_hot_targets(yb, n_cls=n_cls, dtype=xb.dtype)
                    if bsz == 64:
                        net.reset_state(batch_size=64, reset_traces=True, device=dev)
                        for t in range(t_win):
                            runner.step_train(xb[:, t, :], yv, valid_mask=None)
                            steps += 1
                    else:
                        # Pad tail batch cleanly to 64 with valid_mask=False
                        x_pad = torch.zeros((64, t_win, d_in), device=dev, dtype=xb.dtype)
                        y_pad = torch.zeros((64, n_cls), device=dev, dtype=xb.dtype)
                        m_pad = torch.zeros((64,), device=dev, dtype=torch.bool)
                        x_pad[:bsz] = xb
                        y_pad[:bsz] = yv
                        m_pad[:bsz] = True
                        net.reset_state(batch_size=64, reset_traces=True, device=dev)
                        for t in range(t_win):
                            runner.step_train(x_pad[:, t, :], y_pad, valid_mask=m_pad)
                            steps += 1
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                d_vram = float(max(0, int(torch.cuda.max_memory_allocated(dev)) - base_b)) / (1024.0 * 1024.0)
            else:
                d_vram = 0.0
            ms_step = ((time.perf_counter() - t0) * 1000.0) / float(max(1, steps))

            for key, zero_ca in ((name, False), (f"{name}_wo_EvalCa", True)):
                saved_ab = [lyr.ablation for lyr in net.layers]
                if zero_ca:
                    for lyr in net.layers:
                        lyr.ablation = "wo_eval_ca"
                net.eval()
                with torch.no_grad():
                    net.reset_state(batch_size=n_te, reset_traces=False, device=dev)
                    accum = torch.zeros((n_te, n_cls), device=dev, dtype=x_te.dtype)
                    last_sts = None
                    for t in range(t_win):
                        out_t, sts_t = net.forward_step(x_te[:, t, :], update_astrocytes=True)
                        accum = accum + out_t
                        last_sts = sts_t
                    yp = accum.argmax(dim=-1)
                    assert last_sts is not None
                    dc = sum(float((st.d_prime.abs().mean(dim=0) < 0.05).float().sum()) for st in last_sts)
                    bt = sum(float(st.d_prime.shape[1] * st.d_prime.shape[2]) for st in last_sts)
                    dorm = dc / max(1.0, bt)
                if zero_ca:
                    for lyr, ab_old in zip(net.layers, saved_ab):
                        lyr.ablation = ab_old
                per_seed[key].append(
                    {
                        "macro_f1": macro_f1_score(y_te, yp, num_classes=n_cls),
                        "accuracy": float((yp == y_te).float().mean()),
                        "dormant_ratio": dorm,
                        "wall_ms_per_step": ms_step,
                        "delta_peak_vram_mb": d_vram,
                    }
                )
            del runner, net
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()

    summary: Dict[str, Any] = {}
    for m, rows in per_seed.items():
        mf, sd = _mean_std([r["macro_f1"] for r in rows])
        acc, _ = _mean_std([r["accuracy"] for r in rows])
        dorm, _ = _mean_std([r["dormant_ratio"] for r in rows])
        ms, _ = _mean_std([r["wall_ms_per_step"] for r in rows])
        dv, _ = _mean_std([r["delta_peak_vram_mb"] for r in rows])
        summary[m] = {
            "learnable_params": params_map[m],
            "macro_f1": mf,
            "macro_f1_std": sd,
            "accuracy": acc,
            "dormant_ratio": dorm,
            "wall_ms_per_step": ms,
            "delta_peak_vram_mb": dv,
        }
    pvals = {
        "Matched_vs_wo_EvalCa_paired": paired_t_pvalue(
            [r["macro_f1"] for r in per_seed["TDANCore_Matched_H80"]],
            [r["macro_f1"] for r in per_seed["TDANCore_Matched_H80_wo_EvalCa"]],
        ),
        "Matched_vs_wo_ExcitableCa_paired": paired_t_pvalue(
            [r["macro_f1"] for r in per_seed["TDANCore_Matched_H80"]],
            [r["macro_f1"] for r in per_seed["TDANCore_Matched_wo_ExcitableCa"]],
        ),
        "Matched_vs_wo_ExcitableCa_welch": welch_t_pvalue(
            [r["macro_f1"] for r in per_seed["TDANCore_Matched_H80"]],
            [r["macro_f1"] for r in per_seed["TDANCore_Matched_wo_ExcitableCa"]],
        ),
    }
    return {"summary": summary, "p_values": pvals, "per_seed": per_seed}


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Single Universal Default 3-Domain Falsification for TDANCore.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing manifest keys if present.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = (0, 1, 2, 3, 4)
    out_path = REPO_ROOT / "outputs" / "core_universal_falsification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {}
    if args.resume and out_path.is_file():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    payload["git_sha"] = _git_sha()
    payload["timestamp_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    payload["gpu_name"] = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    payload["universal_default"] = {
        "lr": UNIVERSAL_LR,
        "num_branches": UNIVERSAL_BRANCHES,
        "num_astrocytes": UNIVERSAL_ASTROCYTES,
        "branch_fan_in_matched": [24, 60],
        "per_dataset_bio_tuning": False,
    }
    payload["device"] = str(dev)
    payload["seeds"] = list(seeds)

    if "sleep_part_a" not in payload:
        print("=== [1/3] Sleep-EDF-20 Part A (Single Universal Default, 5 seeds) ===", flush=True)
        sleep_dir = REPO_ROOT / "data" / "sleep_edf"
        cohort_sleep = load_sleep_edf_cohort(sleep_dir, pad_epochs=60, use_cache=True)
        part_a = _run_sleep_part_a(cohort_sleep, seeds=seeds, dev=dev)
        payload["sleep_part_a"] = part_a
        for m, s in part_a["summary"].items():
            print(
                f"  {m:<40} P={s['learnable_params']:>6}  F1={s['macro_f1']:.4f}+/-{s['macro_f1_std']:.4f}  "
                f"N1={s['n1_f1']:.3f}  REM={s['rem_f1']:.3f}  Acc={s['accuracy']:.4f}  "
                f"ms={s['wall_ms_per_step']:.3f}  dVRAM={s['delta_peak_vram_mb']:.2f}MB  Dorm={100*s['dormant_ratio']:.1f}%",
                flush=True,
            )
        print("  p_values:", part_a["p_values"], flush=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if "sleep_part_b" not in payload:
        print("\n=== [2/3] Sleep-EDF-20 Part B Continual Spectral-Shift (Single Universal Default, 5 seeds) ===", flush=True)
        sleep_dir = REPO_ROOT / "data" / "sleep_edf"
        blocks_bundle = load_sleep_spectral_shift_blocks(sleep_dir, pad_epochs=60, num_blocks=4, use_cache=True)
        part_b = _run_sleep_part_b(blocks_bundle, seeds=seeds, dev=dev)
        payload["sleep_part_b"] = part_b
        for m, s in part_b["summary"].items():
            print(
                f"  {m:<40} FinalAvgF1={s['final_avg_macro_f1']:.4f}+/-{s['final_avg_macro_f1_std']:.4f}  "
                f"BWT={s['bwt']:+.4f}  Forgot={s['forgetting']:.4f}  Blk4={s['blk4_f1']:.4f}",
                flush=True,
            )
        print("  p_values:", part_b["p_values"], flush=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== [3/3] PTB-XL 12-Lead Clinical ECG 2,675 (IDENTICAL Universal Default, 5 seeds) ===", flush=True)
    ptbxl_dir = REPO_ROOT / "data" / "ptbxl"
    ptbxl = _run_ptbxl(ptbxl_dir, seeds=seeds, dev=dev)
    payload["ptbxl_2675"] = ptbxl
    for m, s in ptbxl["summary"].items():
        print(
            f"  {m:<40} P={s['learnable_params']:>6}  F1={s['macro_f1']:.4f}+/-{s['macro_f1_std']:.4f}  "
            f"Acc={s['accuracy']:.4f}  ms={s['wall_ms_per_step']:.3f}  "
            f"dVRAM={s['delta_peak_vram_mb']:.2f}MB  Dorm={100*s['dormant_ratio']:.1f}%",
            flush=True,
        )
    print("  p_values:", ptbxl["p_values"], flush=True)

    payload["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Single Universal Default manifest to {out_path} ({payload['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
