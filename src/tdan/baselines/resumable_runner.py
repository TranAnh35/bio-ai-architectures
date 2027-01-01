"""Diverse 6-Arena Scaled Benchmark Suite with Atomic Per-Epoch & Per-Seed Resumability.

Lives inside `src/tdan/baselines/` so it can fairly train parameter-matched ML baselines
(`ScaledDenseMLP`, `ScaledGRU`, `ScaledEPropRSNN` with `AdamW`/`CrossEntropy`/BPTT) alongside
the 100% local O(1)-VRAM `TripartiteRecurrentNet` from `src/tdan/core.py`.

Every arena supports:
  - Per-epoch atomic checkpointing (`checkpoints/<arena>__<model>__seed<k>.pt`)
  - Per-seed/model atomic completion ledger (`results_store.json`)
  - Seamless `--resume` recovery after Colab disconnects/preemptions
  - `--eval_only` mode to re-evaluate saved `best_weights/*.pt` without retraining
  - Live `summary.md` & `manifest.json` regeneration after every completed run
"""

from __future__ import annotations

import json
import os
import pickle
import random
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..chbmit_benchmark import (
    CHBMIT_FEATURE_DIM,
    compute_seizure_event_metrics,
    load_chbmit_cohort,
    make_synthetic_chbmit_cohort,
    select_val_threshold,
)
from ..core import SelfCalibratingAstrocyte, TripartiteRecurrentNet
from ..edf_io import (
    compute_mean_std,
    load_sleep_edf_cohort,
    macro_f1_score,
    make_synthetic_sleep_cohort,
)
from ..pmnist_benchmark import load_pmnist_dataset
from ..shd_benchmark import (
    SHD_NUM_CHANNELS,
    SHD_NUM_CLASSES,
    load_shd_dataset,
    make_synthetic_shd_dataset,
)
from .scaled_models import ScaledDenseMLP, ScaledEPropRSNN, ScaledGRU, match_scaled_width

CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
TIER1_ARENAS: Tuple[str, ...] = ("bio_duss2026", "delayed_reversal", "chbmit", "sleep_continual")
TIER2_ARENAS: Tuple[str, ...] = ("shd", "pmnist", "scifar10")
ALL_ARENAS: Tuple[str, ...] = TIER1_ARENAS + TIER2_ARENAS

ARENA_METADATA: Dict[str, Dict[str, str]] = {
    "bio_duss2026": {
        "tier": "Tier 1 — Bio-Native Core",
        "title": "Duss et al. (2026) Real Mouse In-Vivo Astrocyte Ca2+ (16/16 Sessions, Within-Session Causal 60/40 + 3-Surrogate Anti-Tautology)",
        "scale": "SelfCalibratingAstrocyte(6, zero_baseline=True) vs fair unclipped LinearEMA(6) (positive-slope OLS)",
        "role": "Biological Fidelity Gate — Within-session causal 60/40 readout (distinct from ADR-006 LOMO) on Cond A vs Cond B + 3 null surrogates",
        "primary_metric": "r_comb",
    },
    "delayed_reversal": {
        "tier": "Tier 1 — Bio-Native Core",
        "title": "Timescale-Separated Delayed Context-Reversal (T_delay=50 >> tau_m <= 4.0 + Subthreshold Distractors)",
        "scale": "hidden=(24,), K=4 vs fair unclipped LinearEMA / wo_EvalMod / wo_Astro / EPropRSNN (channel-2 cue)",
        "role": "Causal Live EvalMod Gate — Eliminates fast W_rec confounder; proves excitable Li-Rinzel bridges long noisy delays",
        "primary_metric": "test_acc",
    },
    "chbmit": {
        "tier": "Tier 1 — Bio-Native Core",
        "title": "CHB-MIT 65h Real Clinical EEG (T=3600, Rare Seizures, 6-Variant Factorial + Fair Task Weights)",
        "scale": "~370k params, hidden=(512,), identical task class_weight across TDAN & all baselines",
        "role": "Core Strength — Ultra-long physiological sequence, O(1) VRAM, 6-variant factorial component synergy",
        "primary_metric": "test_auprc",
    },
    "sleep_continual": {
        "tier": "Tier 1 — Bio-Native Core",
        "title": "Sleep-EDF-20 Hard Rule-Flip Continual Shift (A->B Polarity+Channel Flip, 6-Variant Factorial)",
        "scale": "~270k params, hidden=(384,), converged AdamW baselines + local per-territory s_ensheath",
        "role": "Core Continual Synergy — Measures super-additive Dendrite x Li-Rinzel x s_ensheath anti-forgetting (BWT & Avg F1)",
        "primary_metric": "avg_f1",
    },
    "shd": {
        "tier": "Tier 2 — Frozen Honest Boundary (ZERO Tuning)",
        "title": "SHD 700-Ch Spiking Heidelberg Digits (T=50, 87.6% Sparse Spikes)",
        "scale": "~320k params, hidden=(384,), F=128",
        "role": "Frozen Boundary Stress Test — High-D sparse spike classification (never tuned)",
        "primary_metric": "test_acc",
    },
    "pmnist": {
        "tier": "Tier 2 — Frozen Honest Boundary (ZERO Tuning)",
        "title": "Permuted Row-Sequential MNIST (70k Images, T=28, Fair t>=14)",
        "scale": "~350k params, 2-layer hidden=(320, 256)",
        "role": "Frozen Boundary Stress Test — Non-native 2-layer spatial vision under local KP (never tuned)",
        "primary_metric": "test_acc",
    },
    "scifar10": {
        "tier": "Tier 2 — Frozen Honest Boundary (ZERO Tuning)",
        "title": "Row-Sequential CIFAR-10 Natural Images (60k Images, T=32, D=96, Fair t>=16)",
        "scale": "~450k params, 2-layer hidden=(384, 256)",
        "role": "Frozen Boundary Stress Test — Natural image ceiling vs BPTT+AdamW (never tuned)",
        "primary_metric": "test_acc",
    },
}


def _match_point_tdan_width(
    target_params: int,
    d_in: int,
    d_out: int,
    use_astro: bool,
    seed: int = 0,
    min_h: int = 16,
    max_h: int = 1024,
) -> int:
    """Find hidden width for K=1 point-neuron `TripartiteRecurrentNet` matching `target_params` within <= 5%."""
    best_h, best_diff = min_h, 10**12
    step = 4 if max_h > 128 else 2
    for h in range(min_h, max_h + 1, step):
        m = TripartiteRecurrentNet(
            d_in=d_in,
            hidden_dims=(h,),
            d_out=d_out,
            num_branches=1,
            branch_fan_in=d_in,
            use_astro=use_astro,
            use_eval_mod=use_astro,
            use_struct_protect=use_astro,
            point_neuron_control=True,
            seed=seed,
        )
        diff = abs(m.count_learnable_params() - target_params)
        if diff < best_diff:
            best_diff = diff
            best_h = h
    return best_h


def build_six_variant_tdan_factorial(
    d_in: int,
    hidden_dim: int,
    d_out: int,
    branch_fan_in: int,
    seed: int = 0,
) -> List[Tuple[str, str, nn.Module]]:
    """Build the 6 equal-parameter factorial ablation variants isolating every bio mechanism & synergy."""
    full_net = TripartiteRecurrentNet(
        d_in=d_in,
        hidden_dims=(hidden_dim,),
        d_out=d_out,
        branch_fan_in=branch_fan_in,
        use_astro=True,
        use_eval_mod=True,
        linear_ema_astro=False,
        use_struct_protect=True,
        point_neuron_control=False,
        seed=seed,
    )
    tp = full_net.count_learnable_params()
    h_pt = _match_point_tdan_width(tp, d_in=d_in, d_out=d_out, use_astro=True, seed=seed, max_h=max(128, hidden_dim * 2))
    return [
        ("TDAN_Full", "tdan", full_net),
        (
            "TDAN_wo_Dendrite",
            "tdan",
            TripartiteRecurrentNet(
                d_in=d_in,
                hidden_dims=(h_pt,),
                d_out=d_out,
                num_branches=1,
                branch_fan_in=d_in,
                use_astro=True,
                use_eval_mod=True,
                linear_ema_astro=False,
                use_struct_protect=True,
                point_neuron_control=True,
                seed=seed,
            ),
        ),
        (
            "TDAN_LinearEMA_Astro",
            "tdan",
            TripartiteRecurrentNet(
                d_in=d_in,
                hidden_dims=(hidden_dim,),
                d_out=d_out,
                branch_fan_in=branch_fan_in,
                use_astro=True,
                use_eval_mod=True,
                linear_ema_astro=True,
                use_struct_protect=True,
                point_neuron_control=False,
                seed=seed,
            ),
        ),
        (
            "TDAN_wo_EvalMod",
            "tdan",
            TripartiteRecurrentNet(
                d_in=d_in,
                hidden_dims=(hidden_dim,),
                d_out=d_out,
                branch_fan_in=branch_fan_in,
                use_astro=True,
                use_eval_mod=False,
                linear_ema_astro=False,
                use_struct_protect=True,
                point_neuron_control=False,
                seed=seed,
            ),
        ),
        (
            "TDAN_wo_Ensheath",
            "tdan",
            TripartiteRecurrentNet(
                d_in=d_in,
                hidden_dims=(hidden_dim,),
                d_out=d_out,
                branch_fan_in=branch_fan_in,
                use_astro=True,
                use_eval_mod=True,
                linear_ema_astro=False,
                use_struct_protect=False,
                point_neuron_control=False,
                seed=seed,
            ),
        ),
        (
            "TDAN_Point_LocalOnly",
            "tdan",
            TripartiteRecurrentNet(
                d_in=d_in,
                hidden_dims=(h_pt,),
                d_out=d_out,
                num_branches=1,
                branch_fan_in=d_in,
                use_astro=False,
                use_eval_mod=False,
                linear_ema_astro=False,
                use_struct_protect=False,
                point_neuron_control=True,
                seed=seed,
            ),
        ),
    ]


# =============================================================================
# Atomic Checkpoint & Resume Manager
# =============================================================================
def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


class CheckpointManager:
    """Crash-safe per-epoch & per-seed checkpoint manager enabling instant `--resume` and `--eval_only`."""

    def __init__(self, out_dir: str | Path, resume: bool = False) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.out_dir / "checkpoints"
        self.best_dir = self.out_dir / "best_weights"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.best_dir.mkdir(parents=True, exist_ok=True)
        self.store_path = self.out_dir / "results_store.json"
        self.resume = bool(resume)
        self.results: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
        if self.resume and self.store_path.is_file():
            self.results = json.loads(self.store_path.read_text(encoding="utf-8"))

    @staticmethod
    def run_key(arena: str, model_name: str, seed: int) -> str:
        return f"{arena}__{model_name}__seed{seed}"

    def is_completed(self, arena: str, model_name: str, seed: int) -> bool:
        return self.resume and str(seed) in self.results.get(arena, {}).get(model_name, {})

    def get_completed(self, arena: str, model_name: str, seed: int) -> Optional[Dict[str, Any]]:
        return self.results.get(arena, {}).get(model_name, {}).get(str(seed))

    def ckpt_path(self, arena: str, model_name: str, seed: int) -> Path:
        return self.ckpt_dir / f"{self.run_key(arena, model_name, seed)}.pt"

    def best_weight_path(self, arena: str, model_name: str, seed: int) -> Path:
        return self.best_dir / f"{self.run_key(arena, model_name, seed)}_best.pt"

    def save_epoch(self, arena: str, model_name: str, seed: int, payload: Dict[str, Any]) -> None:
        _atomic_torch_save(self.ckpt_path(arena, model_name, seed), payload)

    def load_epoch(self, arena: str, model_name: str, seed: int) -> Optional[Dict[str, Any]]:
        p = self.ckpt_path(arena, model_name, seed)
        if self.resume and p.is_file():
            return torch.load(p, map_location="cpu", weights_only=False)
        return None

    def save_best(self, arena: str, model_name: str, seed: int, state_dict: Dict[str, Any], meta: Dict[str, Any]) -> None:
        p = self.best_weight_path(arena, model_name, seed)
        _atomic_torch_save(p, state_dict)
        meta_p = self.best_dir / f"{self.run_key(arena, model_name, seed)}_best_meta.json"
        _atomic_write_text(meta_p, json.dumps(meta, indent=2))

    def load_best(self, arena: str, model_name: str, seed: int) -> Optional[Dict[str, Any]]:
        p = self.best_weight_path(arena, model_name, seed)
        if p.is_file():
            return torch.load(p, map_location="cpu", weights_only=False)
        return None

    def record_completed(self, arena: str, model_name: str, seed: int, metrics: Dict[str, Any]) -> None:
        self.results.setdefault(arena, {}).setdefault(model_name, {})[str(seed)] = metrics
        _atomic_write_text(self.store_path, json.dumps(self.results, indent=2))
        # Clean up epoch checkpoint once seed is completely recorded
        cp = self.ckpt_path(arena, model_name, seed)
        if cp.is_file():
            cp.unlink()
        self.render_reports()

    def render_reports(self) -> str:
        lines: List[str] = [
            "# Diverse Scaled TDAN Benchmark Suite Report (`TripartiteRecurrentNet`)",
            "",
            f"- Output directory: `{self.out_dir}`",
            f"- Updated UTC: `{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}`",
            "",
        ]
        for arena in ALL_ARENAS:
            if arena not in self.results:
                continue
            meta = ARENA_METADATA[arena]
            lines += [
                f"## [{meta['tier']}] Arena: `{arena}` — {meta['title']}",
                f"- **Scale:** {meta['scale']}",
                f"- **Role:** {meta['role']}",
                "",
            ]
            models_dict = self.results[arena]
            if arena == "chbmit":
                lines += [
                    "| Model | Params | Seeds | AUROC | AUPRC | Event F1 | FAR/h | dAlloc MB |",
                    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
                for m_name, seed_map in models_dict.items():
                    runs = [seed_map[k] for k in sorted(seed_map, key=int)]
                    if not runs:
                        continue
                    roc_m, roc_s = compute_mean_std([r["test_auroc"] for r in runs])
                    prc_m, prc_s = compute_mean_std([r["test_auprc"] for r in runs])
                    f1_m, _ = compute_mean_std([r["test_event_f1"] for r in runs])
                    far_m, _ = compute_mean_std([r["test_far_h"] for r in runs])
                    vram_m, _ = compute_mean_std([r.get("vram_mb", 0.0) for r in runs])
                    lines.append(
                        f"| `{m_name}` | {runs[0]['params']:,} | {len(runs)} | `{roc_m:.4f}±{roc_s:.4f}` "
                        f"| `{prc_m:.4f}±{prc_s:.4f}` | `{f1_m:.4f}` | `{far_m:.2f}` | `{vram_m:.1f}` |"
                    )
            elif arena == "sleep_continual":
                lines += [
                    "| Model | Params | Seeds | Phase-A F1 (before B) | Phase-A F1 (after B) | Phase-B F1 | Avg F1 | BWT |",
                    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
                avg_map: Dict[str, float] = {}
                for m_name, seed_map in models_dict.items():
                    runs = [seed_map[k] for k in sorted(seed_map, key=int)]
                    if not runs:
                        continue
                    fa0, _ = compute_mean_std([r["f1_a_before"] for r in runs])
                    fa1, _ = compute_mean_std([r["f1_a_after"] for r in runs])
                    fb1, _ = compute_mean_std([r["f1_b_after"] for r in runs])
                    avg_m, avg_s = compute_mean_std([r["avg_f1"] for r in runs])
                    bwt_m, bwt_s = compute_mean_std([r["bwt"] for r in runs])
                    avg_map[m_name] = avg_m
                    lines.append(
                        f"| `{m_name}` | {runs[0]['params']:,} | {len(runs)} | `{fa0:.4f}` | `{fa1:.4f}` "
                        f"| `{fb1:.4f}` | `{avg_m:.4f}±{avg_s:.4f}` | `{bwt_m:+.4f}±{bwt_s:.4f}` |"
                    )
                if all(k in avg_map for k in ("TDAN_Full", "TDAN_Point_LocalOnly", "TDAN_wo_Dendrite", "TDAN_wo_Ensheath")):
                    # Synergy: excess of Full over Point_LocalOnly minus sum of isolated single-component additions
                    d_dend = avg_map["TDAN_Full"] - avg_map["TDAN_wo_Dendrite"]
                    d_prot = avg_map["TDAN_Full"] - avg_map["TDAN_wo_Ensheath"]
                    gain_full = avg_map["TDAN_Full"] - avg_map["TDAN_Point_LocalOnly"]
                    lines.append(
                        f"\n- **Factorial Decomposition (Avg F1):** `Full - Point_LocalOnly = {gain_full:+.4f}` | "
                        f"`Dendrite marginal = {d_dend:+.4f}` | `Ensheath marginal = {d_prot:+.4f}`"
                    )
            elif arena == "bio_duss2026":
                lines += [
                    "| Variant | Data Source | Sessions | Comb ALL r / R2 | Comb Awake(B) r / R2 | Opto ALL r / R2 | Opto Awake(B) r / R2 | Worst Null Gain | Anti-Tautology |",
                    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
                ]
                for m_name, seed_map in models_dict.items():
                    r = seed_map[sorted(seed_map, key=int)[0]]
                    lines.append(
                        f"| `{m_name}` | `{r.get('data_source', 'real')}` | {r.get('n_sessions', 0)} "
                        f"| `{r['r_comb']:.4f} / {r['r2_comb']:+.4f}` "
                        f"| `{r.get('r_comb_b', r['r_comb']):.4f} / {r.get('r2_comb_b', r['r2_comb']):+.4f}` "
                        f"| `{r['r_opto']:.4f} / {r['r2_opto']:+.4f}` "
                        f"| `{r.get('r_opto_b', r['r_opto']):.4f} / {r.get('r2_opto_b', r['r2_opto']):+.4f}` "
                        f"| `{r.get('worst_null_gain', max(r['white_noise_gain'], r['phase_shuffle_gain'])):+.4f}` "
                        f"| `{'PASS' if r['anti_tautology_pass'] else 'FAIL'}` |"
                    )
            elif arena == "delayed_reversal":
                lines += [
                    "| Model | Params | Seeds | T_delay | Test Acc (mean±std) |",
                    "| :--- | ---: | ---: | ---: | ---: |",
                ]
                for m_name, seed_map in models_dict.items():
                    runs = [seed_map[k] for k in sorted(seed_map, key=int)]
                    if not runs:
                        continue
                    am, asd = compute_mean_std([r["test_acc"] for r in runs])
                    lines.append(
                        f"| `{m_name}` | {runs[0]['params']:,} | {len(runs)} | {runs[0].get('t_delay', 50)} | `{am:.4f} ± {asd:.4f}` |"
                    )
            else:
                lines += [
                    "| Model | Params | Seeds | Test Acc (mean±std) | Macro-F1 (mean±std) | wo_EvalCa Acc | dAlloc MB |",
                    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
                for m_name, seed_map in models_dict.items():
                    runs = [seed_map[k] for k in sorted(seed_map, key=int)]
                    if not runs:
                        continue
                    am, asd = compute_mean_std([r["test_acc"] for r in runs])
                    fm, fsd = compute_mean_std([r["test_f1"] for r in runs])
                    vram_m, _ = compute_mean_std([r.get("vram_mb", 0.0) for r in runs])
                    wo_vals = [r["wo_eval_ca_test_acc"] for r in runs if "wo_eval_ca_test_acc" in r]
                    wo_str = f"`{compute_mean_std(wo_vals)[0]:.4f}`" if wo_vals else "—"
                    lines.append(
                        f"| `{m_name}` | {runs[0]['params']:,} | {len(runs)} | `{am:.4f} ± {asd:.4f}` "
                        f"| `{fm:.4f} ± {fsd:.4f}` | {wo_str} | `{vram_m:.1f}` |"
                    )
            lines.append("")

        md = "\n".join(lines)
        _atomic_write_text(self.out_dir / "summary.md", md)
        _atomic_write_text(self.out_dir / "manifest.json", json.dumps(self.results, indent=2))
        return md


# =============================================================================
# Dataset Loaders (sCIFAR-10 stdlib + Sleep-EDF auto-fetch + Synthetic Helpers)
# =============================================================================
def load_scifar10_dataset(
    cache_dir: str | Path,
    val_size: int = 5000,
    split_seed: int = 202610,
) -> Dict[str, Any]:
    """Download & load Row-Sequential CIFAR-10 (`[N, 32, 96]`) with strict train-only z-score."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    cache_pt = root / "scifar10_rowseq_cache.pt"
    if cache_pt.is_file():
        return torch.load(cache_pt, map_location="cpu", weights_only=False)

    tar_path = root / "cifar-10-python.tar.gz"
    if not tar_path.is_file():
        print(f"[sCIFAR-10] Downloading {CIFAR10_URL} -> {tar_path} ...", flush=True)
        urllib.request.urlretrieve(CIFAR10_URL, tar_path)

    tr_xs: List[torch.Tensor] = []
    tr_ys: List[torch.Tensor] = []
    te_x = None
    te_y = None
    with tarfile.open(tar_path, "r:gz") as tf:
        for batch_i in range(1, 6):
            member = tf.getmember(f"cifar-10-batches-py/data_batch_{batch_i}")
            fobj = tf.extractfile(member)
            assert fobj is not None
            d = pickle.load(fobj, encoding="bytes")
            arr = torch.tensor(d[b"data"], dtype=torch.float32) / 255.0  # [10000, 3072] (C=3, H=32, W=32)
            # Reshape to [N, 3, 32, 32] -> permute to [N, H=32, W=32, C=3] -> [N, T=32, D=96]
            seq = arr.view(-1, 3, 32, 32).permute(0, 2, 3, 1).reshape(-1, 32, 96)
            tr_xs.append(seq)
            tr_ys.append(torch.tensor(d[b"labels"], dtype=torch.long))
        member_te = tf.getmember("cifar-10-batches-py/test_batch")
        fobj_te = tf.extractfile(member_te)
        assert fobj_te is not None
        d_te = pickle.load(fobj_te, encoding="bytes")
        arr_te = torch.tensor(d_te[b"data"], dtype=torch.float32) / 255.0
        te_x = arr_te.view(-1, 3, 32, 32).permute(0, 2, 3, 1).reshape(-1, 32, 96)
        te_y = torch.tensor(d_te[b"labels"], dtype=torch.long)

    all_tr_x = torch.cat(tr_xs, dim=0)
    all_tr_y = torch.cat(tr_ys, dim=0)
    g = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(all_tr_x.shape[0], generator=g)
    va_idx = perm[:val_size]
    tr_idx = perm[val_size:]

    x_tr = all_tr_x[tr_idx]
    x_va = all_tr_x[va_idx]
    assert te_x is not None and te_y is not None

    # Strict train-only per-feature z-score
    mu = x_tr.mean(dim=(0, 1), keepdim=True)
    sd = x_tr.std(dim=(0, 1), keepdim=True).clamp(min=1e-4)
    ds = {
        "train_x": ((x_tr - mu) / sd).contiguous(),
        "train_y": all_tr_y[tr_idx].contiguous(),
        "val_x": ((x_va - mu) / sd).contiguous(),
        "val_y": all_tr_y[va_idx].contiguous(),
        "test_x": ((te_x - mu) / sd).contiguous(),
        "test_y": te_y.contiguous(),
        "n_classes": 10,
        "d_in": 96,
    }
    torch.save(ds, cache_pt)
    return ds


def load_or_fetch_sleep_edf(data_dir: str | Path) -> Dict[str, Any]:
    """Load Sleep-EDF-20 cohort, automatically invoking `scripts/fetch_sleep_edf.py` if missing."""
    root = Path(data_dir)
    if not (root / "sleep_edf_manifest.csv").is_file():
        fetcher = Path(__file__).resolve().parents[3] / "scripts" / "fetch_sleep_edf.py"
        print(f"[Sleep-EDF-20] Fetching real cohort via {fetcher} -> {root} ...", flush=True)
        subprocess.run([sys.executable, str(fetcher), "--data-dir", str(root)], check=True)
    return load_sleep_edf_cohort(data_dir=root)


def make_synthetic_seq_dataset(
    n_train: int, n_val: int, n_test: int, t_len: int, d_in: int, n_classes: int, seed: int = 0
) -> Dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    protos = torch.randn((n_classes, d_in), generator=g) * 0.9

    def _gen(n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        y = torch.randint(0, n_classes, (n,), generator=g)
        x = protos[y].unsqueeze(1).expand(n, t_len, d_in) + 0.6 * torch.randn((n, t_len, d_in), generator=g)
        return x.contiguous(), y.contiguous()

    tr_x, tr_y = _gen(n_train)
    va_x, va_y = _gen(n_val)
    te_x, te_y = _gen(n_test)
    return {
        "train_x": tr_x,
        "train_y": tr_y,
        "val_x": va_x,
        "val_y": va_y,
        "test_x": te_x,
        "test_y": te_y,
        "n_classes": n_classes,
        "d_in": d_in,
    }


def _pack_records(records: Sequence[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
    n_rec = len(records)
    lens = [int(r["x"].shape[0]) for r in records]
    t_max = max(lens)
    d_in = int(records[0]["x"].shape[1])
    x_pad = torch.zeros((n_rec, t_max, d_in), dtype=torch.float32)
    y_pad = torch.zeros((n_rec, t_max), dtype=torch.long)
    m_pad = torch.zeros((n_rec, t_max), dtype=torch.bool)
    for i, r in enumerate(records):
        tl = lens[i]
        x_pad[i, :tl] = r["x"].to(dtype=torch.float32)
        y_pad[i, :tl] = r["y"].to(dtype=torch.long)
        m_pad[i, :tl] = True
    return x_pad, y_pad, m_pad, lens


def _slice_per_record(
    scores: torch.Tensor, labels: torch.Tensor, lens: Sequence[int]
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    return (
        [labels[i, :tl].detach().cpu() for i, tl in enumerate(lens)],
        [scores[i, :tl].detach().cpu() for i, tl in enumerate(lens)],
    )


def _measure_vram_mb(dev: torch.device) -> float:
    if dev.type == "cuda":
        return float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
    return 0.0


def _reset_vram(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# Sequence-Classification Arena Engine (SHD, pMNIST, sCIFAR-10) with --resume
# =============================================================================
@torch.no_grad()
def _eval_seq_cls_model(
    model: nn.Module,
    model_kind: str,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    n_cls: int,
    dev: torch.device,
    freeze_astro: bool = False,
) -> Tuple[float, float]:
    model.eval()
    t_len = int(x_all.shape[1])
    t_start = t_len // 2
    preds: List[torch.Tensor] = []
    for s in range(0, len(x_all), 256):
        xb = x_all[s : s + 256].to(dev)
        bsz = xb.shape[0]
        if model_kind == "tdan":
            assert isinstance(model, TripartiteRecurrentNet)
            model.reset_state(bsz, dev, xb.dtype)
            acc = torch.zeros((bsz, n_cls), device=dev)
            for t in range(t_len):
                p_t, _ = model.forward_step(xb[:, t, :], freeze_astro=freeze_astro)
                if t >= t_start:
                    acc.add_(p_t)
            preds.append(acc.argmax(dim=-1))
        elif model_kind == "eprop":
            assert isinstance(model, ScaledEPropRSNN)
            model.reset_state(bsz)
            acc = torch.zeros((bsz, n_cls), device=dev)
            for t in range(t_len):
                lg, _ = model.forward_step(xb[:, t, :])
                if t >= t_start:
                    acc.add_(lg)
            preds.append(acc.argmax(dim=-1))
        elif model_kind == "gru":
            assert isinstance(model, ScaledGRU)
            logits, _ = model(xb)
            preds.append(logits[:, t_start:, :].mean(dim=1).argmax(dim=-1))
        else:
            assert isinstance(model, ScaledDenseMLP)
            logits = model(xb)  # [B, T, C]
            preds.append(logits[:, t_start:, :].mean(dim=1).argmax(dim=-1))
    p = torch.cat(preds)
    yt = y_all.to(dev)
    return float((p == yt).float().mean().item()), float(macro_f1_score(yt, p, num_classes=n_cls))


def _train_eval_seq_cls_resumable(
    arena: str,
    model_name: str,
    model_kind: str,
    model: nn.Module,
    ds: Dict[str, Any],
    n_cls: int,
    seed: int,
    epochs: int,
    batch_size: int,
    dev: torch.device,
    ckpt_mgr: CheckpointManager,
    eval_only: bool = False,
    stop_after_epoch: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    if not eval_only and ckpt_mgr.is_completed(arena, model_name, seed):
        cached = ckpt_mgr.get_completed(arena, model_name, seed)
        print(f"  [SKIP/RESUME] {arena}/{model_name}/seed{seed} already completed: {cached}", flush=True)
        return cached

    model = model.to(dev)
    params = int(sum(p.numel() for p in model.parameters()))
    tr_x, tr_y = ds["train_x"], ds["train_y"]
    va_x, va_y = ds["val_x"], ds["val_y"]
    te_x, te_y = ds["test_x"], ds["test_y"]

    if eval_only:
        best_sd = ckpt_mgr.load_best(arena, model_name, seed)
        if best_sd is None:
            raise FileNotFoundError(f"Missing best weight for --eval_only: {arena}/{model_name}/seed{seed}")
        model.load_state_dict(best_sd)
        te_acc, te_f1 = _eval_seq_cls_model(model, model_kind, te_x, te_y, n_cls, dev, freeze_astro=False)
        out: Dict[str, Any] = {"params": params, "test_acc": te_acc, "test_f1": te_f1, "eval_only": True}
        if model_kind == "tdan" and getattr(model, "use_astro", False):
            wo_acc, _ = _eval_seq_cls_model(model, model_kind, te_x, te_y, n_cls, dev, freeze_astro=True)
            out["wo_eval_ca_test_acc"] = wo_acc
        return out

    n_tr, t_len = int(tr_x.shape[0]), int(tr_x.shape[1])
    t_start = t_len // 2
    bsz = min(batch_size, n_tr)

    start_ep = 0
    best_val = -1.0
    best_sd: Optional[Dict[str, Any]] = None

    saved = ckpt_mgr.load_epoch(arena, model_name, seed)
    if saved is not None:
        model.load_state_dict(saved["model_state_dict"])
        if hasattr(model, "opt") and saved.get("opt_state_dict") is not None:
            model.opt.load_state_dict(saved["opt_state_dict"])
        start_ep = int(saved["epoch"]) + 1
        best_val = float(saved["best_val"])
        best_sd = saved["best_state_dict"]
        print(f"  [RESUME] {arena}/{model_name}/seed{seed} from epoch {start_ep}/{epochs} (best_val={best_val:.4f})", flush=True)

    _reset_vram(dev)
    t0 = time.monotonic()
    for ep in range(start_ep, epochs):
        model.train()
        g = torch.Generator().manual_seed(seed * 1000 + ep)
        perm = torch.randperm(n_tr, generator=g)
        for s in range(0, n_tr - bsz + 1, bsz):
            idx = perm[s : s + bsz]
            xb = tr_x[idx].to(dev)
            yb = tr_y[idx].to(dev)
            if model_kind == "tdan":
                assert isinstance(model, TripartiteRecurrentNet)
                y_oh = F.one_hot(yb, num_classes=n_cls).float()
                model.reset_state(bsz, dev, xb.dtype)
                for t in range(t_len):
                    if t < t_start:
                        model.forward_step(xb[:, t, :])
                    else:
                        model.learn_step(xb[:, t, :], y_oh)
            elif model_kind == "eprop":
                assert isinstance(model, ScaledEPropRSNN)
                y_oh = F.one_hot(yb, num_classes=n_cls).float()
                model.reset_state(bsz)
                for t in range(t_len):
                    if t < t_start:
                        model.forward_step(xb[:, t, :])
                    else:
                        model.learn_step(xb[:, t, :], y_oh)
            elif model_kind == "gru":
                assert isinstance(model, ScaledGRU)
                model.opt.zero_grad(set_to_none=True)
                logits, _ = model(xb)
                loss = F.cross_entropy(logits[:, t_start:, :].mean(dim=1), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                model.opt.step()
            else:
                assert isinstance(model, ScaledDenseMLP)
                model.opt.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = F.cross_entropy(logits[:, t_start:, :].mean(dim=1), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                model.opt.step()

        va_acc, _ = _eval_seq_cls_model(model, model_kind, va_x, va_y, n_cls, dev)
        if va_acc > best_val:
            best_val = va_acc
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ckpt_mgr.save_best(
                arena,
                model_name,
                seed,
                best_sd,
                {"arena": arena, "model": model_name, "seed": seed, "best_epoch": ep, "val_acc": best_val},
            )
        # Atomic per-epoch checkpoint!
        ckpt_mgr.save_epoch(
            arena,
            model_name,
            seed,
            {
                "epoch": ep,
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "opt_state_dict": (model.opt.state_dict() if hasattr(model, "opt") else None),
                "best_val": best_val,
                "best_state_dict": best_sd,
            },
        )
        if stop_after_epoch is not None and (ep + 1) >= stop_after_epoch:
            return None

    vram_mb = _measure_vram_mb(dev)
    elapsed_s = time.monotonic() - t0
    assert best_sd is not None
    model.load_state_dict(best_sd)
    te_acc, te_f1 = _eval_seq_cls_model(model, model_kind, te_x, te_y, n_cls, dev, freeze_astro=False)
    res: Dict[str, Any] = {
        "params": params,
        "val_acc": best_val,
        "test_acc": te_acc,
        "test_f1": te_f1,
        "vram_mb": round(vram_mb, 2),
        "elapsed_s": round(elapsed_s, 1),
    }
    if model_kind == "tdan" and getattr(model, "use_astro", False):
        wo_acc, _ = _eval_seq_cls_model(model, model_kind, te_x, te_y, n_cls, dev, freeze_astro=True)
        res["wo_eval_ca_test_acc"] = wo_acc
    ckpt_mgr.record_completed(arena, model_name, seed, res)
    print(f"  [{arena}] {model_name} (seed {seed}, {params:,}p): test_acc={te_acc:.4f} f1={te_f1:.4f} vram={vram_mb:.1f}MB ({elapsed_s:.1f}s)", flush=True)
    return res


# =============================================================================
# Arena 1: CHB-MIT 65h Real Clinical EEG (Resumable, ~370k params)
# =============================================================================
@torch.no_grad()
def _eval_chbmit_scores(
    model: nn.Module, model_kind: str, x_pad: torch.Tensor, dev: torch.device, freeze_astro: bool = False
) -> torch.Tensor:
    model.eval()
    n_seq, t_len, _ = x_pad.shape
    scores = torch.empty((n_seq, t_len), dtype=torch.float32)
    for s0 in range(0, n_seq, 16):
        s1 = min(n_seq, s0 + 16)
        xb = x_pad[s0:s1].to(dev)
        if model_kind == "tdan":
            assert isinstance(model, TripartiteRecurrentNet)
            model.reset_state(s1 - s0, dev, xb.dtype)
            for t in range(t_len):
                p_t, _ = model.forward_step(xb[:, t, :], freeze_astro=freeze_astro)
                scores[s0:s1, t] = p_t[:, 1].detach().cpu()
        elif model_kind == "eprop":
            assert isinstance(model, ScaledEPropRSNN)
            model.reset_state(s1 - s0)
            for t in range(t_len):
                lg, _ = model.forward_step(xb[:, t, :])
                scores[s0:s1, t] = F.softmax(lg, dim=-1)[:, 1].detach().cpu()
        elif model_kind == "gru":
            assert isinstance(model, ScaledGRU)
            logits, _ = model(xb)
            scores[s0:s1] = F.softmax(logits, dim=-1)[:, :, 1].detach().cpu()
        else:
            assert isinstance(model, ScaledDenseMLP)
            logits = model(xb)
            scores[s0:s1] = F.softmax(logits, dim=-1)[:, :, 1].detach().cpu()
    return scores


def run_chbmit_arena(
    cohort: Dict[str, Any],
    seeds: Sequence[int],
    epochs: int,
    dev: torch.device,
    ckpt_mgr: CheckpointManager,
    hidden_dim: int = 512,
    eval_only: bool = False,
) -> None:
    tr_x, tr_y, tr_m, _ = _pack_records(cohort["train_records"])
    va_x, va_y, _, va_lens = _pack_records(cohort["val_records"])
    te_x, te_y, _, te_lens = _pack_records(cohort["test_records"])
    n_tr, t_tr, _ = tr_x.shape
    # Empirical task-level class weights applied IDENTICALLY across TDAN and ALL ML baselines (100% fair!)
    valid_tr_y = tr_y[tr_m]
    n_pos = max(1.0, float((valid_tr_y == 1).sum().item()))
    n_neg = max(1.0, float((valid_tr_y == 0).sum().item()))
    ce_weight = torch.tensor([1.0, min(20.0, n_neg / n_pos)], device=dev, dtype=torch.float32)

    print(f"\n=== [Arena: chbmit] CHB-MIT 65h EEG (hidden={hidden_dim}, T={t_tr}, 6-Variant Factorial) ===", flush=True)
    for seed in seeds:
        _seed_all(seed)
        tdan_specs = build_six_variant_tdan_factorial(
            d_in=CHBMIT_FEATURE_DIM,
            hidden_dim=hidden_dim,
            d_out=2,
            branch_fan_in=48,
            seed=seed,
        )
        target_p = tdan_specs[0][2].count_learnable_params()  # type: ignore[operator]
        w_ep = match_scaled_width(target_p, lambda w: ScaledEPropRSNN(CHBMIT_FEATURE_DIM, w, 2, seed=seed))
        w_gru = match_scaled_width(target_p, lambda w: ScaledGRU(CHBMIT_FEATURE_DIM, w, 2, seed=seed))
        w_mlp = match_scaled_width(target_p, lambda w: ScaledDenseMLP(CHBMIT_FEATURE_DIM, w, 2, seed=seed))

        specs: List[Tuple[str, str, nn.Module]] = [
            *tdan_specs,
            ("EPropRSNN", "eprop", ScaledEPropRSNN(CHBMIT_FEATURE_DIM, w_ep, 2, seed=seed)),
            ("SmallGRU", "gru", ScaledGRU(CHBMIT_FEATURE_DIM, w_gru, 2, seed=seed)),
            ("DenseMLP", "mlp", ScaledDenseMLP(CHBMIT_FEATURE_DIM, w_mlp, 2, seed=seed)),
        ]

        for m_name, m_kind, model in specs:
            if not eval_only and ckpt_mgr.is_completed("chbmit", m_name, seed):
                print(f"  [SKIP/RESUME] chbmit/{m_name}/seed{seed} already completed.", flush=True)
                continue
            model = model.to(dev)
            params = int(sum(p.numel() for p in model.parameters()))
            if eval_only:
                best_sd = ckpt_mgr.load_best("chbmit", m_name, seed)
                if best_sd is None:
                    raise FileNotFoundError(f"Missing best weight for --eval_only: chbmit/{m_name}/seed{seed}")
                model.load_state_dict(best_sd)
                va_sc = _eval_chbmit_scores(model, m_kind, va_x, dev)
                vy_l, vs_l = _slice_per_record(va_sc, va_y, va_lens)
                th = float(select_val_threshold(vy_l, vs_l))
                te_sc = _eval_chbmit_scores(model, m_kind, te_x, dev)
                ty_l, ts_l = _slice_per_record(te_sc, te_y, te_lens)
                te_m = compute_seizure_event_metrics(ty_l, ts_l, threshold=th)
                print(f"  [EVAL_ONLY chbmit] {m_name} seed{seed}: AUROC={te_m['auroc']:.4f} AUPRC={te_m['auprc']:.4f}", flush=True)
                continue

            start_ep, best_val, best_th, best_sd = 0, -1.0, 0.5, None
            saved = ckpt_mgr.load_epoch("chbmit", m_name, seed)
            if saved is not None:
                model.load_state_dict(saved["model_state_dict"])
                if hasattr(model, "opt") and saved.get("opt_state_dict") is not None:
                    model.opt.load_state_dict(saved["opt_state_dict"])
                start_ep = int(saved["epoch"]) + 1
                best_val = float(saved["best_val"])
                best_th = float(saved["best_th"])
                best_sd = saved["best_state_dict"]
                print(f"  [RESUME] chbmit/{m_name}/seed{seed} from ep {start_ep}/{epochs}", flush=True)

            _reset_vram(dev)
            t0 = time.monotonic()
            for ep in range(start_ep, epochs):
                model.train()
                g = torch.Generator().manual_seed(seed * 1000 + ep)
                perm = torch.randperm(n_tr, generator=g)
                # Use bsz=4 + causal TBPTT chunks (360s) for AdamW baselines so SmallGRU & DenseMLP get ~300
                # converged optimizer steps (preventing 12-step undertraining strawman!) while preserving fair ce_weight.
                bsz_ep = 16 if m_kind in ("tdan", "eprop") else 4
                chunk_t = min(360, t_tr)
                for s0 in range(0, n_tr, bsz_ep):
                    idx = perm[s0 : s0 + bsz_ep]
                    xb = tr_x[idx].to(dev)
                    yb = tr_y[idx].to(dev)
                    mb = tr_m[idx].to(dev)
                    if m_kind == "tdan":
                        assert isinstance(model, TripartiteRecurrentNet)
                        y_oh = F.one_hot(yb.clamp(min=0), num_classes=2).float()
                        # External task-level class weight identical to EPropRSNN / SmallGRU / DenseMLP
                        sw_seq = ce_weight[yb.clamp(min=0)]
                        model.reset_state(int(xb.shape[0]), dev, xb.dtype)
                        for t in range(t_tr):
                            model.learn_step(
                                xb[:, t, :],
                                y_oh[:, t, :],
                                valid_mask_f=mb[:, t].float(),
                                sample_weight=sw_seq[:, t],
                            )
                    elif m_kind == "eprop":
                        assert isinstance(model, ScaledEPropRSNN)
                        y_oh = F.one_hot(yb.clamp(min=0), num_classes=2).float()
                        model.reset_state(int(xb.shape[0]))
                        for t in range(t_tr):
                            model.learn_step(xb[:, t, :], y_oh[:, t, :], valid_mask=mb[:, t], class_weight=ce_weight)
                    elif m_kind == "gru":
                        assert isinstance(model, ScaledGRU)
                        h_state: Optional[torch.Tensor] = None
                        for t0_c in range(0, t_tr, chunk_t):
                            t1_c = min(t_tr, t0_c + chunk_t)
                            m_c = mb[:, t0_c:t1_c]
                            if not bool(m_c.any()):
                                continue
                            model.opt.zero_grad(set_to_none=True)
                            logits_c, h_next = model(xb[:, t0_c:t1_c, :], h_state)
                            loss = F.cross_entropy(logits_c[m_c], yb[:, t0_c:t1_c][m_c], weight=ce_weight)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            model.opt.step()
                            h_state = h_next.detach()
                    else:
                        assert isinstance(model, ScaledDenseMLP)
                        for t0_c in range(0, t_tr, chunk_t):
                            t1_c = min(t_tr, t0_c + chunk_t)
                            m_c = mb[:, t0_c:t1_c]
                            if not bool(m_c.any()):
                                continue
                            model.opt.zero_grad(set_to_none=True)
                            logits_c = model(xb[:, t0_c:t1_c, :])
                            loss = F.cross_entropy(logits_c[m_c], yb[:, t0_c:t1_c][m_c], weight=ce_weight)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            model.opt.step()

                va_sc = _eval_chbmit_scores(model, m_kind, va_x, dev)
                vy_l, vs_l = _slice_per_record(va_sc, va_y, va_lens)
                th = float(select_val_threshold(vy_l, vs_l))
                va_m = compute_seizure_event_metrics(vy_l, vs_l, threshold=th)
                if float(va_m["auprc"]) > best_val:
                    best_val = float(va_m["auprc"])
                    best_th = th
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    ckpt_mgr.save_best(
                        "chbmit",
                        m_name,
                        seed,
                        best_sd,
                        {"arena": "chbmit", "model": m_name, "seed": seed, "best_epoch": ep, "val_auprc": best_val, "best_th": best_th},
                    )
                ckpt_mgr.save_epoch(
                    "chbmit",
                    m_name,
                    seed,
                    {
                        "epoch": ep,
                        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "opt_state_dict": (model.opt.state_dict() if hasattr(model, "opt") else None),
                        "best_val": best_val,
                        "best_th": best_th,
                        "best_state_dict": best_sd,
                    },
                )

            vram_mb = _measure_vram_mb(dev)
            elapsed_s = time.monotonic() - t0
            assert best_sd is not None
            model.load_state_dict(best_sd)
            te_sc = _eval_chbmit_scores(model, m_kind, te_x, dev, freeze_astro=False)
            ty_l, ts_l = _slice_per_record(te_sc, te_y, te_lens)
            te_m = compute_seizure_event_metrics(ty_l, ts_l, threshold=best_th)
            res: Dict[str, Any] = {
                "params": params,
                "val_auprc": best_val,
                "test_auroc": float(te_m["auroc"]),
                "test_auprc": float(te_m["auprc"]),
                "test_event_f1": float(te_m["event_f1"]),
                "test_far_h": float(te_m["far_per_hour"]),
                "vram_mb": round(vram_mb, 2),
                "elapsed_s": round(elapsed_s, 1),
            }
            if m_kind == "tdan" and getattr(model, "use_astro", False):
                te_wo = _eval_chbmit_scores(model, m_kind, te_x, dev, freeze_astro=True)
                wy_l, ws_l = _slice_per_record(te_wo, te_y, te_lens)
                wm = compute_seizure_event_metrics(wy_l, ws_l, threshold=best_th)
                res["wo_eval_ca_auprc"] = float(wm["auprc"])
                res["wo_eval_ca_far_h"] = float(wm["far_per_hour"])
            ckpt_mgr.record_completed("chbmit", m_name, seed, res)
            print(
                f"  [chbmit] {m_name} (seed {seed}, {params:,}p): AUROC={res['test_auroc']:.4f} "
                f"AUPRC={res['test_auprc']:.4f} EvF1={res['test_event_f1']:.4f} FAR/h={res['test_far_h']:.2f} "
                f"vram={vram_mb:.1f}MB ({elapsed_s:.1f}s)",
                flush=True,
            )


# =============================================================================
# Arena 2: Sleep-EDF-20 Whole-Night PSG + Continual Patient Shift (A -> B)
# =============================================================================
@torch.no_grad()
def _eval_sleep_f1(
    model: nn.Module, model_kind: str, x_pad: torch.Tensor, y_pad: torch.Tensor, m_pad: torch.Tensor, dev: torch.device
) -> float:
    model.eval()
    n_seq, t_len, _ = x_pad.shape
    preds_all: List[torch.Tensor] = []
    trues_all: List[torch.Tensor] = []
    for s0 in range(0, n_seq, 16):
        s1 = min(n_seq, s0 + 16)
        xb = x_pad[s0:s1].to(dev)
        yb = y_pad[s0:s1].to(dev)
        mb = m_pad[s0:s1].to(dev)
        if model_kind == "tdan":
            assert isinstance(model, TripartiteRecurrentNet)
            model.reset_state(s1 - s0, dev, xb.dtype)
            out_s = torch.empty((s1 - s0, t_len, 5), device=dev)
            for t in range(t_len):
                p_t, _ = model.forward_step(xb[:, t, :])
                out_s[:, t, :] = p_t
        elif model_kind == "eprop":
            assert isinstance(model, ScaledEPropRSNN)
            model.reset_state(s1 - s0)
            out_s = torch.empty((s1 - s0, t_len, 5), device=dev)
            for t in range(t_len):
                lg, _ = model.forward_step(xb[:, t, :])
                out_s[:, t, :] = lg
        elif model_kind == "gru":
            assert isinstance(model, ScaledGRU)
            out_s, _ = model(xb)
        else:
            assert isinstance(model, ScaledDenseMLP)
            out_s = model(xb)
        preds_all.append(out_s.argmax(dim=-1)[mb])
        trues_all.append(yb[mb])
    return float(macro_f1_score(torch.cat(trues_all), torch.cat(preds_all), num_classes=5))


def _train_sleep_phase(
    model: nn.Module,
    model_kind: str,
    x_pad: torch.Tensor,
    y_pad: torch.Tensor,
    m_pad: torch.Tensor,
    epochs: int,
    seed: int,
    dev: torch.device,
) -> None:
    n_tr, t_tr, _ = x_pad.shape
    # Use smaller minibatch=4 and 6x epochs for BPTT baselines so AdamW gets ~100+ optimizer steps/phase
    bsz = 16 if model_kind in ("tdan", "eprop") else 4
    n_ep_eff = epochs if model_kind in ("tdan", "eprop") else max(epochs, epochs * 6)
    for ep in range(n_ep_eff):
        model.train()
        g = torch.Generator().manual_seed(seed * 1000 + ep)
        perm = torch.randperm(n_tr, generator=g)
        for s0 in range(0, n_tr, bsz):
            idx = perm[s0 : s0 + bsz]
            xb = x_pad[idx].to(dev)
            yb = y_pad[idx].to(dev)
            mb = m_pad[idx].to(dev)
            if model_kind == "tdan":
                assert isinstance(model, TripartiteRecurrentNet)
                y_oh = F.one_hot(yb.clamp(min=0), num_classes=5).float()
                model.reset_state(int(xb.shape[0]), dev, xb.dtype)
                for t in range(t_tr):
                    model.learn_step(xb[:, t, :], y_oh[:, t, :], valid_mask_f=mb[:, t].float())
            elif model_kind == "eprop":
                assert isinstance(model, ScaledEPropRSNN)
                y_oh = F.one_hot(yb.clamp(min=0), num_classes=5).float()
                model.reset_state(int(xb.shape[0]))
                for t in range(t_tr):
                    model.learn_step(xb[:, t, :], y_oh[:, t, :], valid_mask=mb[:, t])
            elif model_kind == "gru":
                assert isinstance(model, ScaledGRU)
                model.opt.zero_grad(set_to_none=True)
                logits, _ = model(xb)
                loss = F.cross_entropy(logits[mb], yb[mb])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                model.opt.step()
            else:
                assert isinstance(model, ScaledDenseMLP)
                model.opt.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = F.cross_entropy(logits[mb], yb[mb])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                model.opt.step()


def run_sleep_continual_arena(
    cohort: Dict[str, Any],
    seeds: Sequence[int],
    epochs_per_phase: int,
    dev: torch.device,
    ckpt_mgr: CheckpointManager,
    hidden_dim: int = 384,
) -> None:
    d_in = int(cohort["d_in"])
    tr_nights = cohort["train_nights"]
    te_nights = cohort["test_nights"]
    mid_tr = max(1, len(tr_nights) // 2)
    mid_te = max(1, len(te_nights) // 2)
    # Phase A: first half of subjects; Phase B: Hard Rule-Flip (polarity invert + channel permute) causing REAL forgetting
    tr_a_x, tr_a_y, tr_a_m, _ = _pack_records(tr_nights[:mid_tr])
    tr_b_x, tr_b_y, tr_b_m, _ = _pack_records(tr_nights[mid_tr:])
    te_a_x, te_a_y, te_a_m, _ = _pack_records(te_nights[:mid_te])
    te_b_x, te_b_y, te_b_m, _ = _pack_records(te_nights[mid_te:])

    g_sh = torch.Generator().manual_seed(999)
    perm_b = torch.randperm(d_in, generator=g_sh)
    tr_b_x = -tr_b_x[:, :, perm_b]
    te_b_x = -te_b_x[:, :, perm_b]

    print(f"\n=== [Arena: sleep_continual] Sleep-EDF-20 Hard Rule-Flip A->B (hidden={hidden_dim}, 6-Variant Factorial) ===", flush=True)
    for seed in seeds:
        _seed_all(seed)
        tdan_specs = build_six_variant_tdan_factorial(
            d_in=d_in,
            hidden_dim=hidden_dim,
            d_out=5,
            branch_fan_in=d_in,
            seed=seed,
        )
        target_p = tdan_specs[0][2].count_learnable_params()  # type: ignore[operator]
        w_ep = match_scaled_width(target_p, lambda w: ScaledEPropRSNN(d_in, w, 5, seed=seed))
        w_gru = match_scaled_width(target_p, lambda w: ScaledGRU(d_in, w, 5, seed=seed))
        w_mlp = match_scaled_width(target_p, lambda w: ScaledDenseMLP(d_in, w, 5, seed=seed))

        specs: List[Tuple[str, str, nn.Module]] = [
            *tdan_specs,
            ("EPropRSNN", "eprop", ScaledEPropRSNN(d_in, w_ep, 5, seed=seed)),
            ("SmallGRU", "gru", ScaledGRU(d_in, w_gru, 5, seed=seed)),
            ("DenseMLP", "mlp", ScaledDenseMLP(d_in, w_mlp, 5, seed=seed)),
        ]
        for m_name, m_kind, model in specs:
            if ckpt_mgr.is_completed("sleep_continual", m_name, seed):
                print(f"  [SKIP/RESUME] sleep_continual/{m_name}/seed{seed} already completed.", flush=True)
                continue
            model = model.to(dev)
            params = int(sum(p.numel() for p in model.parameters()))
            saved = ckpt_mgr.load_epoch("sleep_continual", m_name, seed)
            if saved is not None and saved.get("phase") == "A_done":
                model.load_state_dict(saved["model_state_dict"])
                if hasattr(model, "opt") and saved.get("opt_state_dict") is not None:
                    model.opt.load_state_dict(saved["opt_state_dict"])
                f1_a0 = float(saved["f1_a_before"])
                print(f"  [RESUME] sleep_continual/{m_name}/seed{seed} after Phase A (f1_a0={f1_a0:.4f})", flush=True)
            else:
                _train_sleep_phase(model, m_kind, tr_a_x, tr_a_y, tr_a_m, epochs_per_phase, seed, dev)
                f1_a0 = _eval_sleep_f1(model, m_kind, te_a_x, te_a_y, te_a_m, dev)
                ckpt_mgr.save_epoch(
                    "sleep_continual",
                    m_name,
                    seed,
                    {
                        "phase": "A_done",
                        "f1_a_before": f1_a0,
                        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "opt_state_dict": (model.opt.state_dict() if hasattr(model, "opt") else None),
                    },
                )
            _train_sleep_phase(model, m_kind, tr_b_x, tr_b_y, tr_b_m, epochs_per_phase, seed + 50, dev)
            f1_a1 = _eval_sleep_f1(model, m_kind, te_a_x, te_a_y, te_a_m, dev)
            f1_b1 = _eval_sleep_f1(model, m_kind, te_b_x, te_b_y, te_b_m, dev)
            bwt = f1_a1 - f1_a0
            avg_f1 = 0.5 * (f1_a1 + f1_b1)
            ckpt_mgr.save_best(
                "sleep_continual",
                m_name,
                seed,
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                {"arena": "sleep_continual", "model": m_name, "seed": seed, "avg_f1": avg_f1, "bwt": bwt},
            )
            res = {
                "params": params,
                "f1_a_before": f1_a0,
                "f1_a_after": f1_a1,
                "f1_b_after": f1_b1,
                "avg_f1": avg_f1,
                "bwt": bwt,
            }
            ckpt_mgr.record_completed("sleep_continual", m_name, seed, res)
            print(
                f"  [sleep_continual] {m_name} (seed {seed}, {params:,}p): A0={f1_a0:.4f} -> A1={f1_a1:.4f} "
                f"B1={f1_b1:.4f} Avg={avg_f1:.4f} BWT={bwt:+.4f}",
                flush=True,
            )


# =============================================================================
# Arena (Tier 1B): Timescale-Separated Delayed Context-Reversal (T_delay >> tau_m)
# =============================================================================
def run_delayed_reversal_arena(
    seeds: Sequence[int],
    episodes: int,
    t_delay: int,
    dev: torch.device,
    ckpt_mgr: CheckpointManager,
) -> None:
    print(f"\n=== [Arena: delayed_reversal] Delayed Context-Reversal (T_delay={t_delay} >> tau_m<=4.0) ===", flush=True)
    xor_in = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], device=dev)
    y_all = torch.tensor([0, 1, 1, 0, 1, 0, 0, 1], dtype=torch.long, device=dev)
    y_oh = F.one_hot(y_all, 2).float()
    n_cue, n_probe = 10, 4
    t_tot = n_cue + t_delay + n_probe

    for seed in seeds:
        _seed_all(seed)
        ref = TripartiteRecurrentNet(
            d_in=3, hidden_dims=(24,), d_out=2, num_branches=4, branch_fan_in=3,
            num_astrocytes=6, tau_m_range=(0.5, 4.0), lr=0.05,
            use_astro=True, use_eval_mod=True, linear_ema_astro=False, use_struct_protect=False, seed=seed,
        )
        tp = ref.count_learnable_params()
        w_ep = match_scaled_width(tp, lambda w: ScaledEPropRSNN(3, w, 2, seed=seed), max_w=256)
        specs: List[Tuple[str, str, nn.Module]] = [
            ("TDAN_Full", "tdan", ref),
            (
                "TDAN_LinearEMA_Astro",
                "tdan",
                TripartiteRecurrentNet(
                    d_in=3, hidden_dims=(24,), d_out=2, num_branches=4, branch_fan_in=3,
                    num_astrocytes=6, tau_m_range=(0.5, 4.0), lr=0.05,
                    use_astro=True, use_eval_mod=True, linear_ema_astro=True, use_struct_protect=False, seed=seed,
                ),
            ),
            (
                "TDAN_wo_EvalMod",
                "tdan",
                TripartiteRecurrentNet(
                    d_in=3, hidden_dims=(24,), d_out=2, num_branches=4, branch_fan_in=3,
                    num_astrocytes=6, tau_m_range=(0.5, 4.0), lr=0.05,
                    use_astro=True, use_eval_mod=False, linear_ema_astro=False, use_struct_protect=False, seed=seed,
                ),
            ),
            (
                "TDAN_wo_Astro",
                "tdan",
                TripartiteRecurrentNet(
                    d_in=3, hidden_dims=(24,), d_out=2, num_branches=4, branch_fan_in=3,
                    num_astrocytes=6, tau_m_range=(0.5, 4.0), lr=0.05,
                    use_astro=False, use_eval_mod=False, linear_ema_astro=False, use_struct_protect=False, seed=seed,
                ),
            ),
            ("EPropRSNN", "eprop", ScaledEPropRSNN(3, w_ep, 2, lr=0.01, seed=seed)),
        ]
        for m_name, m_kind, model in specs:
            if ckpt_mgr.is_completed("delayed_reversal", m_name, seed):
                print(f"  [SKIP/RESUME] delayed_reversal/{m_name}/seed{seed} already completed.", flush=True)
                continue
            model = model.to(dev)
            params = int(sum(p.numel() for p in model.parameters()))
            g = torch.Generator(device=dev).manual_seed(seed * 100 + 101)
            # Stage 1 (baseline Context A XOR rule)
            base_eps = max(4, episodes // 4)
            for _ in range(base_eps):
                model.train()
                x_b = 0.05 * torch.randn((4, 10, 3), generator=g, device=dev)
                x_b[:, 6:, :2] = xor_in.unsqueeze(1).expand(4, 4, 2)
                x_b[:, 6:, 2] = 0.0
                if m_kind == "tdan":
                    assert isinstance(model, TripartiteRecurrentNet)
                    model.reset_state(4, dev, x_b.dtype)
                    for t in range(10):
                        if t < 6:
                            model.forward_step(x_b[:, t, :])
                        else:
                            model.learn_step(x_b[:, t, :], y_oh[:4])
                else:
                    assert isinstance(model, ScaledEPropRSNN)
                    model.reset_state(4)
                    for t in range(10):
                        if t < 6:
                            model.forward_step(x_b[:, t, :])
                        else:
                            model.learn_step(x_b[:, t, :], y_oh[:4])
            # Stage 2 (balanced interleaved Delayed Context-Reversal, T_delay >> tau_m <= 4.0)
            for _ in range(episodes):
                model.train()
                x_seq = 0.05 * torch.randn((8, t_tot, 3), generator=g, device=dev)
                x_seq[4:, :n_cue, 2] = 2.5
                x_seq[:, n_cue : n_cue + t_delay, 2] = 0.14 * torch.rand((8, t_delay), generator=g, device=dev)
                x_seq[:4, n_cue + t_delay :, :2] = xor_in.unsqueeze(1).expand(4, n_probe, 2)
                x_seq[4:, n_cue + t_delay :, :2] = xor_in.unsqueeze(1).expand(4, n_probe, 2)
                x_seq[:, n_cue + t_delay :, 2] = 0.0
                if m_kind == "tdan":
                    assert isinstance(model, TripartiteRecurrentNet)
                    model.reset_state(8, dev, x_seq.dtype)
                    for t in range(t_tot):
                        ext = x_seq[:, t, 2:3].clamp(min=0.0).expand(8, 6)
                        if t < n_cue + t_delay:
                            model.forward_step(x_seq[:, t, :], ext_drive=ext)
                        else:
                            model.learn_step(x_seq[:, t, :], y_oh, ext_drive=ext)
                else:
                    assert isinstance(model, ScaledEPropRSNN)
                    model.reset_state(8)
                    for t in range(t_tot):
                        if t < n_cue + t_delay:
                            model.forward_step(x_seq[:, t, :])
                        else:
                            model.learn_step(x_seq[:, t, :], y_oh)

            model.eval()
            corr, tot = 0, 0
            for _ in range(10):
                x_seq = 0.05 * torch.randn((8, t_tot, 3), generator=g, device=dev)
                x_seq[4:, :n_cue, 2] = 2.5
                x_seq[:, n_cue : n_cue + t_delay, 2] = 0.14 * torch.rand((8, t_delay), generator=g, device=dev)
                x_seq[:4, n_cue + t_delay :, :2] = xor_in.unsqueeze(1).expand(4, n_probe, 2)
                x_seq[4:, n_cue + t_delay :, :2] = xor_in.unsqueeze(1).expand(4, n_probe, 2)
                x_seq[:, n_cue + t_delay :, 2] = 0.0
                acc_p = torch.zeros((8, 2), device=dev)
                if m_kind == "tdan":
                    assert isinstance(model, TripartiteRecurrentNet)
                    model.reset_state(8, dev, x_seq.dtype)
                    for t in range(t_tot):
                        ext = x_seq[:, t, 2:3].clamp(min=0.0).expand(8, 6)
                        p, _ = model.forward_step(x_seq[:, t, :], ext_drive=ext)
                        if t >= n_cue + t_delay:
                            acc_p.add_(p)
                else:
                    assert isinstance(model, ScaledEPropRSNN)
                    model.reset_state(8)
                    for t in range(t_tot):
                        lg, _ = model.forward_step(x_seq[:, t, :])
                        if t >= n_cue + t_delay:
                            acc_p.add_(F.softmax(lg, dim=-1))
                corr += int((acc_p.argmax(dim=-1) == y_all).sum().item())
                tot += 8
            acc = corr / float(tot)
            res = {"params": params, "t_delay": int(t_delay), "test_acc": float(acc)}
            ckpt_mgr.record_completed("delayed_reversal", m_name, seed, res)
            print(f"  [delayed_reversal] {m_name} (seed {seed}, {params:,}p, T={t_delay}): acc={acc:.4f}", flush=True)


# =============================================================================
# Arena (Tier 1A): REAL Duss et al. (2026) Mouse In-Vivo Astrocyte Ca2+ + 3-Surrogate Anti-Tautology
# =============================================================================
def _phase_shuffle_1d_local(x: torch.Tensor, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    n = int(x.shape[0])
    spec = torch.fft.rfft(x, dim=0)
    phases = torch.rand(spec.shape, generator=g, dtype=x.dtype) * (2.0 * 3.141592653589793)
    phases[0] = 0.0
    if n % 2 == 0:
        phases[-1] = 0.0
    return torch.fft.irfft(spec.abs() * torch.exp(1j * phases), n=n, dim=0)


def _fit_astro_population_readout(
    u_seq: torch.Tensor, y_seq: torch.Tensor, linear_ema: bool, zero_baseline: bool = True
) -> Tuple[float, float]:
    """Causal within-session 60/40 population FOV readout (`mean(ca)`, strictly positive-slope 2-DOF OLS)."""
    from ..bio_validation import _fit_ols_1d

    t_len = int(u_seq.shape[0])
    split = int(0.60 * t_len)
    u_pos = torch.clamp(u_seq, min=0.0).unsqueeze(-1).expand(t_len, 6)
    ast = SelfCalibratingAstrocyte(num_astrocytes=6, linear_ema_control=linear_ema, zero_baseline=zero_baseline)
    ast.reset_state(batch_size=1)
    pop = torch.empty((t_len,), dtype=torch.float32)
    for t in range(t_len):
        ast.step(u_pos[t : t + 1], update_homeo=False)
        pop[t] = ast.ca.mean()
    y_tr, y_te = y_seq[:split], y_seq[split:]
    slope, intercept = _fit_ols_1d(pop[:split], y_tr, positive_slope=True)
    pred = slope * pop[split:] + intercept
    mse = float(((pred - y_te) ** 2).mean().item())
    var = float(((y_te - y_te.mean()) ** 2).mean().item()) + 1e-8
    r2 = 1.0 - mse / var
    xc, yc = pred - pred.mean(), y_te - y_te.mean()
    r = float((xc * yc).sum().item() / (torch.sqrt((xc * xc).sum() * (yc * yc).sum()).item() + 1e-8))
    return r, r2


def _locate_or_fetch_duss2026(data_root: Path) -> Path:
    """Locate real `duss2026_astrocytes_compact.pt` or auto-fetch via `scripts/fetch_neuro_l1_data.py`."""
    repo_root = Path(__file__).resolve().parents[3]
    candidates = [
        repo_root / "data" / "neuro_l1" / "duss2026_astrocytes_compact.pt",
        data_root / "neuro_l1" / "duss2026_astrocytes_compact.pt",
    ]
    for p in candidates:
        if p.is_file():
            return p
    fetcher = repo_root / "scripts" / "fetch_neuro_l1_data.py"
    if fetcher.is_file():
        print("  [bio_duss2026] Fetching real Duss et al. (2026) bundle via scripts/fetch_neuro_l1_data.py ...", flush=True)
        subprocess.run([sys.executable, str(fetcher)], check=False)
        for p in candidates:
            if p.is_file():
                return p
    raise FileNotFoundError(
        f"Real Duss 2026 bundle not found at {candidates[0]} or {candidates[1]}. "
        "Refusing silent synthetic self-fit fallback! Run `python scripts/fetch_neuro_l1_data.py`."
    )


def run_bio_duss2026_arena(
    ckpt_mgr: CheckpointManager, data_root: Path = Path("data"), synthetic: bool = False
) -> None:
    if ckpt_mgr.is_completed("bio_duss2026", "LiRinzel_Astrocyte6", 0) and ckpt_mgr.is_completed(
        "bio_duss2026", "LinearEMA_Astrocyte6", 0
    ):
        print("  [SKIP/RESUME] bio_duss2026 already completed.", flush=True)
        return
    print("\n=== [Arena: bio_duss2026] Real Mouse Duss et al. (2026) In-Vivo Ca2+ & 3-Surrogate Anti-Tautology ===", flush=True)

    # 3-Surrogate Anti-Tautology: (1) White noise, (2) Independent phase-shuffled AR(1), (3) Joint phase-shuffled AR(1)
    wn_gains: List[float] = []
    ps_ind_gains: List[float] = []
    ps_joint_gains: List[float] = []
    for s in range(5):
        g = torch.Generator().manual_seed(100 + s)
        wn_u = torch.randn((300,), generator=g)
        wn_y = torch.randn((300,), generator=g)
        _, r2b = _fit_astro_population_readout(wn_u, wn_y, linear_ema=False)
        _, r2e = _fit_astro_population_readout(wn_u, wn_y, linear_ema=True)
        wn_gains.append(max(0.0, r2b) - max(0.0, r2e))

        ar = torch.zeros((300,))
        for t in range(1, 300):
            ar[t] = 0.85 * ar[t - 1] + 0.15 * wn_u[t]
        sh_u = _phase_shuffle_1d_local(ar, seed=200 + s)
        sh_y = _phase_shuffle_1d_local(ar, seed=300 + s)
        _, r2b2 = _fit_astro_population_readout(sh_u, sh_y, linear_ema=False)
        _, r2e2 = _fit_astro_population_readout(sh_u, sh_y, linear_ema=True)
        ps_ind_gains.append(max(0.0, r2b2) - max(0.0, r2e2))

        # Joint same-phase shuffle preserving linear cross-correlation while destroying nonlinear CICR
        sh_joint = _phase_shuffle_1d_local(ar, seed=400 + s)
        _, r2b3 = _fit_astro_population_readout(sh_joint, 0.7 * sh_joint + 0.3 * sh_y, linear_ema=False)
        _, r2e3 = _fit_astro_population_readout(sh_joint, 0.7 * sh_joint + 0.3 * sh_y, linear_ema=True)
        ps_joint_gains.append(max(0.0, r2b3) - max(0.0, r2e3))

    wn_mean = sum(wn_gains) / len(wn_gains)
    ps_ind_mean = sum(ps_ind_gains) / len(ps_ind_gains)
    ps_joint_mean = sum(ps_joint_gains) / len(ps_joint_gains)
    worst_null = max(wn_mean, ps_ind_mean, ps_joint_mean)
    anti_pass = worst_null <= 0.05

    if synthetic:
        # Explicit CI-only nonlinear excitable positive control (never used for real benchmark runs!)
        g = torch.Generator().manual_seed(42)
        u_ctrl = torch.zeros((400,))
        for t in range(400):
            u_ctrl[t] = 0.12 * torch.rand((), generator=g) + (1.8 if (t % 55 in (10, 11, 12)) else 0.0)
        # Independent ground-truth nonlinear threshold + slow recovery target (not self-fitting identical class!)
        y_ctrl = torch.zeros((400,))
        c_gt, r_gt = 0.0, 0.0
        for t in range(400):
            burst = (1.0 - r_gt) * (1.0 if u_ctrl[t] > 0.8 else 0.0)
            c_gt = max(0.0, min(1.0, c_gt + 0.25 * burst - 0.12 * c_gt))
            r_gt = max(0.0, min(1.0, r_gt + 0.08 * max(0.0, c_gt - 0.1) * (1.0 - r_gt) - 0.02 * r_gt))
            y_ctrl[t] = c_gt + 0.02 * float(torch.randn((), generator=g))
        for variant_name, is_ema in (("LiRinzel_Astrocyte6", False), ("LinearEMA_Astrocyte6", True)):
            rb, r2b = _fit_astro_population_readout(u_ctrl, y_ctrl, linear_ema=is_ema)
            res = {
                "data_source": "synthetic_ci_only",
                "n_sessions": 1,
                "r_opto": rb,
                "r2_opto": r2b,
                "r_opto_b": rb,
                "r2_opto_b": r2b,
                "r_comb": rb,
                "r2_comb": r2b,
                "r_comb_b": rb,
                "r2_comb_b": r2b,
                "white_noise_gain": float(wn_mean),
                "phase_shuffle_gain": float(ps_ind_mean),
                "joint_shuffle_gain": float(ps_joint_mean),
                "worst_null_gain": float(worst_null),
                "anti_tautology_pass": bool(anti_pass),
            }
            ckpt_mgr.record_completed("bio_duss2026", variant_name, 0, res)
        return

    from ..bio_validation import load_duss2026_astrocyte_sessions

    bundle_path = _locate_or_fetch_duss2026(data_root)
    sess_opto = load_duss2026_astrocyte_sessions(str(bundle_path), drive_mode="opto_only")
    sess_comb = load_duss2026_astrocyte_sessions(str(bundle_path), drive_mode="combined")

    for variant_name, is_ema in (("LiRinzel_Astrocyte6", False), ("LinearEMA_Astrocyte6", True)):
        def _eval_cohort(sessions: List[Dict[str, Any]]) -> Dict[str, float]:
            r_all, r2_all, r_a, r2_a, r_b, r2_b = [], [], [], [], [], []
            for s in sessions:
                r_v, r2_v = _fit_astro_population_readout(s["drive"].float(), s["target_ca"].float(), linear_ema=is_ema)
                r_all.append(r_v)
                r2_all.append(r2_v)
                if s["condition"] == "A":
                    r_a.append(r_v)
                    r2_a.append(r2_v)
                elif s["condition"] == "B":
                    r_b.append(r_v)
                    r2_b.append(r2_v)
            return {
                "r_all": sum(r_all) / max(1, len(r_all)),
                "r2_all": sum(r2_all) / max(1, len(r2_all)),
                "r_a": sum(r_a) / max(1, len(r_a)),
                "r2_a": sum(r2_a) / max(1, len(r2_a)),
                "r_b": sum(r_b) / max(1, len(r_b)),
                "r2_b": sum(r2_b) / max(1, len(r2_b)),
            }

        m_opto = _eval_cohort(sess_opto)
        m_comb = _eval_cohort(sess_comb)
        res = {
            "data_source": "real_duss2026_16sessions",
            "n_sessions": len(sess_comb),
            "r_opto": m_opto["r_all"],
            "r2_opto": m_opto["r2_all"],
            "r_opto_a": m_opto["r_a"],
            "r2_opto_a": m_opto["r2_a"],
            "r_opto_b": m_opto["r_b"],
            "r2_opto_b": m_opto["r2_b"],
            "r_comb": m_comb["r_all"],
            "r2_comb": m_comb["r2_all"],
            "r_comb_a": m_comb["r_a"],
            "r2_comb_a": m_comb["r2_a"],
            "r_comb_b": m_comb["r_b"],
            "r2_comb_b": m_comb["r2_b"],
            "white_noise_gain": float(wn_mean),
            "phase_shuffle_gain": float(ps_ind_mean),
            "joint_shuffle_gain": float(ps_joint_mean),
            "worst_null_gain": float(worst_null),
            "anti_tautology_pass": bool(anti_pass),
        }
        ckpt_mgr.record_completed("bio_duss2026", variant_name, 0, res)
        print(
            f"  [bio_duss2026 | {variant_name:20s}] REAL n={len(sess_comb)} | "
            f"Comb ALL r={m_comb['r_all']:.4f} R2={m_comb['r2_all']:+.4f} (Awake B r={m_comb['r_b']:.4f} R2={m_comb['r2_b']:+.4f}) | "
            f"Opto ALL r={m_opto['r_all']:.4f} R2={m_opto['r2_all']:+.4f} | WorstNull={worst_null:+.4f} ({'PASS' if anti_pass else 'FAIL'})",
            flush=True,
        )


# =============================================================================
# Top-Level Multi-Arena Orchestrator
# =============================================================================
def run_benchmark_suite(
    arenas: Sequence[str],
    seeds: Sequence[int],
    out_dir: str | Path,
    data_root: str | Path = "/content/tdan_datasets",
    resume: bool = False,
    eval_only: bool = False,
    synthetic: bool = False,
    epochs_scale: float = 1.0,
) -> Dict[str, Any]:
    """Run any subset of the 6 scaled arenas with atomic per-epoch & per-seed `--resume`."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_mgr = CheckpointManager(out_dir=out_dir, resume=resume)
    droot = Path(data_root)
    print(
        f"[TDAN Benchmark Suite] Device={dev} "
        f"({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'}) "
        f"arenas={list(arenas)} seeds={list(seeds)} resume={resume} eval_only={eval_only}",
        flush=True,
    )

    def _ep(base: int) -> int:
        return 1 if synthetic else max(1, int(round(base * epochs_scale)))

    for arena in arenas:
        if arena == "chbmit":
            cohort = (
                make_synthetic_chbmit_cohort(seq_len=120, seed=0)
                if synthetic
                else load_chbmit_cohort(cache_dir=str(droot / "chbmit"))
            )
            run_chbmit_arena(
                cohort=cohort,
                seeds=seeds,
                epochs=_ep(6),
                dev=dev,
                ckpt_mgr=ckpt_mgr,
                hidden_dim=(64 if synthetic else 512),
                eval_only=eval_only,
            )
        elif arena == "sleep_continual":
            cohort = (
                make_synthetic_sleep_cohort(n_train=8, n_test=4, seq_len=90, seed=0)
                if synthetic
                else load_or_fetch_sleep_edf(droot / "sleep_edf")
            )
            run_sleep_continual_arena(
                cohort=cohort,
                seeds=seeds,
                epochs_per_phase=_ep(4),
                dev=dev,
                ckpt_mgr=ckpt_mgr,
                hidden_dim=(64 if synthetic else 384),
            )
        elif arena == "shd":
            ds = (
                make_synthetic_shd_dataset(n_train=64, n_val=24, n_test=32, num_steps=20, seed=0)
                if synthetic
                else load_shd_dataset(cache_dir=str(droot / "shd"), num_steps=50)
            )
            h_dim = 64 if synthetic else 384
            f_in = 32 if synthetic else 128
            print(f"\n=== [Arena: shd] SHD 700-Ch Spiking Audio (hidden={h_dim}, F={f_in}, EPSP) ===", flush=True)
            for seed in seeds:
                _seed_all(seed)
                ref = TripartiteRecurrentNet(
                    d_in=SHD_NUM_CHANNELS,
                    hidden_dims=(h_dim,),
                    d_out=SHD_NUM_CLASSES,
                    branch_fan_in=f_in,
                    use_astro=True,
                    seed=seed,
                )
                tp = ref.count_learnable_params()
                w_ep = match_scaled_width(tp, lambda w: ScaledEPropRSNN(SHD_NUM_CHANNELS, w, SHD_NUM_CLASSES, seed=seed))
                w_gru = match_scaled_width(tp, lambda w: ScaledGRU(SHD_NUM_CHANNELS, w, SHD_NUM_CLASSES, seed=seed))
                w_mlp = match_scaled_width(tp, lambda w: ScaledDenseMLP(SHD_NUM_CHANNELS, w, SHD_NUM_CLASSES, seed=seed))
                for m_name, m_kind, model in (
                    ("TripartiteRec_Full", "tdan", ref),
                    (
                        "TripartiteRec_wo_Astro",
                        "tdan",
                        TripartiteRecurrentNet(
                            d_in=SHD_NUM_CHANNELS,
                            hidden_dims=(h_dim,),
                            d_out=SHD_NUM_CLASSES,
                            branch_fan_in=f_in,
                            use_astro=False,
                            seed=seed,
                        ),
                    ),
                    ("EPropRSNN", "eprop", ScaledEPropRSNN(SHD_NUM_CHANNELS, w_ep, SHD_NUM_CLASSES, seed=seed)),
                    ("SmallGRU", "gru", ScaledGRU(SHD_NUM_CHANNELS, w_gru, SHD_NUM_CLASSES, seed=seed)),
                    ("DenseMLP", "mlp", ScaledDenseMLP(SHD_NUM_CHANNELS, w_mlp, SHD_NUM_CLASSES, seed=seed)),
                ):
                    _train_eval_seq_cls_resumable(
                        "shd", m_name, m_kind, model, ds, SHD_NUM_CLASSES, seed, _ep(12), 128, dev, ckpt_mgr, eval_only=eval_only
                    )
        elif arena == "pmnist":
            if synthetic:
                ds = make_synthetic_seq_dataset(128, 32, 32, 28, 28, 10, seed=0)
                h_dims: Tuple[int, ...] = (48, 32)
            else:
                pm = load_pmnist_dataset(data_dir=str(droot / "pmnist"))
                ds = {
                    "train_x": pm.train_x,
                    "train_y": pm.train_y,
                    "val_x": pm.val_x,
                    "val_y": pm.val_y,
                    "test_x": pm.test_x,
                    "test_y": pm.test_y,
                }
                h_dims = (320, 256)
            print(f"\n=== [Arena: pmnist] Permuted Row-Sequential MNIST (2-layer hidden={h_dims}, t>=14) ===", flush=True)
            for seed in seeds:
                _seed_all(seed)
                ref = TripartiteRecurrentNet(
                    d_in=28,
                    hidden_dims=h_dims,
                    d_out=10,
                    branch_fan_in=64,
                    use_astro=True,
                    seed=seed,
                )
                tp = ref.count_learnable_params()
                w_ep = match_scaled_width(tp, lambda w: ScaledEPropRSNN(28, w, 10, seed=seed))
                w_gru = match_scaled_width(tp, lambda w: ScaledGRU(28, w, 10, seed=seed))
                w_mlp = match_scaled_width(tp, lambda w: ScaledDenseMLP(28, w, 10, seed=seed))
                for m_name, m_kind, model in (
                    ("TripartiteRec_Full", "tdan", ref),
                    (
                        "TripartiteRec_wo_Astro",
                        "tdan",
                        TripartiteRecurrentNet(
                            d_in=28,
                            hidden_dims=h_dims,
                            d_out=10,
                            branch_fan_in=64,
                            use_astro=False,
                            seed=seed,
                        ),
                    ),
                    ("EPropRSNN", "eprop", ScaledEPropRSNN(28, w_ep, 10, seed=seed)),
                    ("SmallGRU", "gru", ScaledGRU(28, w_gru, 10, seed=seed)),
                    ("DenseMLP", "mlp", ScaledDenseMLP(28, w_mlp, 10, seed=seed)),
                ):
                    _train_eval_seq_cls_resumable(
                        "pmnist", m_name, m_kind, model, ds, 10, seed, _ep(6), 256, dev, ckpt_mgr, eval_only=eval_only
                    )
        elif arena == "scifar10":
            if synthetic:
                ds = make_synthetic_seq_dataset(128, 32, 32, 32, 96, 10, seed=1)
                h_dims_c: Tuple[int, ...] = (48, 32)
            else:
                ds = load_scifar10_dataset(cache_dir=droot / "scifar10")
                h_dims_c = (384, 256)
            print(f"\n=== [Arena: scifar10] Row-Sequential CIFAR-10 (2-layer hidden={h_dims_c}, T=32, D=96) ===", flush=True)
            for seed in seeds:
                _seed_all(seed)
                ref = TripartiteRecurrentNet(
                    d_in=96,
                    hidden_dims=h_dims_c,
                    d_out=10,
                    branch_fan_in=64,
                    use_astro=True,
                    seed=seed,
                )
                tp = ref.count_learnable_params()
                w_ep = match_scaled_width(tp, lambda w: ScaledEPropRSNN(96, w, 10, seed=seed))
                w_gru = match_scaled_width(tp, lambda w: ScaledGRU(96, w, 10, seed=seed))
                w_mlp = match_scaled_width(tp, lambda w: ScaledDenseMLP(96, w, 10, seed=seed))
                for m_name, m_kind, model in (
                    ("TripartiteRec_Full", "tdan", ref),
                    (
                        "TripartiteRec_wo_Astro",
                        "tdan",
                        TripartiteRecurrentNet(
                            d_in=96,
                            hidden_dims=h_dims_c,
                            d_out=10,
                            branch_fan_in=64,
                            use_astro=False,
                            seed=seed,
                        ),
                    ),
                    ("EPropRSNN", "eprop", ScaledEPropRSNN(96, w_ep, 10, seed=seed)),
                    ("SmallGRU", "gru", ScaledGRU(96, w_gru, 10, seed=seed)),
                    ("DenseMLP", "mlp", ScaledDenseMLP(96, w_mlp, 10, seed=seed)),
                ):
                    _train_eval_seq_cls_resumable(
                        "scifar10", m_name, m_kind, model, ds, 10, seed, _ep(8), 256, dev, ckpt_mgr, eval_only=eval_only
                    )
        elif arena == "bio_duss2026":
            run_bio_duss2026_arena(ckpt_mgr=ckpt_mgr, data_root=droot, synthetic=synthetic)
        elif arena == "delayed_reversal":
            run_delayed_reversal_arena(
                seeds=seeds,
                episodes=(12 if synthetic else max(30, int(round(150 * epochs_scale)))),
                t_delay=(20 if synthetic else 50),
                dev=dev,
                ckpt_mgr=ckpt_mgr,
            )
        else:
            raise ValueError(f"Unknown arena '{arena}'. Valid arenas: {ALL_ARENAS}")

    summary_md = ckpt_mgr.render_reports()
    print("\n" + summary_md, flush=True)
    return ckpt_mgr.results
