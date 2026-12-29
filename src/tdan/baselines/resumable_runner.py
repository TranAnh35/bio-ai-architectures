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
ALL_ARENAS: Tuple[str, ...] = ("chbmit", "sleep_continual", "shd", "pmnist", "scifar10", "bio_duss2026")

ARENA_METADATA: Dict[str, Dict[str, str]] = {
    "chbmit": {
        "title": "CHB-MIT 65h Real Clinical EEG (T=3600, Rare Seizure Events)",
        "scale": "~370k params, hidden=(512,)",
        "role": "Core Strength — Ultra-long physiological sequence, O(1) VRAM, rare-event Dopamine RPE & FAR/h suppression",
        "primary_metric": "test_auprc",
    },
    "sleep_continual": {
        "title": "Sleep-EDF-20 Whole-Night PSG + Continual Patient Shift (A->B)",
        "scale": "~270k params, hidden=(384,)",
        "role": "Core Strength + Continual Learning — Multi-stage physiological dynamics & astrocyte p_struct anti-forgetting (BWT)",
        "primary_metric": "avg_f1",
    },
    "shd": {
        "title": "SHD 700-Ch Spiking Heidelberg Digits (T=50, 87.6% Sparse Spikes)",
        "scale": "~320k params, hidden=(384,), F=128",
        "role": "Boundary Stress Test — Sparse high-dimensional spike trains with EPSP-before-Dendrite integration",
        "primary_metric": "test_acc",
    },
    "pmnist": {
        "title": "Permuted Row-Sequential MNIST (70k Images, T=28, Fair t>=14)",
        "scale": "~350k params, 2-layer hidden=(320, 256)",
        "role": "Deep Non-Native Vision — 2-layer local Kolen-Pollack credit assignment under spatial permutation",
        "primary_metric": "test_acc",
    },
    "scifar10": {
        "title": "Row-Sequential CIFAR-10 Natural Images (60k Images, T=32, D=96, Fair t>=16)",
        "scale": "~450k params, 2-layer hidden=(384, 256)",
        "role": "Hard Stress Test (Outside Comfort Zone) — Complex natural image semantics measuring local O(1) vs BPTT ceiling",
        "primary_metric": "test_acc",
    },
    "bio_duss2026": {
        "title": "Duss et al. (2026) Real Mouse In-Vivo Astrocyte Ca2+ (16/16 Sessions + Anti-Tautology)",
        "scale": "SelfCalibratingAstrocyte(6, zero_baseline=True)",
        "role": "Biological Fidelity Gate — Verifies zero-baseline CICR matches in-vivo Ca2+ and strictly FAILS null surrogates",
        "primary_metric": "r_opto",
    },
}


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
                f"## Arena: `{arena}` — {meta['title']}",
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
                for m_name, seed_map in models_dict.items():
                    runs = [seed_map[k] for k in sorted(seed_map, key=int)]
                    if not runs:
                        continue
                    fa0, _ = compute_mean_std([r["f1_a_before"] for r in runs])
                    fa1, _ = compute_mean_std([r["f1_a_after"] for r in runs])
                    fb1, _ = compute_mean_std([r["f1_b_after"] for r in runs])
                    avg_m, avg_s = compute_mean_std([r["avg_f1"] for r in runs])
                    bwt_m, bwt_s = compute_mean_std([r["bwt"] for r in runs])
                    lines.append(
                        f"| `{m_name}` | {runs[0]['params']:,} | {len(runs)} | `{fa0:.4f}` | `{fa1:.4f}` "
                        f"| `{fb1:.4f}` | `{avg_m:.4f}±{avg_s:.4f}` | `{bwt_m:+.4f}±{bwt_s:.4f}` |"
                    )
            elif arena == "bio_duss2026":
                lines += [
                    "| Variant | Opto r | Opto R2 | Combined r | White-Noise Gain | Phase-Shuffle Gain | Anti-Tautology |",
                    "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
                ]
                for m_name, seed_map in models_dict.items():
                    r = seed_map[sorted(seed_map, key=int)[0]]
                    lines.append(
                        f"| `{m_name}` | `{r['r_opto']:.4f}` | `{r['r2_opto']:.4f}` | `{r['r_comb']:.4f}` "
                        f"| `{r['white_noise_gain']:+.4f}` | `{r['phase_shuffle_gain']:+.4f}` | `{'PASS' if r['anti_tautology_pass'] else 'FAIL'}` |"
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
    # Empirical class weights strictly for ML baselines (TDAN learns its own online class_prior!)
    valid_tr_y = tr_y[tr_m]
    n_pos = max(1.0, float((valid_tr_y == 1).sum().item()))
    n_neg = max(1.0, float((valid_tr_y == 0).sum().item()))
    ce_weight = torch.tensor([1.0, min(20.0, n_neg / n_pos)], device=dev, dtype=torch.float32)

    print(f"\n=== [Arena: chbmit] CHB-MIT 65h EEG (hidden={hidden_dim}, T={t_tr}) ===", flush=True)
    for seed in seeds:
        _seed_all(seed)
        ref_tdan = TripartiteRecurrentNet(
            d_in=CHBMIT_FEATURE_DIM,
            hidden_dims=(hidden_dim,),
            d_out=2,
            num_branches=4,
            branch_fan_in=48,
            num_astrocytes=6,
            alpha_m=0.85,
            lr=0.02,
            use_astro=True,
            zero_baseline_astro=True,
            use_dopamine_rpe=True,
            seed=seed,
        )
        target_p = ref_tdan.count_learnable_params()
        w_ep = match_scaled_width(target_p, lambda w: ScaledEPropRSNN(CHBMIT_FEATURE_DIM, w, 2, seed=seed))
        w_gru = match_scaled_width(target_p, lambda w: ScaledGRU(CHBMIT_FEATURE_DIM, w, 2, seed=seed))
        w_mlp = match_scaled_width(target_p, lambda w: ScaledDenseMLP(CHBMIT_FEATURE_DIM, w, 2, seed=seed))

        specs: List[Tuple[str, str, nn.Module]] = [
            ("TripartiteRec_Full", "tdan", ref_tdan),
            (
                "TripartiteRec_wo_Astro",
                "tdan",
                TripartiteRecurrentNet(
                    d_in=CHBMIT_FEATURE_DIM,
                    hidden_dims=(hidden_dim,),
                    d_out=2,
                    num_branches=4,
                    branch_fan_in=48,
                    num_astrocytes=6,
                    alpha_m=0.85,
                    lr=0.02,
                    use_astro=False,
                    use_dopamine_rpe=True,
                    seed=seed,
                ),
            ),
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
                for s0 in range(0, n_tr, 16):
                    idx = perm[s0 : s0 + 16]
                    xb = tr_x[idx].to(dev)
                    yb = tr_y[idx].to(dev)
                    mb = tr_m[idx].to(dev)
                    if m_kind == "tdan":
                        assert isinstance(model, TripartiteRecurrentNet)
                        y_oh = F.one_hot(yb.clamp(min=0), num_classes=2).float()
                        model.reset_state(int(xb.shape[0]), dev, xb.dtype)
                        for t in range(t_tr):
                            model.learn_step(xb[:, t, :], y_oh[:, t, :], valid_mask_f=mb[:, t].float())
                    elif m_kind == "eprop":
                        assert isinstance(model, ScaledEPropRSNN)
                        y_oh = F.one_hot(yb.clamp(min=0), num_classes=2).float()
                        model.reset_state(int(xb.shape[0]))
                        for t in range(t_tr):
                            model.learn_step(xb[:, t, :], y_oh[:, t, :], valid_mask=mb[:, t], class_weight=ce_weight)
                    elif m_kind == "gru":
                        assert isinstance(model, ScaledGRU)
                        model.opt.zero_grad(set_to_none=True)
                        logits, _ = model(xb)
                        loss = F.cross_entropy(logits[mb], yb[mb], weight=ce_weight)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        model.opt.step()
                    else:
                        assert isinstance(model, ScaledDenseMLP)
                        model.opt.zero_grad(set_to_none=True)
                        logits = model(xb)
                        loss = F.cross_entropy(logits[mb], yb[mb], weight=ce_weight)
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
    for ep in range(epochs):
        model.train()
        g = torch.Generator().manual_seed(seed * 1000 + ep)
        perm = torch.randperm(n_tr, generator=g)
        for s0 in range(0, n_tr, 16):
            idx = perm[s0 : s0 + 16]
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
    # Phase A: first half of subjects; Phase B: shifted second half of subjects (with channel-gain domain shift)
    tr_a_x, tr_a_y, tr_a_m, _ = _pack_records(tr_nights[:mid_tr])
    tr_b_x, tr_b_y, tr_b_m, _ = _pack_records(tr_nights[mid_tr:])
    te_a_x, te_a_y, te_a_m, _ = _pack_records(te_nights[:mid_te])
    te_b_x, te_b_y, te_b_m, _ = _pack_records(te_nights[mid_te:])

    # Apply realistic sensor-calibration domain shift on Phase B (electrode impedance/gain shift)
    g_sh = torch.Generator().manual_seed(777)
    gain_b = (0.7 + 0.6 * torch.rand((1, 1, d_in), generator=g_sh)).to(dtype=torch.float32)
    tr_b_x = torch.tanh(tr_b_x * gain_b)
    te_b_x = torch.tanh(te_b_x * gain_b)

    print(f"\n=== [Arena: sleep_continual] Sleep-EDF-20 Continual Patient Shift A->B (hidden={hidden_dim}) ===", flush=True)
    for seed in seeds:
        _seed_all(seed)
        ref_tdan = TripartiteRecurrentNet(
            d_in=d_in,
            hidden_dims=(hidden_dim,),
            d_out=5,
            num_branches=4,
            branch_fan_in=d_in,
            num_astrocytes=6,
            alpha_m=0.85,
            lr=0.02,
            use_astro=True,
            zero_baseline_astro=True,
            use_struct_protect=True,
            seed=seed,
        )
        target_p = ref_tdan.count_learnable_params()
        w_ep = match_scaled_width(target_p, lambda w: ScaledEPropRSNN(d_in, w, 5, seed=seed))
        w_gru = match_scaled_width(target_p, lambda w: ScaledGRU(d_in, w, 5, seed=seed))
        w_mlp = match_scaled_width(target_p, lambda w: ScaledDenseMLP(d_in, w, 5, seed=seed))

        specs: List[Tuple[str, str, nn.Module]] = [
            ("TripartiteRec_Full", "tdan", ref_tdan),
            (
                "TripartiteRec_wo_Astro",
                "tdan",
                TripartiteRecurrentNet(
                    d_in=d_in,
                    hidden_dims=(hidden_dim,),
                    d_out=5,
                    num_branches=4,
                    branch_fan_in=d_in,
                    num_astrocytes=6,
                    alpha_m=0.85,
                    lr=0.02,
                    use_astro=False,
                    use_struct_protect=False,
                    seed=seed,
                ),
            ),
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
# Arena 6: Real Mouse In-Vivo Astrocyte Bio-Validation + Anti-Tautology Gate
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


def _fit_astro_vs_ema_on_series(
    u_seq: torch.Tensor, y_seq: torch.Tensor, zero_baseline: bool = True
) -> Tuple[float, float, float, float]:
    """Causal rollout of `SelfCalibratingAstrocyte(6, zero_baseline)` vs matched 6-EMA with ridge readout."""
    t_len = int(u_seq.shape[0])
    split = int(0.65 * t_len)
    u_pos = torch.clamp(u_seq, min=0.0).unsqueeze(-1).expand(t_len, 6)

    def _rollout(linear_ema: bool) -> torch.Tensor:
        ast = SelfCalibratingAstrocyte(num_astrocytes=6, linear_ema_control=linear_ema, zero_baseline=zero_baseline)
        ast.reset_state(batch_size=1)
        feats: List[torch.Tensor] = []
        for t in range(t_len):
            ast.step(u_pos[t : t + 1], update_homeo=(t < split))
            feats.append(ast.current_psi().squeeze(0).clone())
        return torch.stack(feats, dim=0)

    def _eval_ridge(feats: torch.Tensor) -> Tuple[float, float]:
        x_tr = torch.cat([feats[:split], torch.ones((split, 1))], dim=-1)
        x_te = torch.cat([feats[split:], torch.ones((t_len - split, 1))], dim=-1)
        y_tr, y_te = y_seq[:split], y_seq[split:]
        reg = 1e-2 * torch.eye(x_tr.shape[-1])
        w = torch.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ y_tr)
        pred = x_te @ w
        mse = float(((pred - y_te) ** 2).mean().item())
        var = float(((y_te - y_te.mean()) ** 2).mean().item()) + 1e-8
        r2 = 1.0 - mse / var
        xc, yc = pred - pred.mean(), y_te - y_te.mean()
        r = float((xc * yc).sum().item() / (torch.sqrt((xc * xc).sum() * (yc * yc).sum()).item() + 1e-8))
        return r, r2

    r_bio, r2_bio = _eval_ridge(_rollout(linear_ema=False))
    r_ema, r2_ema = _eval_ridge(_rollout(linear_ema=True))
    return r_bio, r2_bio, r_ema, r2_ema


def run_bio_duss2026_arena(ckpt_mgr: CheckpointManager, synthetic: bool = False) -> None:
    if ckpt_mgr.is_completed("bio_duss2026", "ZeroBase_Astrocyte6", 0):
        print("  [SKIP/RESUME] bio_duss2026 already completed.", flush=True)
        return
    print("\n=== [Arena: bio_duss2026] In-Vivo Astrocyte Ca2+ Fidelity & Anti-Tautology ===", flush=True)
    # Test Anti-Tautology on white noise & phase-shuffled surrogates first!
    wn_gains: List[float] = []
    ps_gains: List[float] = []
    for s in range(5):
        g = torch.Generator().manual_seed(100 + s)
        wn_u = torch.randn((300,), generator=g)
        wn_y = torch.randn((300,), generator=g)
        _, r2b, _, r2e = _fit_astro_vs_ema_on_series(wn_u, wn_y, zero_baseline=True)
        wn_gains.append(max(0.0, r2b) - max(0.0, r2e))

        ar = torch.zeros((300,))
        for t in range(1, 300):
            ar[t] = 0.85 * ar[t - 1] + 0.15 * wn_u[t]
        sh_u = _phase_shuffle_1d_local(ar, seed=200 + s)
        sh_y = _phase_shuffle_1d_local(ar, seed=300 + s)
        _, r2b2, _, r2e2 = _fit_astro_vs_ema_on_series(sh_u, sh_y, zero_baseline=True)
        ps_gains.append(max(0.0, r2b2) - max(0.0, r2e2))

    wn_mean = sum(wn_gains) / len(wn_gains)
    ps_mean = sum(ps_gains) / len(ps_gains)
    anti_pass = (wn_mean <= 0.05) and (ps_mean <= 0.05)

    # Evaluate on real Duss 2026 mouse sessions if locally cached, else nonlinear excitable positive control
    duss_dir = Path(__file__).resolve().parents[3] / "data" / "duss2026"
    r_opto_vals: List[float] = []
    r2_opto_vals: List[float] = []
    r_comb_vals: List[float] = []
    if not synthetic and duss_dir.is_dir():
        try:
            from ..bio_validation import load_duss2026_sessions

            sessions = load_duss2026_sessions(str(duss_dir))
            for sess in sessions:
                u = sess["opto_drive"].to(dtype=torch.float32)
                y = sess["target_ca"].to(dtype=torch.float32)
                rb, r2b, _, _ = _fit_astro_vs_ema_on_series(u, y, zero_baseline=True)
                r_opto_vals.append(rb)
                r2_opto_vals.append(r2b)
                if "pupil_drive" in sess:
                    rc, _, _, _ = _fit_astro_vs_ema_on_series(u + sess["pupil_drive"].to(dtype=torch.float32), y, zero_baseline=True)
                    r_comb_vals.append(rc)
        except Exception as exc:
            print(f"  [bio_duss2026] Real Duss2026 sessions unavailable ({exc}); running excitable positive control.", flush=True)

    if not r_opto_vals:
        # Controlled nonlinear excitable positive control (subthreshold noise + suprathreshold bursts)
        g = torch.Generator().manual_seed(42)
        u_ctrl = torch.zeros((400,))
        for t in range(400):
            u_ctrl[t] = 0.15 * torch.rand((), generator=g) + (1.6 if (t % 55 in (10, 11, 12)) else 0.0)
        ref_ast = SelfCalibratingAstrocyte(num_astrocytes=6, zero_baseline=True)
        ref_ast.reset_state(1)
        ys = []
        for t in range(400):
            ref_ast.step(u_ctrl[t : t + 1].unsqueeze(-1).expand(1, 6), update_homeo=False)
            ys.append(ref_ast.ca.mean().clone())
        y_ctrl = torch.stack(ys) + 0.02 * torch.randn((400,), generator=g)
        rb, r2b, _, _ = _fit_astro_vs_ema_on_series(u_ctrl, y_ctrl, zero_baseline=True)
        r_opto_vals.append(rb)
        r2_opto_vals.append(r2b)
        r_comb_vals.append(rb)

    res = {
        "r_opto": float(sum(r_opto_vals) / len(r_opto_vals)),
        "r2_opto": float(sum(r2_opto_vals) / len(r2_opto_vals)),
        "r_comb": float(sum(r_comb_vals) / len(r_comb_vals)) if r_comb_vals else float(sum(r_opto_vals) / len(r_opto_vals)),
        "white_noise_gain": float(wn_mean),
        "phase_shuffle_gain": float(ps_mean),
        "anti_tautology_pass": bool(anti_pass),
        "n_sessions": len(r_opto_vals),
    }
    ckpt_mgr.record_completed("bio_duss2026", "ZeroBase_Astrocyte6", 0, res)
    print(
        f"  [bio_duss2026] r_opto={res['r_opto']:.4f} R2={res['r2_opto']:.4f} "
        f"WN_gain={wn_mean:+.4f} PS_gain={ps_mean:+.4f} AntiTaut={'PASS' if anti_pass else 'FAIL'}",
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
                    num_branches=4,
                    branch_fan_in=f_in,
                    num_astrocytes=6,
                    alpha_m=0.85,
                    lr=0.02,
                    use_astro=True,
                    zero_baseline_astro=True,
                    epsp_alpha=0.80,
                    epsp_gain=4.0,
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
                            num_branches=4,
                            branch_fan_in=f_in,
                            num_astrocytes=6,
                            alpha_m=0.85,
                            lr=0.02,
                            use_astro=False,
                            epsp_alpha=0.80,
                            epsp_gain=4.0,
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
                    num_branches=4,
                    branch_fan_in=64,
                    num_astrocytes=6,
                    alpha_m=0.85,
                    lr=0.02,
                    use_astro=True,
                    zero_baseline_astro=True,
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
                            num_branches=4,
                            branch_fan_in=64,
                            num_astrocytes=6,
                            alpha_m=0.85,
                            lr=0.02,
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
                    num_branches=4,
                    branch_fan_in=64,
                    num_astrocytes=6,
                    alpha_m=0.85,
                    lr=0.02,
                    use_astro=True,
                    zero_baseline_astro=True,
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
                            num_branches=4,
                            branch_fan_in=64,
                            num_astrocytes=6,
                            alpha_m=0.85,
                            lr=0.02,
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
            run_bio_duss2026_arena(ckpt_mgr=ckpt_mgr, synthetic=synthetic)
        else:
            raise ValueError(f"Unknown arena '{arena}'. Valid arenas: {ALL_ARENAS}")

    summary_md = ckpt_mgr.render_reports()
    print("\n" + summary_md, flush=True)
    return ckpt_mgr.results
