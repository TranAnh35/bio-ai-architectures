"""Task 20 Arena #1 — Spiking Heidelberg Digits (SHD, 700 Sparse Spike Channels, ~109k Params).

Strictly zero-leakage loader, causal spike binning, speaker-disjoint train/val split, Pareto
FLOPs/SynOps accounting, and Single Universal Default `TDANCore` variant builders for SHD:
  - Source: Zenke Lab / CompNeuro public HDF5 archives (`shd_train.h5.gz`, `shd_test.h5.gz`).
  - Encoding: 700 cochlear channels binned causally into `T = 50` steps (`dt = 20 ms`, `t_max = 1.0 s`)
    via bounded firing-rate compression `tanh(spike_count / 2.0)` preserving `>95%` structural sparsity.
  - Leakage Guard: Internal validation split is strictly speaker-disjoint (`speaker_overlap == 0`)
    drawn only from `shd_train.h5`; `shd_test.h5` is untouched until final evaluation of `best_weights/`.
  - Universal Default (`ADR-010`): `TDANCore(dims=[700, 256, 128, 20], lr=0.02, num_branches=4,
    num_astrocytes=6, branch_fan_in=(64, 64, 64))` (`108,676` params, ZERO per-dataset bio tuning).

Strictly adheres to the TDAN ML Blacklist (zero AdamW/ReLU/softmax/cross_entropy/.backward()/.item()/.numpy()).
"""

from __future__ import annotations

import gzip
import shutil
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

from .core import TDANCore

SHD_NUM_CHANNELS: int = 700
SHD_NUM_CLASSES: int = 20
SHD_DEFAULT_STEPS: int = 50
SHD_MAX_TIME_SEC: float = 1.0

SHD_URLS: Dict[str, Tuple[str, ...]] = {
    "train": (
        "https://zenkelab.org/datasets/shd_train.h5.gz",
        "https://compneuro.net/datasets/shd_train.h5.gz",
    ),
    "test": (
        "https://zenkelab.org/datasets/shd_test.h5.gz",
        "https://compneuro.net/datasets/shd_test.h5.gz",
    ),
}

# Universal Single Default from Task 18R (ADR-010) — NEVER tuned per dataset
UNIVERSAL_LR: float = 0.02
UNIVERSAL_BRANCHES: int = 4
UNIVERSAL_ASTROCYTES: int = 6


def _download_with_fallback(urls: Sequence[str], dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for url in urls:
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "TDAN-Research/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out_f:
                shutil.copyfileobj(resp, out_f)
            tmp_path.replace(dest_path)
            return
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink()
    raise RuntimeError(f"Failed to download {dest_path.name} from all mirrors: {last_err}")


def bin_shd_sample_spikes(
    times_sec: Sequence[float] | torch.Tensor,
    units: Sequence[int] | torch.Tensor,
    num_steps: int = SHD_DEFAULT_STEPS,
    num_channels: int = SHD_NUM_CHANNELS,
    t_max: float = SHD_MAX_TIME_SEC,
) -> torch.Tensor:
    """Causally bin spike `(times_sec, units)` into `[T, 700]` float32 bounded spike counts `tanh(count / 2)`."""
    t_t = torch.as_tensor(times_sec, dtype=torch.float32)
    u_t = torch.as_tensor(units, dtype=torch.long)
    grid = torch.zeros((num_steps, num_channels), dtype=torch.float32)
    if t_t.numel() == 0:
        return grid
    valid = (t_t >= 0.0) & (t_t < float(t_max)) & (u_t >= 0) & (u_t < num_channels)
    if not bool(valid.any()):
        return grid
    t_idx = torch.clamp((t_t[valid] / float(t_max) * float(num_steps)).long(), min=0, max=num_steps - 1)
    u_idx = u_t[valid]
    flat_idx = t_idx * num_channels + u_idx
    ones = torch.ones_like(flat_idx, dtype=torch.float32)
    grid.view(-1).scatter_add_(0, flat_idx, ones)
    return torch.tanh(0.5 * grid)


def split_shd_train_val_by_speaker(
    speakers: Sequence[int] | torch.Tensor,
    num_val_speakers: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[int]]:
    """Deterministic speaker-disjoint train/val index split (`speaker_overlap == 0`)."""
    spk_t = torch.as_tensor(speakers, dtype=torch.long)
    uniq_t = torch.unique(spk_t, sorted=True)
    uniq = [int(uniq_t[i]) for i in range(int(uniq_t.shape[0]))]
    if len(uniq) <= num_val_speakers:
        raise ValueError(f"Need > {num_val_speakers} unique speakers for speaker-disjoint val split, got {uniq}")
    val_spks = uniq[-num_val_speakers:]
    train_spks = uniq[:-num_val_speakers]
    assert set(train_spks).isdisjoint(set(val_spks)), "Speaker leakage detected between train and val!"

    val_mask = torch.zeros_like(spk_t, dtype=torch.bool)
    for s in val_spks:
        val_mask = val_mask | (spk_t == int(s))
    train_idx = torch.nonzero(~val_mask, as_tuple=False).squeeze(-1)
    val_idx = torch.nonzero(val_mask, as_tuple=False).squeeze(-1)
    return train_idx, val_idx, train_spks, val_spks


def _load_h5_split_binned(h5_path: Path, num_steps: int = SHD_DEFAULT_STEPS) -> Dict[str, Any]:
    import h5py  # Imported lazily so CPU/CI environments without h5py can run synthetic tests

    with h5py.File(str(h5_path), "r") as hf:
        times_ds = hf["spikes"]["times"]
        units_ds = hf["spikes"]["units"]
        labels_raw = hf["labels"][:]
        speakers_raw = hf["extra"]["speaker"][:] if "extra" in hf and "speaker" in hf["extra"] else None
        n_samples = int(len(labels_raw))
        xs = torch.empty((n_samples, num_steps, SHD_NUM_CHANNELS), dtype=torch.float32)
        for i in range(n_samples):
            xs[i] = bin_shd_sample_spikes(times_ds[i], units_ds[i], num_steps=num_steps)
        ys = torch.as_tensor(labels_raw, dtype=torch.long)
        spks = (
            torch.as_tensor(speakers_raw, dtype=torch.long)
            if speakers_raw is not None
            else torch.zeros((n_samples,), dtype=torch.long)
        )
    sparsity = float((xs == 0.0).float().mean())
    return {"x": xs, "y": ys, "speakers": spks, "sparsity": sparsity}


def load_shd_dataset(
    cache_dir: str | Path,
    num_steps: int = SHD_DEFAULT_STEPS,
    num_val_speakers: int = 2,
) -> Dict[str, Any]:
    """Download (if needed), causally bin, cache as `.pt`, and return speaker-disjoint SHD splits."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    pt_cache = cdir / f"shd_binned_T{num_steps}_C{SHD_NUM_CHANNELS}.pt"

    if pt_cache.is_file():
        data = torch.load(str(pt_cache), map_location="cpu", weights_only=True)
    else:
        raw_splits: Dict[str, Dict[str, Any]] = {}
        for split_name in ("train", "test"):
            gz_path = cdir / f"shd_{split_name}.h5.gz"
            h5_path = cdir / f"shd_{split_name}.h5"
            if not h5_path.is_file():
                if not gz_path.is_file():
                    _download_with_fallback(SHD_URLS[split_name], gz_path)
                with gzip.open(gz_path, "rb") as f_in, open(h5_path, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
                gz_path.unlink(missing_ok=True)
            raw_splits[split_name] = _load_h5_split_binned(h5_path, num_steps=num_steps)
            h5_path.unlink(missing_ok=True)
        data = {
            "train_full_x": raw_splits["train"]["x"],
            "train_full_y": raw_splits["train"]["y"],
            "train_full_speakers": raw_splits["train"]["speakers"],
            "test_x": raw_splits["test"]["x"],
            "test_y": raw_splits["test"]["y"],
            "test_speakers": raw_splits["test"]["speakers"],
            "train_sparsity": raw_splits["train"]["sparsity"],
            "test_sparsity": raw_splits["test"]["sparsity"],
        }
        torch.save(data, str(pt_cache))

    tr_idx, val_idx, tr_spks, val_spks = split_shd_train_val_by_speaker(
        data["train_full_speakers"], num_val_speakers=num_val_speakers
    )
    return {
        "train_x": data["train_full_x"][tr_idx],
        "train_y": data["train_full_y"][tr_idx],
        "val_x": data["train_full_x"][val_idx],
        "val_y": data["train_full_y"][val_idx],
        "test_x": data["test_x"],
        "test_y": data["test_y"],
        "train_speakers": tr_spks,
        "val_speakers": val_spks,
        "speaker_overlap_train_val": len(set(tr_spks).intersection(set(val_spks))),
        "train_sparsity": float(data["train_sparsity"]),
        "test_sparsity": float(data["test_sparsity"]),
        "num_steps": int(num_steps),
        "num_channels": SHD_NUM_CHANNELS,
        "num_classes": SHD_NUM_CLASSES,
    }


def tdan_core_flops_and_synops(net: TDANCore) -> Tuple[int, int]:
    """Return `(flops_per_step, synops_per_step)` for `TDANCore` across all sparse dendritic layers."""
    total_synops = 0
    total_flops = 0
    for lyr in net.layers:
        hk = lyr.d_out * lyr.num_branches
        syn = hk * lyr.branch_fan_in
        total_synops += syn
        # Multiply-add on sparse branch dot + pre-nonlinearity modulation + hybrid NMDA/dCaAP + astrocyte step
        total_flops += 2 * syn + 18 * hk + 24 * lyr.num_astrocytes
    return int(total_flops), int(total_synops)


def build_shd_tdan_variants(seed: int = 0) -> Dict[str, TDANCore]:
    """Build parameter-matched (`<= 5%`) `TDANCore` variants at `~109k` params using the Single Universal Default."""
    # Full & wo_ExcitableCa: [700, 256, 128, 20], K=4, F=(64, 64, 64) -> 108,676 params
    # wo_Dendrite (K=1): matched to ~109k params via wider sparse fan-in [700, 320, 160, 20], F=(224, 212, 160) -> 109,520 (+0.78%)
    return {
        "TDANCore_Full": TDANCore(
            dims=[SHD_NUM_CHANNELS, 256, 128, SHD_NUM_CLASSES],
            lr=UNIVERSAL_LR,
            num_branches=UNIVERSAL_BRANCHES,
            num_astrocytes=UNIVERSAL_ASTROCYTES,
            seed=seed,
            branch_fan_in=(64, 64, 64),
            ablation="none",
        ),
        "TDANCore_wo_ExcitableCa": TDANCore(
            dims=[SHD_NUM_CHANNELS, 256, 128, SHD_NUM_CLASSES],
            lr=UNIVERSAL_LR,
            num_branches=UNIVERSAL_BRANCHES,
            num_astrocytes=UNIVERSAL_ASTROCYTES,
            seed=seed,
            branch_fan_in=(64, 64, 64),
            ablation="wo_excitable_ca",
        ),
        "TDANCore_wo_Dendrite": TDANCore(
            dims=[SHD_NUM_CHANNELS, 320, 160, SHD_NUM_CLASSES],
            lr=UNIVERSAL_LR,
            num_branches=UNIVERSAL_BRANCHES,
            num_astrocytes=UNIVERSAL_ASTROCYTES,
            seed=seed,
            branch_fan_in=(224, 212, 160),
            ablation="wo_dendrite",
        ),
    }


def make_synthetic_shd_dataset(
    n_train: int = 64,
    n_val: int = 24,
    n_test: int = 32,
    num_steps: int = 20,
    seed: int = 0,
) -> Dict[str, Any]:
    """Fast synthetic sparse-spike cohort mirroring SHD structure for CI & local smoke tests."""
    gen = torch.Generator().manual_seed(seed)
    n_cls = SHD_NUM_CLASSES
    templates = torch.zeros((n_cls, num_steps, SHD_NUM_CHANNELS), dtype=torch.float32)
    for c in range(n_cls):
        ch_start = (c * 30) % (SHD_NUM_CHANNELS - 30)
        t_center = 4 + (c % max(1, num_steps - 8))
        templates[c, t_center : t_center + 4, ch_start : ch_start + 16] = 0.85

    def _gen_split(n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ys = torch.randint(0, n_cls, (n,), generator=gen)
        noise_mask = torch.rand((n, num_steps, SHD_NUM_CHANNELS), generator=gen) < 0.02
        xs = torch.clamp(templates[ys] + noise_mask.float() * 0.4, 0.0, 1.0)
        return xs, ys

    tr_x, tr_y = _gen_split(n_train)
    va_x, va_y = _gen_split(n_val)
    te_x, te_y = _gen_split(n_test)
    return {
        "train_x": tr_x,
        "train_y": tr_y,
        "val_x": va_x,
        "val_y": va_y,
        "test_x": te_x,
        "test_y": te_y,
        "train_speakers": [0, 1, 2, 3],
        "val_speakers": [4, 5],
        "speaker_overlap_train_val": 0,
        "train_sparsity": float((tr_x == 0.0).float().mean()),
        "test_sparsity": float((te_x == 0.0).float().mean()),
        "num_steps": int(num_steps),
        "num_channels": SHD_NUM_CHANNELS,
        "num_classes": n_cls,
    }
