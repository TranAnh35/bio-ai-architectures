"""Pure-Python EDF/EDF+ binary reader, Sleep-EDF cohort loader, and evaluation metrics.

Zero external dependencies (stdlib + PyTorch only), zero host-sync calls (`.item/.cpu/.numpy`),
strictly causal intra-epoch feature extraction, and strict train-only normalization.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

SLEEP_STAGES: Tuple[str, ...] = ("W", "N1", "N2", "N3", "REM")
TARGET_CHANNELS: Tuple[str, ...] = ("EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal")

_STAGE_TO_IDX: Dict[str, int] = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,  # Standard AASM merges R&K stages 3 + 4 into N3
    "Sleep stage R": 4,
}


def macro_f1_score(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int) -> float:
    """Compute unweighted Macro-F1 across `num_classes` without host-sync `.item()` calls."""
    yt = y_true.reshape(-1).to(dtype=torch.long)
    yp = y_pred.reshape(-1).to(dtype=torch.long)
    f1_sum = 0.0
    for cls in range(int(num_classes)):
        tp = float(int(((yt == cls) & (yp == cls)).sum()))
        fp = float(int(((yt != cls) & (yp == cls)).sum()))
        fn = float(int(((yt == cls) & (yp != cls)).sum()))
        denom = 2.0 * tp + fp + fn
        f1_sum += (2.0 * tp / denom) if denom > 0.0 else 0.0
    return f1_sum / float(max(1, int(num_classes)))


@dataclass(frozen=True)
class EDFHeader:
    """Parsed standard EDF / EDF+ header metadata."""

    header_bytes: int
    num_records: int
    record_duration_sec: float
    num_signals: int
    labels: Tuple[str, ...]
    phys_mins: Tuple[float, ...]
    phys_maxs: Tuple[float, ...]
    dig_mins: Tuple[int, ...]
    dig_maxs: Tuple[int, ...]
    samples_per_record: Tuple[int, ...]


def parse_edf_header(raw_path: str | Path) -> EDFHeader:
    """Parse an EDF / EDF+ binary header using Python stdlib only."""
    p = Path(raw_path)
    with open(p, "rb") as f:
        fixed = f.read(256)
        if len(fixed) < 256:
            raise ValueError(f"Truncated EDF header ({len(fixed)} bytes) in {p}")
        header_bytes = int(fixed[184:192].decode("ascii", errors="ignore").strip())
        num_records = int(fixed[236:244].decode("ascii", errors="ignore").strip())
        record_duration = float(fixed[244:252].decode("ascii", errors="ignore").strip())
        ns = int(fixed[252:256].decode("ascii", errors="ignore").strip())

        sig_bytes = f.read(header_bytes - 256)
        if len(sig_bytes) < ns * 256:
            raise ValueError(f"Truncated EDF signal headers in {p}")

    def _slice_str(offset: int, width: int) -> List[str]:
        base = offset * ns
        return [
            sig_bytes[base + i * width : base + (i + 1) * width].decode("ascii", errors="ignore").strip()
            for i in range(ns)
        ]

    labels = tuple(_slice_str(0, 16))
    phys_mins = tuple(float(v) for v in _slice_str(104, 8))
    phys_maxs = tuple(float(v) for v in _slice_str(112, 8))
    dig_mins = tuple(int(float(v)) for v in _slice_str(120, 8))
    dig_maxs = tuple(int(float(v)) for v in _slice_str(128, 8))
    samples_per_rec = tuple(int(float(v)) for v in _slice_str(216, 8))

    if num_records < 0:
        file_sz = p.stat().st_size
        rec_bytes = sum(samples_per_rec) * 2
        num_records = max(0, (file_sz - header_bytes) // max(1, rec_bytes))

    return EDFHeader(
        header_bytes=header_bytes,
        num_records=num_records,
        record_duration_sec=record_duration,
        num_signals=ns,
        labels=labels,
        phys_mins=phys_mins,
        phys_maxs=phys_maxs,
        dig_mins=dig_mins,
        dig_maxs=dig_maxs,
        samples_per_record=samples_per_rec,
    )


def read_edf_signals(
    psg_path: str | Path,
    target_labels: Sequence[str] = TARGET_CHANNELS,
) -> Tuple[torch.Tensor, float]:
    """Read selected PSG channels into float32 tensor `[C, N_samples]` plus sampling rate `fs` (Hz)."""
    hdr = parse_edf_header(psg_path)
    label_to_idx = {lbl.strip(): i for i, lbl in enumerate(hdr.labels)}
    sel_indices: List[int] = []
    for want in target_labels:
        if want in label_to_idx:
            sel_indices.append(label_to_idx[want])
        else:
            matches = [i for i, lbl in enumerate(hdr.labels) if want.lower() in lbl.lower()]
            if not matches:
                raise KeyError(f"Channel '{want}' not found in {psg_path}; available={hdr.labels}")
            sel_indices.append(matches[0])

    samps_sel = [hdr.samples_per_record[i] for i in sel_indices]
    if len(set(samps_sel)) != 1:
        raise ValueError(f"Selected channels have mismatched samples/record: {samps_sel}")
    spr = samps_sel[0]
    fs = float(spr) / float(hdr.record_duration_sec)

    rec_offsets: List[int] = []
    pos = 0
    for s_count in hdr.samples_per_record:
        rec_offsets.append(pos)
        pos += s_count * 2
    rec_stride = pos

    scales = [
        (hdr.phys_maxs[i] - hdr.phys_mins[i]) / float(max(1, hdr.dig_maxs[i] - hdr.dig_mins[i]))
        for i in sel_indices
    ]
    offsets = [hdr.phys_mins[i] - hdr.dig_mins[i] * sc for i, sc in zip(sel_indices, scales)]

    n_ch = len(sel_indices)
    n_rec = hdr.num_records
    out = torch.empty((n_ch, n_rec * spr), dtype=torch.float32)

    with open(psg_path, "rb") as f:
        f.seek(hdr.header_bytes)
        payload = f.read(n_rec * rec_stride)

    if len(payload) < n_rec * rec_stride:
        n_rec = len(payload) // max(1, rec_stride)
        out = out[:, : n_rec * spr]

    mv = memoryview(payload)
    for c_idx, sig_idx in enumerate(sel_indices):
        byte_off = rec_offsets[sig_idx]
        chunk_bytes = spr * 2
        raw_chunks = bytearray(n_rec * chunk_bytes)
        for r in range(n_rec):
            src_start = r * rec_stride + byte_off
            dst_start = r * chunk_bytes
            raw_chunks[dst_start : dst_start + chunk_bytes] = mv[src_start : src_start + chunk_bytes]
        dig = torch.frombuffer(raw_chunks, dtype=torch.int16).to(dtype=torch.float32)
        out[c_idx].copy_(dig * scales[c_idx] + offsets[c_idx])

    return out, fs


def read_edf_hypnogram_annotations(hyp_path: str | Path) -> List[Tuple[float, float, str]]:
    """Parse EDF+ TAL annotations from a Sleep-EDF Hypnogram `.edf` file."""
    hdr = parse_edf_header(hyp_path)
    ann_indices = [i for i, lbl in enumerate(hdr.labels) if "annotation" in lbl.lower()]
    ann_idx = ann_indices[0] if ann_indices else 0

    rec_offsets: List[int] = []
    pos = 0
    for s_count in hdr.samples_per_record:
        rec_offsets.append(pos)
        pos += s_count * 2
    rec_stride = pos
    ann_off = rec_offsets[ann_idx]
    ann_len = hdr.samples_per_record[ann_idx] * 2

    with open(hyp_path, "rb") as f:
        f.seek(hdr.header_bytes)
        payload = f.read()

    n_rec = len(payload) // max(1, rec_stride)
    raw_ann = bytearray()
    for r in range(n_rec):
        s0 = r * rec_stride + ann_off
        raw_ann.extend(payload[s0 : s0 + ann_len])

    tal_re = re.compile(rb"([+-]\d+(?:\.\d+)?)(?:\x15(\d+(?:\.\d+)?))?\x14([^\x00]*)")
    events: List[Tuple[float, float, str]] = []
    for match in tal_re.finditer(bytes(raw_ann)):
        onset = float(match.group(1).decode("ascii"))
        dur_raw = match.group(2)
        duration = float(dur_raw.decode("ascii")) if dur_raw is not None else 0.0
        for lbl_b in match.group(3).split(b"\x14"):
            lbl = lbl_b.decode("ascii", errors="ignore").strip()
            if lbl:
                events.append((onset, duration, lbl))
    return events


def annotations_to_epoch_labels(
    events: Sequence[Tuple[float, float, str]],
    num_psg_epochs: int,
    epoch_sec: float = 30.0,
) -> torch.Tensor:
    """Convert EDF+ Hypnogram events into per-epoch AASM labels `[num_psg_epochs]`."""
    labels = torch.full((num_psg_epochs,), -1, dtype=torch.long)
    for onset, duration, lbl in events:
        if lbl not in _STAGE_TO_IDX:
            continue
        cls_id = _STAGE_TO_IDX[lbl]
        start_ep = max(0, int(round(onset / epoch_sec)))
        n_ep = max(1, int(round(duration / epoch_sec))) if duration > 0.0 else 1
        end_ep = min(num_psg_epochs, start_ep + n_ep)
        if start_ep < end_ep:
            labels[start_ep:end_ep] = cls_id
    return labels


def trim_in_bed_epochs(epoch_labels: torch.Tensor, pad_epochs: int = 60) -> torch.Tensor:
    """Standard Sleep-EDF in-bed `+-30 min` (`+-60` epochs) trimming around first/last sleep epoch."""
    sleep_mask = (epoch_labels >= 1) & (epoch_labels <= 4)
    sleep_idx = torch.nonzero(sleep_mask, as_tuple=False).squeeze(-1)
    if sleep_idx.numel() == 0:
        return torch.nonzero(epoch_labels >= 0, as_tuple=False).squeeze(-1)
    first_sleep = int(sleep_idx[0])
    last_sleep = int(sleep_idx[-1])
    start = max(0, first_sleep - int(pad_epochs))
    stop = min(int(epoch_labels.shape[0]), last_sleep + int(pad_epochs) + 1)
    idx_range = torch.arange(start, stop, dtype=torch.long)
    return idx_range[epoch_labels[idx_range] >= 0]


def extract_sleep_epoch_features(
    signals: torch.Tensor,
    fs: float = 100.0,
    epoch_sec: float = 30.0,
    epoch_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Extract 48 strictly causal intra-epoch physiological features (`3 channels x 16 features`)."""
    n_ch, n_samps = signals.shape
    ep_len = int(round(fs * epoch_sec))
    n_ep_total = n_samps // ep_len
    trimmed = signals[:, : n_ep_total * ep_len].reshape(n_ch, n_ep_total, ep_len).permute(1, 0, 2)
    if epoch_indices is not None:
        trimmed = trimmed.index_select(0, epoch_indices)

    n_ep = trimmed.shape[0]
    x = trimmed - trimmed.mean(dim=-1, keepdim=True)
    win = torch.hann_window(ep_len, device=x.device, dtype=x.dtype).view(1, 1, ep_len)
    spec = torch.fft.rfft(x * win, dim=-1)
    psd = (spec.real * spec.real + spec.imag * spec.imag) / float(ep_len)
    freqs = torch.fft.rfftfreq(ep_len, d=1.0 / fs, device=x.device)

    bands = ((0.5, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 30.0), (30.0, 45.0))
    band_powers: List[torch.Tensor] = []
    for f_lo, f_hi in bands:
        b_mask = (freqs >= f_lo) & (freqs < f_hi)
        if int(b_mask.sum()) == 0:
            band_powers.append(x.new_zeros(n_ep, n_ch))
        else:
            band_powers.append(psd[:, :, b_mask].mean(dim=-1))

    bp_stack = torch.stack(band_powers, dim=-1)
    total_bp = bp_stack.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    log_bp = torch.log(bp_stack + 1e-6)
    rel_bp = bp_stack / total_bp

    var0 = (x * x).mean(dim=-1).clamp(min=1e-8)
    log_rms = 0.5 * torch.log(var0)
    dx = x[:, :, 1:] - x[:, :, :-1]
    var1 = (dx * dx).mean(dim=-1).clamp(min=1e-8)
    mobility = torch.sqrt(var1 / var0)
    ddx = dx[:, :, 1:] - dx[:, :, :-1]
    var2 = (ddx * ddx).mean(dim=-1).clamp(min=1e-8)
    complexity = torch.sqrt(var2 / var1) / mobility.clamp(min=1e-6)

    abs_x = x.abs()
    mad = abs_x.median(dim=-1).values.clamp(min=1e-6)
    p95 = torch.quantile(abs_x, 0.95, dim=-1)
    peak_ratio = torch.log(p95 / mad + 1.0)

    time_feats = torch.stack([log_rms, mobility, complexity, peak_ratio], dim=-1)
    full_feats = torch.cat([log_bp, rel_bp, time_feats], dim=-1)
    return full_feats.reshape(n_ep, n_ch * 16).to(dtype=torch.float32)


def load_sleep_edf_cohort(
    data_dir: str | Path,
    manifest_name: str = "sleep_edf_manifest.csv",
    pad_epochs: int = 60,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Load subject-disjoint whole-night Sleep-EDF cohort with strict train-only normalization."""
    root = Path(data_dir)
    manifest_path = root / manifest_name
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing Sleep-EDF manifest at {manifest_path}. Run `python scripts/fetch_sleep_edf.py` first."
        )

    rows: List[Dict[str, str]] = []
    with open(manifest_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    cache_path = root / f"{manifest_path.stem}_pad{pad_epochs}_cache.pt"
    sig_key = tuple((r["split"], r["subject_id"], r["night_id"], r["psg_relpath"]) for r in rows)
    if use_cache and cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("manifest_signature") == sig_key:
            return cached

    train_nights: List[Dict[str, Any]] = []
    test_nights: List[Dict[str, Any]] = []
    train_subs: set[str] = set()
    test_subs: set[str] = set()

    for row in rows:
        psg_p = root / row["psg_relpath"]
        hyp_p = root / row["hyp_relpath"]
        if not psg_p.is_file() or not hyp_p.is_file():
            raise FileNotFoundError(f"Missing EDF files for {row['night_id']}: {psg_p}, {hyp_p}")
        sig, fs = read_edf_signals(psg_p, target_labels=TARGET_CHANNELS)
        ep_len = int(round(fs * 30.0))
        n_psg_ep = sig.shape[1] // ep_len
        events = read_edf_hypnogram_annotations(hyp_p)
        raw_labels = annotations_to_epoch_labels(events, num_psg_epochs=n_psg_ep, epoch_sec=30.0)
        keep_idx = trim_in_bed_epochs(raw_labels, pad_epochs=pad_epochs)
        feats_raw = extract_sleep_epoch_features(sig, fs=fs, epoch_sec=30.0, epoch_indices=keep_idx)
        y_keep = raw_labels.index_select(0, keep_idx)

        entry = {
            "subject_id": row["subject_id"],
            "night_id": row["night_id"],
            "x_raw": feats_raw,
            "y": y_keep,
            "raw_total_epochs": int(n_psg_ep),
            "in_bed_epochs": int(y_keep.shape[0]),
        }
        if row["split"] == "train":
            train_subs.add(row["subject_id"])
            train_nights.append(entry)
        else:
            test_subs.add(row["subject_id"])
            test_nights.append(entry)

    overlap = len(train_subs.intersection(test_subs))
    if overlap != 0:
        raise AssertionError(f"CRITICAL SUBJECT LEAKAGE: {overlap} shared subjects in Sleep-EDF!")

    all_tr_x = torch.cat([n["x_raw"] for n in train_nights], dim=0)
    mu = all_tr_x.mean(dim=0, keepdim=True)
    sd = all_tr_x.std(dim=0, keepdim=True).clamp(min=1e-5)

    for lst in (train_nights, test_nights):
        for entry in lst:
            entry["x"] = torch.tanh((entry["x_raw"] - mu) / (2.0 * sd)).to(dtype=torch.float32)
            del entry["x_raw"]

    all_tr_y = torch.cat([n["y"] for n in train_nights], dim=0)
    all_te_y = torch.cat([n["y"] for n in test_nights], dim=0)
    cohort = {
        "manifest_signature": sig_key,
        "train_nights": train_nights,
        "test_nights": test_nights,
        "n_train_nights": len(train_nights),
        "n_test_nights": len(test_nights),
        "n_train_subjects": len(train_subs),
        "n_test_subjects": len(test_subs),
        "subject_overlap": overlap,
        "n_train_epochs": int(all_tr_y.shape[0]),
        "n_test_epochs": int(all_te_y.shape[0]),
        "d_in": int(train_nights[0]["x"].shape[-1]),
        "classes": SLEEP_STAGES,
        "pad_epochs": int(pad_epochs),
    }
    if use_cache:
        torch.save(cohort, cache_path)
    return cohort


def make_synthetic_sleep_cohort(
    n_train: int = 8,
    n_test: int = 4,
    seq_len: int = 120,
    d_in: int = 48,
    seed: int = 0,
) -> Dict[str, Any]:
    """Generate a synthetic subject-disjoint Sleep-EDF-shaped cohort for fast CI tests."""
    gen = torch.Generator().manual_seed(seed)
    prototypes = torch.randn((5, d_in), generator=gen) * 0.8

    def _make_split(n_nights: int, prefix: str) -> List[Dict[str, Any]]:
        nights: List[Dict[str, Any]] = []
        for idx in range(n_nights):
            # Markovian multi-epoch sleep cycles
            y = torch.zeros((seq_len,), dtype=torch.long)
            cur = 0
            for t in range(seq_len):
                if t % 15 == 0 and t > 0:
                    cur = (cur + 1 + int(torch.randint(0, 2, (1,), generator=gen))) % 5
                y[t] = cur
            x = torch.tanh(prototypes[y] + 0.55 * torch.randn((seq_len, d_in), generator=gen))
            nights.append({"subject_id": f"{prefix}_{idx}", "night_id": f"{prefix}_{idx}_N1", "x": x, "y": y})
        return nights

    tr = _make_split(n_train, "TR")
    te = _make_split(n_test, "TE")
    return {
        "train_nights": tr,
        "test_nights": te,
        "n_train_nights": len(tr),
        "n_test_nights": len(te),
        "d_in": d_in,
        "classes": SLEEP_STAGES,
    }


def compute_mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    """Compute sample mean and unbiased std."""
    n = float(len(vals))
    if n <= 0.0:
        return 0.0, 0.0
    m = sum(vals) / n
    if len(vals) <= 1:
        return m, 0.0
    return m, math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1.0))
