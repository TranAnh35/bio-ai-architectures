"""Task 11 — Whole-Night Streaming Sleep-EDF (`sleep-edfx`) Pure-Python EDF Loader & Benchmark.

Real-World Positive Anchor #3 testing whether live excitable 2-variable astrocyte Ca2+ + Cx43
dynamics genuinely improve frozen-weight (`model.eval()`, zero label feedback) whole-night sleep
staging across 30-second epochs (~1,000 epochs/night, 2-min to 20-min ultradian sleep architecture):
  1. Zero-dependency pure-Python EDF & EDF+ TAL (Hypnogram annotations) reader (`struct` + `torch`),
     running 100% on CI without `mne` or `pyedflib`.
  2. Standard 5-class AASM mapping (`W, N1, N2, N3 [R&K 3+4 merged], REM`), dropping `Movement/?`,
     with strict in-bed `+-30 min` (`+-60` epochs) trimming around sleep onset/offset so daytime
     Wake (>65%) cannot artificially inflate slow filters.
  3. Strictly causal single-epoch physiological features (`EEG Fpz-Cz`, `EEG Pz-Oz`, `EOG horizontal`,
     48 intra-epoch spectral + Hjorth + phasic-amplitude features), normalized strictly on training
     subjects only (zero subject overlap, zero test leakage, identical `tanh(z/2)` inputs for all models).
  4. Full 11-model parameter-matched (`<= 5%`) GPU-isolated benchmark comparing `TDAN_Ecosystem`,
     all 5 mandatory ablations (`wo_EvalCa`, fair 2-timescale Linear EMA `wo_ExcitableCa` with
     `tau_fast=2 min [4 epochs]` & `tau_slow=20 min [40 epochs]`, `wo_HybridBranch`, `wo_SoftWTA`,
     `wo_MEGF10`), and 5 non-strawman baselines (`DenseMLP`, `DenseMLP_Slow`, stateful TBPTT
     `SmallGRU_T64` & `SmallGRU_T128`, online O(1) `EPropRSNN`, stateful TBPTT `FastWeightsFiLM`),
     plus an explicit VRAM-vs-horizon `T` curve (`T in [16, 32, 64, 128, 256, 512]`).

Strictly adheres to the TDAN ML Blacklist (zero AdamW/ReLU/softmax/cross_entropy/.backward()/.item()/.cpu()).
"""

from __future__ import annotations

import csv
import gc
import math
import re
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .astrocyte_ca import HeterogeneousAstrocyteProfile, build_heterogeneous_astrocyte_profile
from .baselines import build_matched_sleep_baselines, warmup_cuda_baselines
from .benchmarks import welch_t_pvalue
from .bio_validation import paired_t_pvalue
from .continual_and_ecg import _cuda_warmup, _make_one_hot_targets, macro_f1_score
from .fused_runner import TDANFusedRunner
from .megf10_rewiring import MEGF10SynapticRewiring, effective_rank
from .network import TDANNet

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
        return [sig_bytes[base + i * width : base + (i + 1) * width].decode("ascii", errors="ignore").strip() for i in range(ns)]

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
    """Read selected PSG channels into a float32 tensor `[C, N_samples]` plus sampling rate `fs` (Hz)."""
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

    # Byte offsets of each selected signal within a single EDF data record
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
    # Vectorized chunked slicing via torch.frombuffer (zero numpy, zero host-sync calls)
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
    """Parse EDF+ TAL (Time-stamped Annotations List) from a Sleep-EDF Hypnogram `.edf` file."""
    hdr = parse_edf_header(hyp_path)
    ann_indices = [i for i, lbl in enumerate(hdr.labels) if "annotation" in lbl.lower()]
    if not ann_indices:
        ann_indices = [0]
    ann_idx = ann_indices[0]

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

    # TAL format: [+|-]onset(\x15duration)?\x14label1\x14label2\x14\x00
    tal_re = re.compile(rb"([+-]\d+(?:\.\d+)?)(?:\x15(\d+(?:\.\d+)?))?\x14([^\x00]*)")
    events: List[Tuple[float, float, str]] = []
    for match in tal_re.finditer(bytes(raw_ann)):
        onset = float(match.group(1).decode("ascii"))
        dur_raw = match.group(2)
        duration = float(dur_raw.decode("ascii")) if dur_raw is not None else 0.0
        labels_blob = match.group(3)
        for lbl_b in labels_blob.split(b"\x14"):
            lbl = lbl_b.decode("ascii", errors="ignore").strip()
            if lbl:
                events.append((onset, duration, lbl))
    return events


def annotations_to_epoch_labels(
    events: Sequence[Tuple[float, float, str]],
    num_psg_epochs: int,
    epoch_sec: float = 30.0,
) -> torch.Tensor:
    """Convert EDF+ Hypnogram events into per-epoch AASM labels `[num_psg_epochs]` (`-1` for unknown/movement)."""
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


def trim_in_bed_epochs(
    epoch_labels: torch.Tensor,
    pad_epochs: int = 60,
) -> torch.Tensor:
    """Standard Sleep-EDF in-bed `+-30 min` (`+-60` epochs) trimming around first/last sleep epoch.

    Drops prolonged pre-bed / post-wake daytime Wake epochs (>65% of raw cassette recordings) and
    removes Movement (`M`) / Unknown (`?`) epochs (`label < 0`), returning sorted valid epoch indices.
    """
    sleep_mask = (epoch_labels >= 1) & (epoch_labels <= 4)
    sleep_idx = torch.nonzero(sleep_mask, as_tuple=False).squeeze(-1)
    if sleep_idx.numel() == 0:
        valid_idx = torch.nonzero(epoch_labels >= 0, as_tuple=False).squeeze(-1)
        return valid_idx
    first_sleep = int(sleep_idx[0])
    last_sleep = int(sleep_idx[-1])
    start = max(0, first_sleep - int(pad_epochs))
    stop = min(int(epoch_labels.shape[0]), last_sleep + int(pad_epochs) + 1)
    idx_range = torch.arange(start, stop, dtype=torch.long)
    keep = epoch_labels[idx_range] >= 0
    return idx_range[keep]


def extract_sleep_epoch_features(
    signals: torch.Tensor,
    fs: float = 100.0,
    epoch_sec: float = 30.0,
    epoch_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Extract 48 strictly causal intra-epoch physiological features (`3 channels x 16 features`).

    Per channel (`EEG Fpz-Cz`, `EEG Pz-Oz`, `EOG horizontal`), strictly within each 30 s epoch
    (ZERO lookahead, ZERO cross-epoch smoothing):
      - 6 log spectral band powers: delta [0.5-4], theta [4-8], alpha [8-12], sigma/spindle [12-16],
        beta [16-30], gamma/EMG [30-45] Hz (Hann-windowed `torch.fft.rfft`)
      - 6 relative band powers (`P_band / P_total`)
      - 4 time-domain features: `log(rms)`, Hjorth mobility, Hjorth complexity, phasic peak ratio
        `log(p95(|x|) / (MAD(x) + eps) + 1)` capturing K-complexes, slow waves, and REM saccades.
    """
    n_ch, n_samps = signals.shape
    ep_len = int(round(fs * epoch_sec))
    n_ep_total = n_samps // ep_len
    trimmed = signals[:, : n_ep_total * ep_len].reshape(n_ch, n_ep_total, ep_len).permute(1, 0, 2)  # [T, C, L]
    if epoch_indices is not None:
        trimmed = trimmed.index_select(0, epoch_indices)

    n_ep = trimmed.shape[0]
    x = trimmed - trimmed.mean(dim=-1, keepdim=True)  # Zero-mean per epoch
    win = torch.hann_window(ep_len, device=x.device, dtype=x.dtype).view(1, 1, ep_len)
    spec = torch.fft.rfft(x * win, dim=-1)
    psd = (spec.real * spec.real + spec.imag * spec.imag) / float(ep_len)
    freqs = torch.fft.rfftfreq(ep_len, d=1.0 / fs, device=x.device)

    bands = (
        (0.5, 4.0),
        (4.0, 8.0),
        (8.0, 12.0),
        (12.0, 16.0),
        (16.0, 30.0),
        (30.0, 45.0),
    )
    band_powers: List[torch.Tensor] = []
    for f_lo, f_hi in bands:
        b_mask = (freqs >= f_lo) & (freqs < f_hi)
        if int(b_mask.sum()) == 0:
            band_powers.append(x.new_zeros(n_ep, n_ch))
        else:
            band_powers.append(psd[:, :, b_mask].mean(dim=-1))

    bp_stack = torch.stack(band_powers, dim=-1)  # [T, C, 6]
    total_bp = bp_stack.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    log_bp = torch.log(bp_stack + 1e-6)
    rel_bp = bp_stack / total_bp

    # Time-domain physiological features: log-RMS, Hjorth mobility & complexity, phasic peak ratio
    var0 = (x * x).mean(dim=-1).clamp(min=1e-8)
    log_rms = 0.5 * torch.log(var0)

    dx = x[:, :, 1:] - x[:, :, :-1]
    var1 = (dx * dx).mean(dim=-1).clamp(min=1e-8)
    mobility = torch.sqrt(var1 / var0)

    ddx = dx[:, :, 1:] - dx[:, :, :-1]
    var2 = (ddx * ddx).mean(dim=-1).clamp(min=1e-8)
    mob_dx = torch.sqrt(var2 / var1)
    complexity = mob_dx / mobility.clamp(min=1e-6)

    abs_x = x.abs()
    mad = abs_x.median(dim=-1).values.clamp(min=1e-6)
    p95 = torch.quantile(abs_x, 0.95, dim=-1)
    peak_ratio = torch.log(p95 / mad + 1.0)

    time_feats = torch.stack([log_rms, mobility, complexity, peak_ratio], dim=-1)  # [T, C, 4]
    full_feats = torch.cat([log_bp, rel_bp, time_feats], dim=-1)  # [T, C, 16]
    return full_feats.reshape(n_ep, n_ch * 16).to(dtype=torch.float32)


def build_synthetic_edf_pair(
    psg_path: str | Path,
    hyp_path: str | Path,
    stage_sequence: Sequence[int],
    fs: int = 100,
    epoch_sec: int = 30,
    seed: int = 0,
) -> None:
    """Write a standards-compliant binary EDF PSG + EDF+ Hypnogram pair for deterministic CI testing."""
    idx_to_stage = {0: "Sleep stage W", 1: "Sleep stage 1", 2: "Sleep stage 2", 3: "Sleep stage 3", 4: "Sleep stage R"}
    n_ep = len(stage_sequence)
    rec_dur = 30
    spr = fs * rec_dur
    n_ch = len(TARGET_CHANNELS)
    gen = torch.Generator().manual_seed(seed)

    # Generate stage-distinctive multi-frequency synthetic EEG/EOG (pure torch)
    t_grid = torch.arange(spr, dtype=torch.float32) / float(fs)
    two_pi = 2.0 * math.pi
    records_sig = torch.zeros((n_ep, n_ch, spr), dtype=torch.float32)
    for ep_i, stg in enumerate(stage_sequence):
        noise = torch.randn((n_ch, spr), generator=gen) * 6.0
        if stg == 0:  # Wake: strong alpha (10 Hz) + beta (20 Hz) + EOG blinks
            records_sig[ep_i, 0] = 32.0 * torch.sin(two_pi * 10.0 * t_grid) + 12.0 * torch.sin(two_pi * 22.0 * t_grid)
            records_sig[ep_i, 1] = 35.0 * torch.sin(two_pi * 10.5 * t_grid)
            records_sig[ep_i, 2] = 45.0 * torch.sin(two_pi * 1.2 * t_grid)
        elif stg == 1:  # N1: low-amplitude theta (5.5 Hz)
            records_sig[ep_i, 0] = 16.0 * torch.sin(two_pi * 5.5 * t_grid)
            records_sig[ep_i, 1] = 14.0 * torch.sin(two_pi * 6.0 * t_grid)
            records_sig[ep_i, 2] = 12.0 * torch.sin(two_pi * 0.4 * t_grid)
        elif stg == 2:  # N2: sleep spindles (13.5 Hz) + moderate delta (2.5 Hz)
            records_sig[ep_i, 0] = 26.0 * torch.sin(two_pi * 13.5 * t_grid) + 18.0 * torch.sin(two_pi * 2.5 * t_grid)
            records_sig[ep_i, 1] = 22.0 * torch.sin(two_pi * 13.0 * t_grid)
            records_sig[ep_i, 2] = 8.0 * torch.sin(two_pi * 1.5 * t_grid)
        elif stg == 3:  # N3: high-amplitude slow-wave delta (1.5 Hz)
            records_sig[ep_i, 0] = 65.0 * torch.sin(two_pi * 1.5 * t_grid)
            records_sig[ep_i, 1] = 58.0 * torch.sin(two_pi * 1.2 * t_grid)
            records_sig[ep_i, 2] = 10.0 * torch.sin(two_pi * 1.0 * t_grid)
        else:  # REM: sawtooth theta (6.5 Hz) + rapid EOG saccades (3.5 Hz)
            records_sig[ep_i, 0] = 18.0 * torch.sin(two_pi * 6.5 * t_grid) + 10.0 * torch.sin(two_pi * 18.0 * t_grid)
            records_sig[ep_i, 1] = 16.0 * torch.sin(two_pi * 7.0 * t_grid)
            records_sig[ep_i, 2] = 42.0 * torch.sin(two_pi * 3.5 * t_grid)
        records_sig[ep_i] += noise

    phys_min, phys_max = -250.0, 250.0
    dig_min, dig_max = -32768, 32767
    scale = float(dig_max - dig_min) / (phys_max - phys_min)

    def _pad(s: str, width: int) -> bytes:
        return s.encode("ascii")[:width].ljust(width, b" ")

    hdr_bytes = 256 + n_ch * 256
    fixed = (
        _pad("0", 8)
        + _pad("X X X X", 80)
        + _pad("Startdate 01-JAN-2026 X X X", 80)
        + _pad("01.01.26", 8)
        + _pad("23.00.00", 8)
        + _pad(str(hdr_bytes), 8)
        + _pad("", 44)
        + _pad(str(n_ep), 8)
        + _pad(str(rec_dur), 8)
        + _pad(str(n_ch), 4)
    )
    sig_hdr = (
        b"".join(_pad(lbl, 16) for lbl in TARGET_CHANNELS)
        + b"".join(_pad("AgAgCl", 80) for _ in range(n_ch))
        + b"".join(_pad("uV", 8) for _ in range(n_ch))
        + b"".join(_pad(f"{phys_min:.1f}", 8) for _ in range(n_ch))
        + b"".join(_pad(f"{phys_max:.1f}", 8) for _ in range(n_ch))
        + b"".join(_pad(str(dig_min), 8) for _ in range(n_ch))
        + b"".join(_pad(str(dig_max), 8) for _ in range(n_ch))
        + b"".join(_pad("HP:0.5Hz", 80) for _ in range(n_ch))
        + b"".join(_pad(str(spr), 8) for _ in range(n_ch))
        + b"".join(_pad("", 32) for _ in range(n_ch))
    )

    psg_p = Path(psg_path)
    psg_p.parent.mkdir(parents=True, exist_ok=True)
    with open(psg_p, "wb") as f:
        f.write(fixed + sig_hdr)
        for ep_i in range(n_ep):
            for c_i in range(n_ch):
                q = torch.clamp(torch.round((records_sig[ep_i, c_i] - phys_min) * scale + dig_min), dig_min, dig_max)
                vals = [int(v) for v in q]
                f.write(struct.pack(f"<{spr}h", *vals))

    # Write EDF+ Hypnogram file with run-length compressed TAL annotations
    tal_buf = bytearray()
    run_start = 0
    while run_start < n_ep:
        cur_stg = int(stage_sequence[run_start])
        run_end = run_start + 1
        while run_end < n_ep and int(stage_sequence[run_end]) == cur_stg:
            run_end += 1
        onset_s = run_start * epoch_sec
        dur_s = (run_end - run_start) * epoch_sec
        lbl = idx_to_stage.get(cur_stg, "Sleep stage ?")
        tal_buf.extend(f"+{onset_s}\x15{dur_s}\x14{lbl}\x14\x00".encode("ascii"))
        run_start = run_end

    if len(tal_buf) % 2 == 1:
        tal_buf.append(0)
    ann_samps = max(64, (len(tal_buf) + 1) // 2)
    tal_buf.extend(b"\x00" * (ann_samps * 2 - len(tal_buf)))

    hyp_hdr_bytes = 256 + 256
    hyp_fixed = (
        _pad("0", 8)
        + _pad("X X X X", 80)
        + _pad("Startdate 01-JAN-2026 X X X", 80)
        + _pad("01.01.26", 8)
        + _pad("23.00.00", 8)
        + _pad(str(hyp_hdr_bytes), 8)
        + _pad("EDF+C", 44)
        + _pad("1", 8)
        + _pad("0", 8)
        + _pad("1", 4)
    )
    hyp_sig_hdr = (
        _pad("EDF Annotations", 16)
        + _pad("", 80)
        + _pad("", 8)
        + _pad("-1", 8)
        + _pad("1", 8)
        + _pad("-32768", 8)
        + _pad("32767", 8)
        + _pad("", 80)
        + _pad(str(ann_samps), 8)
        + _pad("", 32)
    )
    hyp_p = Path(hyp_path)
    hyp_p.parent.mkdir(parents=True, exist_ok=True)
    with open(hyp_p, "wb") as f:
        f.write(hyp_fixed + hyp_sig_hdr + bytes(tal_buf))


def load_sleep_edf_cohort(
    data_dir: str | Path,
    manifest_name: str = "sleep_edf_manifest.csv",
    pad_epochs: int = 60,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Load subject-disjoint whole-night Sleep-EDF cohort with strict in-bed `+-30 min` trimming.

    Normalizes all 48 causal intra-epoch features strictly on training-subject epochs only
    (`tanh((x - mean_tr) / (2 * std_tr))`), ensuring zero subject overlap and zero test leakage.
    """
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

    # Strict train-only normalization (zero test-subject statistics!)
    all_tr_x = torch.cat([n["x_raw"] for n in train_nights], dim=0)
    mu = all_tr_x.mean(dim=0, keepdim=True)
    sd = all_tr_x.std(dim=0, keepdim=True).clamp(min=1e-5)

    for lst in (train_nights, test_nights):
        for entry in lst:
            entry["x"] = torch.tanh((entry["x_raw"] - mu) / (2.0 * sd)).to(dtype=torch.float32)
            del entry["x_raw"]

    all_tr_y = torch.cat([n["y"] for n in train_nights], dim=0)
    all_te_y = torch.cat([n["y"] for n in test_nights], dim=0)
    tr_counts = {SLEEP_STAGES[c]: int((all_tr_y == c).sum()) for c in range(len(SLEEP_STAGES))}
    te_counts = {SLEEP_STAGES[c]: int((all_te_y == c).sum()) for c in range(len(SLEEP_STAGES))}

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
        "train_class_counts": tr_counts,
        "test_class_counts": te_counts,
        "pad_epochs": int(pad_epochs),
    }
    if use_cache:
        torch.save(cohort, cache_path)
    return cohort


def _pack_nights_tensor(
    nights: Sequence[Dict[str, Any]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack variable-length nights into end-padded `[N, T_max, D]`, `[N, T_max]`, and `valid_mask [N, T_max]`."""
    n_cnt = len(nights)
    t_max = max(int(n["x"].shape[0]) for n in nights)
    d_in = int(nights[0]["x"].shape[-1])
    x_pad = torch.zeros((n_cnt, t_max, d_in), dtype=torch.float32, device=device)
    y_pad = torch.zeros((n_cnt, t_max), dtype=torch.long, device=device)
    m_pad = torch.zeros((n_cnt, t_max), dtype=torch.bool, device=device)
    for i, entry in enumerate(nights):
        t_i = int(entry["x"].shape[0])
        x_pad[i, :t_i].copy_(entry["x"].to(device=device))
        y_pad[i, :t_i].copy_(entry["y"].to(device=device))
        m_pad[i, :t_i] = True
    return x_pad, y_pad, m_pad


def _per_class_f1(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for c in range(num_classes):
        tp = float(((y_true == c) & (y_pred == c)).sum())
        fp = float(((y_true != c) & (y_pred == c)).sum())
        fn = float(((y_true == c) & (y_pred != c)).sum())
        denom = 2.0 * tp + fp + fn
        out[SLEEP_STAGES[c]] = (2.0 * tp / denom) if denom > 0.0 else 0.0
    return out


def _resolve_device(device: Optional[str | torch.device]) -> torch.device:
    """Resolve canonical device with explicit CUDA index (`cuda:0`) so `tensor.device == dev` never mismatches."""
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device(f"cuda:{torch.cuda.current_device()}")
    return dev


def _warmup_tdan_cuda(
    dev: torch.device,
    d_in: int,
    n_classes: int,
    hidden_dim: int = 48,
    num_branches: int = 4,
    branch_fan_in: Sequence[int] = (24, 32),
    batch_size: int = 27,
) -> None:
    """Pre-initialize TDAN CUDA kernels at exact benchmark dimensions so seed-0 model-0 dVRAM has zero warmup bump."""
    if dev.type != "cuda":
        return
    fan_l = [min(int(branch_fan_in[0]), d_in), min(int(branch_fan_in[1]), hidden_dim)]
    net = TDANNet(
        dims=[d_in, hidden_dim, n_classes],
        num_branches=num_branches,
        branch_fan_in=fan_l,
        num_astrocytes=n_classes,
        topology="ring",
        num_monotone_branches=min(2, num_branches),
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        share_upstream_microdomain=False,
        excitatory_microdomain=True,
        seed=0,
    ).to(device=dev)
    rew = MEGF10SynapticRewiring(net=net, prune_fraction=0.02, layer_indices=[0, 1], seed=0)
    net.reset_state(batch_size=batch_size, device=dev)
    x = torch.randn(batch_size, d_in, device=dev)
    y = _make_one_hot_targets(torch.zeros(batch_size, dtype=torch.long, device=dev), n_cls=n_classes, dtype=x.dtype)
    _, ins, sts, psis, cas = net.forward_step(x, update_astrocytes=True)
    _, dvs, das = net.plasticity.compute_apical_local_errors(net.dendrite_layers, sts, target=y)
    net.plasticity.update_traces(net.dendrite_layers, ins, sts, dvs, das)
    net.plasticity.consolidate_with_ca(
        net.dendrite_layers,
        ca_states=[c.mean(dim=0).unsqueeze(-1) for c in cas],
        psi_states=[p.mean(dim=0).unsqueeze(-1) for p in psis],
    )
    rew.observe(net, ins, sts)
    del net, rew, x, y, ins, sts, psis, cas, dvs, das
    gc.collect()
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()


def _eval_tdan_whole_night(
    mdl: TDANNet,
    x_te_pad: torch.Tensor,
    y_te_pad: torch.Tensor,
    m_te_pad: torch.Tensor,
    n_cls: int,
    force_zero_eval_ca: bool = False,
) -> Dict[str, Any]:
    """Run strictly frozen-weight whole-night `model.eval()` on `TDANNet` (optionally forcing `c=0, psi=0`)."""
    n_te_nights, t_te_max, _ = x_te_pad.shape
    dev = x_te_pad.device
    saved_ablations = [lyr.ablation for lyr in mdl.layers]
    saved_net_ablation = mdl.ablation
    if force_zero_eval_ca:
        mdl.ablation = "wo_eval_ca"
        for lyr in mdl.layers:
            lyr.ablation = "wo_eval_ca"

    mdl.eval()
    eval_ca_telemetry: Dict[str, float] = {}
    with torch.no_grad():
        mdl.reset_state(batch_size=n_te_nights, reset_traces=False, device=dev, dtype=x_te_pad.dtype)
        preds_pad = torch.empty((n_te_nights, t_te_max), dtype=torch.long, device=dev)
        ca_hist: List[torch.Tensor] = []
        psi_hist: List[torch.Tensor] = []
        ref_hist: List[torch.Tensor] = []
        h_sample_list: List[torch.Tensor] = []
        dorm_accum = 0.0
        dorm_cnt = 0
        for t in range(t_te_max):
            out_t, _, sts_t, psis_t, _ = mdl.forward_step(x_te_pad[:, t, :], update_astrocytes=True)
            preds_pad[:, t] = out_t.argmax(dim=-1)
            mt = m_te_pad[:, t]
            if t % 10 == 0 and float(mt.sum()) > 0.0:
                last_lyr = mdl.layers[-1]
                if force_zero_eval_ca or last_lyr.ablation == "wo_eval_ca":
                    ca_l = x_te_pad.new_zeros(int(mt.sum()), last_lyr.num_astrocytes)
                    ref_l = x_te_pad.new_zeros(int(mt.sum()), last_lyr.num_astrocytes)
                else:
                    ca_l = last_lyr.astrocyte.ca[mt]
                    ref_l = last_lyr.astrocyte.ref[mt]
                psi_l = psis_t[-1][mt].mean(dim=-1)
                ca_hist.append(ca_l)
                ref_hist.append(ref_l)
                psi_hist.append(psi_l)
                h_sample_list.append(sts_t[0].r_basal[mt])
                d_c = sum(float((st.d_prime[mt].abs().mean(dim=0) < 0.05).float().sum()) for st in sts_t)
                b_t = sum(float(st.d_prime.shape[1] * st.d_prime.shape[2]) for st in sts_t)
                dorm_accum += d_c / max(1.0, b_t)
                dorm_cnt += 1
        dorm = dorm_accum / float(max(1, dorm_cnt))
        erank = effective_rank(torch.cat(h_sample_list, dim=0)) if h_sample_list else 0.0
        if ca_hist:
            ca_cat = torch.cat(ca_hist, dim=0)
            psi_cat = torch.cat(psi_hist, dim=0)
            ref_cat = torch.cat(ref_hist, dim=0)
            eval_ca_telemetry = {
                "ca_mean": float(ca_cat.mean()),
                "ca_std": float(ca_cat.std()),
                "ca_max": float(ca_cat.max()),
                "ref_mean": float(ref_cat.mean()),
                "psi_mean": float(psi_cat.mean()),
                "psi_std": float(psi_cat.std()),
                "psi_spatial_std": float(psi_cat.std(dim=-1).mean()),
            }

    if force_zero_eval_ca:
        mdl.ablation = saved_net_ablation
        for lyr, orig_ab in zip(mdl.layers, saved_ablations):
            lyr.ablation = orig_ab

    y_true_flat = y_te_pad[m_te_pad]
    y_pred_flat = preds_pad[m_te_pad]
    pooled_mf1 = macro_f1_score(y_true_flat, y_pred_flat, num_classes=n_cls)
    pooled_acc = float((y_true_flat == y_pred_flat).float().mean())
    per_cls = _per_class_f1(y_true_flat, y_pred_flat, num_classes=n_cls)
    night_f1s = [macro_f1_score(y_te_pad[ni][m_te_pad[ni]], preds_pad[ni][m_te_pad[ni]], num_classes=n_cls) for ni in range(n_te_nights)]
    return {
        "macro_f1": pooled_mf1,
        "night_mean_macro_f1": sum(night_f1s) / float(max(1, len(night_f1s))),
        "accuracy": pooled_acc,
        "per_class_f1": per_cls,
        "dormant_ratio": dorm,
        "effective_rank": erank,
        "eval_ca_telemetry": eval_ca_telemetry,
    }


def measure_sleep_vram_vs_horizon(
    d_in: int = 48,
    n_classes: int = 5,
    hidden_dim: int = 48,
    num_branches: int = 4,
    num_monotone_branches: int = 2,
    branch_fan_in: Sequence[int] = (24, 32),
    batch_size: int = 27,
    horizons: Sequence[int] = (16, 32, 64, 128, 256, 512),
    device: Optional[str | torch.device] = None,
    seed: int = 0,
) -> Dict[str, Any]:
    """Measure isolated GPU `delta_peak_vram_mb` & analytical `train_total_kb` across TBPTT horizon `T`.

    Explicitly proves `O(1)` scaling of `TDAN_Ecosystem` and `EPropRSNN` vs `O(T)` scaling of
    `SmallGRU` across `T in [16, 32, 64, 128, 256, 512]` (no strawman `T=1000+`!).
    """
    dev = _resolve_device(device)
    _cuda_warmup(dev)
    warmup_cuda_baselines(dev)
    fan_list = [min(int(branch_fan_in[0]), d_in), min(int(branch_fan_in[1]), hidden_dim)]
    _warmup_tdan_cuda(
        dev,
        d_in=d_in,
        n_classes=n_classes,
        hidden_dim=hidden_dim,
        num_branches=num_branches,
        branch_fan_in=fan_list,
        batch_size=batch_size,
    )

    def _make_tdan() -> TDANNet:
        return TDANNet(
            dims=[d_in, hidden_dim, n_classes],
            num_branches=num_branches,
            branch_fan_in=fan_list,
            num_astrocytes=n_classes,
            topology="ring",
            num_monotone_branches=num_monotone_branches,
            readout_mode="divisive_wta",
            bias_metaplasticity=True,
            share_upstream_microdomain=False,
            excitatory_microdomain=True,
            seed=seed,
        ).to(device=dev)

    probe = _make_tdan()
    target_p = probe.count_learnable_params()
    del probe

    max_t = max(int(t) for t in horizons)
    x_buf = torch.randn((batch_size, max_t, d_in), device=dev)
    y_buf = torch.randint(0, n_classes, (batch_size, max_t), device=dev)

    curve: Dict[str, List[Dict[str, float]]] = {"TDAN_Ecosystem": [], "EPropRSNN": [], "SmallGRU": []}

    for t_h in horizons:
        t_len = int(t_h)
        xc = x_buf[:, :t_len, :]
        yc = y_buf[:, :t_len]
        for m_name in ("TDAN_Ecosystem", "EPropRSNN", "SmallGRU"):
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize(dev)
                base_b = int(torch.cuda.memory_allocated(dev))
                torch.cuda.reset_peak_memory_stats(dev)
            else:
                base_b = 0

            if m_name == "TDAN_Ecosystem":
                mdl: Any = _make_tdan()
                rew = MEGF10SynapticRewiring(net=mdl, prune_fraction=0.02, layer_indices=[0, 1], seed=seed)
                mdl.train()
                mdl.reset_state(batch_size=batch_size, reset_traces=True)
                for t in range(t_len):
                    yv = _make_one_hot_targets(yc[:, t], n_cls=n_classes, dtype=xc.dtype)
                    _, ins, sts, psis, cas = mdl.forward_step(xc[:, t, :], update_astrocytes=True)
                    _, dvs, das = mdl.plasticity.compute_apical_local_errors(mdl.dendrite_layers, sts, target=yv)
                    mdl.plasticity.update_traces(mdl.dendrite_layers, ins, sts, dvs, das)
                    mdl.plasticity.consolidate_with_ca(
                        mdl.dendrite_layers,
                        ca_states=[c.mean(dim=0).unsqueeze(-1) for c in cas],
                        psi_states=[p.mean(dim=0).unsqueeze(-1) for p in psis],
                    )
                    rew.observe(mdl, ins, sts)
                audit_kb = float(mdl.memory_audit(batch_size=batch_size, seq_len=t_len)["train_total_kb"]) + (
                    rew.memory_bytes() / 1024.0
                )
                del rew
            else:
                bl = build_matched_sleep_baselines(d_in=d_in, n_classes=n_classes, target_params=target_p, seed=seed)
                key = "SmallGRU_T64" if m_name == "SmallGRU" else "EPropRSNN"
                mdl = bl[key].to(device=dev)
                del bl
                mdl.train()
                if m_name == "SmallGRU":
                    mdl.learn_tbptt_chunk(xc, yc, valid_mask=None, h_init=None)
                else:
                    mdl.reset_state(batch_size=batch_size)
                    for t in range(t_len):
                        mdl.learn_step_masked(xc[:, t, :], yc[:, t], valid_mask=None)
                audit_kb = float(mdl.memory_audit(batch_size=batch_size, seq_len=t_len)["train_total_kb"])

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                delta_mb = float(max(0, int(torch.cuda.max_memory_allocated(dev)) - base_b)) / (1024.0 * 1024.0)
            else:
                delta_mb = 0.0

            curve[m_name].append(
                {
                    "horizon_T": float(t_len),
                    "delta_peak_vram_mb": delta_mb,
                    "audit_train_kb": audit_kb,
                }
            )
            del mdl
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()

    del x_buf, y_buf
    return {
        "device": str(dev),
        "batch_size": int(batch_size),
        "target_params": int(target_p),
        "horizons": [int(t) for t in horizons],
        "curve": curve,
    }


def run_sleep_edf_benchmark(
    cohort: Dict[str, Any],
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    models_order: Sequence[str] = (
        "TDAN_Ecosystem",
        "TDAN_wo_EvalCa",
        "TDAN_wo_ExcitableCa",
        "TDAN_wo_HybridBranch",
        "TDAN_wo_SoftWTA",
        "TDAN_wo_MEGF10",
        "DenseMLP",
        "DenseMLP_Slow",
        "SmallGRU_T64",
        "SmallGRU_T128",
        "SmallGRU_T128_4e3",
        "EPropRSNN",
        "FastWeightsFiLM",
    ),
    hidden_dim: int = 48,
    num_branches: int = 4,
    num_monotone_branches: int = 2,
    branch_fan_in: Sequence[int] = (24, 32),
    num_astrocytes: int = 5,
    beta_nmda: float = 0.50,
    theta_d: float = 1.6,
    num_epochs: int = 6,
    batch_nights: int = 27,
    lr_struct: float = 0.025,
    lr_mod: float = 0.050,
    lambda_e: float = 0.72,
    gamma_meta: float = 1.2,
    eta_homeo: float = 0.005,
    struct_protect: float = 0.25,
    c_cap: float = 0.05,
    astro_dt: float = 0.12,
    astro_tau_ref: float = 4.8,  # dt / tau_ref = 0.025 -> tau_ref = 40 epochs = 20 minutes!
    astro_kappa_gap: float = 0.25,
    astro_c_base: float = 0.10,
    astro_profile: Optional[HeterogeneousAstrocyteProfile] = None,
    astro_k_inact_homo: Optional[float] = None,
    astro_k_rec_homo: Optional[float] = None,
    micro_gain: float = 1.40,
    tonic_background: float = 0.12,
    ema_eta_fast: float = 0.25,  # tau_fast = 4 epochs = 2 minutes
    ema_eta_slow: float = 0.025,  # tau_slow = 40 epochs = 20 minutes
    ema_two_scale_mode: str = "dual_bank",
    ema_adapt_alpha: float = 0.65,
    ema_2scale_c_base: Optional[float] = None,
    ema_5scale_eta_fast: float = 0.35,
    ema_5scale_eta_slow: float = 0.015,
    ema_5scale_c_base: float = 0.08,
    share_upstream_microdomain: bool = False,
    excitatory_microdomain: bool = True,
    megf10_prune_fraction: float = 0.02,
    megf10_rewire_stride: int = 197,
    mlp_lr: float = 1e-3,
    mlp_slow_lr: float = 2e-4,
    gru_lr: float = 2e-3,
    gru_t128_fast_lr: float = 4e-3,
    eprop_lr: float = 4.0e-2,
    eprop_alpha: float = 0.85,
    film_lr: float = 2e-3,
    film_chunk_len: int = 64,
    astro_alpha_micro: float = 0.0,
    astro_eta_micro: float = 0.15,
    astro_m_base: float = 0.08,
    gamma_meta_mod: float = 0.0,
    eta_homeo_mod: float = 0.0,
    rho_target_mod: Optional[float] = None,
    use_fused_runner: bool = False,
    device: Optional[str | torch.device] = None,
    include_vram_curve: bool = True,
) -> Dict[str, Any]:
    """Run Task 11 Whole-Night Streaming Sleep-EDF benchmark with strict GPU isolation & frozen `eval()`.

    Every model is trained sequentially across training-subject whole nights (with exact valid-mask
    handling for variable night lengths) and evaluated in frozen-weight `model.eval()` continuously
    across every held-out test-subject night with ZERO label feedback and ZERO mid-night resets.
    """
    dev = _resolve_device(device)
    _cuda_warmup(dev)
    warmup_cuda_baselines(dev)

    train_nights: List[Dict[str, Any]] = cohort["train_nights"]
    test_nights: List[Dict[str, Any]] = cohort["test_nights"]
    d_in = int(cohort["d_in"])
    n_cls = len(SLEEP_STAGES)
    fan_list = [min(int(branch_fan_in[0]), d_in), min(int(branch_fan_in[1]), hidden_dim)]
    eff_batch_nights = min(int(batch_nights), len(train_nights))
    _warmup_tdan_cuda(
        dev,
        d_in=d_in,
        n_classes=n_cls,
        hidden_dim=hidden_dim,
        num_branches=num_branches,
        branch_fan_in=fan_list,
        batch_size=eff_batch_nights,
    )

    x_te_pad, y_te_pad, m_te_pad = _pack_nights_tensor(test_nights, device=dev)
    n_te_nights = len(test_nights)
    t_te_max = int(x_te_pad.shape[1])

    # Probe exact parameter target once before isolated runs
    probe_net = TDANNet(
        dims=[d_in, hidden_dim, n_cls],
        num_branches=num_branches,
        branch_fan_in=fan_list,
        num_astrocytes=num_astrocytes,
        topology="ring",
        theta_d=theta_d,
        use_tripartite_mod=True,
        num_monotone_branches=num_monotone_branches,
        beta_nmda=beta_nmda,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        seed=0,
    )
    target_p = probe_net.count_learnable_params()
    del probe_net

    eff_profile = astro_profile
    if eff_profile is None and any(
        n in models_order
        for n in (
            "TDAN_Asymmetric_Hetero",
            "TDAN_DualCompartment_AsymHetero",
            "TDAN_Symmetric_Hetero",
            "TDAN_Asymmetric_Homo",
            "TDAN_Asymmetric_Hetero_wo_HybridBranch",
            "TDAN_Asymmetric_Hetero_wo_MEGF10",
        )
    ):
        eff_profile = build_heterogeneous_astrocyte_profile(
            num_astrocytes=num_astrocytes,
            theta_range=(0.22, 0.58),
            g_range=(7.0, 14.0),
            k_rec_range=(1.2, 0.18),
            rho_range=(2.2, 0.50),
            c_base_range=(0.05, 0.12),
        )
    if astro_k_inact_homo is not None and astro_k_rec_homo is not None:
        eff_ki_homo = float(astro_k_inact_homo)
        eff_kr_homo = float(astro_k_rec_homo)
    elif eff_profile is not None:
        eff_ki_homo = math.sqrt(max(1e-6, eff_profile.k_inact[0]) * max(1e-6, eff_profile.k_inact[-1]))
        eff_kr_homo = math.sqrt(max(1e-6, eff_profile.k_rec[0]) * max(1e-6, eff_profile.k_rec[-1]))
    else:
        eff_ki_homo = 0.50
        eff_kr_homo = 0.25

    def _build_model(name: str, seed: int) -> Tuple[Any, Optional[MEGF10SynapticRewiring]]:
        if name.startswith("TDAN_"):
            ab = "none"
            ref_mode = "symmetric"
            use_prof: Optional[HeterogeneousAstrocyteProfile] = None
            ki_arg: Optional[float] = None
            kr_arg: Optional[float] = None
            cur_ema_fast = ema_eta_fast
            cur_ema_slow = ema_eta_slow
            cur_ema_mode = ema_two_scale_mode
            cur_c_base = astro_c_base

            if name == "TDAN_wo_EvalCa":
                ab = "wo_eval_ca"
            elif name == "TDAN_wo_ExcitableCa":
                ab = "wo_excitable_ca"
                if ema_2scale_c_base is not None:
                    cur_c_base = float(ema_2scale_c_base)
            elif name == "TDAN_LinearEMA_5Scale":
                ab = "wo_excitable_ca"
                cur_ema_fast = float(ema_5scale_eta_fast)
                cur_ema_slow = float(ema_5scale_eta_slow)
                cur_ema_mode = "multi_scale"
                cur_c_base = float(ema_5scale_c_base)
            elif name in (
                "TDAN_Asymmetric_Hetero",
                "TDAN_DualCompartment_AsymHetero",
                "TDAN_Asymmetric_Hetero_wo_HybridBranch",
                "TDAN_Asymmetric_Hetero_wo_MEGF10",
            ):
                ref_mode = "asymmetric"
                use_prof = eff_profile
            elif name == "TDAN_Asymmetric_Homo":
                ref_mode = "asymmetric"
                ki_arg = eff_ki_homo
                kr_arg = eff_kr_homo
            elif name == "TDAN_Symmetric_Hetero":
                ref_mode = "symmetric"
                use_prof = eff_profile
            elif name == "TDAN_Symmetric_Homo":
                ref_mode = "symmetric"

            k_mono = (
                0
                if name in ("TDAN_wo_HybridBranch", "TDAN_Asymmetric_Hetero_wo_HybridBranch")
                else num_monotone_branches
            )
            r_mode = "ei_divisive" if name == "TDAN_wo_SoftWTA" else "divisive_wta"
            use_megf = (name not in ("TDAN_wo_MEGF10", "TDAN_Asymmetric_Hetero_wo_MEGF10")) and (
                megf10_prune_fraction > 0.0
            )
            use_dual_this = name == "TDAN_DualCompartment_AsymHetero"
            net = TDANNet(
                dims=[d_in, hidden_dim, n_cls],
                num_branches=num_branches,
                branch_fan_in=fan_list,
                num_astrocytes=num_astrocytes,
                topology="ring",
                theta_d=theta_d,
                beta_theta=0.22,
                use_tripartite_mod=True,
                dale_layer0=False,
                ablation=ab,
                lr_struct=lr_struct,
                lr_mod=lr_mod,
                lambda_e=lambda_e,
                gamma_meta=gamma_meta,
                eta_homeo=eta_homeo,
                gamma_meta_mod=gamma_meta_mod if use_dual_this else 0.0,
                eta_homeo_mod=eta_homeo_mod if use_dual_this else 0.0,
                rho_target_mod=rho_target_mod if use_dual_this else None,
                lambda_mod_decay=0.015,
                lambda_kp=0.04,
                c_cap=c_cap,
                struct_protect=struct_protect,
                micro_gain=micro_gain,
                tonic_background=tonic_background,
                astro_dt=astro_dt,
                astro_tau_ref=astro_tau_ref,
                astro_kappa_gap=astro_kappa_gap,
                astro_c_base=cur_c_base,
                astro_refractory_mode=ref_mode,
                astro_k_inact=ki_arg,
                astro_k_rec=kr_arg,
                astro_profile=use_prof,
                astro_alpha_micro=astro_alpha_micro if use_dual_this else 0.0,
                astro_eta_micro=astro_eta_micro,
                astro_m_base=astro_m_base,
                ema_eta=cur_ema_fast,
                ema_eta_slow=cur_ema_slow,
                ema_two_scale_mode=cur_ema_mode,
                ema_adapt_alpha=ema_adapt_alpha,
                share_upstream_microdomain=share_upstream_microdomain,
                excitatory_microdomain=excitatory_microdomain,
                ema_kappa_gap_linear=0.05,
                shared_batch_astrocyte=False,
                num_monotone_branches=k_mono,
                beta_nmda=beta_nmda,
                readout_mode=r_mode,
                sigma_wta=0.25,
                eps_wta=0.25,
                bias_metaplasticity=True,
                seed=seed,
            ).to(device=dev)
            rew = (
                MEGF10SynapticRewiring(
                    net=net,
                    beta_utility=0.10,
                    eps_slope=1e-4,
                    alpha_sat=1.0,
                    maturity_steps=40,
                    prune_fraction=megf10_prune_fraction,
                    bias_relax=0.15,
                    activity_weighted_regrow=False,
                    ca_boost=0.20,
                    layer_indices=[0, 1],
                    seed=seed * 23 + 7,
                )
                if use_megf
                else None
            )
            return net, rew

        ml_map = build_matched_sleep_baselines(
            d_in=d_in,
            n_classes=n_cls,
            target_params=target_p,
            mlp_lr=mlp_lr,
            mlp_slow_lr=mlp_slow_lr,
            gru_lr=gru_lr,
            gru_t128_fast_lr=gru_t128_fast_lr,
            eprop_lr=eprop_lr,
            eprop_alpha=eprop_alpha,
            film_lr=film_lr,
            seed=seed,
        )
        chosen = ml_map[name].to(device=dev)
        del ml_map
        return chosen, None

    matched_eval_ctrls: Dict[str, str] = {}
    if "TDAN_wo_ExcitableCa" in models_order:
        matched_eval_ctrls["TDAN_wo_ExcitableCa"] = "TDAN_EMA_wo_EvalCa"
    if "TDAN_Asymmetric_Hetero" in models_order:
        matched_eval_ctrls["TDAN_Asymmetric_Hetero"] = "TDAN_Asymmetric_Hetero_wo_EvalCa"
    if "TDAN_DualCompartment_AsymHetero" in models_order:
        matched_eval_ctrls["TDAN_DualCompartment_AsymHetero"] = "TDAN_DualCompartment_AsymHetero_wo_EvalCa"
    if "TDAN_LinearEMA_5Scale" in models_order:
        matched_eval_ctrls["TDAN_LinearEMA_5Scale"] = "TDAN_LinearEMA_5Scale_wo_EvalCa"

    all_report_names = list(models_order)
    for src_name, ctrl_name in matched_eval_ctrls.items():
        if ctrl_name not in all_report_names:
            idx_src = all_report_names.index(src_name) + 1
            all_report_names.insert(idx_src, ctrl_name)

    per_seed: Dict[str, List[Dict[str, Any]]] = {m: [] for m in all_report_names}
    resources: Dict[str, Dict[str, float]] = {}

    # Pre-pack all training nights once on device; slice batches by index per epoch (zero duplication!)
    x_tr_all, y_tr_all, m_tr_all = _pack_nights_tensor(train_nights, device=dev)
    n_tr_nights = len(train_nights)

    for seed in seeds:
        gen = torch.Generator().manual_seed(2026 + seed * 37)
        epoch_batches: List[List[torch.Tensor]] = []
        for _ in range(num_epochs):
            perm = torch.randperm(n_tr_nights, generator=gen)
            b_list: List[torch.Tensor] = []
            for start in range(0, n_tr_nights, eff_batch_nights):
                b_list.append(perm[start : start + eff_batch_nights].to(device=dev))
            epoch_batches.append(b_list)

        for name in models_order:
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize(dev)
                base_vram_bytes = int(torch.cuda.memory_allocated(dev))
                torch.cuda.reset_peak_memory_stats(dev)
            else:
                base_vram_bytes = 0

            mdl, rew = _build_model(name, seed=seed)
            t_start = time.perf_counter()
            total_steps = 0
            optimizer_steps = 0
            mdl.train()

            for b_list in epoch_batches:
                for sl in b_list:
                    if int(sl.shape[0]) == n_tr_nights:
                        xb, yb, mb = x_tr_all, y_tr_all, m_tr_all
                    else:
                        xb = x_tr_all.index_select(0, sl)  # [B, T_max, D]
                        yb = y_tr_all.index_select(0, sl)  # [B, T_max]
                        mb = m_tr_all.index_select(0, sl)  # [B, T_max]
                    # Trim trailing all-False columns for this mini-batch of nights
                    t_eff = int(mb.any(dim=0).sum())
                    xb = xb[:, :t_eff, :]
                    yb = yb[:, :t_eff]
                    mb = mb[:, :t_eff]
                    bsz = int(xb.shape[0])

                    if isinstance(mdl, TDANNet):
                        is_wta = name != "TDAN_wo_SoftWTA"
                        mdl.reset_state(batch_size=bsz, reset_traces=True)
                        runner = (
                            TDANFusedRunner(mdl, rewirer=rew, use_cuda_graph=True)
                            if (use_fused_runner and dev.type == "cuda")
                            else None
                        )
                        for t in range(t_eff):
                            mt = mb[:, t]
                            total_steps += 1
                            optimizer_steps += 1
                            if is_wta:
                                yv = _make_one_hot_targets(yb[:, t], n_cls=n_cls, dtype=xb.dtype)
                            else:
                                yv = torch.full((bsz, n_cls), -0.20, device=dev, dtype=xb.dtype)
                                yv.scatter_(1, yb[:, t].unsqueeze(-1), 0.80)
                            if runner is not None:
                                runner.step_train(
                                    xb[:, t, :],
                                    yv,
                                    valid_mask=mt,
                                    return_output=False,
                                )
                                cas = runner.last_ca_states
                            else:
                                _, cas = mdl.learn_step_masked(
                                    xb[:, t, :],
                                    yv,
                                    valid_mask=mt,
                                    use_ca_gating=True,
                                    update_astrocytes=True,
                                    rewirer=rew,
                                )
                            if rew is not None and total_steps % megf10_rewire_stride == 0:
                                ca_rw = [c[mt] for c in cas] if bool(mt.any()) else None
                                rew.rewire_step(mdl, ca_states=ca_rw)
                        del runner
                    elif name in ("SmallGRU_T64", "SmallGRU_T128", "SmallGRU_T128_4e3"):
                        c_len = 64 if name == "SmallGRU_T64" else 128
                        h_carry: Optional[torch.Tensor] = None
                        for t0 in range(0, t_eff, c_len):
                            t1 = min(t_eff, t0 + c_len)
                            _, h_carry = mdl.learn_tbptt_chunk(
                                xb[:, t0:t1, :], yb[:, t0:t1], valid_mask=mb[:, t0:t1], h_init=h_carry
                            )
                            total_steps += t1 - t0
                            optimizer_steps += 1
                    elif name == "FastWeightsFiLM":
                        mdl.reset_state(batch_size=bsz)
                        for t0 in range(0, t_eff, film_chunk_len):
                            t1 = min(t_eff, t0 + film_chunk_len)
                            mdl.learn_tbptt_chunk(xb[:, t0:t1, :], yb[:, t0:t1], valid_mask=mb[:, t0:t1])
                            total_steps += t1 - t0
                            optimizer_steps += 1
                    elif name == "EPropRSNN":
                        mdl.reset_state(batch_size=bsz)
                        for t in range(t_eff):
                            mt = mb[:, t]
                            if float(mt.sum()) <= 0.0:
                                continue
                            mdl.learn_step_masked(xb[:, t, :], yb[:, t], valid_mask=mt)
                            total_steps += 1
                            optimizer_steps += 1
                    else:
                        # DenseMLP / DenseMLP_Slow: epoch-independent frames
                        for t in range(t_eff):
                            mt = mb[:, t]
                            if float(mt.sum()) <= 0.0:
                                continue
                            mdl.learn_step(xb[mt, t, :], yb[mt, t])
                            total_steps += 1
                            optimizer_steps += 1
                    del xb, yb, mb

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                abs_peak_bytes = int(torch.cuda.max_memory_allocated(dev))
                abs_peak_vram_mb = float(abs_peak_bytes) / (1024.0 * 1024.0)
                delta_peak_vram_mb = float(max(0, abs_peak_bytes - base_vram_bytes)) / (1024.0 * 1024.0)
            else:
                abs_peak_vram_mb = 0.0
                delta_peak_vram_mb = 0.0
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            ms_per_step = elapsed_ms / float(max(1, total_steps))

            # Frozen-weight whole-night evaluation (`model.eval()`, ZERO label feedback, ZERO mid-night resets!)
            mdl.eval()
            eval_ca_telemetry: Dict[str, float] = {}
            matched_ctrl_name: Optional[str] = matched_eval_ctrls.get(name)
            matched_ctrl_rec: Optional[Dict[str, Any]] = None
            if isinstance(mdl, TDANNet):
                ev_res = _eval_tdan_whole_night(mdl, x_te_pad, y_te_pad, m_te_pad, n_cls=n_cls, force_zero_eval_ca=False)
                pooled_mf1 = float(ev_res["macro_f1"])
                night_mean_f1 = float(ev_res["night_mean_macro_f1"])
                pooled_acc = float(ev_res["accuracy"])
                per_cls = ev_res["per_class_f1"]
                dorm = float(ev_res["dormant_ratio"])
                erank = float(ev_res["effective_rank"])
                eval_ca_telemetry = ev_res["eval_ca_telemetry"]
                if matched_ctrl_name is not None:
                    # Matched-weight un-confounded control: EXACT same trained weights with c=0, psi=0 at eval()
                    matched_ctrl_rec = _eval_tdan_whole_night(
                        mdl, x_te_pad, y_te_pad, m_te_pad, n_cls=n_cls, force_zero_eval_ca=True
                    )
            else:
                with torch.no_grad():
                    if name in ("SmallGRU_T64", "SmallGRU_T128", "SmallGRU_T128_4e3", "EPropRSNN", "FastWeightsFiLM"):
                        logits_pad, h_pad = mdl.predict_night_logits_and_hidden(x_te_pad)
                        preds_pad = logits_pad.argmax(dim=-1)
                        # Strictly mask valid frames (zero end-padding contamination, matching TDAN/DenseMLP!)
                        h_valid = h_pad[:, ::10, :][m_te_pad[:, ::10]]
                        dorm = float((h_valid.abs().mean(dim=0) < 0.01).float().mean())
                        erank = effective_rank(h_valid)
                        del logits_pad, h_pad, h_valid
                    else:
                        logits_pad = mdl.predict_logits(x_te_pad.reshape(n_te_nights * t_te_max, d_in)).view(
                            n_te_nights, t_te_max, n_cls
                        )
                        preds_pad = logits_pad.argmax(dim=-1)
                        valid_x = x_te_pad[:, ::10, :][m_te_pad[:, ::10]]
                        dorm = mdl.dormant_unit_ratio(valid_x, threshold=0.01)
                        erank = effective_rank(mdl.hidden_representation(valid_x))
                        del logits_pad, valid_x
                y_true_flat = y_te_pad[m_te_pad]
                y_pred_flat = preds_pad[m_te_pad]
                pooled_mf1 = macro_f1_score(y_true_flat, y_pred_flat, num_classes=n_cls)
                pooled_acc = float((y_true_flat == y_pred_flat).float().mean())
                per_cls = _per_class_f1(y_true_flat, y_pred_flat, num_classes=n_cls)
                night_f1s = [
                    macro_f1_score(y_te_pad[ni][m_te_pad[ni]], preds_pad[ni][m_te_pad[ni]], num_classes=n_cls)
                    for ni in range(n_te_nights)
                ]
                night_mean_f1 = sum(night_f1s) / float(max(1, len(night_f1s)))
                del preds_pad, y_true_flat, y_pred_flat

            per_seed[name].append(
                {
                    "macro_f1": pooled_mf1,
                    "night_mean_macro_f1": night_mean_f1,
                    "accuracy": pooled_acc,
                    "per_class_f1": per_cls,
                    "dormant_ratio": dorm,
                    "effective_rank": erank,
                    "wall_ms_per_step": ms_per_step,
                    "delta_peak_vram_mb": delta_peak_vram_mb,
                    "peak_vram_mb": abs_peak_vram_mb,
                    "optimizer_steps": float(optimizer_steps),
                    "total_rewired": float(rew.total_rewired()) if rew is not None else 0.0,
                    "eval_ca_telemetry": eval_ca_telemetry,
                }
            )
            if matched_ctrl_name is not None and matched_ctrl_rec is not None:
                per_seed[matched_ctrl_name].append(
                    {
                        "macro_f1": float(matched_ctrl_rec["macro_f1"]),
                        "night_mean_macro_f1": float(matched_ctrl_rec["night_mean_macro_f1"]),
                        "accuracy": float(matched_ctrl_rec["accuracy"]),
                        "per_class_f1": matched_ctrl_rec["per_class_f1"],
                        "dormant_ratio": float(matched_ctrl_rec["dormant_ratio"]),
                        "effective_rank": float(matched_ctrl_rec["effective_rank"]),
                        "wall_ms_per_step": ms_per_step,
                        "delta_peak_vram_mb": delta_peak_vram_mb,
                        "peak_vram_mb": abs_peak_vram_mb,
                        "optimizer_steps": float(optimizer_steps),
                        "total_rewired": float(rew.total_rewired()) if rew is not None else 0.0,
                        "eval_ca_telemetry": matched_ctrl_rec["eval_ca_telemetry"],
                    }
                )

            if seed == seeds[0]:
                if name == "SmallGRU_T64":
                    seq_audit = 64
                elif name in ("SmallGRU_T128", "SmallGRU_T128_4e3"):
                    seq_audit = 128
                elif name == "FastWeightsFiLM":
                    seq_audit = film_chunk_len
                else:
                    seq_audit = 1
                mem_b = mdl.memory_audit(batch_size=eff_batch_nights, seq_len=seq_audit)
                mem_1 = mdl.memory_audit(batch_size=1, seq_len=seq_audit)
                extra_kb = (rew.memory_bytes() / 1024.0) if rew is not None else 0.0
                res_entry = {
                    "learnable_params": float(mdl.count_learnable_params()),
                    "train_total_kb": float(mem_b["train_total_kb"]) + extra_kb,
                    "online_b1_train_kb": float(mem_1["train_total_kb"]) + extra_kb,
                    "infer_total_kb": float(mem_1["infer_total_kb"]),
                    "megf10_kb": extra_kb,
                    "flops_per_sample": float(mdl.flops_per_sample()),
                    "effective_synops": float(mdl.effective_synops()),
                    "optimizer_steps": float(optimizer_steps),
                }
                resources[name] = res_entry
                if matched_ctrl_name is not None and matched_ctrl_rec is not None:
                    resources[matched_ctrl_name] = dict(res_entry)

            del mdl, rew
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()

    summary: Dict[str, Dict[str, Any]] = {}
    scalar_keys = (
        "macro_f1",
        "night_mean_macro_f1",
        "accuracy",
        "dormant_ratio",
        "effective_rank",
        "wall_ms_per_step",
        "delta_peak_vram_mb",
        "peak_vram_mb",
        "optimizer_steps",
        "total_rewired",
    )
    for name in all_report_names:
        rows = per_seed[name]
        n = float(len(rows))
        agg: Dict[str, Any] = {k: sum(float(r[k]) for r in rows) / n for k in scalar_keys}
        m_f1 = float(agg["macro_f1"])
        agg["macro_f1_std"] = math.sqrt(sum((float(r["macro_f1"]) - m_f1) ** 2 for r in rows) / max(1.0, n - 1.0))
        agg["per_class_f1"] = {
            cls: sum(float(r["per_class_f1"][cls]) for r in rows) / n for cls in SLEEP_STAGES
        }
        if rows[0]["eval_ca_telemetry"]:
            t_keys = rows[0]["eval_ca_telemetry"].keys()
            agg["eval_ca_telemetry"] = {
                tk: sum(float(r["eval_ca_telemetry"][tk]) for r in rows) / n for tk in t_keys
            }
        summary[name] = agg
        resources[name]["delta_peak_vram_mb"] = float(agg["delta_peak_vram_mb"])
        resources[name]["peak_vram_mb"] = float(agg["peak_vram_mb"])

    pvals: Dict[str, float] = {}
    paired_pvals: Dict[str, float] = {}
    for anchor in ("TDAN_Ecosystem", "TDAN_Asymmetric_Hetero"):
        if anchor in per_seed:
            anc_f1 = [float(r["macro_f1"]) for r in per_seed[anchor]]
            for opp in all_report_names:
                if opp != anchor:
                    opp_f1 = [float(r["macro_f1"]) for r in per_seed[opp]]
                    pvals[f"{anchor}_vs_{opp}"] = welch_t_pvalue(anc_f1, opp_f1)
                    paired_pvals[f"{anchor}_vs_{opp}"] = paired_t_pvalue(anc_f1, opp_f1)
    for src_name, ctrl_name in matched_eval_ctrls.items():
        if src_name in per_seed and ctrl_name in per_seed:
            live_f1 = [float(r["macro_f1"]) for r in per_seed[src_name]]
            zero_f1 = [float(r["macro_f1"]) for r in per_seed[ctrl_name]]
            pvals[f"{src_name}_vs_{ctrl_name}"] = welch_t_pvalue(live_f1, zero_f1)
            paired_pvals[f"{src_name}_vs_{ctrl_name}"] = paired_t_pvalue(live_f1, zero_f1)

    vram_curve = (
        measure_sleep_vram_vs_horizon(
            d_in=d_in,
            n_classes=n_cls,
            hidden_dim=hidden_dim,
            num_branches=num_branches,
            num_monotone_branches=num_monotone_branches,
            branch_fan_in=fan_list,
            batch_size=eff_batch_nights,
            device=dev,
            seed=int(seeds[0]),
        )
        if include_vram_curve
        else None
    )

    config = {
        "hidden_dim": int(hidden_dim),
        "num_branches": int(num_branches),
        "num_monotone_branches": int(num_monotone_branches),
        "branch_fan_in": list(fan_list),
        "num_astrocytes": int(num_astrocytes),
        "beta_nmda": float(beta_nmda),
        "theta_d": float(theta_d),
        "num_epochs": int(num_epochs),
        "batch_nights": int(eff_batch_nights),
        "lr_struct": float(lr_struct),
        "lr_mod": float(lr_mod),
        "lambda_e": float(lambda_e),
        "gamma_meta": float(gamma_meta),
        "eta_homeo": float(eta_homeo),
        "struct_protect": float(struct_protect),
        "c_cap": float(c_cap),
        "astro_dt": float(astro_dt),
        "astro_tau_ref": float(astro_tau_ref),
        "astro_kappa_gap": float(astro_kappa_gap),
        "astro_c_base": float(astro_c_base),
        "micro_gain": float(micro_gain),
        "tonic_background": float(tonic_background),
        "ema_eta_fast": float(ema_eta_fast),
        "ema_eta_slow": float(ema_eta_slow),
        "ema_two_scale_mode": str(ema_two_scale_mode),
        "ema_adapt_alpha": float(ema_adapt_alpha),
        "share_upstream_microdomain": bool(share_upstream_microdomain),
        "excitatory_microdomain": bool(excitatory_microdomain),
        "megf10_prune_fraction": float(megf10_prune_fraction),
        "megf10_rewire_stride": int(megf10_rewire_stride),
        "mlp_lr": float(mlp_lr),
        "mlp_slow_lr": float(mlp_slow_lr),
        "gru_lr": float(gru_lr),
        "gru_t128_fast_lr": float(gru_t128_fast_lr),
        "eprop_lr": float(eprop_lr),
        "eprop_alpha": float(eprop_alpha),
        "film_lr": float(film_lr),
        "film_chunk_len": int(film_chunk_len),
        "isolated_gpu_vram_measurement": True,
        "frozen_weight_eval_zero_labels": True,
        "masked_megf10_observation": True,
        "masked_stateful_hidden_rank_audit": True,
        "matched_weight_ema_wo_eval_ca_control": bool("TDAN_wo_ExcitableCa" in matched_eval_ctrls),
        "matched_weight_eval_controls": dict(matched_eval_ctrls),
        "ema_5scale_eta_fast": float(ema_5scale_eta_fast),
        "ema_5scale_eta_slow": float(ema_5scale_eta_slow),
        "ema_5scale_c_base": float(ema_5scale_c_base),
        "astro_k_inact_homo": float(eff_ki_homo),
        "astro_k_rec_homo": float(eff_kr_homo),
        "astro_profile": (
            {
                "theta_cicr": list(eff_profile.theta_cicr),
                "g_cicr": list(eff_profile.g_cicr),
                "gamma_cicr": list(eff_profile.gamma_cicr),
                "k_inact": list(eff_profile.k_inact),
                "k_rec": list(eff_profile.k_rec),
                "c_base": list(eff_profile.c_base),
            }
            if eff_profile is not None
            else None
        ),
    }

    return {
        "suite": "Task11_SleepEDF_WholeNight_Streaming",
        "config": config,
        "device": str(dev),
        "seeds": [int(s) for s in seeds],
        "n_train_nights": int(cohort["n_train_nights"]),
        "n_test_nights": int(cohort["n_test_nights"]),
        "n_train_subjects": int(cohort["n_train_subjects"]),
        "n_test_subjects": int(cohort["n_test_subjects"]),
        "subject_overlap": int(cohort["subject_overlap"]),
        "n_train_epochs": int(cohort["n_train_epochs"]),
        "n_test_epochs": int(cohort["n_test_epochs"]),
        "d_in": d_in,
        "classes": list(SLEEP_STAGES),
        "train_class_counts": cohort["train_class_counts"],
        "test_class_counts": cohort["test_class_counts"],
        "summary": summary,
        "per_seed": per_seed,
        "resources": resources,
        "p_values_macro_f1": pvals,
        "paired_p_values_macro_f1": paired_pvals,
        "vram_vs_horizon": vram_curve,
    }


# =============================================================================
# Task 15 — 2x2 Factorial Validation Selector & Continual Spectral-Shift Drift
# =============================================================================

TASK15_PART_A_MODELS: Tuple[str, ...] = (
    "TDAN_Asymmetric_Hetero",
    "TDAN_Asymmetric_Homo",
    "TDAN_Symmetric_Hetero",
    "TDAN_Symmetric_Homo",
    "TDAN_wo_ExcitableCa",
    "TDAN_LinearEMA_5Scale",
    "DenseMLP",
    "DenseMLP_Slow",
    "SmallGRU_T64",
    "SmallGRU_T128_4e3",
    "EPropRSNN",
    "FastWeightsFiLM",
)

TASK15_PART_B_MODELS: Tuple[str, ...] = (
    "TDAN_Asymmetric_Hetero",
    "TDAN_Asymmetric_Hetero_wo_HybridBranch",
    "TDAN_Asymmetric_Hetero_wo_MEGF10",
    "TDAN_wo_ExcitableCa",
    "TDAN_LinearEMA_5Scale",
    "DenseMLP",
    "DenseMLP_Slow",
    "EPropRSNN",
    "SmallGRU_T64",
    "SmallGRU_T128_4e3",
)


def task15_val_candidate_grids() -> Dict[str, List[Dict[str, Any]]]:
    """Equal-budget (`6` candidates/family) biophysical search grids for Task 15 internal train-val selection.

    Every `TDAN_Asymmetric_Hetero` candidate is parameterized strictly by compact anatomical scalar
    ranges mapped along depth `s_a = a / max(1, A - 1)`, with peripheral microdomains (`rho_0 > 1`,
    low `theta_0`) and deep integrative somata (`rho_soma <= 1.0`, higher `theta_soma`) directly
    motivated by the `ADR-006` equation-level diagnosis.
    """
    return {
        "TDAN_Asymmetric_Hetero": [
            {
                "name": "asym_c0_balanced",
                "theta_range": (0.20, 0.56),
                "g_range": (7.0, 14.0),
                "k_rec_range": (1.20, 0.18),
                "rho_range": (2.00, 0.50),
                "c_base_range": (0.05, 0.12),
            },
            {
                "name": "asym_c1_low_theta_open_soma",
                "theta_range": (0.16, 0.52),
                "g_range": (6.0, 14.0),
                "k_rec_range": (1.00, 0.15),
                "rho_range": (1.80, 0.35),
                "c_base_range": (0.04, 0.10),
            },
            {
                "name": "asym_c2_wide_timescale",
                "theta_range": (0.18, 0.58),
                "g_range": (6.0, 14.0),
                "k_rec_range": (1.50, 0.12),
                "rho_range": (2.40, 0.40),
                "c_base_range": (0.04, 0.10),
            },
            {
                "name": "asym_c3_mod_threshold",
                "theta_range": (0.24, 0.60),
                "g_range": (8.0, 14.0),
                "k_rec_range": (1.20, 0.20),
                "rho_range": (2.20, 0.65),
                "c_base_range": (0.06, 0.12),
            },
            {
                "name": "asym_c4_gentle_refractory",
                "theta_range": (0.18, 0.54),
                "g_range": (6.0, 12.0),
                "k_rec_range": (0.90, 0.16),
                "rho_range": (1.50, 0.45),
                "c_base_range": (0.04, 0.09),
            },
            {
                "name": "asym_c5_sharp_peripheral",
                "theta_range": (0.22, 0.62),
                "g_range": (7.0, 14.0),
                "k_rec_range": (1.40, 0.14),
                "rho_range": (2.50, 0.80),
                "c_base_range": (0.05, 0.11),
            },
        ],
        "TDAN_LinearEMA_5Scale": [
            {"name": "ema5_c0_default_span", "ema_eta_fast": 0.25, "ema_eta_slow": 0.025, "c_base": 0.10},
            {"name": "ema5_c1_wide_span", "ema_eta_fast": 0.35, "ema_eta_slow": 0.015, "c_base": 0.08},
            {"name": "ema5_c2_fast_low_base", "ema_eta_fast": 0.40, "ema_eta_slow": 0.020, "c_base": 0.06},
            {"name": "ema5_c3_ultra_slow", "ema_eta_fast": 0.25, "ema_eta_slow": 0.012, "c_base": 0.06},
            {"name": "ema5_c4_mid_span", "ema_eta_fast": 0.35, "ema_eta_slow": 0.025, "c_base": 0.08},
            {"name": "ema5_c5_smooth_span", "ema_eta_fast": 0.20, "ema_eta_slow": 0.015, "c_base": 0.10},
        ],
        "TDAN_wo_ExcitableCa": [
            {"name": "ema2_c0_phase2_default", "ema_eta_fast": 0.25, "ema_eta_slow": 0.025, "c_base": 0.10},
            {"name": "ema2_c1_wide_span", "ema_eta_fast": 0.35, "ema_eta_slow": 0.015, "c_base": 0.08},
            {"name": "ema2_c2_fast_low_base", "ema_eta_fast": 0.40, "ema_eta_slow": 0.020, "c_base": 0.06},
            {"name": "ema2_c3_ultra_slow", "ema_eta_fast": 0.25, "ema_eta_slow": 0.015, "c_base": 0.08},
            {"name": "ema2_c4_mid_span", "ema_eta_fast": 0.35, "ema_eta_slow": 0.025, "c_base": 0.08},
            {"name": "ema2_c5_smooth_span", "ema_eta_fast": 0.20, "ema_eta_slow": 0.015, "c_base": 0.10},
        ],
    }


def select_task15_hyperparams_on_train_val(
    cohort: Dict[str, Any],
    val_subjects: Sequence[str] = ("SC410", "SC411", "SC412", "SC413"),
    val_seeds: Sequence[int] = (0, 1),
    num_epochs: int = 6,
    num_astrocytes: int = 5,
    hidden_dim: int = 48,
    num_branches: int = 4,
    num_monotone_branches: int = 2,
    branch_fan_in: Sequence[int] = (24, 32),
    device: Optional[str | torch.device] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Select Task 15 hyperparameters STRICTLY on internal train-val (`SC400..SC409 -> SC410..SC413`).

    Zero access to held-out `test_nights` (`SC414..SC419`). Evaluates an exact equal candidate
    budget (`6` candidates each) for `TDAN_Asymmetric_Hetero`, `TDAN_LinearEMA_5Scale`, and
    `TDAN_wo_ExcitableCa`, and returns a tamper-proof `val_selection_log`.
    """
    train_nights: List[Dict[str, Any]] = cohort["train_nights"]
    test_subs = {str(n["subject_id"]) for n in cohort["test_nights"]}
    val_sub_set = set(str(s) for s in val_subjects)
    if val_sub_set.intersection(test_subs):
        raise AssertionError(f"CRITICAL LEAKAGE: val_subjects overlaps test_subjects: {val_sub_set & test_subs}")

    inner_train = [n for n in train_nights if str(n["subject_id"]) not in val_sub_set]
    inner_val = [n for n in train_nights if str(n["subject_id"]) in val_sub_set]
    if not inner_train or not inner_val:
        # Fallback for small synthetic CI cohorts: hold out last training subject
        all_tr_subs = sorted({str(n["subject_id"]) for n in train_nights})
        if len(all_tr_subs) < 2:
            raise ValueError("Need at least 2 training subjects for internal train-val selection")
        val_sub_set = {all_tr_subs[-1]}
        inner_train = [n for n in train_nights if str(n["subject_id"]) not in val_sub_set]
        inner_val = [n for n in train_nights if str(n["subject_id"]) in val_sub_set]

    inner_tr_y = torch.cat([n["y"] for n in inner_train], dim=0)
    inner_va_y = torch.cat([n["y"] for n in inner_val], dim=0)
    inner_cohort = {
        "train_nights": inner_train,
        "test_nights": inner_val,
        "n_train_nights": len(inner_train),
        "n_test_nights": len(inner_val),
        "n_train_subjects": len({str(n["subject_id"]) for n in inner_train}),
        "n_test_subjects": len({str(n["subject_id"]) for n in inner_val}),
        "subject_overlap": 0,
        "n_train_epochs": int(inner_tr_y.shape[0]),
        "n_test_epochs": int(inner_va_y.shape[0]),
        "d_in": int(cohort["d_in"]),
        "classes": cohort["classes"],
        "train_class_counts": {SLEEP_STAGES[c]: int((inner_tr_y == c).sum()) for c in range(len(SLEEP_STAGES))},
        "test_class_counts": {SLEEP_STAGES[c]: int((inner_va_y == c).sum()) for c in range(len(SLEEP_STAGES))},
    }

    grids = task15_val_candidate_grids()
    val_log: Dict[str, Any] = {
        "inner_train_subjects": sorted({str(n["subject_id"]) for n in inner_train}),
        "inner_val_subjects": sorted({str(n["subject_id"]) for n in inner_val}),
        "held_out_test_subjects_untouched": sorted(test_subs),
        "val_seeds": [int(s) for s in val_seeds],
        "num_epochs": int(num_epochs),
        "equal_candidate_budget": {k: len(v) for k, v in grids.items()},
        "candidates": {},
        "selected": {},
    }

    for family in ("TDAN_Asymmetric_Hetero", "TDAN_LinearEMA_5Scale", "TDAN_wo_ExcitableCa"):
        fam_entries: List[Dict[str, Any]] = []
        best_idx = 0
        best_score = -1.0
        for idx, cfg in enumerate(grids[family]):
            kwargs: Dict[str, Any] = {
                "cohort": inner_cohort,
                "seeds": val_seeds,
                "models_order": (family,),
                "hidden_dim": hidden_dim,
                "num_branches": num_branches,
                "num_monotone_branches": num_monotone_branches,
                "branch_fan_in": branch_fan_in,
                "num_astrocytes": num_astrocytes,
                "num_epochs": num_epochs,
                "batch_nights": len(inner_train),
                "device": device,
                "include_vram_curve": False,
            }
            if family == "TDAN_Asymmetric_Hetero":
                kwargs["astro_profile"] = build_heterogeneous_astrocyte_profile(
                    num_astrocytes=num_astrocytes,
                    theta_range=tuple(cfg["theta_range"]),
                    g_range=tuple(cfg["g_range"]),
                    k_rec_range=tuple(cfg["k_rec_range"]),
                    rho_range=tuple(cfg["rho_range"]),
                    c_base_range=tuple(cfg["c_base_range"]),
                )
            elif family == "TDAN_LinearEMA_5Scale":
                kwargs["ema_5scale_eta_fast"] = float(cfg["ema_eta_fast"])
                kwargs["ema_5scale_eta_slow"] = float(cfg["ema_eta_slow"])
                kwargs["ema_5scale_c_base"] = float(cfg["c_base"])
            else:
                kwargs["ema_eta_fast"] = float(cfg["ema_eta_fast"])
                kwargs["ema_eta_slow"] = float(cfg["ema_eta_slow"])
                kwargs["ema_2scale_c_base"] = float(cfg["c_base"])

            res = run_sleep_edf_benchmark(**kwargs)
            s = res["summary"][family]
            mf1 = float(s["macro_f1"])
            entry = {
                "candidate_idx": idx,
                "config": dict(cfg),
                "val_macro_f1": mf1,
                "val_macro_f1_std": float(s["macro_f1_std"]),
                "val_accuracy": float(s["accuracy"]),
                "val_n1_f1": float(s["per_class_f1"]["N1"]),
                "val_per_class_f1": dict(s["per_class_f1"]),
            }
            fam_entries.append(entry)
            if verbose:
                print(
                    f"    [val] {family} cand {idx+1}/{len(grids[family])} ({cfg['name']}): "
                    f"val_F1={mf1:.4f} N1={entry['val_n1_f1']:.3f} Acc={entry['val_accuracy']:.4f}",
                    flush=True,
                )
            if mf1 > best_score:
                best_score = mf1
                best_idx = idx

        val_log["candidates"][family] = fam_entries
        val_log["selected"][family] = fam_entries[best_idx]

    return val_log


def load_sleep_spectral_shift_blocks(
    data_dir: str | Path,
    manifest_name: str = "sleep_edf_manifest.csv",
    pad_epochs: int = 60,
    num_blocks: int = 4,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Build 4 deterministic continual spectral-shift blocks across all two-night Sleep-EDF subjects.

    Anti-leakage guarantees (enforced mechanically):
      1. Ordering metric (`log(delta/alpha)` on EEG Fpz-Cz) is computed STRICTLY on **Night 1**
         raw features (zero Night-2 peeking, zero label usage).
      2. Feature normalization `(mu_b1, sd_b1)` is computed STRICTLY on **Block 1 Night 1 ONLY**
         (zero Night-2 peeking AND zero future Blocks 2..4 peeking!), preserving genuine spectral
         distribution shift across `Block 1 -> Block 2 -> Block 3 -> Block 4`.
      3. Every subject appears in exactly 1 block: Night 1 is used strictly for sequential online
         training (zero replay), and Night 2 is held out strictly for frozen-weight `model.eval()`.
    """
    root = Path(data_dir)
    manifest_path = root / manifest_name
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Sleep-EDF manifest at {manifest_path}")

    rows: List[Dict[str, str]] = []
    with open(manifest_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    by_sub: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        by_sub.setdefault(str(r["subject_id"]), []).append(r)

    two_night_subs: List[Tuple[str, Dict[str, str], Dict[str, str]]] = []
    for sid, r_list in sorted(by_sub.items()):
        if len(r_list) >= 2:
            r_sorted = sorted(r_list, key=lambda x: str(x["night_num"]))
            two_night_subs.append((sid, r_sorted[0], r_sorted[1]))

    if len(two_night_subs) < num_blocks:
        raise ValueError(f"Need at least {num_blocks} two-night subjects, got {len(two_night_subs)}")

    sig_key = tuple((sid, r1["night_id"], r2["night_id"], pad_epochs, num_blocks) for sid, r1, r2 in two_night_subs)
    cache_path = root / f"{manifest_path.stem}_spectral_blocks{num_blocks}_pad{pad_epochs}_cache.pt"
    if use_cache and cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("signature") == sig_key:
            return cached

    def _extract_night(row: Dict[str, str]) -> Dict[str, Any]:
        psg_p = root / row["psg_relpath"]
        hyp_p = root / row["hyp_relpath"]
        sig, fs = read_edf_signals(psg_p, target_labels=TARGET_CHANNELS)
        ep_len = int(round(fs * 30.0))
        n_psg_ep = sig.shape[1] // ep_len
        events = read_edf_hypnogram_annotations(hyp_p)
        raw_labels = annotations_to_epoch_labels(events, num_psg_epochs=n_psg_ep, epoch_sec=30.0)
        keep_idx = trim_in_bed_epochs(raw_labels, pad_epochs=pad_epochs)
        feats_raw = extract_sleep_epoch_features(sig, fs=fs, epoch_sec=30.0, epoch_indices=keep_idx)
        y_keep = raw_labels.index_select(0, keep_idx)
        return {
            "subject_id": str(row["subject_id"]),
            "night_id": str(row["night_id"]),
            "night_num": str(row["night_num"]),
            "x_raw": feats_raw,
            "y": y_keep,
            "in_bed_epochs": int(y_keep.shape[0]),
        }

    records: List[Dict[str, Any]] = []
    for sid, r1, r2 in two_night_subs:
        n1 = _extract_night(r1)
        n2 = _extract_night(r2)
        # Strictly Night-1 label-free spectral index: mean log(delta / alpha) on EEG Fpz-Cz (feats 0 & 2)
        log_da_n1 = float((n1["x_raw"][:, 0] - n1["x_raw"][:, 2]).mean())
        n3_frac_n1 = float((n1["y"] == 3).float().mean())
        records.append(
            {
                "subject_id": sid,
                "log_delta_alpha_n1": log_da_n1,
                "n3_frac_n1": n3_frac_n1,
                "night1": n1,
                "night2": n2,
            }
        )

    records.sort(key=lambda rec: (rec["log_delta_alpha_n1"], rec["subject_id"]))
    n_tot = len(records)
    base_sz = n_tot // num_blocks
    rem = n_tot % num_blocks

    blocks: List[Dict[str, Any]] = []
    cursor = 0
    for b_idx in range(num_blocks):
        sz = base_sz + (1 if b_idx < rem else 0)
        chunk = records[cursor : cursor + sz]
        cursor += sz
        blocks.append(
            {
                "block_idx": b_idx,
                "subjects": [c["subject_id"] for c in chunk],
                "mean_log_delta_alpha_n1": sum(c["log_delta_alpha_n1"] for c in chunk) / float(sz),
                "mean_n3_frac_n1": sum(c["n3_frac_n1"] for c in chunk) / float(sz),
                "night1_list": [c["night1"] for c in chunk],
                "night2_list": [c["night2"] for c in chunk],
            }
        )

    # Strict Block-1 Night-1 ONLY normalization (ZERO Night-2 peeking, ZERO future Blocks 2..4 peeking!)
    b1_n1_x = torch.cat([n["x_raw"] for n in blocks[0]["night1_list"]], dim=0)
    mu_b1 = b1_n1_x.mean(dim=0, keepdim=True)
    sd_b1 = b1_n1_x.std(dim=0, keepdim=True).clamp(min=1e-5)

    for blk in blocks:
        for lst_key in ("night1_list", "night2_list"):
            for entry in blk[lst_key]:
                entry["x"] = torch.tanh((entry["x_raw"] - mu_b1) / (2.0 * sd_b1)).to(dtype=torch.float32)
                del entry["x_raw"]

    payload = {
        "signature": sig_key,
        "num_blocks": int(num_blocks),
        "num_subjects": int(n_tot),
        "d_in": int(blocks[0]["night1_list"][0]["x"].shape[-1]),
        "classes": SLEEP_STAGES,
        "pad_epochs": int(pad_epochs),
        "ordering_metric": "night1_fpz_cz_log_delta_alpha",
        "normalization_source": "block0_night1_only",
        "night2_used_in_ordering": False,
        "night2_used_in_normalization": False,
        "future_blocks_used_in_normalization": False,
        "blocks": blocks,
    }
    if use_cache:
        torch.save(payload, cache_path)
    return payload


def _eval_any_model_night_pack(
    name: str,
    mdl: Any,
    x_te_pad: torch.Tensor,
    y_te_pad: torch.Tensor,
    m_te_pad: torch.Tensor,
    n_cls: int,
    d_in: int,
    force_zero_eval_ca: bool = False,
) -> Dict[str, Any]:
    """Run strictly frozen-weight `model.eval()` on a packed Night-2 block for any TDAN or ML baseline."""
    if isinstance(mdl, TDANNet):
        return _eval_tdan_whole_night(
            mdl, x_te_pad, y_te_pad, m_te_pad, n_cls=n_cls, force_zero_eval_ca=force_zero_eval_ca
        )
    mdl.eval()
    n_te_nights, t_te_max, _ = x_te_pad.shape
    with torch.no_grad():
        if name in ("SmallGRU_T64", "SmallGRU_T128", "SmallGRU_T128_4e3", "EPropRSNN", "FastWeightsFiLM"):
            logits_pad, h_pad = mdl.predict_night_logits_and_hidden(x_te_pad)
            preds_pad = logits_pad.argmax(dim=-1)
            h_valid = h_pad[:, ::10, :][m_te_pad[:, ::10]]
            dorm = float((h_valid.abs().mean(dim=0) < 0.01).float().mean())
            erank = effective_rank(h_valid)
            del logits_pad, h_pad, h_valid
        else:
            logits_pad = mdl.predict_logits(x_te_pad.reshape(n_te_nights * t_te_max, d_in)).view(
                n_te_nights, t_te_max, n_cls
            )
            preds_pad = logits_pad.argmax(dim=-1)
            valid_x = x_te_pad[:, ::10, :][m_te_pad[:, ::10]]
            dorm = mdl.dormant_unit_ratio(valid_x, threshold=0.01)
            erank = effective_rank(mdl.hidden_representation(valid_x))
            del logits_pad, valid_x
    y_true_flat = y_te_pad[m_te_pad]
    y_pred_flat = preds_pad[m_te_pad]
    pooled_mf1 = macro_f1_score(y_true_flat, y_pred_flat, num_classes=n_cls)
    pooled_acc = float((y_true_flat == y_pred_flat).float().mean())
    per_cls = _per_class_f1(y_true_flat, y_pred_flat, num_classes=n_cls)
    return {
        "macro_f1": pooled_mf1,
        "accuracy": pooled_acc,
        "per_class_f1": per_cls,
        "dormant_ratio": dorm,
        "effective_rank": erank,
    }


def run_sleep_continual_spectral_drift(
    blocks_bundle: Dict[str, Any],
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    models_order: Sequence[str] = TASK15_PART_B_MODELS,
    hidden_dim: int = 48,
    num_branches: int = 4,
    num_monotone_branches: int = 2,
    branch_fan_in: Sequence[int] = (24, 32),
    num_astrocytes: int = 5,
    beta_nmda: float = 0.50,
    theta_d: float = 1.6,
    num_epochs_per_block: int = 4,
    lr_struct: float = 0.025,
    lr_mod: float = 0.050,
    lambda_e: float = 0.72,
    gamma_meta: float = 1.2,
    eta_homeo: float = 0.005,
    struct_protect: float = 0.25,
    c_cap: float = 0.05,
    astro_dt: float = 0.12,
    astro_tau_ref: float = 4.8,
    astro_kappa_gap: float = 0.25,
    astro_c_base: float = 0.10,
    astro_profile: Optional[HeterogeneousAstrocyteProfile] = None,
    micro_gain: float = 1.40,
    tonic_background: float = 0.12,
    ema_eta_fast: float = 0.25,
    ema_eta_slow: float = 0.025,
    ema_2scale_c_base: Optional[float] = None,
    ema_5scale_eta_fast: float = 0.35,
    ema_5scale_eta_slow: float = 0.015,
    ema_5scale_c_base: float = 0.08,
    megf10_prune_fraction: float = 0.02,
    megf10_rewire_stride: int = 197,
    mlp_lr: float = 1e-3,
    mlp_slow_lr: float = 2e-4,
    gru_lr: float = 2e-3,
    gru_t128_fast_lr: float = 4e-3,
    eprop_lr: float = 4.0e-2,
    eprop_alpha: float = 0.85,
    film_lr: float = 2e-3,
    film_chunk_len: int = 64,
    astro_alpha_micro: float = 0.0,
    astro_eta_micro: float = 0.15,
    astro_m_base: float = 0.08,
    gamma_meta_mod: float = 0.0,
    eta_homeo_mod: float = 0.0,
    rho_target_mod: Optional[float] = None,
    use_fused_runner: bool = False,
    device: Optional[str | torch.device] = None,
) -> Dict[str, Any]:
    """Run Task 15 Part B: Zero-Replay Continual 4-Block Spectral-Shift Drift (Night 1 train -> Night 2 eval).

    Trains each model sequentially on `Block 1 Night 1 -> Block 2 Night 1 -> Block 3 Night 1 ->
    Block 4 Night 1` with ZERO replay and ZERO task-ID oracle. After finishing each block `b`,
    evaluates frozen `model.eval()` on Night 2 of all 4 blocks to compute the exact 4x4 continual
    matrix `R[b, j]`, `Final Avg Macro-F1`, `BWT`, `Forgetting`, `Block 4 Plasticity`, and
    `Dormant Ratio`.
    """
    dev = _resolve_device(device)
    _cuda_warmup(dev)
    warmup_cuda_baselines(dev)

    blocks: List[Dict[str, Any]] = blocks_bundle["blocks"]
    num_blocks = len(blocks)
    d_in = int(blocks_bundle["d_in"])
    n_cls = len(SLEEP_STAGES)
    fan_list = [min(int(branch_fan_in[0]), d_in), min(int(branch_fan_in[1]), hidden_dim)]
    max_blk_b = max(len(blk["night1_list"]) for blk in blocks)
    _warmup_tdan_cuda(
        dev,
        d_in=d_in,
        n_classes=n_cls,
        hidden_dim=hidden_dim,
        num_branches=num_branches,
        branch_fan_in=fan_list,
        batch_size=max_blk_b,
    )

    n1_packs = [_pack_nights_tensor(blk["night1_list"], device=dev) for blk in blocks]
    n2_packs = [_pack_nights_tensor(blk["night2_list"], device=dev) for blk in blocks]

    eff_profile = astro_profile
    if eff_profile is None:
        eff_profile = build_heterogeneous_astrocyte_profile(
            num_astrocytes=num_astrocytes,
            theta_range=(0.20, 0.56),
            g_range=(7.0, 14.0),
            k_rec_range=(1.20, 0.18),
            rho_range=(2.00, 0.50),
            c_base_range=(0.05, 0.12),
        )

    probe_net = TDANNet(
        dims=[d_in, hidden_dim, n_cls],
        num_branches=num_branches,
        branch_fan_in=fan_list,
        num_astrocytes=num_astrocytes,
        topology="ring",
        theta_d=theta_d,
        use_tripartite_mod=True,
        num_monotone_branches=num_monotone_branches,
        beta_nmda=beta_nmda,
        readout_mode="divisive_wta",
        bias_metaplasticity=True,
        seed=0,
    )
    target_p = probe_net.count_learnable_params()
    del probe_net

    def _build_model(name: str, seed: int) -> Tuple[Any, Optional[MEGF10SynapticRewiring]]:
        if name.startswith("TDAN_"):
            ab = "none"
            ref_mode = "asymmetric"
            use_prof: Optional[HeterogeneousAstrocyteProfile] = eff_profile
            cur_ema_fast = ema_eta_fast
            cur_ema_slow = ema_eta_slow
            cur_ema_mode = "dual_bank"
            cur_c_base = astro_c_base
            if name == "TDAN_wo_ExcitableCa":
                ab = "wo_excitable_ca"
                use_prof = None
                ref_mode = "symmetric"
                if ema_2scale_c_base is not None:
                    cur_c_base = float(ema_2scale_c_base)
            elif name == "TDAN_LinearEMA_5Scale":
                ab = "wo_excitable_ca"
                use_prof = None
                ref_mode = "symmetric"
                cur_ema_fast = float(ema_5scale_eta_fast)
                cur_ema_slow = float(ema_5scale_eta_slow)
                cur_ema_mode = "multi_scale"
                cur_c_base = float(ema_5scale_c_base)

            k_mono = 0 if name == "TDAN_Asymmetric_Hetero_wo_HybridBranch" else num_monotone_branches
            use_megf = (name != "TDAN_Asymmetric_Hetero_wo_MEGF10") and (megf10_prune_fraction > 0.0)
            use_dual_this = name == "TDAN_DualCompartment_AsymHetero"
            net = TDANNet(
                dims=[d_in, hidden_dim, n_cls],
                num_branches=num_branches,
                branch_fan_in=fan_list,
                num_astrocytes=num_astrocytes,
                topology="ring",
                theta_d=theta_d,
                beta_theta=0.22,
                use_tripartite_mod=True,
                dale_layer0=False,
                ablation=ab,
                lr_struct=lr_struct,
                lr_mod=lr_mod,
                lambda_e=lambda_e,
                gamma_meta=gamma_meta,
                eta_homeo=eta_homeo,
                gamma_meta_mod=gamma_meta_mod if use_dual_this else 0.0,
                eta_homeo_mod=eta_homeo_mod if use_dual_this else 0.0,
                rho_target_mod=rho_target_mod if use_dual_this else None,
                lambda_mod_decay=0.015,
                lambda_kp=0.04,
                c_cap=c_cap,
                struct_protect=struct_protect,
                micro_gain=micro_gain,
                tonic_background=tonic_background,
                astro_dt=astro_dt,
                astro_tau_ref=astro_tau_ref,
                astro_kappa_gap=astro_kappa_gap,
                astro_c_base=cur_c_base,
                astro_refractory_mode=ref_mode,
                astro_profile=use_prof,
                astro_alpha_micro=astro_alpha_micro if use_dual_this else 0.0,
                astro_eta_micro=astro_eta_micro,
                astro_m_base=astro_m_base,
                ema_eta=cur_ema_fast,
                ema_eta_slow=cur_ema_slow,
                ema_two_scale_mode=cur_ema_mode,
                share_upstream_microdomain=False,
                excitatory_microdomain=True,
                ema_kappa_gap_linear=0.05,
                shared_batch_astrocyte=False,
                num_monotone_branches=k_mono,
                beta_nmda=beta_nmda,
                readout_mode="divisive_wta",
                sigma_wta=0.25,
                eps_wta=0.25,
                bias_metaplasticity=True,
                seed=seed,
            ).to(device=dev)
            rew = (
                MEGF10SynapticRewiring(
                    net=net,
                    beta_utility=0.10,
                    eps_slope=1e-4,
                    alpha_sat=1.0,
                    maturity_steps=40,
                    prune_fraction=megf10_prune_fraction,
                    bias_relax=0.15,
                    activity_weighted_regrow=False,
                    ca_boost=0.20,
                    layer_indices=[0, 1],
                    seed=seed * 23 + 7,
                )
                if use_megf
                else None
            )
            return net, rew

        ml_map = build_matched_sleep_baselines(
            d_in=d_in,
            n_classes=n_cls,
            target_params=target_p,
            mlp_lr=mlp_lr,
            mlp_slow_lr=mlp_slow_lr,
            gru_lr=gru_lr,
            gru_t128_fast_lr=gru_t128_fast_lr,
            eprop_lr=eprop_lr,
            eprop_alpha=eprop_alpha,
            film_lr=film_lr,
            seed=seed,
        )
        chosen = ml_map[name].to(device=dev)
        del ml_map
        return chosen, None

    all_report_names = list(models_order)
    wo_eval_map: Dict[str, str] = {}
    if "TDAN_Asymmetric_Hetero" in models_order:
        wo_eval_map["TDAN_Asymmetric_Hetero"] = "TDAN_Asymmetric_Hetero_wo_EvalCa"
    if "TDAN_DualCompartment_AsymHetero" in models_order:
        wo_eval_map["TDAN_DualCompartment_AsymHetero"] = "TDAN_DualCompartment_AsymHetero_wo_EvalCa"
    for src_m, ctrl_m in wo_eval_map.items():
        if ctrl_m not in all_report_names:
            all_report_names.insert(all_report_names.index(src_m) + 1, ctrl_m)

    per_seed: Dict[str, List[Dict[str, Any]]] = {m: [] for m in all_report_names}

    for seed in seeds:
        for name in models_order:
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize(dev)
                base_vram_bytes = int(torch.cuda.memory_allocated(dev))
                torch.cuda.reset_peak_memory_stats(dev)
            else:
                base_vram_bytes = 0

            mdl, rew = _build_model(name, seed=seed)
            train_elapsed_ms = 0.0
            train_peak_vram_bytes = base_vram_bytes
            total_steps = 0
            r_mat: List[List[float]] = []
            r_mat_wo_eval: List[List[float]] = []
            last_dorm = 0.0
            last_erank = 0.0
            last_dorm_wo = 0.0
            last_erank_wo = 0.0

            # Sequential zero-replay training across Block 0 -> Block 1 -> ... -> Block (num_blocks - 1)
            for b_idx in range(num_blocks):
                xb, yb, mb = n1_packs[b_idx]
                bsz, t_eff, _ = xb.shape
                mdl.train()
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                    torch.cuda.reset_peak_memory_stats(dev)
                t_blk_start = time.perf_counter()
                for _ in range(num_epochs_per_block):
                    if isinstance(mdl, TDANNet):
                        mdl.reset_state(batch_size=bsz, reset_traces=True)
                        runner = (
                            TDANFusedRunner(mdl, rewirer=rew, use_cuda_graph=True)
                            if (use_fused_runner and dev.type == "cuda")
                            else None
                        )
                        for t in range(t_eff):
                            mt = mb[:, t]
                            total_steps += 1
                            yv = _make_one_hot_targets(yb[:, t], n_cls=n_cls, dtype=xb.dtype)
                            if runner is not None:
                                runner.step_train(
                                    xb[:, t, :],
                                    yv,
                                    valid_mask=mt,
                                    return_output=False,
                                )
                                cas = runner.last_ca_states
                            else:
                                _, cas = mdl.learn_step_masked(
                                    xb[:, t, :],
                                    yv,
                                    valid_mask=mt,
                                    use_ca_gating=True,
                                    update_astrocytes=True,
                                    rewirer=rew,
                                )
                            if rew is not None and total_steps % megf10_rewire_stride == 0:
                                ca_rw = [c[mt] for c in cas] if bool(mt.any()) else None
                                rew.rewire_step(mdl, ca_states=ca_rw)
                        del runner
                    elif name in ("SmallGRU_T64", "SmallGRU_T128", "SmallGRU_T128_4e3"):
                        c_len = 64 if name == "SmallGRU_T64" else 128
                        h_carry: Optional[torch.Tensor] = None
                        for t0 in range(0, t_eff, c_len):
                            t1 = min(t_eff, t0 + c_len)
                            _, h_carry = mdl.learn_tbptt_chunk(
                                xb[:, t0:t1, :], yb[:, t0:t1], valid_mask=mb[:, t0:t1], h_init=h_carry
                            )
                            total_steps += t1 - t0
                    elif name == "FastWeightsFiLM":
                        mdl.reset_state(batch_size=bsz)
                        for t0 in range(0, t_eff, film_chunk_len):
                            t1 = min(t_eff, t0 + film_chunk_len)
                            mdl.learn_tbptt_chunk(xb[:, t0:t1, :], yb[:, t0:t1], valid_mask=mb[:, t0:t1])
                            total_steps += t1 - t0
                    elif name == "EPropRSNN":
                        mdl.reset_state(batch_size=bsz)
                        for t in range(t_eff):
                            mt = mb[:, t]
                            if float(mt.sum()) <= 0.0:
                                continue
                            mdl.learn_step_masked(xb[:, t, :], yb[:, t], valid_mask=mt)
                            total_steps += 1
                    else:
                        for t in range(t_eff):
                            mt = mb[:, t]
                            if float(mt.sum()) <= 0.0:
                                continue
                            mdl.learn_step(xb[mt, t, :], yb[mt, t])
                            total_steps += 1
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                    train_peak_vram_bytes = max(train_peak_vram_bytes, int(torch.cuda.max_memory_allocated(dev)))
                train_elapsed_ms += (time.perf_counter() - t_blk_start) * 1000.0

                # Frozen-weight `model.eval()` on Night 2 of ALL blocks (strictly excluded from train timer & VRAM!)
                row_f1: List[float] = []
                row_f1_wo: List[float] = []
                dorm_b: List[float] = []
                erank_b: List[float] = []
                dorm_wo_b: List[float] = []
                erank_wo_b: List[float] = []
                for j in range(num_blocks):
                    x2, y2, m2 = n2_packs[j]
                    ev = _eval_any_model_night_pack(
                        name, mdl, x2, y2, m2, n_cls=n_cls, d_in=d_in, force_zero_eval_ca=False
                    )
                    row_f1.append(float(ev["macro_f1"]))
                    dorm_b.append(float(ev["dormant_ratio"]))
                    erank_b.append(float(ev["effective_rank"]))
                    if name in wo_eval_map:
                        ev_wo = _eval_any_model_night_pack(
                            name, mdl, x2, y2, m2, n_cls=n_cls, d_in=d_in, force_zero_eval_ca=True
                        )
                        row_f1_wo.append(float(ev_wo["macro_f1"]))
                        dorm_wo_b.append(float(ev_wo["dormant_ratio"]))
                        erank_wo_b.append(float(ev_wo["effective_rank"]))
                r_mat.append(row_f1)
                if b_idx == num_blocks - 1:
                    last_dorm = sum(dorm_b) / float(num_blocks)
                    last_erank = sum(erank_b) / float(num_blocks)
                if name in wo_eval_map:
                    r_mat_wo_eval.append(row_f1_wo)
                    if b_idx == num_blocks - 1:
                        last_dorm_wo = sum(dorm_wo_b) / float(num_blocks)
                        last_erank_wo = sum(erank_wo_b) / float(num_blocks)

            if dev.type == "cuda":
                delta_vram_mb = float(max(0, train_peak_vram_bytes - base_vram_bytes)) / (1024.0 * 1024.0)
            else:
                delta_vram_mb = 0.0
            ms_per_step = train_elapsed_ms / float(max(1, total_steps))

            def _continual_metrics(mat: List[List[float]]) -> Dict[str, Any]:
                final_row = mat[-1]
                final_avg = sum(final_row) / float(num_blocks)
                bwt = sum(final_row[j] - mat[j][j] for j in range(num_blocks - 1)) / float(max(1, num_blocks - 1))
                forg = sum(
                    max(0.0, max(mat[k][j] for k in range(j, num_blocks - 1)) - final_row[j])
                    for j in range(num_blocks - 1)
                ) / float(max(1, num_blocks - 1))
                return {
                    "final_avg_macro_f1": final_avg,
                    "bwt": bwt,
                    "forgetting": forg,
                    "block_last_plasticity_f1": float(final_row[-1]),
                    "final_per_block_f1": list(final_row),
                    "r_matrix": mat,
                }

            cm = _continual_metrics(r_mat)
            cm.update(
                {
                    "dormant_ratio": last_dorm,
                    "effective_rank": last_erank,
                    "wall_ms_per_step": ms_per_step,
                    "delta_peak_vram_mb": delta_vram_mb,
                    "total_rewired": float(rew.total_rewired()) if rew is not None else 0.0,
                }
            )
            per_seed[name].append(cm)

            if name in wo_eval_map:
                cm_wo = _continual_metrics(r_mat_wo_eval)
                cm_wo.update(
                    {
                        "dormant_ratio": last_dorm_wo,
                        "effective_rank": last_erank_wo,
                        "wall_ms_per_step": ms_per_step,
                        "delta_peak_vram_mb": delta_vram_mb,
                        "total_rewired": float(rew.total_rewired()) if rew is not None else 0.0,
                    }
                )
                per_seed[wo_eval_map[name]].append(cm_wo)

            del mdl, rew
            if dev.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()

    summary: Dict[str, Dict[str, Any]] = {}
    s_keys = (
        "final_avg_macro_f1",
        "bwt",
        "forgetting",
        "block_last_plasticity_f1",
        "dormant_ratio",
        "effective_rank",
        "wall_ms_per_step",
        "delta_peak_vram_mb",
        "total_rewired",
    )
    for name in all_report_names:
        rows = per_seed[name]
        n = float(len(rows))
        agg: Dict[str, Any] = {k: sum(float(r[k]) for r in rows) / n for k in s_keys}
        mf = float(agg["final_avg_macro_f1"])
        agg["final_avg_macro_f1_std"] = math.sqrt(
            sum((float(r["final_avg_macro_f1"]) - mf) ** 2 for r in rows) / max(1.0, n - 1.0)
        )
        fg = float(agg["forgetting"])
        agg["forgetting_std"] = math.sqrt(
            sum((float(r["forgetting"]) - fg) ** 2 for r in rows) / max(1.0, n - 1.0)
        )
        agg["final_per_block_f1"] = [
            sum(float(r["final_per_block_f1"][j]) for r in rows) / n for j in range(num_blocks)
        ]
        agg["r_matrix_mean"] = [
            [sum(float(r["r_matrix"][bi][bj]) for r in rows) / n for bj in range(num_blocks)]
            for bi in range(num_blocks)
        ]
        summary[name] = agg

    pvals_f1: Dict[str, float] = {}
    paired_pvals_f1: Dict[str, float] = {}
    pvals_forg: Dict[str, float] = {}
    paired_pvals_forg: Dict[str, float] = {}
    if "TDAN_Asymmetric_Hetero" in per_seed:
        anc_f1 = [float(r["final_avg_macro_f1"]) for r in per_seed["TDAN_Asymmetric_Hetero"]]
        anc_fg = [float(r["forgetting"]) for r in per_seed["TDAN_Asymmetric_Hetero"]]
        for opp in all_report_names:
            if opp == "TDAN_Asymmetric_Hetero":
                continue
            opp_f1 = [float(r["final_avg_macro_f1"]) for r in per_seed[opp]]
            opp_fg = [float(r["forgetting"]) for r in per_seed[opp]]
            pvals_f1[f"TDAN_Asymmetric_Hetero_vs_{opp}"] = welch_t_pvalue(anc_f1, opp_f1)
            paired_pvals_f1[f"TDAN_Asymmetric_Hetero_vs_{opp}"] = paired_t_pvalue(anc_f1, opp_f1)
            pvals_forg[f"TDAN_Asymmetric_Hetero_vs_{opp}"] = welch_t_pvalue(anc_fg, opp_fg)
            paired_pvals_forg[f"TDAN_Asymmetric_Hetero_vs_{opp}"] = paired_t_pvalue(anc_fg, opp_fg)
    for src_m, ctrl_m in wo_eval_map.items():
        if src_m in per_seed and ctrl_m in per_seed:
            k_pair = f"{src_m}_vs_{ctrl_m}"
            if k_pair not in pvals_f1:
                sf1 = [float(r["final_avg_macro_f1"]) for r in per_seed[src_m]]
                cf1 = [float(r["final_avg_macro_f1"]) for r in per_seed[ctrl_m]]
                sfg = [float(r["forgetting"]) for r in per_seed[src_m]]
                cfg = [float(r["forgetting"]) for r in per_seed[ctrl_m]]
                pvals_f1[k_pair] = welch_t_pvalue(sf1, cf1)
                paired_pvals_f1[k_pair] = paired_t_pvalue(sf1, cf1)
                pvals_forg[k_pair] = welch_t_pvalue(sfg, cfg)
                paired_pvals_forg[k_pair] = paired_t_pvalue(sfg, cfg)

    return {
        "suite": "Task15_SleepEDF_Continual_Spectral_Shift_Drift",
        "device": str(dev),
        "seeds": [int(s) for s in seeds],
        "num_blocks": int(num_blocks),
        "num_subjects": int(blocks_bundle["num_subjects"]),
        "num_epochs_per_block": int(num_epochs_per_block),
        "ordering_metric": blocks_bundle["ordering_metric"],
        "normalization_source": blocks_bundle["normalization_source"],
        "night2_used_in_ordering": bool(blocks_bundle["night2_used_in_ordering"]),
        "night2_used_in_normalization": bool(blocks_bundle["night2_used_in_normalization"]),
        "future_blocks_used_in_normalization": bool(blocks_bundle["future_blocks_used_in_normalization"]),
        "block_metadata": [
            {
                "block_idx": int(b["block_idx"]),
                "subjects": list(b["subjects"]),
                "mean_log_delta_alpha_n1": float(b["mean_log_delta_alpha_n1"]),
                "mean_n3_frac_n1": float(b["mean_n3_frac_n1"]),
            }
            for b in blocks
        ],
        "summary": summary,
        "per_seed": per_seed,
        "p_values_final_f1": pvals_f1,
        "paired_p_values_final_f1": paired_pvals_f1,
        "p_values_forgetting": pvals_forg,
        "paired_p_values_forgetting": paired_pvals_forg,
    }

