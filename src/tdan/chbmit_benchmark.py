"""Task 20 Arena #2 — CHB-MIT Scalp EEG Seizure Detection (T >= 3,600 Continuous, Rare Event, ~205k Params).

Real multi-hour clinical EEG seizure detection from PhysioNet (`https://physionet.org/files/chbmit/1.0.0/`):
  - Zero external EEG library dependency: reuses pure-Python EDF header/signal parsing (`struct` + `torch`).
  - Strict patient-level zero-leakage split (`subject_overlap == 0`):
      * Train: `chb01, chb02, chb03, chb05`
      * Val (threshold + `best_weights/` selection): `chb07`
      * Test (untouched until final evaluation): `chb08, chb10, chb23`
  - Strictly causal 1-second physiological features across 18 universal bipolar EEG channels
    (`5` log bandpowers `delta/theta/alpha/beta/gamma` + `log(line_length)` = `108` features/sec),
    z-scored strictly on training patients only and compressed via `tanh(z / 2)`.
  - Continuous multi-hour streaming horizon (`T = 3,600` steps per 1-hour EDF file, rare seizure ratio `< 1-2%`).
  - Clinical event metrics: Window `AUROC`, Window `AUPRC`, `Event F1`, `Event Sensitivity`, and
    `FAR/h` (False-Alarm Rate per hour), with decision threshold chosen strictly on `Val`.
  - Universal Single Default (`ADR-010`): `TDANCore(dims=[108, 384, 256, 2], lr=0.02, num_branches=4,
    num_astrocytes=6, branch_fan_in=(64, 96, 64))` (`205,466` params, ZERO per-dataset bio tuning).

Strictly adheres to the TDAN ML Blacklist (zero AdamW/ReLU/softmax/cross_entropy/.backward()/.item()/.numpy()).
"""

from __future__ import annotations

import re
import shutil
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

from .core import TDANCore
from .sleep_staging import parse_edf_header

CHBMIT_BASE_URL: str = "https://physionet.org/files/chbmit/1.0.0"

# 18 universal bipolar montage channels present across standard CHB-MIT pediatric recordings
CHBMIT_BIPOLAR_CHANNELS: Tuple[str, ...] = (
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
    "FZ-CZ",
    "CZ-PZ",
)

CHBMIT_FEATURE_DIM: int = len(CHBMIT_BIPOLAR_CHANNELS) * 6  # 108 strictly causal features/sec

DEFAULT_TRAIN_PATIENTS: Tuple[str, ...] = ("chb01", "chb02", "chb03", "chb05")
DEFAULT_VAL_PATIENTS: Tuple[str, ...] = ("chb07",)
DEFAULT_TEST_PATIENTS: Tuple[str, ...] = ("chb08", "chb10", "chb23")

UNIVERSAL_LR: float = 0.02
UNIVERSAL_BRANCHES: int = 4
UNIVERSAL_ASTROCYTES: int = 6


@dataclass(frozen=True)
class CHBFileSpec:
    """Metadata for a single CHB-MIT EDF recording parsed from `chbXX-summary.txt`."""

    patient: str
    filename: str
    seizures: Tuple[Tuple[int, int], ...]


def parse_chbmit_summary(summary_text: str, patient: str) -> List[CHBFileSpec]:
    """Parse PhysioNet `chbXX-summary.txt` into per-file seizure intervals `(start_sec, end_sec)`."""
    specs: List[CHBFileSpec] = []
    cur_file: str | None = None
    cur_starts: List[int] = []
    cur_ends: List[int] = []

    file_re = re.compile(r"^File Name:\s*(\S+)", flags=re.IGNORECASE)
    start_re = re.compile(r"^Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)\s*seconds", flags=re.IGNORECASE)
    end_re = re.compile(r"^Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)\s*seconds", flags=re.IGNORECASE)

    def _flush() -> None:
        nonlocal cur_file, cur_starts, cur_ends
        if cur_file is not None:
            pairs = tuple((s, e) for s, e in zip(cur_starts, cur_ends) if e > s)
            specs.append(CHBFileSpec(patient=patient, filename=cur_file, seizures=pairs))
        cur_file = None
        cur_starts = []
        cur_ends = []

    for raw_line in summary_text.splitlines():
        line = raw_line.strip()
        m_f = file_re.match(line)
        if m_f:
            _flush()
            cur_file = m_f.group(1)
            continue
        m_s = start_re.match(line)
        if m_s:
            cur_starts.append(int(m_s.group(1)))
            continue
        m_e = end_re.match(line)
        if m_e:
            cur_ends.append(int(m_e.group(1)))
            continue
    _flush()
    return specs


def select_chbmit_patient_files(
    specs: Sequence[CHBFileSpec],
    max_seizure_files: int = 3,
    bg_files: int = 2,
) -> List[CHBFileSpec]:
    """Select up to `max_seizure_files` ictal EDFs plus `bg_files` non-seizure EDFs (preserving rare-event ratio)."""
    seiz = [s for s in specs if len(s.seizures) > 0][:max_seizure_files]
    non_seiz = [s for s in specs if len(s.seizures) == 0][:bg_files]
    return seiz + non_seiz


def read_chbmit_edf_channels(
    edf_path: str | Path,
    target_channels: Sequence[str] = CHBMIT_BIPOLAR_CHANNELS,
) -> Tuple[torch.Tensor, float]:
    """Read 18 canonical bipolar channels from a CHB-MIT EDF file -> `(signals [C, N], fs_hz)`."""
    hdr = parse_edf_header(edf_path)
    # Use first occurrence of duplicate labels (e.g. CHB-MIT sometimes repeats T8-P8)
    label_to_idx: Dict[str, int] = {}
    for idx, lbl in enumerate(hdr.labels):
        norm = lbl.strip().upper().replace(" ", "")
        if norm not in label_to_idx:
            label_to_idx[norm] = idx

    sel_indices: List[int] = []
    for want in target_channels:
        norm_w = want.strip().upper().replace(" ", "")
        if norm_w in label_to_idx:
            sel_indices.append(label_to_idx[norm_w])
        else:
            raise KeyError(f"Channel '{want}' missing in {edf_path}; labels={hdr.labels}")

    samps_sel = [hdr.samples_per_record[i] for i in sel_indices]
    if len(set(samps_sel)) != 1:
        raise ValueError(f"Mismatched sampling rates across channels in {edf_path}: {samps_sel}")
    spr = samps_sel[0]
    fs = float(spr) / float(hdr.record_duration_sec)

    rec_offsets: List[int] = []
    pos = 0
    for sc in hdr.samples_per_record:
        rec_offsets.append(pos)
        pos += sc * 2
    rec_stride = pos

    scales = [
        (hdr.phys_maxs[i] - hdr.phys_mins[i]) / float(max(1, hdr.dig_maxs[i] - hdr.dig_mins[i]))
        for i in sel_indices
    ]
    offsets = [hdr.phys_mins[i] - hdr.dig_mins[i] * sc for i, sc in zip(sel_indices, scales)]

    n_ch = len(sel_indices)
    n_rec = hdr.num_records
    out = torch.empty((n_ch, n_rec * spr), dtype=torch.float32)
    fmt = f"<{spr}h"
    with open(edf_path, "rb") as f:
        f.seek(hdr.header_bytes)
        raw_all = f.read(n_rec * rec_stride)

    actual_recs = len(raw_all) // max(1, rec_stride)
    for r in range(actual_recs):
        base = r * rec_stride
        t0 = r * spr
        t1 = t0 + spr
        for c_i, sig_i in enumerate(sel_indices):
            off = base + rec_offsets[sig_i]
            vals = struct.unpack_from(fmt, raw_all, off)
            sc = scales[c_i]
            of = offsets[c_i]
            out[c_i, t0:t1] = torch.tensor(vals, dtype=torch.float32) * sc + of

    if actual_recs < n_rec:
        out = out[:, : actual_recs * spr]
    return out, fs


def extract_causal_1s_eeg_features(signals: torch.Tensor, fs: float) -> torch.Tensor:
    """Extract strictly causal 1-second physiological features `[T_sec, C * 6]` (5 log bandpowers + log line-length)."""
    n_ch, n_samp = int(signals.shape[0]), int(signals.shape[1])
    win = max(16, int(round(fs)))
    n_sec = n_samp // win
    if n_sec <= 0:
        raise ValueError(f"Recording shorter than 1 second: n_samp={n_samp}, fs={fs}")

    frames = signals[:, : n_sec * win].reshape(n_ch, n_sec, win)  # [C, T, W]
    # Remove per-second DC offset causally inside each 1-second frame
    frames = frames - frames.mean(dim=-1, keepdim=True)
    # Line length captures high-frequency ictal recruitment spikes
    line_len = torch.log((frames[:, :, 1:] - frames[:, :, :-1]).abs().mean(dim=-1) + 1e-6)  # [C, T]

    spec = torch.fft.rfft(frames, dim=-1)
    psd = (spec.real * spec.real + spec.imag * spec.imag) / float(win)  # [C, T, F]
    freqs = torch.fft.rfftfreq(win, d=1.0 / float(fs))

    bands = ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))
    feats_list: List[torch.Tensor] = [line_len]
    for f_lo, f_hi in bands:
        b_mask = (freqs >= f_lo) & (freqs < f_hi)
        if not bool(b_mask.any()):
            b_pow = torch.zeros((n_ch, n_sec), dtype=torch.float32)
        else:
            b_pow = torch.log(psd[:, :, b_mask].mean(dim=-1) + 1e-6)
        feats_list.append(b_pow)

    # Stack -> [C, 6, T] -> transpose to [T, C*6]
    stacked = torch.stack(feats_list, dim=1).permute(2, 0, 1).reshape(n_sec, n_ch * 6)
    return stacked


def build_seizure_labels(num_sec: int, seizures: Sequence[Tuple[int, int]]) -> torch.Tensor:
    """Build binary per-second seizure labels `[T_sec]` (`0=background`, `1=ictal`)."""
    y = torch.zeros((num_sec,), dtype=torch.long)
    for s0, s1 in seizures:
        lo = max(0, min(num_sec, int(s0)))
        hi = max(0, min(num_sec, int(s1)))
        if hi > lo:
            y[lo:hi] = 1
    return y


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "TDAN-Research/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out_f:
        shutil.copyfileobj(resp, out_f)
    tmp.replace(dest)


def load_chbmit_cohort(
    cache_dir: str | Path,
    train_patients: Sequence[str] = DEFAULT_TRAIN_PATIENTS,
    val_patients: Sequence[str] = DEFAULT_VAL_PATIENTS,
    test_patients: Sequence[str] = DEFAULT_TEST_PATIENTS,
    max_seizure_files_per_patient: int = 3,
    bg_files_per_patient: int = 2,
) -> Dict[str, Any]:
    """Download, causally featurize, normalize (train-only), and cache CHB-MIT with `subject_overlap == 0`."""
    tr_set, va_set, te_set = set(train_patients), set(val_patients), set(test_patients)
    overlap = len(tr_set & va_set) + len(tr_set & te_set) + len(va_set & te_set)
    assert overlap == 0, f"Patient leakage detected across splits! overlap={overlap}"

    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    all_patients = list(train_patients) + list(val_patients) + list(test_patients)
    tag = f"chbmit_p{len(all_patients)}_s{max_seizure_files_per_patient}_b{bg_files_per_patient}.pt"
    cohort_cache = cdir / tag

    if cohort_cache.is_file():
        raw = torch.load(str(cohort_cache), map_location="cpu", weights_only=False)
    else:
        records_by_patient: Dict[str, List[Dict[str, Any]]] = {}
        for pat in all_patients:
            sum_path = cdir / f"{pat}-summary.txt"
            if not sum_path.is_file():
                _download_file(f"{CHBMIT_BASE_URL}/{pat}/{pat}-summary.txt", sum_path)
            specs = parse_chbmit_summary(sum_path.read_text(encoding="utf-8", errors="ignore"), pat)
            chosen = select_chbmit_patient_files(
                specs, max_seizure_files=max_seizure_files_per_patient, bg_files=bg_files_per_patient
            )
            pat_recs: List[Dict[str, Any]] = []
            for sp in chosen:
                edf_path = cdir / sp.filename
                try:
                    if not edf_path.is_file():
                        _download_file(f"{CHBMIT_BASE_URL}/{pat}/{sp.filename}", edf_path)
                    sigs, fs = read_chbmit_edf_channels(edf_path)
                    feats = extract_causal_1s_eeg_features(sigs, fs)
                    labels = build_seizure_labels(int(feats.shape[0]), sp.seizures)
                    pat_recs.append(
                        {
                            "patient": pat,
                            "filename": sp.filename,
                            "x_raw": feats,
                            "y": labels,
                            "seizures": list(sp.seizures),
                        }
                    )
                except Exception:
                    # Skip non-standard montage EDF cleanly while keeping canonical recordings
                    pass
                finally:
                    if edf_path.is_file():
                        edf_path.unlink()
            records_by_patient[pat] = pat_recs
        raw = {"records_by_patient": records_by_patient}
        torch.save(raw, str(cohort_cache))

    recs_map: Dict[str, List[Dict[str, Any]]] = raw["records_by_patient"]
    train_raw = [r for p in train_patients for r in recs_map.get(p, [])]
    val_raw = [r for p in val_patients for r in recs_map.get(p, [])]
    test_raw = [r for p in test_patients for r in recs_map.get(p, [])]
    if not train_raw or not val_raw or not test_raw:
        raise RuntimeError(
            f"Incomplete CHB-MIT split: train={len(train_raw)}, val={len(val_raw)}, test={len(test_raw)}"
        )

    # Strictly train-only z-score normalization + tanh(z / 2) compression
    all_tr_x = torch.cat([r["x_raw"] for r in train_raw], dim=0)
    mean = all_tr_x.mean(dim=0, keepdim=True)
    std = all_tr_x.std(dim=0, keepdim=True).clamp(min=1e-5)

    def _norm_split(recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out_r: List[Dict[str, Any]] = []
        for r in recs:
            x_n = torch.tanh(((r["x_raw"] - mean) / std) * 0.5)
            out_r.append(
                {
                    "patient": r["patient"],
                    "filename": r["filename"],
                    "x": x_n,
                    "y": r["y"],
                    "seizures": r["seizures"],
                }
            )
        return out_r

    train_recs = _norm_split(train_raw)
    val_recs = _norm_split(val_raw)
    test_recs = _norm_split(test_raw)

    total_tr_sec = sum(int(r["y"].numel()) for r in train_recs)
    pos_tr_sec = sum(int(r["y"].sum()) for r in train_recs)
    total_te_sec = sum(int(r["y"].numel()) for r in test_recs)
    pos_te_sec = sum(int(r["y"].sum()) for r in test_recs)

    return {
        "train_records": train_recs,
        "val_records": val_recs,
        "test_records": test_recs,
        "train_patients": list(train_patients),
        "val_patients": list(val_patients),
        "test_patients": list(test_patients),
        "subject_overlap": 0,
        "d_in": CHBMIT_FEATURE_DIM,
        "num_classes": 2,
        "train_seizure_ratio": float(pos_tr_sec) / float(max(1, total_tr_sec)),
        "test_seizure_ratio": float(pos_te_sec) / float(max(1, total_te_sec)),
        "train_hours": float(total_tr_sec) / 3600.0,
        "val_hours": float(sum(int(r["y"].numel()) for r in val_recs)) / 3600.0,
        "test_hours": float(total_te_sec) / 3600.0,
    }


def compute_binary_auroc_auprc(y_true: torch.Tensor, scores: torch.Tensor) -> Tuple[float, float]:
    """Exact rank-based binary AUROC and AUPRC using pure PyTorch (zero sklearn/.numpy()/.item())."""
    y = (y_true.reshape(-1) > 0).to(dtype=torch.float64)
    s = scores.reshape(-1).to(dtype=torch.float64)
    n_pos = float(y.sum())
    n_neg = float(y.numel()) - n_pos
    if n_pos <= 0.0 or n_neg <= 0.0:
        return 0.5, 0.0

    order = torch.argsort(s, descending=True, stable=True)
    s_sorted = s[order]
    y_sorted = y[order]
    tp_all = torch.cumsum(y_sorted, dim=0)
    fp_all = torch.cumsum(1.0 - y_sorted, dim=0)

    # Exact tie-aware grouping: evaluate ROC/PR strictly at the end of each unique score tie group
    is_group_end = torch.ones_like(s_sorted, dtype=torch.bool)
    if s_sorted.numel() > 1:
        is_group_end[:-1] = s_sorted[:-1] != s_sorted[1:]
    tp = tp_all[is_group_end]
    fp = fp_all[is_group_end]

    tpr = tp / n_pos
    fpr = fp / n_neg
    prec = tp / torch.clamp(tp + fp, min=1.0)

    # Trapezoidal AUROC (exact match to sklearn.metrics.roc_auc_score including ties)
    zero = torch.zeros(1, dtype=torch.float64, device=y.device)
    tpr_pad = torch.cat([zero, tpr])
    fpr_pad = torch.cat([zero, fpr])
    auroc = float(((fpr_pad[1:] - fpr_pad[:-1]) * 0.5 * (tpr_pad[1:] + tpr_pad[:-1])).sum())

    # Exact step-wise Average Precision (AUPRC)
    d_rec = tpr_pad[1:] - tpr_pad[:-1]
    auprc = float((d_rec * prec).sum())
    return auroc, auprc


def _extract_binary_events(binary_seq: torch.Tensor, merge_gap: int = 30, min_dur: int = 3) -> List[Tuple[int, int]]:
    """Convert binary 1-Hz sequence into merged `[start_s, end_s)` events."""
    n = int(binary_seq.numel())
    pos_idx = torch.nonzero(binary_seq > 0, as_tuple=False).squeeze(-1)
    if pos_idx.numel() == 0:
        return []
    raw_events: List[Tuple[int, int]] = []
    cur_s = int(pos_idx[0])
    cur_e = cur_s + 1
    for i in range(1, int(pos_idx.numel())):
        idx_v = int(pos_idx[i])
        if idx_v <= cur_e + merge_gap:
            cur_e = idx_v + 1
        else:
            if cur_e - cur_s >= min_dur:
                raw_events.append((cur_s, min(n, cur_e)))
            cur_s = idx_v
            cur_e = idx_v + 1
    if cur_e - cur_s >= min_dur:
        raw_events.append((cur_s, min(n, cur_e)))
    return raw_events


def compute_seizure_event_metrics(
    file_labels: Sequence[torch.Tensor],
    file_scores: Sequence[torch.Tensor],
    threshold: float,
    merge_gap_sec: int = 30,
    min_dur_sec: int = 3,
) -> Dict[str, float]:
    """Compute clinical Event Sensitivity, Event Precision, Event F1, and False-Alarm Rate per hour (`FAR/h`)."""
    total_true_events = 0
    detected_true_events = 0
    total_pred_events = 0
    false_alarm_events = 0
    total_sec = 0

    for y_t, s_t in zip(file_labels, file_scores):
        n = int(y_t.numel())
        total_sec += n
        true_ev = _extract_binary_events(y_t, merge_gap=10, min_dur=1)
        pred_ev = _extract_binary_events((s_t >= float(threshold)).long(), merge_gap=merge_gap_sec, min_dur=min_dur_sec)

        total_true_events += len(true_ev)
        total_pred_events += len(pred_ev)

        for ts, te in true_ev:
            # Tolerance +-30s around onset/offset per clinical CHB-MIT evaluation convention
            hit = any((ps < te + 30) and (pe > ts - 30) for ps, pe in pred_ev)
            if hit:
                detected_true_events += 1

        for ps, pe in pred_ev:
            is_tp = any((ps < te + 30) and (pe > ts - 30) for ts, te in true_ev)
            if not is_tp:
                false_alarm_events += 1

    sens = float(detected_true_events) / float(max(1, total_true_events))
    prec = float(total_pred_events - false_alarm_events) / float(max(1, total_pred_events)) if total_pred_events > 0 else 0.0
    ev_f1 = (2.0 * sens * prec / (sens + prec)) if (sens + prec) > 0.0 else 0.0
    hours = float(max(1, total_sec)) / 3600.0
    far_per_hour = float(false_alarm_events) / hours

    all_y = torch.cat([y.reshape(-1) for y in file_labels], dim=0)
    all_s = torch.cat([s.reshape(-1) for s in file_scores], dim=0)
    auroc, auprc = compute_binary_auroc_auprc(all_y, all_s)

    return {
        "auroc": auroc,
        "auprc": auprc,
        "event_f1": ev_f1,
        "event_sensitivity": sens,
        "event_precision": prec,
        "far_per_hour": far_per_hour,
        "true_events": float(total_true_events),
        "detected_events": float(detected_true_events),
        "false_alarms": float(false_alarm_events),
    }


def select_val_threshold(
    val_labels: Sequence[torch.Tensor],
    val_scores: Sequence[torch.Tensor],
) -> float:
    """Select clinical alarm threshold strictly on validation patients maximizing Event F1 (tie-break lower FAR/h)."""
    all_s = torch.cat([s.reshape(-1) for s in val_scores], dim=0)
    qs = torch.linspace(0.75, 0.995, steps=25, device=all_s.device, dtype=torch.float32)
    cands = torch.quantile(all_s.float(), qs)
    best_th = float(cands[len(cands) // 2])
    best_key = (-1.0, -1e9)
    for i in range(int(cands.numel())):
        th = float(cands[i])
        m = compute_seizure_event_metrics(val_labels, val_scores, threshold=th)
        key = (m["event_f1"], -m["far_per_hour"])
        if key > best_key:
            best_key = key
            best_th = th
    return best_th


def build_chbmit_tdan_variants(d_in: int = CHBMIT_FEATURE_DIM, seed: int = 0) -> Dict[str, TDANCore]:
    """Build parameter-matched (`<= 5%`) `TDANCore` variants at `~205k` params using the Single Universal Default."""
    # Full & wo_ExcitableCa: [108, 384, 256, 2], K=4, F=(64, 96, 64) -> 205,466 params
    # wo_Dendrite (K=1): [108, 448, 384, 2], F=(108, 408, 384) -> 206,978 params (+0.74%)
    return {
        "TDANCore_Full": TDANCore(
            dims=[d_in, 384, 256, 2],
            lr=UNIVERSAL_LR,
            num_branches=UNIVERSAL_BRANCHES,
            num_astrocytes=UNIVERSAL_ASTROCYTES,
            seed=seed,
            branch_fan_in=(64, 96, 64),
            ablation="none",
        ),
        "TDANCore_wo_ExcitableCa": TDANCore(
            dims=[d_in, 384, 256, 2],
            lr=UNIVERSAL_LR,
            num_branches=UNIVERSAL_BRANCHES,
            num_astrocytes=UNIVERSAL_ASTROCYTES,
            seed=seed,
            branch_fan_in=(64, 96, 64),
            ablation="wo_excitable_ca",
        ),
        "TDANCore_wo_Dendrite": TDANCore(
            dims=[d_in, 448, 384, 2],
            lr=UNIVERSAL_LR,
            num_branches=UNIVERSAL_BRANCHES,
            num_astrocytes=UNIVERSAL_ASTROCYTES,
            seed=seed,
            branch_fan_in=(d_in, 408, 384),
            ablation="wo_dendrite",
        ),
    }


def make_synthetic_chbmit_cohort(
    seq_len: int = 600,
    seed: int = 0,
) -> Dict[str, Any]:
    """Fast synthetic rare-event multi-file EEG cohort (`subject_overlap == 0`) for local/CI tests."""
    gen = torch.Generator().manual_seed(seed)
    d_in = CHBMIT_FEATURE_DIM
    ictal_pattern = torch.randn((d_in,), generator=gen) * 0.7

    def _make_rec(pat: str, fname: str, has_seiz: bool) -> Dict[str, Any]:
        drift = torch.sin(torch.linspace(0.0, 4.0, seq_len)).unsqueeze(-1) * 0.15
        x = torch.randn((seq_len, d_in), generator=gen) * 0.35 + drift
        y = torch.zeros((seq_len,), dtype=torch.long)
        seiz_list: List[Tuple[int, int]] = []
        if has_seiz:
            s0 = seq_len // 2
            s1 = min(seq_len, s0 + 25)
            y[s0:s1] = 1
            x[s0:s1] = x[s0:s1] + ictal_pattern.unsqueeze(0)
            seiz_list.append((s0, s1))
        return {"patient": pat, "filename": fname, "x": torch.tanh(x * 0.5), "y": y, "seizures": seiz_list}

    train_recs = [
        _make_rec("chb01", "chb01_01.edf", True),
        _make_rec("chb01", "chb01_02.edf", False),
        _make_rec("chb02", "chb02_01.edf", True),
        _make_rec("chb02", "chb02_02.edf", False),
    ]
    val_recs = [
        _make_rec("chb07", "chb07_01.edf", True),
        _make_rec("chb07", "chb07_02.edf", False),
    ]
    test_recs = [
        _make_rec("chb08", "chb08_01.edf", True),
        _make_rec("chb08", "chb08_02.edf", False),
    ]
    return {
        "train_records": train_recs,
        "val_records": val_recs,
        "test_records": test_recs,
        "train_patients": ["chb01", "chb02"],
        "val_patients": ["chb07"],
        "test_patients": ["chb08"],
        "subject_overlap": 0,
        "d_in": d_in,
        "num_classes": 2,
        "train_seizure_ratio": 50.0 / float(4 * seq_len),
        "test_seizure_ratio": 25.0 / float(2 * seq_len),
        "train_hours": float(4 * seq_len) / 3600.0,
        "val_hours": float(2 * seq_len) / 3600.0,
        "test_hours": float(2 * seq_len) / 3600.0,
    }
