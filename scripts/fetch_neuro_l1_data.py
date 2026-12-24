"""Fetch and extract multimodal LC-NE / Arousal + Astrocyte Ca2+ dataset (Task 9 — L1 Anchor).

Source:
  Duss, Wilhelm, Marinescu, Zhang, Helmchen, Bohacek & Rupprecht (2026),
  "Chronic two-photon calcium imaging of hippocampal astrocytes, pyramidal cells and
  interneurons during natural arousal and optogenetic stimulation of locus coeruleus",
  Zenodo DOI: 10.5281/zenodo.18672975
  File: 2024-Nov-26_astrocytes_all_datasets_pwcorr_movMod_LC_linear_model_LC_LC_activity_bouts.mat

Verified MATLAB v7.3 (HDF5) schema per session:
  - `sessionID`: e.g., `Mouse_4364_A1` (A=Anesthesia, B=Awake Behavior, P=Pharmacology)
  - `frame_rate`: ~9.99 Hz
  - `FOV_dFF`: `[3, T]` (3 imaging planes spaced 40 um apart)
  - `somata_dFF`: `[N_rois, T]` with `noise_level_accept` `[1, N_rois]`
  - `pupil`, `paw_movement`, `mouth_movement`: `[1, T]`
  - `opto_timepoints`: `[1, K]` LC optogenetic stimulation onset in **frame indices**
  - `opto_type_all`: `[1, K]` stimulation frequency in **Hz** (`1, 3, 5, 10, 20, 40`)
  - `airpuff_timepoints`: frame indices of airpuff events (when present)

Downloads the raw HDF5 MAT v7.3 file via resumable multi-threaded HTTP Range requests into
gitignored `data/neuro_l1/`, then extracts a compact pure-PyTorch bundle (~4 MB) so all runtime
code and tests require ZERO `h5py` dependency.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

ZENODO_RECORD_ID = "18672975"
MAT_FILENAME = "2024-Nov-26_astrocytes_all_datasets_pwcorr_movMod_LC_linear_model_LC_LC_activity_bouts.mat"
ZENODO_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}/files/{MAT_FILENAME}/content"
EXPECTED_SIZE = 2879164325

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "neuro_l1"
COMPACT_FILENAME = "duss2026_astrocytes_compact.pt"


def _download_chunk(
    url: str,
    start: int,
    end: int,
    part_path: Path,
    max_retries: int = 6,
) -> int:
    expected = end - start + 1
    if part_path.is_file() and part_path.stat().st_size == expected:
        return expected
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": f"bytes={start}-{end}", "User-Agent": "TDAN-Research-Fetcher/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) != expected:
                raise IOError(f"Short chunk {start}-{end}: got {len(data)}, expected {expected}")
            tmp_path = part_path.with_suffix(".tmp")
            tmp_path.write_bytes(data)
            os.replace(tmp_path, part_path)
            return expected
        except Exception as exc:
            if attempt + 1 >= max_retries:
                raise RuntimeError(f"Failed chunk {start}-{end} after {max_retries} attempts: {exc}") from exc
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    return 0


def download_mat_resumable(
    out_dir: Path,
    chunk_mb: int = 8,
    workers: int = 16,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / MAT_FILENAME
    if target.is_file() and target.stat().st_size == EXPECTED_SIZE:
        print(f"[ok] Raw MAT already present and verified ({EXPECTED_SIZE:,} bytes): {target}", flush=True)
        return target

    parts_dir = out_dir / "_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    chunk_bytes = chunk_mb * 1024 * 1024
    chunks: List[tuple[int, int, int, Path]] = []
    idx = 0
    pos = 0
    while pos < EXPECTED_SIZE:
        end = min(pos + chunk_bytes - 1, EXPECTED_SIZE - 1)
        chunks.append((idx, pos, end, parts_dir / f"part_{idx:04d}.bin"))
        pos = end + 1
        idx += 1

    print(
        f"[download] Zenodo {ZENODO_RECORD_ID} ({EXPECTED_SIZE / 1e9:.2f} GB) "
        f"in {len(chunks)} chunks x {chunk_mb} MB using {workers} threads ...",
        flush=True,
    )
    t0 = time.monotonic()
    done_bytes = 0
    done_chunks = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        fut_map = {
            ex.submit(_download_chunk, ZENODO_URL, start, end, ppath): (cidx, end - start + 1)
            for cidx, start, end, ppath in chunks
        }
        for fut in concurrent.futures.as_completed(fut_map):
            nbytes = fut.result()
            done_bytes += nbytes
            done_chunks += 1
            if done_chunks % 10 == 0 or done_chunks == len(chunks):
                elapsed = max(time.monotonic() - t0, 1e-3)
                speed = done_bytes / 1e6 / elapsed
                pct = 100.0 * done_bytes / EXPECTED_SIZE
                eta_min = max(0.0, (EXPECTED_SIZE - done_bytes) / 1e6 / max(speed, 1e-3) / 60.0)
                print(
                    f"  [{done_chunks:3d}/{len(chunks)}] {pct:5.1f}% | {speed:5.2f} MB/s | ETA {eta_min:4.1f} min",
                    flush=True,
                )

    print(f"[assemble] Writing {target} ...", flush=True)
    tmp_target = target.with_suffix(".mat.tmp")
    with open(tmp_target, "wb") as out_f:
        for _, _, _, ppath in chunks:
            out_f.write(ppath.read_bytes())
    os.replace(tmp_target, target)

    if target.stat().st_size != EXPECTED_SIZE:
        raise RuntimeError(f"Size mismatch after assembly: {target.stat().st_size} != {EXPECTED_SIZE}")

    for _, _, _, ppath in chunks:
        ppath.unlink(missing_ok=True)
    try:
        parts_dir.rmdir()
    except OSError:
        pass
    print(f"[ok] Assembled {target} ({EXPECTED_SIZE:,} bytes)", flush=True)
    return target


def _decode_h5_string(obj: Any) -> str:
    arr = np.asarray(obj)
    if arr.dtype.kind in ("u", "i"):
        return "".join(chr(int(c)) for c in arr.flat if int(c) != 0).strip()
    if arr.dtype.kind in ("S", "U"):
        return "".join(x.decode("utf-8", errors="ignore") if isinstance(x, bytes) else str(x) for x in arr.flat).strip()
    return str(arr)


def _read_float_array(grp: Any, key: str) -> Optional[np.ndarray]:
    import h5py

    if key not in grp:
        return None
    ds = grp[key]
    if not isinstance(ds, h5py.Dataset):
        return None
    arr = np.asarray(ds)
    if arr.dtype == object or arr.dtype.kind not in ("f", "i", "u", "b"):
        return None
    return arr.astype(np.float32, copy=False)


def _parse_session_metadata(sid: str) -> tuple[str, str]:
    """Parse `Mouse_4364_B1` -> `(mouse_id='Mouse_4364', condition='B')`."""
    parts = sid.split("_")
    if len(parts) >= 3:
        mouse_id = f"{parts[0]}_{parts[1]}"
        cond_token = parts[2]
        cond = cond_token[0].upper() if cond_token else "U"
        return mouse_id, cond
    return sid, "U"


def extract_compact_bundle(mat_path: Path, out_pt: Path) -> Dict[str, Any]:
    """Extract verified lightweight multimodal astrocyte bundle from Duss et al. (2026) HDF5 MAT v7.3."""
    import h5py

    sessions: List[Dict[str, Any]] = []
    with h5py.File(mat_path, "r") as h5f:
        refs = np.asarray(h5f["astromice_sian_batch2"]).reshape(-1)
        print(f"[extract] Extracting {refs.shape[0]} sessions from astromice_sian_batch2 ...", flush=True)

        for i, ref in enumerate(refs):
            grp = h5f[ref]
            sid = _decode_h5_string(grp["sessionID"]) if "sessionID" in grp else f"session_{i:02d}"
            mouse_id, condition = _parse_session_metadata(sid)
            fr_arr = _read_float_array(grp, "frame_rate")
            frame_rate = float(fr_arr.reshape(-1)[0]) if fr_arr is not None and fr_arr.size > 0 else float("nan")

            # FOV_dFF has shape [3_planes, T]; compute plane-averaged [T] and keep [T, 3]
            fov_raw = _read_float_array(grp, "FOV_dFF")
            if fov_raw is None or fov_raw.size == 0:
                continue
            if fov_raw.ndim == 2:
                if fov_raw.shape[0] <= 8 and fov_raw.shape[1] > fov_raw.shape[0]:
                    fov_planes = fov_raw.T  # [T, P]
                else:
                    fov_planes = fov_raw
                fov_mean = np.nanmean(fov_planes, axis=1).astype(np.float32)
            else:
                fov_mean = fov_raw.reshape(-1).astype(np.float32)
                fov_planes = fov_mean[:, None]
            t_len = int(fov_mean.shape[0])

            # somata_dFF has shape [N_rois, T]; store accepted-ROI mean [T] + ROI count (keeps bundle compact)
            som_raw = _read_float_array(grp, "somata_dFF")
            acc_raw = _read_float_array(grp, "noise_level_accept")
            somata_mean_t: Optional[torch.Tensor] = None
            n_rois = 0
            if som_raw is not None and som_raw.ndim == 2:
                som_tn = som_raw.T if som_raw.shape[1] == t_len else som_raw
                n_rois = int(som_tn.shape[1])
                if acc_raw is not None and acc_raw.size == n_rois and np.any(acc_raw.reshape(-1) > 0.5):
                    mask = acc_raw.reshape(-1) > 0.5
                    som_m = np.nanmean(som_tn[:, mask], axis=1).astype(np.float32)
                else:
                    som_m = np.nanmean(som_tn, axis=1).astype(np.float32)
                somata_mean_t = torch.from_numpy(np.ascontiguousarray(som_m))

            def _aligned_1d(key: str) -> Optional[torch.Tensor]:
                arr = _read_float_array(grp, key)
                if arr is None:
                    return None
                flat = arr.reshape(-1).astype(np.float32)
                if flat.shape[0] != t_len or not np.any(np.isfinite(flat)):
                    return None
                return torch.from_numpy(np.ascontiguousarray(flat))

            opto_f = _read_float_array(grp, "opto_timepoints")
            opto_hz = _read_float_array(grp, "opto_type_all")
            airpuff_f = _read_float_array(grp, "airpuff_timepoints")

            # Filter MATLAB HDF5 empty [0, 0] placeholders and keep strictly valid in-range positive-Hz pulses
            opto_frames: Optional[torch.Tensor] = None
            opto_freqs: Optional[torch.Tensor] = None
            if opto_f is not None and opto_f.size > 0:
                f_flat = opto_f.reshape(-1)
                hz_flat = opto_hz.reshape(-1) if (opto_hz is not None and opto_hz.size == f_flat.size) else None
                valid_mask = np.isfinite(f_flat) & (f_flat > 0) & (f_flat < t_len)
                if hz_flat is not None:
                    valid_mask = valid_mask & np.isfinite(hz_flat) & (hz_flat > 0)
                if np.any(valid_mask):
                    opto_frames = torch.from_numpy(np.ascontiguousarray(f_flat[valid_mask], dtype=np.float32))
                    if hz_flat is not None:
                        opto_freqs = torch.from_numpy(np.ascontiguousarray(hz_flat[valid_mask], dtype=np.float32))
            # In MATLAB HDF5, empty arrays are stored as [0, 0] uint64 placeholders (size == 2 with zeros)
            airpuff_frames: Optional[torch.Tensor] = None
            if airpuff_f is not None and airpuff_f.size > 0:
                valid_ap = airpuff_f.reshape(-1)
                valid_ap = valid_ap[(valid_ap > 0) & (valid_ap < t_len)]
                if valid_ap.size > 0:
                    airpuff_frames = torch.from_numpy(np.ascontiguousarray(valid_ap, dtype=np.float32))

            sessions.append(
                {
                    "index": i,
                    "session_id": sid,
                    "mouse_id": mouse_id,
                    "condition": condition,
                    "frame_rate": frame_rate,
                    "num_frames": t_len,
                    "num_rois": n_rois,
                    "fov_dff": torch.from_numpy(np.ascontiguousarray(fov_mean)),
                    "fov_dff_planes": torch.from_numpy(np.ascontiguousarray(fov_planes)),
                    "somata_mean_dff": somata_mean_t,
                    "pupil": _aligned_1d("pupil"),
                    "paw_movement": _aligned_1d("paw_movement"),
                    "mouth_movement": _aligned_1d("mouth_movement"),
                    "opto_frames": opto_frames,
                    "opto_freqs_hz": opto_freqs,
                    "airpuff_frames": airpuff_frames,
                }
            )

    bundle = {
        "source_doi": "10.5281/zenodo.18672975",
        "source_file": MAT_FILENAME,
        "num_sessions": len(sessions),
        "sessions": sessions,
    }
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out_pt)
    print(f"[ok] Saved compact bundle ({out_pt.stat().st_size / 1e6:.2f} MB, {len(sessions)} sessions): {out_pt}", flush=True)
    for s in sessions:
        n_op = int(s["opto_frames"].numel()) if s["opto_frames"] is not None else 0
        print(
            f"  - {s['session_id']:16s} [{s['condition']}] mouse={s['mouse_id']:10s} | "
            f"T={s['num_frames']:5d} ({s['num_frames']/s['frame_rate']/60:4.1f}m) | "
            f"pupil={'Y' if s['pupil'] is not None else 'N'} paw={'Y' if s['paw_movement'] is not None else 'N'} | "
            f"opto={n_op:2d} rois={s['num_rois']:3d}",
            flush=True,
        )
    return bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Download & extract Duss et al. (2026) multimodal astrocyte dataset.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--chunk-mb", type=int, default=8)
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--keep-raw", action="store_true", help="Keep raw 2.88 GB .mat file after extraction.")
    args = parser.parse_args()

    mat_path = args.out_dir / MAT_FILENAME
    if not args.extract_only:
        mat_path = download_mat_resumable(args.out_dir, chunk_mb=args.chunk_mb, workers=args.workers)
    elif not mat_path.is_file():
        print(f"[error] Raw MAT not found: {mat_path}", file=sys.stderr)
        return 1

    compact_pt = args.out_dir / COMPACT_FILENAME
    extract_compact_bundle(mat_path, compact_pt)
    if not args.keep_raw and compact_pt.is_file():
        mat_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
