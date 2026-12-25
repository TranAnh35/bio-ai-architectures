"""Task 10 — Fast AWS Open Data S3 PhysioNet PTB-XL v1.0.3 Scaled Single-Label Cohort Fetcher (`scripts/fetch_ptbxl_scaled.py`).

Builds the maximum class-balanced, strictly single-label, strictly patient-disjoint 5-superclass
cohort from official PhysioNet PTB-XL v1.0.3 (`strat_fold 1-8` train, `strat_fold 9-10` test):
  - Strictly excludes ALL multi-superclass records (even secondary SCP codes with likelihood 0.0)
    so labels are 100% mutually exclusive across `("NORM", "MI", "STTC", "CD", "HYP")`, matching the
    open probability simplex `sum_c p_c < 1` of `QuadraticDivisiveSoftWTA`.
  - Uses ALL `415` single-label `HYP` train records + `120` `HYP` test records in PTB-XL v1.0.3 and
    uniformly samples `415` train / `120` test per remaining superclass (`seed=2026`), yielding
    `2,675` records (`2,075` train + `600` test, `patient_overlap == 0`).
  - Downloads missing 100 Hz WFDB `.hea` + `.dat` files from the official public AWS Open Data
    PhysioNet mirror (`s3://physionet-open/ptb-xl/1.0.3/`) over IPv4 HTTPS keep-alive worker pools
    (Python stdlib only, zero third-party deps) and writes `data/ptbxl/scaled_cohort_manifest.csv`
    without modifying the Task 5 600-record `cohort_manifest.csv`.

Usage:
  python scripts/fetch_ptbxl_scaled.py
  python scripts/fetch_ptbxl_scaled.py --data-dir data/ptbxl --workers 32
"""

from __future__ import annotations

import argparse
import ast
import csv
import http.client
import random
import socket
import ssl
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

S3_HOST = "s3.us-east-1.amazonaws.com"
S3_PREFIX = "/physionet-open/ptb-xl/1.0.3/"
PTBXL_CLASSES: Tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
USER_AGENT = "TDAN-Research/1.0"


def _load_diagnostic_map(scp_path: Path) -> Dict[str, str]:
    scp_map: Dict[str, str] = {}
    with open(scp_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("diagnostic") == "1.0":
                cls = row.get("diagnostic_class", "").strip()
                code = row.get("", "").strip()
                if code and cls in PTBXL_CLASSES:
                    scp_map[code] = cls
    return scp_map


def build_scaled_manifest_rows(
    data_dir: Path,
    train_per_class: int = 415,
    test_per_class: int = 120,
    seed: int = 2026,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    """Select strictly single-label, strictly patient-disjoint balanced PTB-XL cohort rows."""
    db_path = data_dir / "ptbxl_database.csv"
    scp_path = data_dir / "scp_statements.csv"
    if not db_path.is_file() or not scp_path.is_file():
        raise FileNotFoundError(
            f"PTB-XL metadata CSVs missing in {data_dir} (expected ptbxl_database.csv and scp_statements.csv)."
        )

    scp_map = _load_diagnostic_map(scp_path)
    buckets: Dict[Tuple[str, str], List[Dict[str, str]]] = {
        (split, cls): [] for split in ("train", "test") for cls in PTBXL_CLASSES
    }

    with open(db_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            codes = ast.literal_eval(row["scp_codes"])
            superclasses = sorted({scp_map[k] for k in codes if k in scp_map})
            if len(superclasses) != 1:
                continue
            cls = superclasses[0]
            fold = int(row["strat_fold"])
            split = "train" if fold <= 8 else "test"
            buckets[(split, cls)].append(
                {
                    "split": split,
                    "superclass": cls,
                    "ecg_id": row["ecg_id"].strip(),
                    "patient_id": row["patient_id"].strip(),
                    "strat_fold": str(fold),
                    "filename_lr": row["filename_lr"].strip(),
                }
            )

    rng = random.Random(seed)
    selected: List[Dict[str, str]] = []
    train_pids: set[str] = set()
    test_pids: set[str] = set()

    for split, quota in (("train", train_per_class), ("test", test_per_class)):
        for cls in PTBXL_CLASSES:
            pool = buckets[(split, cls)]
            if len(pool) < quota:
                raise ValueError(
                    f"Requested {quota} single-label records for ({split}, {cls}), but only {len(pool)} exist."
                )
            pool_copy = list(pool)
            rng.shuffle(pool_copy)
            chosen = sorted(pool_copy[:quota], key=lambda r: int(r["ecg_id"]))
            selected.extend(chosen)
            for item in chosen:
                if split == "train":
                    train_pids.add(item["patient_id"])
                else:
                    test_pids.add(item["patient_id"])

    overlap = len(train_pids.intersection(test_pids))
    if overlap != 0:
        raise AssertionError(f"CRITICAL PATIENT LEAKAGE in PTB-XL strat_fold split: {overlap} shared patients!")

    stats = {
        "n_total": len(selected),
        "n_train": sum(1 for r in selected if r["split"] == "train"),
        "n_test": sum(1 for r in selected if r["split"] == "test"),
        "n_train_patients": len(train_pids),
        "n_test_patients": len(test_pids),
        "patient_overlap": overlap,
    }
    return selected, stats


class _IPv4HTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection forced to IPv4 so Windows never stalls on unreachable IPv6 endpoints."""

    def connect(self) -> None:
        raw_sock = None
        last_err: Exception | None = None
        for res in socket.getaddrinfo(self.host, self.port, socket.AF_INET, socket.SOCK_STREAM):
            af, socktype, proto, _, sa = res
            try:
                raw_sock = socket.socket(af, socktype, proto)
                raw_sock.settimeout(self.timeout)
                raw_sock.connect(sa)
                break
            except OSError as exc:
                last_err = exc
                if raw_sock is not None:
                    raw_sock.close()
                    raw_sock = None
        if raw_sock is None:
            raise OSError(f"IPv4 connect failed for {self.host}:{self.port}: {last_err}")
        self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)


class _S3KeepAliveFetcher:
    """Thread-local IPv4 HTTPS keep-alive fetcher for public AWS Open Data PhysioNet S3."""

    def __init__(self, timeout: float = 20.0) -> None:
        self.timeout = float(timeout)
        self._tls = threading.local()
        self._ssl_ctx = ssl.create_default_context()

    def _get_conn(self) -> _IPv4HTTPSConnection:
        conn = getattr(self._tls, "conn", None)
        if conn is None:
            conn = _IPv4HTTPSConnection(S3_HOST, 443, timeout=self.timeout, context=self._ssl_ctx)
            self._tls.conn = conn
        return conn

    def _reset_conn(self) -> None:
        conn = getattr(self._tls, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._tls.conn = None

    def download_file(self, rel_path: str, dest: Path, retries: int = 5) -> Tuple[str, int]:
        if dest.is_file() and dest.stat().st_size > 0:
            return ("cached", dest.stat().st_size)

        url_path = S3_PREFIX + rel_path.lstrip("/")
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                conn = self._get_conn()
                conn.request(
                    "GET",
                    url_path,
                    headers={"User-Agent": USER_AGENT, "Connection": "keep-alive"},
                )
                resp = conn.getresponse()
                body = resp.read()
                if resp.status == 200 and len(body) > 0:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    tmp.write_bytes(body)
                    tmp.replace(dest)
                    return ("downloaded", len(body))
                self._reset_conn()
                if resp.status in (429, 500, 502, 503, 504):
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise RuntimeError(f"HTTP {resp.status} for {url_path}")
            except Exception as exc:
                last_err = exc
                self._reset_conn()
                time.sleep(0.4 * (attempt + 1))
        raise RuntimeError(f"Failed to fetch {rel_path} after {retries} retries: {last_err}")


def fetch_scaled_ptbxl_cohort(
    data_dir: Path,
    manifest_name: str = "scaled_cohort_manifest.csv",
    train_per_class: int = 415,
    test_per_class: int = 120,
    seed: int = 2026,
    workers: int = 32,
) -> Dict[str, int]:
    """Build manifest and download all missing `.hea`/`.dat` waveforms from AWS Open Data S3."""
    data_dir.mkdir(parents=True, exist_ok=True)
    # Auto-fetch PTB-XL metadata CSVs on fresh clones
    meta_fetcher = _S3KeepAliveFetcher(timeout=30.0)
    for meta_file in ("ptbxl_database.csv", "scp_statements.csv"):
        meta_dst = data_dir / meta_file
        if not (meta_dst.is_file() and meta_dst.stat().st_size > 0):
            print(f"[ptbxl-scaled] Downloading missing metadata {meta_file} from S3...", flush=True)
            meta_fetcher.download_file(meta_file, meta_dst)

    rows, stats = build_scaled_manifest_rows(
        data_dir=data_dir,
        train_per_class=train_per_class,
        test_per_class=test_per_class,
        seed=seed,
    )

    tasks: List[Tuple[str, Path]] = []
    for r in rows:
        base = r["filename_lr"]
        for ext in (".hea", ".dat"):
            rel = base + ext
            tasks.append((rel, data_dir / rel))

    missing = [(rel, dst) for rel, dst in tasks if not (dst.is_file() and dst.stat().st_size > 0)]
    print(
        f"[ptbxl-scaled] Cohort={stats['n_total']} ({stats['n_train']} train / {stats['n_test']} test, "
        f"patients={stats['n_train_patients']}/{stats['n_test_patients']}, overlap={stats['patient_overlap']})",
        flush=True,
    )
    print(
        f"[ptbxl-scaled] Files total={len(tasks)}, cached={len(tasks) - len(missing)}, missing={len(missing)}",
        flush=True,
    )

    t0 = time.perf_counter()
    downloaded = 0
    total_bytes = 0
    if missing:
        fetcher = _S3KeepAliveFetcher(timeout=20.0)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(fetcher.download_file, rel, dst) for rel, dst in missing]
            for idx, fut in enumerate(as_completed(futs), start=1):
                status, n_bytes = fut.result()
                if status == "downloaded":
                    downloaded += 1
                    total_bytes += n_bytes
                if idx % 500 == 0 or idx == len(missing):
                    dt = max(1e-3, time.perf_counter() - t0)
                    mb_s = (total_bytes / (1024.0 * 1024.0)) / dt
                    print(
                        f"  progress {idx}/{len(missing)} ({100.0 * idx / len(missing):.1f}%) | "
                        f"{total_bytes / (1024.0 * 1024.0):.1f} MB | {mb_s:.2f} MB/s",
                        flush=True,
                    )

    for _, dst in tasks:
        if not dst.is_file() or dst.stat().st_size == 0:
            raise FileNotFoundError(f"Post-download verification failed: missing {dst}")

    manifest_path = data_dir / manifest_name
    fieldnames = ["split", "superclass", "ecg_id", "patient_id", "strat_fold", "filename_lr"]
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    dt_tot = time.perf_counter() - t0
    print(
        f"[ptbxl-scaled] Done! Wrote {manifest_path} ({len(rows)} rows) in {dt_tot:.1f}s "
        f"(downloaded {downloaded} files, {total_bytes / (1024.0 * 1024.0):.2f} MB).",
        flush=True,
    )
    stats["downloaded_files"] = downloaded
    return stats


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch scaled strictly single-label PTB-XL v1.0.3 cohort.")
    parser.add_argument("--data-dir", default="data/ptbxl", help="Target PTB-XL directory")
    parser.add_argument("--manifest-name", default="scaled_cohort_manifest.csv", help="Output manifest filename")
    parser.add_argument("--train-per-class", type=int, default=415, help="Single-label train records per class")
    parser.add_argument("--test-per-class", type=int, default=120, help="Single-label test records per class")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic uniform sampling seed")
    parser.add_argument("--workers", type=int, default=32, help="Concurrent IPv4 HTTPS keep-alive S3 workers")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    fetch_scaled_ptbxl_cohort(
        data_dir=repo_root / args.data_dir,
        manifest_name=args.manifest_name,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
        seed=args.seed,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
