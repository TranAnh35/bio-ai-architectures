"""Task 11 — Fast AWS Open Data S3 PhysioNet Sleep-EDF Expanded (`sleep-edfx`) Cohort Fetcher.

Fetches the canonical Sleep-EDF-20 healthy cassette cohort (`SC400`..`SC419`, 20 independent subjects,
39 whole-night PSG + Hypnogram EDF/EDF+ pairs) from the official public AWS Open Data PhysioNet mirror
(`s3://physionet-open/sleep-edfx/1.0.0/sleep-cassette/`) using Python stdlib only over IPv4 HTTPS.

Writes a strictly subject-disjoint manifest (`data/sleep_edf/sleep_edf_manifest.csv`):
  - Train subjects: `SC400`..`SC413` (14 subjects, 27 whole nights; `SC413` has night 1 only)
  - Test subjects:  `SC414`..`SC419` (6 subjects, 12 whole nights)
  - `subject_overlap == 0` verified mechanically before writing the manifest.

Usage:
  python scripts/fetch_sleep_edf.py
  python scripts/fetch_sleep_edf.py --data-dir data/sleep_edf --n-subjects 20 --train-subjects 14 --workers 8
"""

from __future__ import annotations

import argparse
import csv
import http.client
import re
import socket
import ssl
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

S3_HOST = "s3.us-east-1.amazonaws.com"
S3_BUCKET_PATH = "/physionet-open/"
S3_CASSETTE_PREFIX = "sleep-edfx/1.0.0/sleep-cassette/"
USER_AGENT = "TDAN-Research/1.0"
PSG_RE = re.compile(r"^(SC4(\d{2})(\d))[A-Z0-9]{2}-PSG\.edf$")
HYP_RE = re.compile(r"^(SC4(\d{2})(\d))[A-Z0-9]{2}-Hypnogram\.edf$")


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


class _S3StreamFetcher:
    """Thread-local IPv4 HTTPS streaming fetcher for large Sleep-EDF `.edf` files."""

    def __init__(self, timeout: float = 60.0) -> None:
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

    def list_cassette_keys(self, max_keys: int = 400) -> List[Tuple[str, int]]:
        """List all `SC4*` keys and byte sizes under `sleep-edfx/1.0.0/sleep-cassette/`."""
        url_path = f"{S3_BUCKET_PATH}?list-type=2&prefix={S3_CASSETTE_PREFIX}SC4&max-keys={max_keys}"
        conn = self._get_conn()
        conn.request("GET", url_path, headers={"User-Agent": USER_AGENT, "Connection": "keep-alive"})
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            self._reset_conn()
            raise RuntimeError(f"S3 list failed with HTTP {resp.status}")
        root = ET.fromstring(body)
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        out: List[Tuple[str, int]] = []
        for elem in root.findall("s3:Contents", ns):
            key_el = elem.find("s3:Key", ns)
            size_el = elem.find("s3:Size", ns)
            if key_el is not None and size_el is not None and key_el.text and size_el.text:
                out.append((key_el.text, int(size_el.text)))
        return out

    def download_file(self, s3_key: str, dest: Path, expected_size: int = 0, retries: int = 5) -> Tuple[str, int]:
        if dest.is_file() and dest.stat().st_size > 0:
            if expected_size <= 0 or dest.stat().st_size == expected_size:
                return ("cached", dest.stat().st_size)

        url_path = S3_BUCKET_PATH + s3_key.lstrip("/")
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                conn = self._get_conn()
                conn.request("GET", url_path, headers={"User-Agent": USER_AGENT, "Connection": "keep-alive"})
                resp = conn.getresponse()
                if resp.status == 200:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    n_written = 0
                    with open(tmp, "wb") as f:
                        while True:
                            chunk = resp.read(262144)
                            if not chunk:
                                break
                            f.write(chunk)
                            n_written += len(chunk)
                    if expected_size > 0 and n_written != expected_size:
                        tmp.unlink(missing_ok=True)
                        raise RuntimeError(f"Incomplete download for {s3_key}: {n_written} != {expected_size}")
                    tmp.replace(dest)
                    return ("downloaded", n_written)
                _ = resp.read()
                self._reset_conn()
                if resp.status in (429, 500, 502, 503, 504):
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise RuntimeError(f"HTTP {resp.status} for {url_path}")
            except Exception as exc:
                last_err = exc
                self._reset_conn()
                time.sleep(0.8 * (attempt + 1))
        raise RuntimeError(f"Failed to fetch {s3_key} after {retries} retries: {last_err}")


def pair_sleep_edf_recordings(
    s3_items: List[Tuple[str, int]],
    n_subjects: int = 20,
    train_subjects: int = 14,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    """Pair PSG + Hypnogram EDF files for subjects `SC400..SC4{n_subjects-1:02d}` with strict subject split."""
    if train_subjects <= 0 or train_subjects >= n_subjects:
        raise ValueError(f"train_subjects ({train_subjects}) must be strictly inside (0, {n_subjects})")

    psg_by_night: Dict[str, Tuple[str, int, int, int]] = {}
    hyp_by_night: Dict[str, Tuple[str, int]] = {}

    for key, size in s3_items:
        fname = key.split("/")[-1]
        m_psg = PSG_RE.match(fname)
        if m_psg:
            night_key, sub_num, night_num = m_psg.group(1), int(m_psg.group(2)), int(m_psg.group(3))
            if sub_num < n_subjects:
                psg_by_night[night_key] = (key, size, sub_num, night_num)
            continue
        m_hyp = HYP_RE.match(fname)
        if m_hyp:
            night_key, sub_num = m_hyp.group(1), int(m_hyp.group(2))
            if sub_num < n_subjects:
                hyp_by_night[night_key] = (key, size)

    rows: List[Dict[str, str]] = []
    train_subs: set[str] = set()
    test_subs: set[str] = set()

    for night_key in sorted(psg_by_night.keys()):
        if night_key not in hyp_by_night:
            continue
        psg_key, psg_sz, sub_num, night_num = psg_by_night[night_key]
        hyp_key, hyp_sz = hyp_by_night[night_key]
        subject_id = f"SC4{sub_num:02d}"
        split = "train" if sub_num < train_subjects else "test"
        if split == "train":
            train_subs.add(subject_id)
        else:
            test_subs.add(subject_id)
        rows.append(
            {
                "split": split,
                "subject_id": subject_id,
                "night_id": night_key,
                "night_num": str(night_num),
                "psg_s3_key": psg_key,
                "psg_bytes": str(psg_sz),
                "hyp_s3_key": hyp_key,
                "hyp_bytes": str(hyp_sz),
                "psg_relpath": f"sleep-cassette/{psg_key.split('/')[-1]}",
                "hyp_relpath": f"sleep-cassette/{hyp_key.split('/')[-1]}",
            }
        )

    overlap = len(train_subs.intersection(test_subs))
    if overlap != 0:
        raise AssertionError(f"CRITICAL SUBJECT LEAKAGE in Sleep-EDF split: {overlap} shared subjects!")

    stats = {
        "n_nights": len(rows),
        "n_train_nights": sum(1 for r in rows if r["split"] == "train"),
        "n_test_nights": sum(1 for r in rows if r["split"] == "test"),
        "n_train_subjects": len(train_subs),
        "n_test_subjects": len(test_subs),
        "subject_overlap": overlap,
    }
    return rows, stats


def fetch_sleep_edf_cohort(
    data_dir: Path,
    manifest_name: str = "sleep_edf_manifest.csv",
    n_subjects: int = 20,
    train_subjects: int = 14,
    workers: int = 8,
) -> Dict[str, int]:
    """Download Sleep-EDF-20 PSG + Hypnogram EDF files from AWS S3 and write subject-disjoint manifest."""
    data_dir.mkdir(parents=True, exist_ok=True)
    fetcher = _S3StreamFetcher(timeout=90.0)
    s3_items = fetcher.list_cassette_keys(max_keys=400)
    rows, stats = pair_sleep_edf_recordings(s3_items, n_subjects=n_subjects, train_subjects=train_subjects)

    tasks: List[Tuple[str, Path, int]] = []
    for r in rows:
        tasks.append((r["psg_s3_key"], data_dir / r["psg_relpath"], int(r["psg_bytes"])))
        tasks.append((r["hyp_s3_key"], data_dir / r["hyp_relpath"], int(r["hyp_bytes"])))

    missing = [
        (key, dst, sz)
        for key, dst, sz in tasks
        if not (dst.is_file() and dst.stat().st_size == sz and sz > 0)
    ]
    total_mb = sum(sz for _, _, sz in missing) / 1e6
    print(
        f"[sleep-edf] Cohort={stats['n_nights']} nights ({stats['n_train_nights']} train / "
        f"{stats['n_test_nights']} test; subjects={stats['n_train_subjects']}/{stats['n_test_subjects']}, "
        f"overlap={stats['subject_overlap']})",
        flush=True,
    )
    print(
        f"[sleep-edf] Files total={len(tasks)}, cached={len(tasks) - len(missing)}, "
        f"missing={len(missing)} ({total_mb:.1f} MB)",
        flush=True,
    )

    t0 = time.perf_counter()
    downloaded = 0
    total_bytes = 0
    if missing:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(fetcher.download_file, key, dst, sz) for key, dst, sz in missing]
            for fut in as_completed(futs):
                status, nbytes = fut.result()
                total_bytes += nbytes
                if status == "downloaded":
                    downloaded += 1
                if downloaded % 10 == 0 or downloaded == len(missing):
                    dt = max(time.perf_counter() - t0, 1e-6)
                    rate = (total_bytes / 1e6) / dt
                    print(
                        f"[sleep-edf] Progress {downloaded}/{len(missing)} "
                        f"({total_bytes / 1e6:.1f} MB in {dt:.1f}s, {rate:.2f} MB/s)",
                        flush=True,
                    )

    manifest_path = data_dir / manifest_name
    fields = ["split", "subject_id", "night_id", "night_num", "psg_relpath", "hyp_relpath", "psg_bytes", "hyp_bytes"]
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fields})

    elapsed = time.perf_counter() - t0
    print(
        f"[sleep-edf] Done! Manifest written to {manifest_path} "
        f"(downloaded={downloaded}, {total_bytes / 1e6:.1f} MB in {elapsed:.1f}s)",
        flush=True,
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Sleep-EDF Expanded (sleep-edfx) cohort via AWS S3")
    parser.add_argument("--data-dir", type=Path, default=Path("data/sleep_edf"))
    parser.add_argument("--manifest-name", type=str, default="sleep_edf_manifest.csv")
    parser.add_argument("--n-subjects", type=int, default=20)
    parser.add_argument("--train-subjects", type=int, default=14)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    fetch_sleep_edf_cohort(
        data_dir=args.data_dir,
        manifest_name=args.manifest_name,
        n_subjects=args.n_subjects,
        train_subjects=args.train_subjects,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
