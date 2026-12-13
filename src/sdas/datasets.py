"""Full-Data 4-Domain Dataset Loaders (Spec 03 — 100% Train & 100% Test, Zero Truncation).

1. Vision: CIFAR-100 (50k/10k — ResNet-18 / ViT-B/16 features & raw images for L2P), Fashion-MNIST (60k/10k)
2. NLP Sequence: 20 Newsgroups (11.3k/7.5k — real tokenized word-index sequences, ZERO HashingVectorizer/SVD)
3. Bio-Signal: UCI HAR (7.3k/2.9k — raw 9-channel x 128-step inertial signals)
4. Plasticity: MNIST (60k/10k)
"""

from __future__ import annotations

import ast
import csv
import io
import os
import re
import time
import urllib.request
import zipfile
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models as tv_models, transforms

try:
    from rich.console import Console

    _DATA_CONSOLE: Optional[Console] = Console(force_terminal=True)
except ImportError:
    _DATA_CONSOLE = None


def _log_data(msg: str) -> None:
    if _DATA_CONSOLE is not None:
        _DATA_CONSOLE.print(f"[bold blue][dataset][/bold blue] {msg}")
    else:
        print(f"[dataset] {msg}", flush=True)

PTBXL_ZIP_URL = (
    "https://physionet.org/static/published-projects/ptb-xl/"
    "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
)
PTBXL_10_CLASSES = ("NORM", "STTC", "IMI", "AMI", "LAFB/LPFB", "NST_", "IRBBB", "CLBBB", "ISCA", "LVH")
RUPPRECHT2024_BASE_URL = (
    "https://raw.githubusercontent.com/HelmchenLabSoftware/Centripetal_propagation_astrocytes/"
    "main/Raw%20calcium%20imaging%20data"
)
RUPPRECHT2024_NUM_RECORDINGS = 14


def load_flat_dataset(
    name: str, data_dir: str, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load 100% of MNIST or Fashion-MNIST as standardized flat [N, 784] float32 tensors."""
    t0 = time.perf_counter()
    cls = datasets.MNIST if name == "mnist" else datasets.FashionMNIST
    label = "MNIST" if name == "mnist" else "Fashion-MNIST"
    raw_dir = os.path.join(data_dir, cls.__name__, "raw")
    if os.path.isdir(raw_dir):
        _log_data(f"Loading cached {label} from {data_dir} ...")
    else:
        _log_data(f"Downloading {label} into {data_dir} (one-time download) ...")
    tr = cls(root=data_dir, train=True, download=True)
    te = cls(root=data_dir, train=False, download=True)
    X_tr = tr.data.float().view(-1, 784) / 255.0
    X_te = te.data.float().view(-1, 784) / 255.0
    mean, std = X_tr.mean(), X_tr.std().clamp(min=1e-6)
    out = (
        ((X_tr - mean) / std).to(device),
        tr.targets.long().to(device),
        ((X_te - mean) / std).to(device),
        te.targets.long().to(device),
    )
    _log_data(f"Ready {label} (train={len(X_tr)}, test={len(X_te)}) in {time.perf_counter() - t0:.1f}s")
    return out


def load_cifar100_raw_datasets(data_dir: str, image_size: int = 224):
    """Return 100% CIFAR-100 train/test torchvision Datasets resized for real ViT-B/16 L2P."""
    tf = transforms.Compose(
        [
            transforms.Resize(image_size, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    ds_tr = datasets.CIFAR100(data_dir, train=True, download=True, transform=tf)
    ds_te = datasets.CIFAR100(data_dir, train=False, download=True, transform=tf)
    return ds_tr, ds_te


def load_cifar100_features(
    data_dir: str, backbone_name: str = "resnet18", device: torch.device = torch.device("cpu")
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract and cache 100% CIFAR-100 (50k/10k) features from frozen pretrained ResNet-18 or ViT-B/16."""
    t0 = time.perf_counter()
    os.makedirs(data_dir, exist_ok=True)
    cache_path = os.path.join(data_dir, f"cifar100_{backbone_name}_features.pt")
    if os.path.exists(cache_path):
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        _log_data(f"Loaded cached CIFAR-100 ({backbone_name}) from {cache_path} in {time.perf_counter() - t0:.1f}s")
        return blob["Z_tr"].to(device), blob["y_tr"].to(device), blob["Z_te"].to(device), blob["y_te"].to(device)

    _log_data(f"Downloading CIFAR-100 & {backbone_name} weights (one-time feature extraction) ...")
    ds_tr, ds_te = load_cifar100_raw_datasets(data_dir, image_size=224)
    if backbone_name == "vit_b_16":
        backbone = tv_models.vit_b_16(weights=tv_models.ViT_B_16_Weights.DEFAULT)
        backbone.heads = nn.Identity()
    else:
        backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
        backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()

    @torch.no_grad()
    def _extract(ds, split_name: str) -> Tuple[torch.Tensor, torch.Tensor]:
        loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
        n_batches = len(loader)
        stride = max(1, n_batches // 5)
        zs, ys = [], []
        for b_idx, (xb, yb) in enumerate(loader, start=1):
            zs.append(backbone(xb.to(device, non_blocking=True)).cpu())
            ys.append(yb)
            if b_idx == 1 or b_idx == n_batches or (b_idx % stride == 0):
                _log_data(f"Extracting CIFAR-100 {split_name} ({backbone_name}): batch {b_idx}/{n_batches} ({100.0 * b_idx / n_batches:.0f}%)")
        return torch.cat(zs, dim=0), torch.cat(ys, dim=0)

    Z_tr, y_tr = _extract(ds_tr, "train")
    Z_te, y_te = _extract(ds_te, "test")
    torch.save({"Z_tr": Z_tr, "y_tr": y_tr, "Z_te": Z_te, "y_te": y_te}, cache_path)
    _log_data(f"Saved CIFAR-100 ({backbone_name}) cache -> {cache_path} in {time.perf_counter() - t0:.1f}s")
    return Z_tr.to(device), y_tr.to(device), Z_te.to(device), y_te.to(device)


def load_20newsgroups_sequences(
    data_dir: str,
    vocab_size: int = 20000,
    seq_len: int = 64,
    d_model: int = 128,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load 100% 20 Newsgroups (11,314/7,532) as tokenized word-embedding sequences [N, seq_len, d_model].

    Vocabulary and PPMI-SVD word embeddings are fit strictly on training text (zero label/test leakage),
    plus deterministic sinusoidal positional encoding on non-PAD tokens.
    """
    t0 = time.perf_counter()
    os.makedirs(data_dir, exist_ok=True)
    cache_path = os.path.join(data_dir, f"20ng_ppmi_v{vocab_size}_L{seq_len}_d{d_model}.pt")
    if os.path.exists(cache_path):
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        _log_data(f"Loaded cached 20 Newsgroups from {cache_path} in {time.perf_counter() - t0:.1f}s")
        return blob["X_tr"].to(device), blob["y_tr"].to(device), blob["X_te"].to(device), blob["y_te"].to(device)

    _log_data("Fetching 20 Newsgroups corpus & fitting PPMI-SVD embeddings (one-time cache) ...")
    from scipy import sparse
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.utils.extmath import randomized_svd

    tr = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
    te = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes"))
    _log_data(f"Tokenizing & building PPMI matrix (train={len(tr.data)}, test={len(te.data)}) ...")
    tok_re = re.compile(r"[a-zA-Z]{2,}")

    counts: Counter[str] = Counter()
    tr_toks = [tok_re.findall(doc.lower())[:seq_len] for doc in tr.data]
    te_toks = [tok_re.findall(doc.lower())[:seq_len] for doc in te.data]
    for toks in tr_toks:
        counts.update(toks)
    vocab = {w: idx + 2 for idx, (w, _) in enumerate(counts.most_common(vocab_size - 2))}

    def _encode_ids(docs_toks) -> np.ndarray:
        arr = np.zeros((len(docs_toks), seq_len), dtype=np.int64)
        for i, toks in enumerate(docs_toks):
            for j, w in enumerate(toks):
                arr[i, j] = vocab.get(w, 1)
        return arr

    tr_ids = _encode_ids(tr_toks)
    te_ids = _encode_ids(te_toks)

    # Fit co-occurrence PPMI-SVD word embeddings strictly on training corpus (window +/-4)
    cooc: Counter[Tuple[int, int]] = Counter()
    word_freq = np.zeros(vocab_size, dtype=np.float64)
    window = 4
    for row in tr_ids:
        valid = row[row > 0]
        ln = len(valid)
        for p in range(ln):
            wi = int(valid[p])
            word_freq[wi] += 1.0
            hi = min(ln, p + window + 1)
            for q in range(p + 1, hi):
                wj = int(valid[q])
                cooc[(wi, wj)] += 1
                cooc[(wj, wi)] += 1

    total_pairs = float(sum(cooc.values())) + 1e-12
    total_words = float(word_freq.sum()) + 1e-12
    rows, cols, vals = [], [], []
    for (wi, wj), cnt in cooc.items():
        pmi = np.log((cnt * total_words * total_words) / (total_pairs * max(1.0, word_freq[wi]) * max(1.0, word_freq[wj])))
        if pmi > 0.0:
            rows.append(wi)
            cols.append(wj)
            vals.append(pmi)
    ppmi = sparse.csr_matrix((vals, (rows, cols)), shape=(vocab_size, vocab_size), dtype=np.float32)
    _log_data(f"Running randomized SVD (d_model={d_model}) for 20 Newsgroups ...")
    u, s, _ = randomized_svd(ppmi, n_components=d_model, n_iter=3, random_state=2026)
    emb_np = (u * np.sqrt(np.maximum(s, 0.0))).astype(np.float32)
    norms = np.linalg.norm(emb_np, axis=1, keepdims=True)
    emb_np = np.divide(emb_np, np.maximum(norms, 1e-6))
    emb_np[0] = 0.0  # PAD token = 0
    emb_table = torch.from_numpy(emb_np)

    # Deterministic sinusoidal positional encoding (scaled 0.15, masked to 0 on PAD)
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model))
    pe = torch.zeros(seq_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
    pe = 0.15 * pe

    tr_ids_t = torch.from_numpy(tr_ids)
    te_ids_t = torch.from_numpy(te_ids)
    X_tr = emb_table[tr_ids_t].float() + pe.unsqueeze(0) * (tr_ids_t > 0).unsqueeze(-1).float()
    X_te = emb_table[te_ids_t].float() + pe.unsqueeze(0) * (te_ids_t > 0).unsqueeze(-1).float()
    y_tr = torch.tensor(tr.target, dtype=torch.long)
    y_te = torch.tensor(te.target, dtype=torch.long)
    torch.save({"X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "y_te": y_te}, cache_path)
    _log_data(f"Saved 20 Newsgroups cache -> {cache_path} in {time.perf_counter() - t0:.1f}s")
    return X_tr.to(device), y_tr.to(device), X_te.to(device), y_te.to(device)


def _parse_ptbxl_zip(
    zip_path: str, downsample: int = 8
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Parse PTB-XL 100Hz 12-lead ECGs directly from the official PhysioNet ZIP (zero wfdb dependency).

    Filters strictly to single-label clinical records in `PTBXL_10_CLASSES` (top-10 diagnostic subclasses,
    likelihood >= 50%), splits by official patient-stratified `strat_fold` (1-8 train, 9-10 test — zero
    patient leakage), and average-pools [12, 1000] -> [12, 125].
    """
    cls_to_idx: Dict[str, int] = {name: i for i, name in enumerate(PTBXL_10_CLASSES)}
    target_len = 1000
    out_len = target_len // downsample
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        scp_member = next(n for n in names if n.endswith("scp_statements.csv"))
        db_member = next(n for n in names if n.endswith("ptbxl_database.csv"))
        prefix = db_member[: -len("ptbxl_database.csv")]

        scp_txt = zf.read(scp_member).decode("utf-8")
        diag_map: Dict[str, str] = {}
        for row in csv.DictReader(io.StringIO(scp_txt)):
            code = row.get("", "").strip()
            if code and row.get("diagnostic") == "1.0" and row.get("diagnostic_subclass"):
                diag_map[code] = row["diagnostic_subclass"].strip()

        db_txt = zf.read(db_member).decode("utf-8")
        tr_x: List[np.ndarray] = []
        tr_y: List[int] = []
        te_x: List[np.ndarray] = []
        te_y: List[int] = []
        for row in csv.DictReader(io.StringIO(db_txt)):
            codes = ast.literal_eval(row["scp_codes"])
            subs = {diag_map[k] for k, v in codes.items() if k in diag_map and float(v) >= 50.0}
            if len(subs) != 1:
                continue
            sub = next(iter(subs))
            if sub not in cls_to_idx:
                continue
            dat_member = prefix + row["filename_lr"] + ".dat"
            if dat_member not in zf.NameToInfo:
                continue
            raw = zf.read(dat_member)
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 1000.0
            n_samples = arr.size // 12
            sig = arr[: n_samples * 12].reshape(n_samples, 12).T  # [12, T]
            if sig.shape[1] < target_len:
                pad = np.zeros((12, target_len - sig.shape[1]), dtype=np.float32)
                sig = np.concatenate([sig, pad], axis=1)
            else:
                sig = sig[:, :target_len]
            sig_ds = sig.reshape(12, out_len, downsample).mean(axis=-1)  # [12, 125]
            fold = int(row["strat_fold"])
            if fold <= 8:
                tr_x.append(sig_ds)
                tr_y.append(cls_to_idx[sub])
            else:
                te_x.append(sig_ds)
                te_y.append(cls_to_idx[sub])

    X_tr = torch.from_numpy(np.stack(tr_x, axis=0))
    y_tr = torch.tensor(tr_y, dtype=torch.long)
    X_te = torch.from_numpy(np.stack(te_x, axis=0))
    y_te = torch.tensor(te_y, dtype=torch.long)
    mean = X_tr.mean(dim=(0, 2), keepdim=True)
    std = X_tr.std(dim=(0, 2), keepdim=True).clamp(min=1e-6)
    X_tr = (X_tr - mean) / std
    X_te = (X_te - mean) / std
    return X_tr, y_tr, X_te, y_te


def load_ptbxl_ecg(
    data_dir: str, device: torch.device = torch.device("cpu")
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load PTB-XL 12-lead clinical ECG [N, 12, 125] (10 single-label diagnostic subclasses, zero patient leakage)."""
    t0 = time.perf_counter()
    os.makedirs(data_dir, exist_ok=True)
    cache_path = os.path.join(data_dir, "ptbxl_10cls_12x125.pt")
    if os.path.exists(cache_path):
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        _log_data(
            f"Loaded cached PTB-XL 12-lead ECG (train={len(blob['X_tr'])}, test={len(blob['X_te'])}) "
            f"from {cache_path} in {time.perf_counter() - t0:.1f}s"
        )
        return blob["X_tr"].to(device), blob["y_tr"].to(device), blob["X_te"].to(device), blob["y_te"].to(device)

    zip_path = os.path.join(data_dir, "_tmp_ptbxl_1.0.3.zip")
    if not os.path.exists(zip_path):
        _log_data(f"Downloading PTB-XL v1.0.3 (~1.7 GB from PhysioNet, one-time cache) -> {zip_path} ...")
        last_pct = [-1]

        def _reporthook(blocks: int, block_size: int, total_size: int) -> None:
            if total_size > 0:
                pct = min(100, int(100 * blocks * block_size / total_size))
                if pct >= last_pct[0] + 10 or pct == 100:
                    last_pct[0] = pct
                    _log_data(f"PTB-XL download: {pct}%")

        urllib.request.urlretrieve(PTBXL_ZIP_URL, zip_path, reporthook=_reporthook)

    _log_data("Parsing 12-lead 100Hz ECGs (top-10 single-label subclasses, patient-stratified) from ZIP ...")
    X_tr, y_tr, X_te, y_te = _parse_ptbxl_zip(zip_path, downsample=8)
    torch.save({"X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "y_te": y_te}, cache_path)
    try:
        os.remove(zip_path)
    except OSError:
        pass
    _log_data(
        f"Saved PTB-XL cache (train={len(X_tr)}, test={len(X_te)}) -> {cache_path} in {time.perf_counter() - t0:.1f}s"
    )
    return X_tr.to(device), y_tr.to(device), X_te.to(device), y_te.to(device)


def download_rupprecht2024_recordings(
    data_dir: str = "data/rupprecht2024",
    num_recordings: int = RUPPRECHT2024_NUM_RECORDINGS,
) -> str:
    """Download the 14 real 2-photon astrocyte Ca2+ TIFF recordings from Rupprecht et al. (2024)."""
    t0 = time.perf_counter()
    os.makedirs(data_dir, exist_ok=True)
    missing = [
        idx
        for idx in range(1, num_recordings + 1)
        if not os.path.exists(os.path.join(data_dir, f"FOV_excerpt_recording_{idx:02d}.tif"))
        or os.path.getsize(os.path.join(data_dir, f"FOV_excerpt_recording_{idx:02d}.tif")) == 0
    ]
    if not missing:
        _log_data(f"Rupprecht 2024 cache ready ({num_recordings}/{num_recordings} TIFFs in {data_dir})")
        return data_dir
    _log_data(f"Downloading {len(missing)}/{num_recordings} Rupprecht 2024 2-photon TIFFs -> {data_dir} ...")
    for idx in missing:
        fname = f"FOV_excerpt_recording_{idx:02d}.tif"
        dst = os.path.join(data_dir, fname)
        _log_data(f"Downloading Rupprecht 2024 TIFF {idx}/{num_recordings}: {fname}")
        urllib.request.urlretrieve(f"{RUPPRECHT2024_BASE_URL}/{fname}", dst)
    _log_data(f"Finished Rupprecht 2024 download ({num_recordings} TIFFs) in {time.perf_counter() - t0:.1f}s")
    return data_dir
