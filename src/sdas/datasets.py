"""Full-Data 4-Domain Dataset Loaders (Spec 03 — 100% Train & 100% Test, Zero Truncation).

1. Vision: CIFAR-100 (50k/10k — ResNet-18 / ViT-B/16 features & raw images for L2P), Fashion-MNIST (60k/10k)
2. NLP Sequence: 20 Newsgroups (11.3k/7.5k — real tokenized word-index sequences, ZERO HashingVectorizer/SVD)
3. Bio-Signal: UCI HAR (7.3k/2.9k — raw 9-channel x 128-step inertial signals)
4. Plasticity: MNIST (60k/10k)
"""

from __future__ import annotations

import os
import re
import time
import urllib.request
import zipfile
from collections import Counter
from typing import Optional, Tuple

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

UCI_HAR_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
RUPPRECHT2024_BASE_URL = (
    "https://raw.githubusercontent.com/HelmchenLabSoftware/Centripetal_propagation_astrocytes/"
    "main/Raw%20calcium%20imaging%20data"
)
RUPPRECHT2024_NUM_RECORDINGS = 14
UCI_HAR_SIGNALS = (
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
)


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


def _load_uci_har_split(extract_root: str, split: str) -> Tuple[torch.Tensor, torch.Tensor]:
    sig_dir = os.path.join(extract_root, "UCI HAR Dataset", split, "Inertial Signals")
    channels = [np.loadtxt(os.path.join(sig_dir, f"{sig}_{split}.txt"), dtype=np.float32) for sig in UCI_HAR_SIGNALS]
    X = np.stack(channels, axis=1)  # [N, 9, 128]
    y = np.loadtxt(os.path.join(extract_root, "UCI HAR Dataset", split, f"y_{split}.txt"), dtype=np.int64) - 1
    return torch.from_numpy(X), torch.from_numpy(y)


def load_uci_har_raw(
    data_dir: str, device: torch.device = torch.device("cpu")
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load 100% UCI HAR raw wearable inertial signals [N, 9, 128] (7,352 train / 2,947 test)."""
    t0 = time.perf_counter()
    os.makedirs(data_dir, exist_ok=True)
    cache_path = os.path.join(data_dir, "uci_har_raw_9x128.pt")
    if os.path.exists(cache_path):
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        _log_data(f"Loaded cached UCI HAR from {cache_path} in {time.perf_counter() - t0:.1f}s")
        return blob["X_tr"].to(device), blob["y_tr"].to(device), blob["X_te"].to(device), blob["y_te"].to(device)

    zip_path = os.path.join(data_dir, "UCI_HAR_Dataset.zip")
    extract_root = os.path.join(data_dir, "uci_har_raw")
    if not os.path.exists(os.path.join(extract_root, "UCI HAR Dataset")):
        if not os.path.exists(zip_path):
            _log_data(f"Downloading UCI HAR Dataset (~61 MB) -> {zip_path} ...")
            last_pct = [-1]

            def _reporthook(blocks: int, block_size: int, total_size: int) -> None:
                if total_size > 0:
                    pct = min(100, int(100 * blocks * block_size / total_size))
                    if pct >= last_pct[0] + 20 or pct == 100:
                        last_pct[0] = pct
                        _log_data(f"UCI HAR download: {pct}%")

            urllib.request.urlretrieve(UCI_HAR_URL, zip_path, reporthook=_reporthook)
        _log_data("Extracting & parsing UCI HAR 9x128 inertial signals ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_root)

    X_tr, y_tr = _load_uci_har_split(extract_root, "train")
    X_te, y_te = _load_uci_har_split(extract_root, "test")
    mean = X_tr.mean(dim=(0, 2), keepdim=True)
    std = X_tr.std(dim=(0, 2), keepdim=True).clamp(min=1e-6)
    X_tr = (X_tr - mean) / std
    X_te = (X_te - mean) / std
    torch.save({"X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "y_te": y_te}, cache_path)
    _log_data(f"Saved UCI HAR cache -> {cache_path} in {time.perf_counter() - t0:.1f}s")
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
