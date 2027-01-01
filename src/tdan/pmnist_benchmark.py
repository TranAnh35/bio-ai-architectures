"""Non-Biological Stress-Test Dataset Loader: Permuted Row-Sequential MNIST (`T=28, D=28`, 10 classes).

Deterministic 784-pixel permutation with strict train-only z-score normalization for Tier 2
frozen boundary evaluation of `TripartiteRecurrentNet` and parameter-matched baselines.

Strictly adheres to the TDAN ML Blacklist (zero AdamW/ReLU/LayerNorm/softmax/cross_entropy/
.backward()/.item()/.tolist()/.cpu()/.numpy()/.data).
"""

from __future__ import annotations

import gzip
import os
import struct
import urllib.request
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

MNIST_MIRRORS: Tuple[str, ...] = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)
MNIST_FILES: Dict[str, str] = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


@dataclass
class PMNISTDataset:
    """Train/Val/Test split of Permuted Row-Sequential MNIST (`[N, 28, 28]`)."""

    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    perm_seed: int
    n_classes: int = 10


def _download_mnist_file(filename: str, dest_dir: str) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    dest_path = os.path.join(dest_dir, filename)
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1000:
        return dest_path
    last_err: Optional[Exception] = None
    for base in MNIST_MIRRORS:
        url = base + filename
        try:
            urllib.request.urlretrieve(url, dest_path)
            if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1000:
                return dest_path
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {filename} from MNIST mirrors: {last_err}")


def _read_idx_images(gz_path: str) -> torch.Tensor:
    with gzip.open(gz_path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid IDX image magic {magic} in {gz_path}")
        buf = f.read()
    arr = torch.frombuffer(bytearray(buf), dtype=torch.uint8).reshape(num, rows * cols)
    return arr.to(dtype=torch.float32) / 255.0


def _read_idx_labels(gz_path: str) -> torch.Tensor:
    with gzip.open(gz_path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid IDX label magic {magic} in {gz_path}")
        buf = f.read()
    return torch.frombuffer(bytearray(buf), dtype=torch.uint8).to(dtype=torch.long)[:num]


def build_permuted_row_mnist(
    train_images: torch.Tensor,
    train_labels: torch.Tensor,
    test_images: torch.Tensor,
    test_labels: torch.Tensor,
    val_fraction: float = 1.0 / 6.0,
    perm_seed: int = 202604,
    split_seed: int = 202605,
) -> PMNISTDataset:
    """Create deterministic Permuted Row-Sequential MNIST `[N, 28, 28]` with train-only z-score."""
    g_perm = torch.Generator().manual_seed(int(perm_seed))
    perm = torch.randperm(784, generator=g_perm)

    n_total = int(train_images.shape[0])
    g_split = torch.Generator().manual_seed(int(split_seed))
    idx_all = torch.randperm(n_total, generator=g_split)
    n_val = int(round(n_total * float(val_fraction)))
    val_idx = idx_all[:n_val]
    tr_idx = idx_all[n_val:]

    tr_flat = train_images[tr_idx][:, perm]
    va_flat = train_images[val_idx][:, perm]
    te_flat = test_images[:, perm]

    # Strict train-only z-score normalization (zero val/test leakage)
    mean = tr_flat.mean(dim=0, keepdim=True)
    std = tr_flat.std(dim=0, keepdim=True).clamp(min=1e-4)

    tr_seq = ((tr_flat - mean) / std).reshape(-1, 28, 28).contiguous()
    va_seq = ((va_flat - mean) / std).reshape(-1, 28, 28).contiguous()
    te_seq = ((te_flat - mean) / std).reshape(-1, 28, 28).contiguous()

    return PMNISTDataset(
        train_x=tr_seq,
        train_y=train_labels[tr_idx].contiguous(),
        val_x=va_seq,
        val_y=train_labels[val_idx].contiguous(),
        test_x=te_seq,
        test_y=test_labels.contiguous(),
        perm_seed=int(perm_seed),
        n_classes=10,
    )


def load_pmnist_dataset(
    data_dir: str,
    perm_seed: int = 202604,
    split_seed: int = 202605,
) -> PMNISTDataset:
    """Download (if needed) and load Permuted Row-Sequential MNIST `[N, 28, 28]`."""
    paths = {k: _download_mnist_file(v, data_dir) for k, v in MNIST_FILES.items()}
    tr_img = _read_idx_images(paths["train_images"])
    tr_lbl = _read_idx_labels(paths["train_labels"])
    te_img = _read_idx_images(paths["test_images"])
    te_lbl = _read_idx_labels(paths["test_labels"])
    return build_permuted_row_mnist(
        train_images=tr_img,
        train_labels=tr_lbl,
        test_images=te_img,
        test_labels=te_lbl,
        perm_seed=perm_seed,
        split_seed=split_seed,
    )


def compute_multiclass_acc_f1(
    preds: torch.Tensor,
    targets: torch.Tensor,
    n_classes: int = 10,
) -> Tuple[float, float]:
    """Compute overall accuracy and macro-F1 strictly with tensor ops."""
    correct = (preds == targets).to(torch.float64).mean()
    f1_sum = torch.zeros((), dtype=torch.float64, device=preds.device)
    for c in range(n_classes):
        tp = ((preds == c) & (targets == c)).to(torch.float64).sum()
        fp = ((preds == c) & (targets != c)).to(torch.float64).sum()
        fn = ((preds != c) & (targets == c)).to(torch.float64).sum()
        denom = 2.0 * tp + fp + fn
        f1_sum = f1_sum + torch.where(denom > 0.0, 2.0 * tp / denom.clamp(min=1.0), torch.zeros_like(denom))
    return float(correct), float(f1_sum / float(n_classes))
