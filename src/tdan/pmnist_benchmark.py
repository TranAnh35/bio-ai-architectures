"""Task 21 Non-Biological Stress Test: Permuted Row-Sequential MNIST (`100k-250k`, 3 Hidden Layers).

Anti-cherry-picking stress test evaluating a 3-hidden-layer `TDANCore` stack (Single Universal
Default `ADR-010`: `lr=0.02, K=4, A=6`, zero per-dataset tuning) on a standard non-biological
vision sequence benchmark (`T=28, D=28`, 10 classes, fixed deterministic 784-pixel permutation)
at parameter-matched `~130k` scale (`<= 5%` parity).

Strictly adheres to the TDAN ML Blacklist (zero AdamW/ReLU/LayerNorm/softmax/cross_entropy/
.backward()/.item()/.tolist()/.cpu()/.numpy()/.data).
"""

from __future__ import annotations

import gzip
import os
import struct
import time
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .core import TDANCore, TDANCoreGraphRunner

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


def compute_kolen_pollack_alignment(model: TDANCore) -> List[float]:
    """Measure per-layer cosine alignment between forward `W` and feedback `feedback_i` weights."""
    cos_vals: List[float] = []
    for idx, layer in enumerate(model.layers):
        w_flat = layer.W.detach().to(torch.float64).reshape(-1)
        b_flat = getattr(model, f"feedback_{idx}").detach().to(torch.float64).reshape(-1)
        denom = (w_flat.norm() * b_flat.norm()).clamp(min=1e-12)
        cos_vals.append(float((w_flat * b_flat).sum() / denom))
    return cos_vals


def _eval_tdan_pmnist(
    model: TDANCore,
    x_data: torch.Tensor,
    y_data: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    n = int(x_data.shape[0])
    preds_all: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            xb = x_data[start : start + batch_size].to(device=device, dtype=torch.float32)
            bsz, t_steps, _ = xb.shape
            model.reset_state(bsz, device=device, dtype=torch.float32)
            out_acc = torch.zeros(bsz, model.dims[-1], device=device, dtype=torch.float32)
            for t in range(t_steps):
                out_t, _ = model.forward_step(xb[:, t, :])
                if t >= t_steps // 2:
                    out_acc = out_acc + out_t
            preds_all.append(out_acc.argmax(dim=-1))
    preds = torch.cat(preds_all, dim=0)
    return compute_multiclass_acc_f1(preds, y_data.to(device=device), n_classes=model.dims[-1])


def train_eval_tdan_pmnist(
    dataset: PMNISTDataset,
    dims: Sequence[int] = (28, 160, 128, 96, 10),
    ablation: str = "none",
    seed: int = 0,
    epochs: int = 12,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
    save_best_path: Optional[str] = None,
) -> Dict[str, object]:
    """Train and evaluate 3-hidden-layer `TDANCore` on Permuted Row-Sequential MNIST."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TDANCore(
        dims=dims,
        lr=0.02,
        num_branches=4,
        num_astrocytes=6,
        seed=seed,
        ablation=ablation,
    ).to(dev)
    runner = TDANCoreGraphRunner(model)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        base_alloc = torch.cuda.memory_allocated(dev)
        base_res = torch.cuda.memory_reserved(dev)
    else:
        base_alloc = 0
        base_res = 0

    best_val_acc = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    step_times_ms: List[float] = []
    n_train = int(dataset.train_x.shape[0])
    n_classes = int(dataset.n_classes)

    for epoch in range(epochs):
        model.train()
        g_ep = torch.Generator().manual_seed(seed * 1000 + epoch)
        perm = torch.randperm(n_train, generator=g_ep)
        for start in range(0, n_train - batch_size + 1, batch_size):
            idx = perm[start : start + batch_size]
            xb = dataset.train_x[idx].to(device=dev, dtype=torch.float32)
            yb = dataset.train_y[idx].to(device=dev, dtype=torch.long)
            y_oh = torch.zeros(batch_size, n_classes, device=dev, dtype=torch.float32)
            y_oh.scatter_(1, yb.unsqueeze(1), 1.0)
            y_seq = y_oh.unsqueeze(1).expand(batch_size, 7, n_classes).contiguous()

            model.reset_state(batch_size, device=dev, dtype=torch.float32)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for c_start in range(0, 28, 7):
                x_chunk = xb[:, c_start : c_start + 7, :].contiguous()
                runner.step_train_chunk(x_chunk, y_seq)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if epoch == 0 and len(step_times_ms) < 50:
                step_times_ms.append(elapsed_ms / 28.0)

        val_acc, _ = _eval_tdan_pmnist(model, dataset.val_x, dataset.val_y, batch_size=256, device=dev)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if dev.type == "cuda":
        dalloc_mb = float(max(0, torch.cuda.max_memory_allocated(dev) - base_alloc)) / (1024.0 ** 2)
        dres_mb = float(max(0, torch.cuda.max_memory_reserved(dev) - base_res)) / (1024.0 ** 2)
    else:
        dalloc_mb = 0.0
        dres_mb = 0.0

    if best_state is not None:
        model.load_state_dict(best_state)
        if save_best_path is not None:
            os.makedirs(os.path.dirname(save_best_path), exist_ok=True)
            torch.save(best_state, save_best_path)

    test_acc, test_f1 = _eval_tdan_pmnist(model, dataset.test_x, dataset.test_y, batch_size=256, device=dev)
    kp_cos = compute_kolen_pollack_alignment(model)
    wall_ms = float(sum(step_times_ms) / max(1, len(step_times_ms)))

    return {
        "model": f"TDANCore_{ablation}" if ablation != "none" else "TDANCore_Full",
        "params": int(model.count_learnable_params()),
        "val_acc": float(best_val_acc),
        "test_acc": float(test_acc),
        "macro_f1": float(test_f1),
        "wall_ms_per_step": wall_ms,
        "dalloc_mb": dalloc_mb,
        "dres_mb": dres_mb,
        "kp_cos_layers": kp_cos,
    }
