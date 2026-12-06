"""Domain-Specific 1D-ResNet Backbone & UCI HAR Biomedical/Wearable Inertial Signal Loader.

Demonstrates MGDAN generalization beyond images and text to 1D physiological / wearable
time-series signals (9 inertial sensor channels x 128 timesteps, 6 human activities).
"""

from __future__ import annotations

import os
import urllib.request
import zipfile
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

UCI_HAR_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
UCI_HAR_SIGNALS = (
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
)


class ResNet1DBlock(nn.Module):
    """Standard 1D Residual Block for biomedical / wearable time-series."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=5, stride=1, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.skip = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class ResNet1DStem(nn.Module):
    """3-Stage 1D-ResNet Feature Extractor: [N, 9, 128] -> [N, out_dim]."""

    def __init__(self, in_ch: int = 9, out_dim: int = 128) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_dim = out_dim
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
        )
        self.stage1 = ResNet1DBlock(32, 64, stride=2)
        self.stage2 = ResNet1DBlock(64, out_dim, stride=2)
        self.stage3 = ResNet1DBlock(out_dim, out_dim, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        return self.pool(h).squeeze(-1)


def _augment_1d(x: torch.Tensor) -> torch.Tensor:
    """Fast GPU temporal augmentations for unsupervised 1D-ResNet contrastive pretraining."""
    scale = 0.85 + 0.30 * torch.rand(x.shape[0], 1, 1, device=x.device)
    noise = 0.05 * torch.randn_like(x)
    out = x * scale + noise
    # Random 16-step temporal cutout
    t0 = int(torch.randint(0, max(1, x.shape[-1] - 16), (1,), device=x.device).item())
    out[:, :, t0 : t0 + 16] = 0.0
    return out


def _train_unsupervised_1dresnet(
    X_tr: torch.Tensor, device: torch.device, out_dim: int = 128, epochs: int = 15, batch_size: int = 256
) -> ResNet1DStem:
    """Train 1D-ResNet stem via unsupervised 2-view NT-Xent contrastive learning (ZERO labels)."""
    stem = ResNet1DStem(in_ch=X_tr.shape[1], out_dim=out_dim).to(device)
    proj = nn.Sequential(nn.Linear(out_dim, 128), nn.SiLU(inplace=True), nn.Linear(128, 64)).to(device)
    opt = torch.optim.AdamW(list(stem.parameters()) + list(proj.parameters()), lr=2e-3, weight_decay=1e-4)
    n = X_tr.shape[0]
    stem.train()
    proj.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n - batch_size + 1, batch_size):
            xb = X_tr[perm[i : i + batch_size]]
            z1 = F.normalize(proj(stem(_augment_1d(xb))), dim=-1)
            z2 = F.normalize(proj(stem(_augment_1d(xb))), dim=-1)
            z = torch.cat([z1, z2], dim=0)
            B = xb.shape[0]
            sim = (z @ z.t()) / 0.2
            sim.fill_diagonal_(-1e9)
            targets = torch.cat([torch.arange(B, 2 * B, device=device), torch.arange(0, B, device=device)], dim=0)
            loss = F.cross_entropy(sim, targets)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    stem.eval()
    for p in stem.parameters():
        p.requires_grad_(False)
    return stem


def _load_uci_har_split(extract_root: str, split: str) -> Tuple[torch.Tensor, torch.Tensor]:
    sig_dir = os.path.join(extract_root, "UCI HAR Dataset", split, "Inertial Signals")
    channels = []
    for sig in UCI_HAR_SIGNALS:
        arr = np.loadtxt(os.path.join(sig_dir, f"{sig}_{split}.txt"), dtype=np.float32)
        channels.append(arr)
    # [N, 9, 128]
    X = np.stack(channels, axis=1)
    y = np.loadtxt(os.path.join(extract_root, "UCI HAR Dataset", split, f"y_{split}.txt"), dtype=np.int64) - 1
    return torch.from_numpy(X), torch.from_numpy(y)


def load_or_build_uci_har_features(
    datasets_dir: str, device: torch.device, out_dim: int = 128
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Download UCI HAR, pretrain 1D-ResNet unsupervised (0 labels), and cache [N, 128] embeddings."""
    os.makedirs(datasets_dir, exist_ok=True)
    cache_path = os.path.join(datasets_dir, f"uci_har_1dresnet_d{out_dim}.pt")
    if os.path.exists(cache_path):
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        return (
            blob["Z_tr"].to(device),
            blob["y_tr"].to(device),
            blob["Z_te"].to(device),
            blob["y_te"].to(device),
        )

    zip_path = os.path.join(datasets_dir, "UCI_HAR_Dataset.zip")
    extract_root = os.path.join(datasets_dir, "uci_har_raw")
    if not os.path.exists(os.path.join(extract_root, "UCI HAR Dataset")):
        if not os.path.exists(zip_path):
            urllib.request.urlretrieve(UCI_HAR_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_root)

    X_tr, y_tr = _load_uci_har_split(extract_root, "train")
    X_te, y_te = _load_uci_har_split(extract_root, "test")
    # Per-channel standardization using train stats only
    mean = X_tr.mean(dim=(0, 2), keepdim=True)
    std = X_tr.std(dim=(0, 2), keepdim=True).clamp(min=1e-6)
    X_tr = ((X_tr - mean) / std).to(device)
    X_te = ((X_te - mean) / std).to(device)

    torch.manual_seed(42)
    stem = _train_unsupervised_1dresnet(X_tr, device=device, out_dim=out_dim, epochs=15)

    @torch.no_grad()
    def _extract(X: torch.Tensor) -> torch.Tensor:
        outs = [stem(X[i : i + 512]).cpu() for i in range(0, X.shape[0], 512)]
        return torch.cat(outs, dim=0)

    Z_tr = _extract(X_tr)
    Z_te = _extract(X_te)
    torch.save({"Z_tr": Z_tr, "y_tr": y_tr, "Z_te": Z_te, "y_te": y_te}, cache_path)
    return Z_tr.to(device), y_tr.to(device), Z_te.to(device), y_te.to(device)
