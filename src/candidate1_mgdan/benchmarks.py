"""Unified 5-Seed SOTA Benchmark Runner for Candidate 1 (MGDAN).

Supports 3 Survival Benchmarks:
1. `split_fmnist`: Strict Replay-Free Split Fashion-MNIST (5 tasks x 2 classes, 10-way Class-IL, raw pixels)
2. `split_cifar100`: Strict Replay-Free Split CIFAR-100 From Scratch (10 tasks x 10 classes, 100-way Class-IL,
   ConvStem + Head, ZERO pretrained weights, ZERO replay, ZERO Task-ID)
3. `permuted_mnist`: Long-Horizon Permuted MNIST (100-200 tasks, Plasticity + Anchor Retention, zero Task-ID)

Compares MGDAN against parameter- & FLOP-matched SOTA CL & Anti-Metaphor baselines:
Dense, CBP (Nature 2024), Online_EWC, LwF, AGMP_ANN, Cosine_NCM (Substrate-2 Anti-Metaphor), AblA_NoMeta.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torchvision import datasets

from .baselines import (
    AGMPBaseline,
    CBPBaseline,
    ContinualModelBase,
    ConvStem,
    CosineNCMBaseline,
    DeepCBPBaseline,
    DeepContinualNet,
    DeepDenseMLPBaseline,
    DeepFrozenSlotMoEBaseline,
    DeepOnlineEWCBaseline,
    DenseMLPBaseline,
    FrozenSlotMoEBaseline,
    LwFBaseline,
    OnlineEWCBaseline,
    match_deep_mlp_hidden,
    match_mlp_hidden,
    train_v1_critical_period_stem,
)
from .config import MGDANConfig
from .diagnostics import (
    compute_ci95,
    compute_dormant_ratio,
    compute_effective_rank,
    compute_total_memory_kb,
    welch_t_test_pvalue,
)
from .mgdan_layer import DeepMGDANNet, MGDANLayer


def _layer_budget_metrics(model: ContinualModelBase) -> Dict[str, float]:
    if hasattr(model, "get_layer_budgets"):
        b = model.get_layer_budgets()  # type: ignore[attr-defined]
        return {
            "budget_l0": float(b[0]) if len(b) > 0 else 0.0,
            "budget_l1": float(b[1]) if len(b) > 1 else 0.0,
            "budget_l2": float(b[2]) if len(b) > 2 else 0.0,
        }
    return {"budget_l0": 0.0, "budget_l1": 0.0, "budget_l2": 0.0}


def load_flat_dataset(
    name: str, data_dir: str, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load MNIST or FashionMNIST directly onto GPU as flat float32 tensors [N, 784]."""
    cls = datasets.MNIST if name == "mnist" else datasets.FashionMNIST
    train_ds = cls(root=data_dir, train=True, download=True)
    test_ds = cls(root=data_dir, train=False, download=True)

    X_tr = train_ds.data.float().view(-1, 784) / 255.0
    X_te = test_ds.data.float().view(-1, 784) / 255.0
    mean, std = X_tr.mean(), X_tr.std().clamp(min=1e-6)
    X_tr = ((X_tr - mean) / std).to(device)
    X_te = ((X_te - mean) / std).to(device)
    y_tr = train_ds.targets.long().to(device)
    y_te = test_ds.targets.long().to(device)
    return X_tr, y_tr, X_te, y_te


def load_cifar100_dataset(
    data_dir: str, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load CIFAR-100 directly onto GPU as float32 NCHW tensors [N, 3, 32, 32] (fits in ~600 MB VRAM)."""
    train_ds = datasets.CIFAR100(root=data_dir, train=True, download=True)
    test_ds = datasets.CIFAR100(root=data_dir, train=False, download=True)

    X_tr = torch.from_numpy(train_ds.data).permute(0, 3, 1, 2).float() / 255.0
    X_te = torch.from_numpy(test_ds.data).permute(0, 3, 1, 2).float() / 255.0
    mean = X_tr.mean(dim=(0, 2, 3), keepdim=True)
    std = X_tr.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-6)
    X_tr = ((X_tr - mean) / std).to(device)
    X_te = ((X_te - mean) / std).to(device)
    y_tr = torch.tensor(train_ds.targets, dtype=torch.long, device=device)
    y_te = torch.tensor(test_ds.targets, dtype=torch.long, device=device)
    return X_tr, y_tr, X_te, y_te


def build_flat_models(cfg: MGDANConfig, device: torch.device) -> Dict[str, ContinualModelBase]:
    mgdan = MGDANLayer(cfg).to(device)
    target_params = mgdan.memory_audit()["total_trainable"]
    h_dense = match_mlp_hidden(target_params, cfg.d_in, cfg.d_out, is_swiglu=False)
    cfg_no_meta = MGDANConfig(**{**asdict(cfg), "use_metabolic_gate": False})

    return {
        "Dense_MLP": DenseMLPBaseline(cfg.d_in, h_dense, cfg.d_out).to(device),
        "CBP_MLP": CBPBaseline(cfg.d_in, h_dense, cfg.d_out, replacement_rate=5e-3, maturity_threshold=50).to(device),
        "Online_EWC": OnlineEWCBaseline(cfg.d_in, h_dense, cfg.d_out, ewc_lambda=400.0).to(device),
        "LwF_MLP": LwFBaseline(cfg.d_in, h_dense, cfg.d_out, kd_lambda=2.0).to(device),
        "AGMP_ANN": AGMPBaseline(cfg.d_in, h_dense, cfg.d_out).to(device),
        "Cosine_NCM": CosineNCMBaseline(cfg.d_in, cfg.d_out).to(device),
        "AblA_NoMeta": MGDANLayer(cfg_no_meta, snp_shrink=1e-3, snp_noise=1e-3).to(device),
        "MGDAN": mgdan,
    }


def build_cifar100_models(device: torch.device) -> Dict[str, ContinualModelBase]:
    """Build parameter-matched ConvStem + Head models for from-scratch Split CIFAR-100 (100 classes)."""
    d_in, d_hidden, d_out = 512, 1024, 100
    # 40 branches * 20 = 800 + 224 plastic = 1024 (10 consolidated slots + strong 224-D plastic residual)
    cfg = MGDANConfig(
        d_in=d_in,
        d_hidden=d_hidden,
        d_out=d_out,
        num_branches=40,
        d_plastic=224,
        top_k_branches=4,
        alpha_spend=0.025,
    )
    mgdan_head = MGDANLayer(cfg)
    target_head_params = mgdan_head.memory_audit()["total_trainable"]
    h_dense = match_mlp_hidden(target_head_params, d_in, d_out, is_swiglu=False)
    cfg_no_meta = MGDANConfig(**{**asdict(cfg), "use_metabolic_gate": False})

    return {
        "Dense_Conv": DeepContinualNet(ConvStem(3, d_in), DenseMLPBaseline(d_in, h_dense, d_out)).to(device),
        "CBP_Conv": DeepContinualNet(
            ConvStem(3, d_in), CBPBaseline(d_in, h_dense, d_out, replacement_rate=5e-3, maturity_threshold=50)
        ).to(device),
        "Online_EWC": DeepContinualNet(
            ConvStem(3, d_in),
            OnlineEWCBaseline(d_in, h_dense, d_out, ewc_lambda=400.0),
            ewc_stem_lambda=400.0,
        ).to(device),
        "LwF_Conv": DeepContinualNet(
            ConvStem(3, d_in),
            DenseMLPBaseline(d_in, h_dense, d_out),
            lwf_stem_lambda=2.0,
        ).to(device),
        "AGMP_Conv": DeepContinualNet(ConvStem(3, d_in), AGMPBaseline(d_in, h_dense, d_out)).to(device),
        "Cosine_NCM": DeepContinualNet(ConvStem(3, d_in), CosineNCMBaseline(d_in, d_out)).to(device),
        "AblA_NoMeta": DeepContinualNet(
            ConvStem(3, d_in), MGDANLayer(cfg_no_meta, snp_shrink=1e-3, snp_noise=1e-3)
        ).to(device),
        "MGDAN_Conv": DeepContinualNet(ConvStem(3, d_in), mgdan_head, retrograde_stabilize=True).to(device),
    }


def _train_step(
    model: ContinualModelBase,
    optimizer: torch.optim.Optimizer,
    xb: torch.Tensor,
    yb: torch.Tensor,
) -> None:
    if isinstance(model, CosineNCMBaseline):
        model.update_prototypes(xb, yb)
        return
    if isinstance(model, DeepContinualNet) and isinstance(model.head, CosineNCMBaseline):
        optimizer.zero_grad(set_to_none=True)
        z = model.stem(xb)
        model.head.update_prototypes(z.detach(), yb)
        logits = model.head(z)
        loss = F.cross_entropy(logits, yb)
        loss.backward()
        optimizer.step()
        return

    optimizer.zero_grad(set_to_none=True)
    if getattr(model, "use_neuromod_keys", False):
        logits = model(xb, targets=yb)
    else:
        logits = model(xb)
    loss = F.cross_entropy(logits, yb) + model.compute_extra_loss(xb, logits)
    loss.backward()
    model.post_backward_gate()
    optimizer.step()
    model.post_step_update()


def eval_permuted_mnist(
    model: ContinualModelBase,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    perms: List[torch.Tensor],
    steps_per_task: int = 40,
    batch_size: int = 128,
    lr: float = 2e-3,
    device: torch.device = torch.device("cuda"),
    progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
) -> Dict[str, float]:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.0, fused=(device.type == "cuda" and not isinstance(model, CosineNCMBaseline))
    )
    n_tr = X_tr.shape[0]
    task_accs: List[float] = []
    total_steps = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for perm in perms:
        model.train()
        for _ in range(steps_per_task):
            idx = torch.randint(0, n_tr, (batch_size,), device=device)
            xb = X_tr[idx][:, perm]
            yb = y_tr[idx]
            _train_step(model, optimizer, xb, yb)
            total_steps += 1

        # Task-boundary consolidation hook (used ONLY by Online_EWC / LwF; no-op for MGDAN!)
        model.on_task_end(X_tr[:512][:, perm], y_tr[:512])

        model.eval()
        with torch.no_grad():
            preds = model(X_te[:2000][:, perm]).argmax(dim=-1)
            task_accs.append(float((preds == y_te[:2000]).float().mean().item()))

    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_step = ((time.perf_counter() - t0) * 1000.0) / max(1, total_steps)

    model.eval()
    anchor_accs: List[float] = []
    eval_hiddens: List[torch.Tensor] = []
    with torch.no_grad():
        for perm in perms[:3]:
            preds = model(X_te[:2000][:, perm]).argmax(dim=-1)
            anchor_accs.append(float((preds == y_te[:2000]).float().mean().item()))
            h = model.get_last_hidden()
            if h is not None:
                eval_hiddens.append(h[:512])

        # Honest All-Stream Retention across 5 evenly spaced tasks (exposes any 7-task cliff!)
        n_p = len(perms)
        probe_ids = sorted(set([0, n_p // 4, n_p // 2, (3 * n_p) // 4, n_p - 1]))
        stream_accs = [
            float((model(X_te[:2000][:, perms[i]]).argmax(dim=-1) == y_te[:2000]).float().mean().item())
            for i in probe_ids
        ]

    h_cat = torch.cat(eval_hiddens, dim=0) if eval_hiddens else None
    early_p = sum(task_accs[:5]) / min(5, len(task_accs))
    late_p = sum(task_accs[-10:]) / min(10, len(task_accs))
    ret = sum(anchor_accs) / len(anchor_accs)
    all_stream_ret = sum(stream_accs) / len(stream_accs)
    dual = (2.0 * late_p * ret) / max(1e-8, late_p + ret)
    mem = compute_total_memory_kb(model, optimizer)
    act_spars = float((h_cat.abs() < 1e-4).float().mean().item()) if h_cat is not None else 0.0

    return {
        "early_plasticity": early_p,
        "late_plasticity": late_p,
        "anchor_retention": ret,
        "all_stream_ret": all_stream_ret,
        "dual_harmonic": dual,
        "ms_per_step": ms_per_step,
        "total_mem_kb": mem["total_kb"],
        "flops_per_sample": float(model.flops_per_sample()),
        "eff_synops": float(model.effective_synops_per_sample(act_spars)),
        "act_sparsity": act_spars,
        "dormant_ratio": compute_dormant_ratio(h_cat),
        "effective_rank": compute_effective_rank(h_cat),
    }


def eval_split_class_il(
    model: ContinualModelBase,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    num_tasks: int,
    classes_per_task: int,
    steps_per_task: int = 120,
    batch_size: int = 128,
    lr: float = 2e-3,
    device: torch.device = torch.device("cuda"),
    progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
) -> Dict[str, float]:
    """Strict Replay-Free Class-IL evaluator (works for both Split Fashion-MNIST and Split CIFAR-100)."""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.0, fused=(device.type == "cuda" and not isinstance(model, CosineNCMBaseline))
    )
    task_splits = [
        (t * classes_per_task, (t + 1) * classes_per_task) for t in range(num_tasks)
    ]
    total_steps = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for t_idx, (c_lo, c_hi) in enumerate(task_splits):
        model.set_active_classes(c_lo, c_hi)
        model.set_task_id(t_idx)
        mask = (y_tr >= c_lo) & (y_tr < c_hi)
        Xt, yt = X_tr[mask], y_tr[mask]
        n = Xt.shape[0]
        model.train()
        for _ in range(steps_per_task):
            idx = torch.randint(0, n, (batch_size,), device=device)
            _train_step(model, optimizer, Xt[idx], yt[idx])
            total_steps += 1
        # Task-boundary consolidation hook (used ONLY by Online_EWC / LwF; no-op for MGDAN!)
        model.on_task_end(Xt[:512], yt[:512])
        if progress_cb is not None:
            model.eval()
            with torch.no_grad():
                m_te = (y_te >= c_lo) & (y_te < c_hi)
                t_acc = float((model(X_te[m_te][:512]).argmax(dim=-1) == y_te[m_te][:512]).float().mean().item())
            progress_cb(t_idx + 1, len(task_splits), t_acc, time.perf_counter() - t0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_step = ((time.perf_counter() - t0) * 1000.0) / max(1, total_steps)

    model.eval()
    per_task_acc: List[float] = []
    eval_hiddens: List[torch.Tensor] = []
    with torch.no_grad():
        for t_idx, (c_lo, c_hi) in enumerate(task_splits):
            model.set_task_id(t_idx)
            mask = (y_te >= c_lo) & (y_te < c_hi)
            X_eval, y_eval = X_te[mask], y_te[mask]
            # Evaluate in chunks of 512 to stay well within 4 GB VRAM on CIFAR-100
            preds_list = []
            for i in range(0, X_eval.shape[0], 512):
                preds_list.append(model(X_eval[i : i + 512]).argmax(dim=-1))
            preds = torch.cat(preds_list, dim=0)
            per_task_acc.append(float((preds == y_eval).float().mean().item()))
            h = model.get_last_hidden()
            if h is not None:
                eval_hiddens.append(h[:128])

    h_cat = torch.cat(eval_hiddens, dim=0) if eval_hiddens else None
    avg_class_il = sum(per_task_acc) / len(per_task_acc)
    old_ret = sum(per_task_acc[:-1]) / (len(per_task_acc) - 1)
    last_acc = per_task_acc[-1]
    mem = compute_total_memory_kb(model, optimizer)
    act_spars = float((h_cat.abs() < 1e-4).float().mean().item()) if h_cat is not None else 0.0

    return {
        "class_il_avg": avg_class_il,
        "old_tasks_ret": old_ret,
        "last_task_acc": last_acc,
        "ms_per_step": ms_per_step,
        "total_mem_kb": mem["total_kb"],
        "flops_per_sample": float(model.flops_per_sample()),
        "eff_synops": float(model.effective_synops_per_sample(act_spars)),
        "act_sparsity": act_spars,
        "dormant_ratio": compute_dormant_ratio(h_cat),
        "effective_rank": compute_effective_rank(h_cat),
        **_layer_budget_metrics(model),
    }


def eval_static_iid(
    model: ContinualModelBase,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    steps: int = 300,
    batch_size: int = 128,
    lr: float = 2e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, float]:
    """Gate 1: Standard Static IID Benchmark (verifies parity & speed vs Dense MLP/Transformer)."""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.0, fused=(device.type == "cuda")
    )
    n = X_tr.shape[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (batch_size,), device=device)
        _train_step(model, optimizer, X_tr[idx], y_tr[idx])

    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_step = ((time.perf_counter() - t0) * 1000.0) / max(1, steps)

    model.eval()
    preds_list = []
    eval_hiddens: List[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, X_te.shape[0], 512):
            preds_list.append(model(X_te[i : i + 512]).argmax(dim=-1))
            h = model.get_last_hidden()
            if h is not None and len(eval_hiddens) < 4:
                eval_hiddens.append(h[:128])
    preds = torch.cat(preds_list, dim=0)
    iid_acc = float((preds == y_te).float().mean().item())
    h_cat = torch.cat(eval_hiddens, dim=0) if eval_hiddens else None
    mem = compute_total_memory_kb(model, optimizer)
    act_spars = float((h_cat.abs() < 1e-4).float().mean().item()) if h_cat is not None else 0.0

    return {
        "iid_acc": iid_acc,
        "ms_per_step": ms_per_step,
        "total_mem_kb": mem["total_kb"],
        "flops_per_sample": float(model.flops_per_sample()),
        "eff_synops": float(model.effective_synops_per_sample(act_spars)),
        "act_sparsity": act_spars,
        "dormant_ratio": compute_dormant_ratio(h_cat),
        "effective_rank": compute_effective_rank(h_cat),
        **_layer_budget_metrics(model),
    }


def generate_continual_bandit_regimes(
    num_regimes: int,
    d_in: int,
    d_out: int,
    n_train: int,
    n_test: int,
    seed: int,
    device: torch.device,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Non-vision Continual Contextual Decision / Regime-Switching Bandit Stream.

    Each regime r has a distinct context manifold center on S^{d_in-1} and a distinct
    nonlinear 2-layer teacher policy mapping context x -> optimal action a* in {0..d_out-1}.
    """
    g = torch.Generator(device="cpu").manual_seed(seed + 7777)
    regimes = []
    centers = F.normalize(torch.randn(num_regimes, d_in, generator=g), dim=-1)
    for r in range(num_regimes):
        w1 = torch.randn(d_in, 48, generator=g) / math.sqrt(d_in)
        w2 = torch.randn(48, d_out, generator=g) / math.sqrt(48)

        def _sample(n: int) -> Tuple[torch.Tensor, torch.Tensor]:
            noise = torch.randn(n, d_in, generator=g) * 0.35
            x = centers[r].unsqueeze(0) + noise
            x = (x - x.mean(dim=-1, keepdim=True)) / x.std(dim=-1, keepdim=True).clamp(min=1e-6)
            y = (torch.tanh(x @ w1) @ w2).argmax(dim=-1)
            return x.to(device), y.to(device)

        Xtr, ytr = _sample(n_train)
        Xte, yte = _sample(n_test)
        regimes.append((Xtr, ytr, Xte, yte))
    return regimes


def eval_continual_bandit(
    model: ContinualModelBase,
    regimes: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    steps_per_regime: int = 80,
    batch_size: int = 128,
    lr: float = 3e-3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, float]:
    """Evaluate Online Adaptation + Zero-Shot Regime Recall across non-stationary decision regimes."""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.0, fused=(device.type == "cuda" and not isinstance(model, CosineNCMBaseline))
    )
    online_accs: List[float] = []
    total_steps = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for Xtr, ytr, Xte, yte in regimes:
        n = Xtr.shape[0]
        model.train()
        for _ in range(steps_per_regime):
            idx = torch.randint(0, n, (batch_size,), device=device)
            _train_step(model, optimizer, Xtr[idx], ytr[idx])
            total_steps += 1
        model.on_task_end(Xtr[:512], ytr[:512])
        model.eval()
        with torch.no_grad():
            online_accs.append(float((model(Xte).argmax(dim=-1) == yte).float().mean().item()))

    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_step = ((time.perf_counter() - t0) * 1000.0) / max(1, total_steps)

    model.eval()
    recall_accs: List[float] = []
    eval_hiddens: List[torch.Tensor] = []
    with torch.no_grad():
        for _, _, Xte, yte in regimes:
            recall_accs.append(float((model(Xte).argmax(dim=-1) == yte).float().mean().item()))
            h = model.get_last_hidden()
            if h is not None:
                eval_hiddens.append(h[:128])

    h_cat = torch.cat(eval_hiddens, dim=0) if eval_hiddens else None
    online_p = sum(online_accs) / len(online_accs)
    recall = sum(recall_accs) / len(recall_accs)
    dual = (2.0 * online_p * recall) / max(1e-8, online_p + recall)
    mem = compute_total_memory_kb(model, optimizer)
    act_spars = float((h_cat.abs() < 1e-4).float().mean().item()) if h_cat is not None else 0.0

    return {
        "online_adapt": online_p,
        "regime_recall": recall,
        "dual_harmonic": dual,
        "ms_per_step": ms_per_step,
        "total_mem_kb": mem["total_kb"],
        "flops_per_sample": float(model.flops_per_sample()),
        "eff_synops": float(model.effective_synops_per_sample(act_spars)),
        "act_sparsity": act_spars,
        "dormant_ratio": compute_dormant_ratio(h_cat),
        "effective_rank": compute_effective_rank(h_cat),
    }


def eval_asymmetric_revisiting(
    model: ContinualModelBase,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    perms: List[torch.Tensor],
    task_steps: List[int],
    revisit_ids: Tuple[int, ...] = (0, 2, 4),
    revisit_steps: int = 20,
    batch_size: int = 128,
    lr: float = 2e-3,
    device: torch.device = torch.device("cuda"),
    progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
) -> Dict[str, float]:
    """Anti-Metaphor Stress Test: 12 asymmetric-duration Permuted MNIST tasks + revisit phase."""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.0, fused=(device.type == "cuda" and not isinstance(model, CosineNCMBaseline))
    )
    n_tr = X_tr.shape[0]
    total_steps = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for perm, n_steps in zip(perms, task_steps):
        model.train()
        for _ in range(n_steps):
            idx = torch.randint(0, n_tr, (batch_size,), device=device)
            _train_step(model, optimizer, X_tr[idx][:, perm], y_tr[idx])
            total_steps += 1
        model.on_task_end(X_tr[:512][:, perm], y_tr[:512])

    # Revisit phase: re-expose earlier tasks briefly
    for rid in revisit_ids:
        perm = perms[rid]
        model.train()
        for _ in range(revisit_steps):
            idx = torch.randint(0, n_tr, (batch_size,), device=device)
            _train_step(model, optimizer, X_tr[idx][:, perm], y_tr[idx])
            total_steps += 1
        model.on_task_end(X_tr[:512][:, perm], y_tr[:512])

    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_step = ((time.perf_counter() - t0) * 1000.0) / max(1, total_steps)

    model.eval()
    per_task_accs: List[float] = []
    eval_hiddens: List[torch.Tensor] = []
    with torch.no_grad():
        for perm in perms:
            preds = model(X_te[:2000][:, perm]).argmax(dim=-1)
            per_task_accs.append(float((preds == y_te[:2000]).float().mean().item()))
            h = model.get_last_hidden()
            if h is not None:
                eval_hiddens.append(h[:128])

    long_accs = [a for a, s in zip(per_task_accs, task_steps) if s >= 80]
    short_accs = [a for a, s in zip(per_task_accs, task_steps) if s <= 25]
    rev_accs = [per_task_accs[i] for i in revisit_ids]
    h_cat = torch.cat(eval_hiddens, dim=0) if eval_hiddens else None
    mem = compute_total_memory_kb(model, optimizer)
    act_spars = float((h_cat.abs() < 1e-4).float().mean().item()) if h_cat is not None else 0.0

    return {
        "all_tasks_avg": sum(per_task_accs) / len(per_task_accs),
        "long_task_acc": sum(long_accs) / max(1, len(long_accs)),
        "short_task_ret": sum(short_accs) / max(1, len(short_accs)),
        "revisit_acc": sum(rev_accs) / max(1, len(rev_accs)),
        "ms_per_step": ms_per_step,
        "total_mem_kb": mem["total_kb"],
        "flops_per_sample": float(model.flops_per_sample()),
        "eff_synops": float(model.effective_synops_per_sample(act_spars)),
        "act_sparsity": act_spars,
        "dormant_ratio": compute_dormant_ratio(h_cat),
        "effective_rank": compute_effective_rank(h_cat),
        **_layer_budget_metrics(model),
    }


def eval_plasticity_stress(
    model: ContinualModelBase,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    perms: List[torch.Tensor],
    steps_per_task: int = 40,
    batch_size: int = 128,
    lr: float = 0.05,
    device: torch.device = torch.device("cuda"),
    optimizer_type: str = "sgd",
    progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
) -> Dict[str, float]:
    """Real Loss-of-Plasticity Benchmark (Dohare et al., Nature 2024 regime: SGD or Adam + ReLU)."""
    if optimizer_type == "adam":
        optimizer: torch.optim.Optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0, weight_decay=0.0)
    n_tr = X_tr.shape[0]
    task_accs: List[float] = []
    total_steps = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    n_perms = len(perms)
    report_every = max(1, min(25, n_perms // 5)) if n_perms >= 20 else max(1, n_perms // 2)
    for t_idx, perm in enumerate(perms):
        model.train()
        for _ in range(steps_per_task):
            idx = torch.randint(0, n_tr, (batch_size,), device=device)
            _train_step(model, optimizer, X_tr[idx][:, perm], y_tr[idx])
            total_steps += 1
        model.eval()
        with torch.no_grad():
            preds = model(X_te[:2000][:, perm]).argmax(dim=-1)
            acc_t = float((preds == y_te[:2000]).float().mean().item())
            task_accs.append(acc_t)
        if progress_cb is not None and ((t_idx + 1) % report_every == 0 or (t_idx + 1) == n_perms):
            progress_cb(t_idx + 1, n_perms, acc_t, time.perf_counter() - t0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_step = ((time.perf_counter() - t0) * 1000.0) / max(1, total_steps)

    model.eval()
    anchor_accs: List[float] = []
    eval_hiddens: List[torch.Tensor] = []
    with torch.no_grad():
        for perm in perms[:3]:
            preds = model(X_te[:2000][:, perm]).argmax(dim=-1)
            anchor_accs.append(float((preds == y_te[:2000]).float().mean().item()))
            h = model.get_last_hidden()
            if h is not None:
                eval_hiddens.append(h[:256])

        n_p = len(perms)
        probe_ids = sorted(set([int(round(i * (n_p - 1) / 7.0)) for i in range(8)]))
        stream_accs = [
            float((model(X_te[:2000][:, perms[i]]).argmax(dim=-1) == y_te[:2000]).float().mean().item())
            for i in probe_ids
        ]

    h_cat = torch.cat(eval_hiddens, dim=0) if eval_hiddens else None
    early_p = sum(task_accs[:10]) / min(10, len(task_accs))
    late_p = sum(task_accs[-20:]) / min(20, len(task_accs))
    ret = sum(anchor_accs) / len(anchor_accs)
    all_stream_ret = sum(stream_accs) / len(stream_accs)
    mem = compute_total_memory_kb(model, optimizer)
    act_spars = float((h_cat.abs() < 1e-4).float().mean().item()) if h_cat is not None else 0.0

    return {
        "early_plasticity": early_p,
        "late_plasticity": late_p,
        "plasticity_drop": early_p - late_p,
        "anchor_retention": ret,
        "all_stream_ret": all_stream_ret,
        "ms_per_step": ms_per_step,
        "total_mem_kb": mem["total_kb"],
        "flops_per_sample": float(model.flops_per_sample()),
        "eff_synops": float(model.effective_synops_per_sample(act_spars)),
        "act_sparsity": act_spars,
        "dormant_ratio": compute_dormant_ratio(h_cat),
        "effective_rank": compute_effective_rank(h_cat),
        **_layer_budget_metrics(model),
    }


def build_deep_models(
    d_in: int,
    d_model: int,
    d_out: int,
    device: torch.device,
    activation: str = "silu",
    include_ewc: bool = True,
    include_ncm: bool = False,
    include_flat_tau: bool = True,
    basis_rank: int = 0,
    d_plastic: int = 64,
    use_layernorm: bool = True,
) -> Dict[str, ContinualModelBase]:
    deep_mgdan = DeepMGDANNet(
        d_in=d_in, d_model=d_model, d_out=d_out, num_layers=3,
        num_branches=48, d_branch=16, basis_rank=basis_rank, top_k_branches=4,
        tau_a_base=8.0, tau_a_growth=1.0, alpha_res=0.5, activation=activation,
        d_plastic=d_plastic, use_sparse_gemm=False,
        stability_triggered=True, stability_beta0=0.35,
        context_anchored_routing=True, committed_only_maturation=True,
        use_bio_divnorm=True, column_local_maturation=True, top_down_certainty=False,
    ).to(device)
    target_params = deep_mgdan.memory_audit()["total_trainable"]
    h_deep = match_deep_mlp_hidden(target_params, d_in, d_out, num_layers=3, use_layernorm=use_layernorm)

    models: Dict[str, ContinualModelBase] = {
        "DeepDense_MLP": DeepDenseMLPBaseline(
            d_in, h_deep, d_out, activation=activation, use_layernorm=use_layernorm
        ).to(device),
        "DeepCBP_MLP": DeepCBPBaseline(
            d_in, h_deep, d_out, replacement_rate=5e-3, maturity_threshold=50,
            activation=activation, use_layernorm=use_layernorm,
        ).to(device),
    }
    if include_ewc:
        models["DeepOnline_EWC"] = DeepOnlineEWCBaseline(
            d_in, h_deep, d_out, ewc_lambda=400.0, activation=activation
        ).to(device)
    if include_ncm:
        models["Cosine_NCM"] = CosineNCMBaseline(d_in, d_out).to(device)
    models["DeepFrozenSlot_MoE"] = DeepFrozenSlotMoEBaseline(
        d_in=d_in, d_model=d_model, d_out=d_out, num_layers=3,
        num_branches=48, d_branch=16, basis_rank=basis_rank, top_k_branches=4,
        freeze_steps=40, alpha_res=0.5, activation=activation,
        d_plastic=d_plastic, use_sparse_gemm=False,
        context_anchored_routing=True, use_bio_divnorm=True,
    ).to(device)
    models["DeepMGDAN_NoMeta"] = DeepMGDANNet(
        d_in=d_in, d_model=d_model, d_out=d_out, num_layers=3,
        num_branches=48, d_branch=16, basis_rank=basis_rank, top_k_branches=4,
        tau_a_base=8.0, tau_a_growth=1.0, alpha_res=0.5, activation=activation,
        use_metabolic_gate=False, d_plastic=d_plastic, use_sparse_gemm=False,
        context_anchored_routing=True, use_bio_divnorm=True,
    ).to(device)
    if include_flat_tau:
        models["DeepMGDAN_FlatTau"] = DeepMGDANNet(
            d_in=d_in, d_model=d_model, d_out=d_out, num_layers=3,
            num_branches=48, d_branch=16, basis_rank=basis_rank, top_k_branches=4,
            tau_a_base=8.0, tau_a_growth=1.0, alpha_res=0.5, activation=activation,
            d_plastic=d_plastic, use_sparse_gemm=False, stability_triggered=False,
            context_anchored_routing=True, use_bio_divnorm=True,
        ).to(device)
    models["DeepMGDAN"] = deep_mgdan
    return models


def run_benchmark(
    benchmark: str,
    num_seeds: int,
    num_tasks: int,
    steps_per_task: int,
    data_dir: str,
    save_prefix: str = "phase_a2",
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[MGDAN Phase A2 Benchmark: {benchmark}] Device: {device} | Seeds: {num_seeds} | Tasks: {num_tasks}")

    if benchmark in ("split_cifar100", "split_cifar100_v1"):
        X_tr, y_tr, X_te, y_te = load_cifar100_dataset(data_dir, device)
    elif benchmark == "continual_bandit":
        X_tr = y_tr = X_te = y_te = None
    else:
        ds_name = "mnist" if benchmark in ("permuted_mnist", "asymmetric_revisiting", "plasticity_stress", "deep_asymmetric_revisiting", "deep_plasticity_stress") else "fmnist"
        X_tr, y_tr, X_te, y_te = load_flat_dataset(ds_name, data_dir, device)

    cfg = MGDANConfig(d_in=784, d_hidden=1024, d_out=10, num_branches=28, d_plastic=128, top_k_branches=4)
    cfg_asym = MGDANConfig(d_in=784, d_hidden=1024, d_out=10, num_branches=48, d_plastic=64, top_k_branches=4)
    cfg_plast = MGDANConfig(
        d_in=784, d_hidden=1024, d_out=10, num_branches=64, d_plastic=128, top_k_branches=2, activation="relu"
    )
    cfg_v1 = MGDANConfig(
        d_in=512, d_hidden=1024, d_out=100, num_branches=64, d_plastic=128, top_k_branches=2, alpha_spend=0.015
    )
    cfg_bandit = MGDANConfig(
        d_in=64, d_hidden=256, d_out=8, num_branches=32, d_plastic=0, top_k_branches=2, alpha_spend=0.055, use_plastic_residual=False
    )

    # Atomic per-(seed, model) checkpoint for crash-safe resume
    out_dir = os.path.join("research", "candidate1_dendritic_astrocyte")
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, f"{save_prefix}_{benchmark}_progress.json")
    completed: Dict[str, Dict[str, Dict[str, float]]] = {}
    if os.path.exists(ckpt_path):
        try:
            with open(ckpt_path, "r", encoding="utf-8") as f:
                completed = json.load(f)
            n_done = sum(len(v) for v in completed.values())
            print(f"  [Resume] Loaded {n_done} completed (seed, model) runs from {ckpt_path}", flush=True)
        except Exception:
            completed = {}

    def _save_progress() -> None:
        tmp_path = ckpt_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(completed, f, indent=2)
        os.replace(tmp_path, ckpt_path)

    all_runs: Dict[str, List[Dict[str, float]]] = {}
    for seed in range(num_seeds):
        seed_key = str(seed)
        completed.setdefault(seed_key, {})

        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        perms: List[torch.Tensor] = []
        asym_steps = [120, 15, 120, 20, 100, 15, 90, 20, 100, 15, 80, 25]
        if benchmark in ("permuted_mnist", "plasticity_stress", "deep_plasticity_stress"):
            g = torch.Generator(device="cpu").manual_seed(seed + 5000)
            perms = [torch.randperm(784, generator=g).to(device) for _ in range(num_tasks)]
        elif benchmark in ("asymmetric_revisiting", "deep_asymmetric_revisiting"):
            g = torch.Generator(device="cpu").manual_seed(seed + 6000)
            perms = [torch.randperm(784, generator=g).to(device) for _ in range(len(asym_steps))]

        if benchmark == "split_cifar100_v1":
            # Only train V1 critical-period stem if at least 1 model in this seed is not yet completed
            models = build_flat_models(cfg_v1, device)
            need_run = any(name not in completed[seed_key] for name in models.keys())
            if need_run:
                t_v1 = time.perf_counter()
                v1_stem = train_v1_critical_period_stem(X_tr, device, out_dim=512, epochs=15)
                with torch.no_grad():
                    Z_tr = torch.cat([v1_stem(X_tr[i : i + 1024]) for i in range(0, X_tr.shape[0], 1024)], dim=0)
                    Z_te = torch.cat([v1_stem(X_te[i : i + 1024]) for i in range(0, X_te.shape[0], 1024)], dim=0)
                print(f"  [Seed {seed + 1}/{num_seeds}] Unsupervised V1 critical-period closed in {time.perf_counter() - t_v1:.1f}s", flush=True)
            else:
                Z_tr, Z_te = X_tr, X_te
        elif benchmark == "split_cifar100":
            models = build_cifar100_models(device)
        elif benchmark == "continual_bandit":
            regimes = generate_continual_bandit_regimes(num_tasks, 64, 8, 1024, 256, seed, device)
            models = build_flat_models(cfg_bandit, device)
        elif benchmark == "asymmetric_revisiting":
            mgdan_a = MGDANLayer(cfg_asym).to(device)
            h_dense_a = match_mlp_hidden(mgdan_a.memory_audit()["total_trainable"], 784, 10)
            cfg_asym_nometa = MGDANConfig(**{**asdict(cfg_asym), "use_metabolic_gate": False})
            models = {
                "Dense_MLP": DenseMLPBaseline(784, h_dense_a, 10).to(device),
                "CBP_MLP": CBPBaseline(784, h_dense_a, 10, replacement_rate=5e-3, maturity_threshold=50).to(device),
                "Online_EWC": OnlineEWCBaseline(784, h_dense_a, 10, ewc_lambda=400.0).to(device),
                "AblA_NoMeta": MGDANLayer(cfg_asym_nometa, snp_shrink=1e-3, snp_noise=1e-3).to(device),
                "FrozenSlot_MoE": FrozenSlotMoEBaseline(cfg_asym, freeze_steps=40).to(device),
                "MGDAN": mgdan_a,
            }
        elif benchmark == "plasticity_stress":
            mgdan_p = MGDANLayer(cfg_plast).to(device)
            h_dense_p = match_mlp_hidden(mgdan_p.memory_audit()["total_trainable"], 784, 10)
            models = {
                "Dense_MLP": DenseMLPBaseline(784, h_dense_p, 10, activation="relu").to(device),
                "CBP_MLP": CBPBaseline(784, h_dense_p, 10, replacement_rate=5e-3, maturity_threshold=50, activation="relu").to(device),
                "FrozenSlot_MoE": FrozenSlotMoEBaseline(cfg_plast, freeze_steps=40).to(device),
                "MGDAN": mgdan_p,
            }
        elif benchmark == "deep_asymmetric_revisiting":
            models = build_deep_models(
                784, 128, 10, device, activation="silu",
                include_ewc=True, include_ncm=True, include_flat_tau=True,
                basis_rank=0, d_plastic=64, use_layernorm=True,
            )
        elif benchmark == "deep_split_fmnist":
            models = build_deep_models(
                784, 128, 10, device, activation="silu",
                include_ewc=True, include_ncm=True, include_flat_tau=True,
                basis_rank=0, d_plastic=64, use_layernorm=True,
            )
        elif benchmark == "deep_plasticity_stress":
            models = build_deep_models(
                784, 128, 10, device, activation="relu",
                include_ewc=False, include_ncm=False, include_flat_tau=False,
                basis_rank=0, d_plastic=64, use_layernorm=False,
            )
        else:
            models = build_flat_models(cfg, device)

        for name, model in models.items():
            if name in completed[seed_key]:
                res = completed[seed_key][name]
                all_runs.setdefault(name, []).append(res)
                continue

            torch.manual_seed(seed + 100)
            if benchmark == "permuted_mnist":
                res = eval_permuted_mnist(model, X_tr, y_tr, X_te, y_te, perms, steps_per_task=steps_per_task, device=device)
            elif benchmark in ("asymmetric_revisiting", "deep_asymmetric_revisiting"):
                res = eval_asymmetric_revisiting(model, X_tr, y_tr, X_te, y_te, perms, asym_steps, device=device)
            elif benchmark in ("plasticity_stress", "deep_plasticity_stress"):
                res = eval_plasticity_stress(model, X_tr, y_tr, X_te, y_te, perms, steps_per_task=steps_per_task, device=device)
            elif benchmark == "continual_bandit":
                res = eval_continual_bandit(model, regimes, steps_per_regime=steps_per_task, device=device)
            elif benchmark == "split_cifar100":
                res = eval_split_class_il(
                    model, X_tr, y_tr, X_te, y_te, num_tasks=10, classes_per_task=10,
                    steps_per_task=steps_per_task, lr=1.5e-3, device=device,
                )
            elif benchmark == "split_cifar100_v1":
                res = eval_split_class_il(
                    model, Z_tr, y_tr, Z_te, y_te, num_tasks=10, classes_per_task=10,
                    steps_per_task=steps_per_task, lr=2e-3, device=device,
                )
            else:
                res = eval_split_class_il(
                    model, X_tr, y_tr, X_te, y_te, num_tasks=5, classes_per_task=2,
                    steps_per_task=steps_per_task, lr=2e-3, device=device,
                )
            completed[seed_key][name] = res
            all_runs.setdefault(name, []).append(res)
            _save_progress()
            if benchmark in ("asymmetric_revisiting", "deep_asymmetric_revisiting"):
                metric_key = "all_tasks_avg"
            elif benchmark in ("plasticity_stress", "deep_plasticity_stress"):
                metric_key = "late_plasticity"
            elif benchmark in ("permuted_mnist", "continual_bandit"):
                metric_key = "dual_harmonic"
            else:
                metric_key = "class_il_avg"
            print(f"  [Seed {seed + 1}/{num_seeds}] {name:<18} -> {metric_key}={res[metric_key]*100:5.1f}% ({res['ms_per_step']:.2f} ms/step)", flush=True)
        print(f"  Completed seed {seed + 1}/{num_seeds}", flush=True)

    summary: Dict[str, Dict[str, float]] = {}
    if benchmark == "split_cifar100":
        mgdan_key = "MGDAN_Conv"
    elif benchmark.startswith("deep_"):
        mgdan_key = "DeepMGDAN"
    else:
        mgdan_key = "MGDAN"
    if benchmark in ("asymmetric_revisiting", "deep_asymmetric_revisiting"):
        primary_key = "all_tasks_avg"
    elif benchmark in ("plasticity_stress", "deep_plasticity_stress"):
        primary_key = "late_plasticity"
    elif benchmark in ("permuted_mnist", "continual_bandit"):
        primary_key = "dual_harmonic"
    else:
        primary_key = "class_il_avg"
    mgdan_primary = [r[primary_key] for r in all_runs[mgdan_key]]

    for name, runs in all_runs.items():
        agg: Dict[str, float] = {}
        for k in runs[0].keys():
            mean, std, ci95 = compute_ci95([r[k] for r in runs])
            agg[f"{k}_mean"] = mean
            agg[f"{k}_std"] = std
            agg[f"{k}_ci95"] = ci95
        agg["p_vs_mgdan"] = 1.0 if name == mgdan_key else welch_t_test_pvalue(mgdan_primary, [r[primary_key] for r in runs])
        summary[name] = agg

    if benchmark == "permuted_mnist":
        print("\n| Model | Early P. | Late P. | Anchor Ret. | All-Stream Ret | Dual Harmonic (95% CI) | p vs MGDAN | ms/step | Mem (MB) | Eff.SynOps(K) | Act.Spars | Dormant | Eff.Rank |")
        print("| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |")
        for name, a in summary.items():
            print(
                f"| {name:<13} | {a['early_plasticity_mean']*100:5.1f}% "
                f"| {a['late_plasticity_mean']*100:5.1f}±{a['late_plasticity_std']*100:3.1f}% "
                f"| {a['anchor_retention_mean']*100:5.1f}±{a['anchor_retention_std']*100:3.1f}% "
                f"| {a['all_stream_ret_mean']*100:5.1f}±{a['all_stream_ret_std']*100:3.1f}% "
                f"| **{a['dual_harmonic_mean']*100:5.1f}±{a['dual_harmonic_ci95']*100:3.1f}%** "
                f"| {a['p_vs_mgdan']:8.2e} "
                f"| {a['ms_per_step_mean']:6.3f} | {a['total_mem_kb_mean']/1024.0:6.2f} "
                f"| {a['eff_synops_mean']/1e3:8.1f} | {a['act_sparsity_mean']*100:5.1f}% "
                f"| {a['dormant_ratio_mean']*100:5.1f}% | {a['effective_rank_mean']:6.1f} |"
            )
    elif benchmark in ("asymmetric_revisiting", "deep_asymmetric_revisiting"):
        print("\n| Model | All-Tasks Avg (95% CI) | Long-Task Acc | Short-Task Ret | Revisit Acc | p vs MGDAN | ms/step | Mem (MB) | Eff.SynOps(K) | Dormant | Eff.Rank |")
        print("| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |")
        for name, a in summary.items():
            print(
                f"| {name:<14} | **{a['all_tasks_avg_mean']*100:5.1f}±{a['all_tasks_avg_ci95']*100:3.1f}%** "
                f"| {a['long_task_acc_mean']*100:5.1f}±{a['long_task_acc_std']*100:3.1f}% "
                f"| {a['short_task_ret_mean']*100:5.1f}±{a['short_task_ret_std']*100:3.1f}% "
                f"| {a['revisit_acc_mean']*100:5.1f}% "
                f"| {a['p_vs_mgdan']:8.2e} "
                f"| {a['ms_per_step_mean']:6.3f} | {a['total_mem_kb_mean']/1024.0:6.2f} "
                f"| {a['eff_synops_mean']/1e3:8.1f} | {a['dormant_ratio_mean']*100:5.1f}% | {a['effective_rank_mean']:6.1f} |"
            )
    elif benchmark in ("plasticity_stress", "deep_plasticity_stress"):
        print("\n| Model | Early P. | Late P. (95% CI) | Drop (E-L) | Anchor Ret | All-Stream Ret | p vs MGDAN | ms/step | Mem (MB) | Eff.SynOps(K) | Dormant | Eff.Rank |")
        print("| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |")
        for name, a in summary.items():
            print(
                f"| {name:<14} | {a['early_plasticity_mean']*100:5.1f}% "
                f"| **{a['late_plasticity_mean']*100:5.1f}±{a['late_plasticity_ci95']*100:3.1f}%** "
                f"| {a['plasticity_drop_mean']*100:+5.1f}% "
                f"| {a['anchor_retention_mean']*100:5.1f}% "
                f"| {a['all_stream_ret_mean']*100:5.1f}% "
                f"| {a['p_vs_mgdan']:8.2e} "
                f"| {a['ms_per_step_mean']:6.3f} | {a['total_mem_kb_mean']/1024.0:6.2f} "
                f"| {a['eff_synops_mean']/1e3:8.1f} | {a['dormant_ratio_mean']*100:5.1f}% | {a['effective_rank_mean']:6.1f} |"
            )
    elif benchmark == "continual_bandit":
        print("\n| Model | Online Adapt | Zero-Shot Regime Recall | Dual Harmonic (95% CI) | p vs MGDAN | ms/step | Mem (KB) | Eff.SynOps(K) | Act.Spars | Dormant | Eff.Rank |")
        print("| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |")
        for name, a in summary.items():
            print(
                f"| {name:<13} | {a['online_adapt_mean']*100:5.1f}±{a['online_adapt_std']*100:3.1f}% "
                f"| {a['regime_recall_mean']*100:5.1f}±{a['regime_recall_std']*100:3.1f}% "
                f"| **{a['dual_harmonic_mean']*100:5.1f}±{a['dual_harmonic_ci95']*100:3.1f}%** "
                f"| {a['p_vs_mgdan']:8.2e} "
                f"| {a['ms_per_step_mean']:6.3f} | {a['total_mem_kb_mean']:6.1f} "
                f"| {a['eff_synops_mean']/1e3:8.1f} | {a['act_sparsity_mean']*100:5.1f}% "
                f"| {a['dormant_ratio_mean']*100:5.1f}% | {a['effective_rank_mean']:6.1f} |"
            )
    else:
        print("\n| Model | Class-IL Avg (95% CI) | Old Tasks Ret | Last Task | p vs MGDAN | ms/step | Mem (MB) | Eff.SynOps(K) | Act.Spars | Dormant | Eff.Rank |")
        print("| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |")
        for name, a in summary.items():
            print(
                f"| {name:<13} | **{a['class_il_avg_mean']*100:5.1f}±{a['class_il_avg_ci95']*100:3.1f}%** "
                f"| {a['old_tasks_ret_mean']*100:5.1f}±{a['old_tasks_ret_std']*100:3.1f}% "
                f"| {a['last_task_acc_mean']*100:5.1f}% "
                f"| {a['p_vs_mgdan']:8.2e} "
                f"| {a['ms_per_step_mean']:6.3f} | {a['total_mem_kb_mean']/1024.0:6.2f} "
                f"| {a['eff_synops_mean']/1e3:8.1f} | {a['act_sparsity_mean']*100:5.1f}% "
                f"| {a['dormant_ratio_mean']*100:5.1f}% | {a['effective_rank_mean']:6.1f} |"
            )

    if benchmark.startswith("deep_"):
        print("\n[Per-Layer Final Metabolic Budgets (Bottom-Up Maturation Check)]")
        for mname in ("DeepMGDAN", "DeepMGDAN_FlatTau"):
            if mname in summary:
                a = summary[mname]
                print(
                    f"  {mname:<18}: E_0={a['budget_l0_mean']:.3f}, "
                    f"E_1={a['budget_l1_mean']:.3f}, E_2={a['budget_l2_mean']:.3f}"
                )

    out_path = os.path.join("research", "candidate1_dendritic_astrocyte", f"{save_prefix}_{benchmark}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark",
        type=str,
        choices=[
            "permuted_mnist",
            "split_fmnist",
            "split_cifar100",
            "split_cifar100_v1",
            "continual_bandit",
            "asymmetric_revisiting",
            "plasticity_stress",
            "deep_asymmetric_revisiting",
            "deep_split_fmnist",
            "deep_plasticity_stress",
        ],
        required=True,
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--tasks", type=int, default=200)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--save_prefix", type=str, default="phase_a2")
    args = parser.parse_args()
    run_benchmark(args.benchmark, args.seeds, args.tasks, args.steps, args.data_dir, args.save_prefix)
