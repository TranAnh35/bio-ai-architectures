"""Zero-Shortcut Benchmark Protocols (Spec 03 & 04).

Mechanically enforced contracts:
- ZERO random-with-replacement subsampling (every epoch visits 100% of samples via randperm).
- ZERO data truncation in on_task_end (100% of task Xt, yt passed).
- ZERO test-set truncation (100% of X_te, y_te evaluated).
- Mandatory frozen AuditStamp returned by every evaluator.
- Co-designed `model.build_optimizer()` & `model.compute_task_loss()` hooks (baselines stay 100% standard).
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

import torch

from .baselines_cl import CosineNCM, RanPAC
from .diagnostics import (
    audit_benchmark_run,
    compute_dormant_ratio,
    compute_effective_rank,
    compute_total_memory_kb,
)
from .models_native import ContinualModelBase


def _train_step(
    model: ContinualModelBase,
    optimizer: torch.optim.Optimizer,
    xb: torch.Tensor,
    yb: torch.Tensor,
) -> torch.Tensor:
    if isinstance(model, (CosineNCM, RanPAC)):
        return xb.new_zeros(())
    optimizer.zero_grad(set_to_none=True)
    # Pure forward pass: ZERO target leakage into routing (Lean F1) & ZERO per-step `.item()` GPU sync!
    logits = model(xb)
    loss = model.compute_task_loss(logits, yb) + model.compute_extra_loss(xb, logits)
    loss.backward()
    model.post_backward_gate()
    optimizer.step()
    loss_det = loss.detach()
    model.set_last_loss(loss_det)
    model.post_step_update()
    return loss_det


@torch.no_grad()
def _eval_full_tensor(
    model: ContinualModelBase,
    X: torch.Tensor,
    y: torch.Tensor,
    chunk_size: int = 512,
) -> tuple[float, int, Optional[torch.Tensor]]:
    model.eval()
    preds_list: List[torch.Tensor] = []
    hiddens: List[torch.Tensor] = []
    n = int(X.shape[0])
    for i in range(0, n, chunk_size):
        preds_list.append(model(X[i : i + chunk_size]).argmax(dim=-1))
        h = model.get_last_hidden()
        if h is not None and len(hiddens) < 4:
            hiddens.append(h[:128])
    preds = torch.cat(preds_list, dim=0)
    acc = float((preds == y).float().mean().item())
    h_cat = torch.cat(hiddens, dim=0) if hiddens else None
    return acc, n, h_cat


def eval_static_iid(
    model: ContinualModelBase,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 2e-3,
    device: torch.device = torch.device("cpu"),
    progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
) -> Dict[str, Any]:
    """Track 1A: Full-epoch Static IID benchmark with AuditStamp and optional per-epoch progress callback."""
    optimizer = model.build_optimizer(lr=lr, weight_decay=1e-4, optimizer_type="adamw")
    n_tr = int(X_tr.shape[0])
    steps_per_epoch = max(1, (n_tr + batch_size - 1) // batch_size)
    use_external_sched = (not isinstance(model, (CosineNCM, RanPAC))) and (
        not getattr(model, "uses_endogenous_clock", False)
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs * steps_per_epoch))
        if use_external_sched
        else None
    )

    t_wall0 = time.perf_counter()
    train_sec = 0.0
    train_samples_seen = 0
    total_steps = 0
    last_loss_t = torch.tensor(0.0, device=device)
    model.train()
    for ep in range(epochs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_ep0 = time.perf_counter()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            last_loss_t = _train_step(model, optimizer, X_tr[idx], y_tr[idx])
            if scheduler is not None:
                scheduler.step()
            train_samples_seen += int(idx.shape[0])
            total_steps += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_sec += time.perf_counter() - t_ep0
        if progress_cb is not None:
            progress_cb(ep + 1, epochs, float(last_loss_t.item()), time.perf_counter() - t_wall0)

    ms_per_step = (train_sec * 1000.0) / max(1, total_steps)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_cons0 = time.perf_counter()
    model.on_task_end(X_tr, y_tr)
    if device.type == "cuda":
        torch.cuda.synchronize()
    consolidation_ms = (time.perf_counter() - t_cons0) * 1000.0
    last_loss = float(last_loss_t.item())

    iid_acc, test_eval_count, h_cat = _eval_full_tensor(model, X_te, y_te)
    mem = compute_total_memory_kb(model, optimizer)
    act_spars = float((h_cat.abs() < 1e-4).float().mean().item()) if h_cat is not None else 0.0
    stamp = audit_benchmark_run(
        model, X_tr, y_tr, X_te, y_te, epochs, train_samples_seen, test_eval_count, last_loss
    )
    return {
        "iid_acc": iid_acc,
        "ms_per_step": ms_per_step,
        "consolidation_ms": consolidation_ms,
        "total_mem_kb": mem["total_kb"],
        "flops_per_sample": float(model.flops_per_sample()),
        "eff_synops": float(model.effective_synops_per_sample(act_spars)),
        "act_sparsity": act_spars,
        "dormant_ratio": compute_dormant_ratio(h_cat),
        "effective_rank": compute_effective_rank(h_cat),
        "audit_stamp": stamp,
    }


def eval_split_class_il(
    model: ContinualModelBase,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    num_tasks: int,
    classes_per_task: int,
    epochs_per_task: int = 10,
    batch_size: int = 128,
    lr: float = 2e-3,
    device: torch.device = torch.device("cpu"),
    progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
) -> Dict[str, Any]:
    """Track 1B & Track 2: Strict Replay-Free Class-IL (full epochs, 100% on_task_end, 100% test set)."""
    optimizer = model.build_optimizer(lr=lr, weight_decay=0.0, optimizer_type="adamw")
    task_splits = [(t * classes_per_task, (t + 1) * classes_per_task) for t in range(num_tasks)]

    t_wall0 = time.perf_counter()
    train_sec = 0.0
    consolidation_sec = 0.0
    total_steps = 0
    train_samples_seen = 0
    total_train_in_tasks = 0
    last_loss_t = torch.tensor(0.0, device=device)

    for t_idx, (c_lo, c_hi) in enumerate(task_splits):
        model.set_active_classes(c_lo, c_hi)
        model.set_task_id(t_idx)
        mask = (y_tr >= c_lo) & (y_tr < c_hi)
        Xt, yt = X_tr[mask], y_tr[mask]
        n_t = int(Xt.shape[0])
        total_train_in_tasks += n_t
        steps_t = max(1, epochs_per_task * ((n_t + batch_size - 1) // batch_size))
        use_external_sched = (not isinstance(model, (CosineNCM, RanPAC))) and (
            not getattr(model, "uses_endogenous_clock", False)
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps_t, eta_min=lr * 0.05)
            if use_external_sched
            else None
        )

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_tr0 = time.perf_counter()
        model.train()
        for _ in range(epochs_per_task):
            perm = torch.randperm(n_t, device=device)
            for i in range(0, n_t, batch_size):
                idx = perm[i : i + batch_size]
                last_loss_t = _train_step(model, optimizer, Xt[idx], yt[idx])
                if scheduler is not None:
                    scheduler.step()
                train_samples_seen += int(idx.shape[0])
                total_steps += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_tr1 = time.perf_counter()
        train_sec += t_tr1 - t_tr0

        model.on_task_end(Xt, yt)
        if device.type == "cuda":
            torch.cuda.synchronize()
        consolidation_sec += time.perf_counter() - t_tr1

        if progress_cb is not None:
            m_te = (y_te >= c_lo) & (y_te < c_hi)
            t_acc, _, _ = _eval_full_tensor(model, X_te[m_te], y_te[m_te])
            progress_cb(t_idx + 1, len(task_splits), t_acc, time.perf_counter() - t_wall0)

    ms_per_step = (train_sec * 1000.0) / max(1, total_steps)
    consolidation_ms = consolidation_sec * 1000.0
    last_loss = float(last_loss_t.item())

    per_task_acc: List[float] = []
    eval_hiddens: List[torch.Tensor] = []
    test_eval_total = 0
    for t_idx, (c_lo, c_hi) in enumerate(task_splits):
        model.set_task_id(t_idx)
        mask = (y_te >= c_lo) & (y_te < c_hi)
        acc_t, n_ev, h_t = _eval_full_tensor(model, X_te[mask], y_te[mask])
        per_task_acc.append(acc_t)
        test_eval_total += n_ev
        if h_t is not None:
            eval_hiddens.append(h_t)

    h_cat = torch.cat(eval_hiddens, dim=0) if eval_hiddens else None
    avg_class_il = sum(per_task_acc) / max(1, len(per_task_acc))
    old_ret = sum(per_task_acc[:-1]) / max(1, len(per_task_acc) - 1)
    mem = compute_total_memory_kb(model, optimizer)
    act_spars = float((h_cat.abs() < 1e-4).float().mean().item()) if h_cat is not None else 0.0

    active_tr = torch.empty(total_train_in_tasks)
    active_te = torch.empty(test_eval_total)
    stamp = audit_benchmark_run(
        model, active_tr, active_tr, active_te, active_te,
        epochs_per_task, train_samples_seen, test_eval_total, last_loss,
    )
    return {
        "class_il_avg": avg_class_il,
        "old_tasks_ret": old_ret,
        "last_task_acc": per_task_acc[-1],
        "ms_per_step": ms_per_step,
        "consolidation_ms": consolidation_ms,
        "total_mem_kb": mem["total_kb"],
        "flops_per_sample": float(model.flops_per_sample()),
        "eff_synops": float(model.effective_synops_per_sample(act_spars)),
        "act_sparsity": act_spars,
        "dormant_ratio": compute_dormant_ratio(h_cat),
        "effective_rank": compute_effective_rank(h_cat),
        "audit_stamp": stamp,
    }


def eval_plasticity_stress(
    model: ContinualModelBase,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    perms: List[torch.Tensor],
    epochs_per_task: int = 1,
    batch_size: int = 128,
    lr: float = 1e-2,
    device: torch.device = torch.device("cpu"),
    optimizer_type: str = "adam",
    progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
) -> Dict[str, Any]:
    """Long-Horizon Plasticity (Dohare et al., Nature 2024: 1 full epoch/task, 100% test set)."""
    optimizer = model.build_optimizer(lr=lr, weight_decay=0.0, optimizer_type=optimizer_type)

    n_tr = int(X_tr.shape[0])
    task_accs: List[float] = []
    total_steps = 0
    train_samples_seen = 0
    last_loss_t = torch.tensor(0.0, device=device)

    t_wall0 = time.perf_counter()
    train_sec = 0.0
    n_perms = len(perms)
    report_every = max(1, min(10, n_perms // 10)) if n_perms >= 20 else 1
    for t_idx, perm in enumerate(perms):
        # Pre-permute task inputs once per task (bit-exact vs per-batch gather, avoids 93k wasted copies!)
        X_tr_p = X_tr[:, perm]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_tr0 = time.perf_counter()
        model.train()
        for _ in range(epochs_per_task):
            order = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, batch_size):
                idx = order[i : i + batch_size]
                last_loss_t = _train_step(model, optimizer, X_tr_p[idx], y_tr[idx])
                train_samples_seen += int(idx.shape[0])
                total_steps += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_sec += time.perf_counter() - t_tr0

        acc_t, _, _ = _eval_full_tensor(model, X_te[:, perm], y_te)
        task_accs.append(acc_t)
        if progress_cb is not None and ((t_idx + 1) % report_every == 0 or (t_idx + 1) == n_perms):
            progress_cb(t_idx + 1, n_perms, acc_t, time.perf_counter() - t_wall0)

    ms_per_step = (train_sec * 1000.0) / max(1, total_steps)
    last_loss = float(last_loss_t.item())

    anchor_accs: List[float] = []
    eval_hiddens: List[torch.Tensor] = []
    test_eval_n = 0
    for perm in perms[: min(3, len(perms))]:
        acc_a, n_ev, h_a = _eval_full_tensor(model, X_te[:, perm], y_te)
        anchor_accs.append(acc_a)
        test_eval_n = n_ev
        if h_a is not None:
            eval_hiddens.append(h_a)

    h_cat = torch.cat(eval_hiddens, dim=0) if eval_hiddens else None
    early_p = sum(task_accs[: min(10, len(task_accs))]) / max(1, min(10, len(task_accs)))
    late_p = sum(task_accs[-min(20, len(task_accs)) :]) / max(1, min(20, len(task_accs)))
    mem = compute_total_memory_kb(model, optimizer)
    act_spars = float((h_cat.abs() < 1e-4).float().mean().item()) if h_cat is not None else 0.0
    stamp = audit_benchmark_run(
        model, X_tr, y_tr, X_te, y_te,
        epochs_per_task * n_perms, train_samples_seen, test_eval_n, last_loss,
    )
    return {
        "early_plasticity": early_p,
        "late_plasticity": late_p,
        "plasticity_drop": early_p - late_p,
        "anchor_retention": sum(anchor_accs) / max(1, len(anchor_accs)),
        "ms_per_step": ms_per_step,
        "total_mem_kb": mem["total_kb"],
        "flops_per_sample": float(model.flops_per_sample()),
        "eff_synops": float(model.effective_synops_per_sample(act_spars)),
        "act_sparsity": act_spars,
        "dormant_ratio": compute_dormant_ratio(h_cat),
        "effective_rank": compute_effective_rank(h_cat),
        "audit_stamp": stamp,
    }
