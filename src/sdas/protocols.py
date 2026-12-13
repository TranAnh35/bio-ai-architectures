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

from .baselines_cl import ACIL, CosineNCM, RanPAC
from .diagnostics import (
    audit_benchmark_run,
    compute_dormant_ratio,
    compute_effective_rank,
    compute_macro_f1,
    compute_total_memory_kb,
)
from .models_baselines import ContinualModelBase


def _is_analytic(model: ContinualModelBase) -> bool:
    return isinstance(model, (CosineNCM, RanPAC, ACIL)) or isinstance(
        getattr(model, "base", None), (CosineNCM, RanPAC, ACIL)
    )


def _train_step(
    model: ContinualModelBase,
    optimizer: torch.optim.Optimizer,
    xb: torch.Tensor,
    yb: torch.Tensor,
) -> torch.Tensor:
    if _is_analytic(model):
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
def _eval_full_logits(
    model: ContinualModelBase,
    X: torch.Tensor,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    model.eval()
    logits_list: List[torch.Tensor] = []
    hiddens: List[torch.Tensor] = []
    n = int(X.shape[0])
    for i in range(0, n, chunk_size):
        logits_list.append(model(X[i : i + chunk_size]))
        h = model.get_last_hidden()
        if h is not None and len(hiddens) < 4:
            hiddens.append(h[:128])
    logits = torch.cat(logits_list, dim=0)
    h_cat = torch.cat(hiddens, dim=0) if hiddens else None
    return logits, h_cat


@torch.no_grad()
def _eval_full_tensor(
    model: ContinualModelBase,
    X: torch.Tensor,
    y: torch.Tensor,
    chunk_size: int = 512,
) -> tuple[float, int, Optional[torch.Tensor]]:
    logits, h_cat = _eval_full_logits(model, X, chunk_size=chunk_size)
    preds = logits.argmax(dim=-1)
    acc = float((preds == y).float().mean().item())
    return acc, int(X.shape[0]), h_cat


@torch.no_grad()
def _eval_full_metrics(
    model: ContinualModelBase,
    X: torch.Tensor,
    y: torch.Tensor,
    chunk_size: int = 512,
) -> tuple[float, float, int, Optional[torch.Tensor], torch.Tensor]:
    logits, h_cat = _eval_full_logits(model, X, chunk_size=chunk_size)
    preds = logits.argmax(dim=-1)
    acc = float((preds == y).float().mean().item())
    mf1 = compute_macro_f1(preds, y, num_classes=int(logits.shape[-1]))
    return acc, mf1, int(X.shape[0]), h_cat, logits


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
    use_external_sched = (not _is_analytic(model)) and (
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

    iid_acc, macro_f1, test_eval_count, h_cat, _ = _eval_full_metrics(model, X_te, y_te)
    mem = compute_total_memory_kb(model, optimizer)
    act_spars = float((h_cat.abs() < 1e-4).float().mean().item()) if h_cat is not None else 0.0
    stamp = audit_benchmark_run(
        model, X_tr, y_tr, X_te, y_te, epochs, train_samples_seen, test_eval_count, last_loss
    )
    return {
        "iid_acc": iid_acc,
        "macro_f1": macro_f1,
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
    allow_task_id_eval: bool = False,
    class_order: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Track 1B & Track 2: Strict Class-IL (full epochs, 100% on_task_end, 100% test set, per-task AIA).

    `allow_task_id_eval` defaults to False so Class-IL models NEVER receive task IDs at test time
    (only set True for explicit Task-IL Oracles such as `XdG+SI (Oracle)`).
    """
    optimizer = model.build_optimizer(lr=lr, weight_decay=0.0, optimizer_type="adamw")
    total_classes = num_tasks * classes_per_task
    order = list(class_order) if class_order is not None else list(range(total_classes))
    task_class_lists = [order[t * classes_per_task : (t + 1) * classes_per_task] for t in range(num_tasks)]

    t_wall0 = time.perf_counter()
    train_sec = 0.0
    consolidation_sec = 0.0
    total_steps = 0
    train_samples_seen = 0
    total_train_in_tasks = 0
    last_loss_t = torch.tensor(0.0, device=device)
    per_task_aia: List[float] = []
    seen_classes: List[int] = []
    n_tasks = len(task_class_lists)
    acc_matrix: List[List[float]] = [[0.0] * n_tasks for _ in range(n_tasks)]

    for t_idx, t_classes in enumerate(task_class_lists):
        model.train()
        c_lo, c_hi = min(t_classes), max(t_classes) + 1
        model.set_active_classes(c_lo, c_hi)
        model.set_task_id(t_idx)
        cls_tensor = torch.tensor(t_classes, device=y_tr.device, dtype=y_tr.dtype)
        mask = torch.isin(y_tr, cls_tensor)
        Xt, yt = X_tr[mask], y_tr[mask]
        n_t = int(Xt.shape[0])
        total_train_in_tasks += n_t
        steps_t = max(1, epochs_per_task * ((n_t + batch_size - 1) // batch_size))
        use_external_sched = (not _is_analytic(model)) and (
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

        # Per-task accuracy matrix R[t_idx][prev_idx] & Average Incremental Accuracy (AIA)
        seen_classes.extend(t_classes)
        seen_accs: List[float] = []
        for prev_idx in range(t_idx + 1):
            if allow_task_id_eval:
                model.set_task_id(prev_idx)
            p_t = torch.tensor(task_class_lists[prev_idx], device=y_te.device, dtype=y_te.dtype)
            m_p = torch.isin(y_te, p_t)
            acc_p, _, _ = _eval_full_tensor(model, X_te[m_p], y_te[m_p])
            acc_matrix[t_idx][prev_idx] = acc_p
            seen_accs.append(acc_p)
        per_task_aia.append(sum(seen_accs) / max(1, len(seen_accs)))

        if progress_cb is not None:
            progress_cb(t_idx + 1, len(task_class_lists), acc_matrix[t_idx][t_idx], time.perf_counter() - t_wall0)

    ms_per_step = (train_sec * 1000.0) / max(1, total_steps)
    consolidation_ms = consolidation_sec * 1000.0
    last_loss = float(last_loss_t.item())

    per_task_acc: List[float] = []
    per_task_wp: List[float] = []
    per_task_tp: List[float] = []
    all_final_preds: List[torch.Tensor] = []
    all_final_targets: List[torch.Tensor] = []
    eval_hiddens: List[torch.Tensor] = []
    test_eval_total = 0
    num_out_classes: Optional[int] = None
    for t_idx, t_classes in enumerate(task_class_lists):
        if allow_task_id_eval:
            model.set_task_id(t_idx)
        cls_tensor = torch.tensor(t_classes, device=y_te.device, dtype=y_te.dtype)
        mask = torch.isin(y_te, cls_tensor)
        acc_t, _, n_ev, h_t, logits_t = _eval_full_metrics(model, X_te[mask], y_te[mask])
        num_out_classes = int(logits_t.shape[-1])
        preds_t = logits_t.argmax(dim=-1)
        yt_m = y_te[mask]
        all_final_preds.append(preds_t)
        all_final_targets.append(yt_m)

        # WP (Within-Task / Task-IL accuracy) & TP (Task-ID Prediction accuracy)
        wp_idx = logits_t[:, cls_tensor].argmax(dim=-1)
        wp_preds = cls_tensor[wp_idx]
        per_task_wp.append(float((wp_preds == yt_m).float().mean().item()))
        per_task_tp.append(float(torch.isin(preds_t, cls_tensor).float().mean().item()))

        per_task_acc.append(acc_t)
        acc_matrix[n_tasks - 1][t_idx] = acc_t
        test_eval_total += n_ev
        if h_t is not None:
            eval_hiddens.append(h_t)

    h_cat = torch.cat(eval_hiddens, dim=0) if eval_hiddens else None
    avg_class_il = sum(per_task_acc) / max(1, len(per_task_acc))
    old_ret = sum(per_task_acc[:-1]) / max(1, len(per_task_acc) - 1)
    aia = sum(per_task_aia) / max(1, len(per_task_aia))
    task_il_avg = sum(per_task_wp) / max(1, len(per_task_wp))
    tp_acc = sum(per_task_tp) / max(1, len(per_task_tp))
    if n_tasks > 1:
        forgetting = sum(
            max(acc_matrix[t][i] for t in range(i, n_tasks)) - acc_matrix[n_tasks - 1][i]
            for i in range(n_tasks - 1)
        ) / float(n_tasks - 1)
        bwt = sum(acc_matrix[n_tasks - 1][i] - acc_matrix[i][i] for i in range(n_tasks - 1)) / float(n_tasks - 1)
    else:
        forgetting, bwt = 0.0, 0.0
    macro_f1 = (
        compute_macro_f1(torch.cat(all_final_preds, dim=0), torch.cat(all_final_targets, dim=0), num_classes=num_out_classes)
        if all_final_preds
        else 0.0
    )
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
        "macro_f1": macro_f1,
        "aia": aia,
        "old_tasks_ret": old_ret,
        "last_task_acc": per_task_acc[-1],
        "forgetting": forgetting,
        "bwt": bwt,
        "task_il_avg": task_il_avg,
        "tp_acc": tp_acc,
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


def eval_boundary_free_stream(
    model: ContinualModelBase,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    num_segments: int = 5,
    classes_per_segment: int = 2,
    blurry_frac: float = 0.25,
    epochs_per_segment: int = 5,
    batch_size: int = 128,
    lr: float = 2e-3,
    device: torch.device = torch.device("cpu"),
    progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
) -> Dict[str, Any]:
    """Task-Boundary-Free Blurry Streaming Class-IL (ZERO `on_task_end`, ZERO `set_task_id`, ZERO `set_active_classes`).

    Partition `(X_tr, y_tr)` into `num_segments` overlapping blurry phases (75% primary classes +
    25% blurry overlap from other classes), visiting 100% of samples exactly `epochs_per_segment`
    times. Models adapt strictly online via `_train_step` + `model.online_capture_step(xb, yb)`.
    """
    optimizer = model.build_optimizer(lr=lr, weight_decay=0.0, optimizer_type="adamw")
    total_classes = num_segments * classes_per_segment
    seg_indices: List[List[torch.Tensor]] = [[] for _ in range(num_segments)]

    for seg_idx in range(num_segments):
        c_lo = seg_idx * classes_per_segment
        c_hi = (seg_idx + 1) * classes_per_segment
        idx_c = torch.nonzero((y_tr >= c_lo) & (y_tr < c_hi), as_tuple=False).squeeze(-1)
        perm_c = idx_c[torch.randperm(int(idx_c.shape[0]), device=device)]
        n_c = int(perm_c.shape[0])
        n_blur = int(round(n_c * blurry_frac))
        n_main = n_c - n_blur
        seg_indices[seg_idx].append(perm_c[:n_main])
        if n_blur > 0 and num_segments > 1:
            other_segs = [s for s in range(num_segments) if s != seg_idx]
            chunks = torch.chunk(perm_c[n_main:], len(other_segs))
            for s_dst, ch in zip(other_segs, chunks):
                if ch.numel() > 0:
                    seg_indices[s_dst].append(ch)

    segments = [torch.cat(parts, dim=0) for parts in seg_indices]
    total_train_in_stream = sum(int(s.shape[0]) for s in segments)

    t_wall0 = time.perf_counter()
    train_sec = 0.0
    total_steps = 0
    train_samples_seen = 0
    last_loss_t = torch.tensor(0.0, device=device)

    model.train()
    for seg_idx, seg_idx_t in enumerate(segments):
        n_s = int(seg_idx_t.shape[0])
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_s0 = time.perf_counter()
        for _ in range(epochs_per_segment):
            order = seg_idx_t[torch.randperm(n_s, device=device)]
            for i in range(0, n_s, batch_size):
                idx = order[i : i + batch_size]
                xb, yb = X_tr[idx], y_tr[idx]
                last_loss_t = _train_step(model, optimizer, xb, yb)
                model.online_capture_step(xb, yb)
                train_samples_seen += int(idx.shape[0])
                total_steps += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_sec += time.perf_counter() - t_s0
        if progress_cb is not None:
            acc_so_far, _, _ = _eval_full_tensor(model, X_te, y_te)
            progress_cb(seg_idx + 1, num_segments, acc_so_far, time.perf_counter() - t_wall0)

    ms_per_step = (train_sec * 1000.0) / max(1, total_steps)
    last_loss = float(last_loss_t.item())

    per_seg_acc: List[float] = []
    all_seg_preds: List[torch.Tensor] = []
    all_seg_targets: List[torch.Tensor] = []
    eval_hiddens: List[torch.Tensor] = []
    test_eval_total = 0
    num_out_classes: Optional[int] = None
    for seg_idx in range(num_segments):
        c_lo = seg_idx * classes_per_segment
        c_hi = (seg_idx + 1) * classes_per_segment
        mask = (y_te >= c_lo) & (y_te < c_hi)
        acc_s, _, n_ev, h_s, logits_s = _eval_full_metrics(model, X_te[mask], y_te[mask])
        num_out_classes = int(logits_s.shape[-1])
        all_seg_preds.append(logits_s.argmax(dim=-1))
        all_seg_targets.append(y_te[mask])
        per_seg_acc.append(acc_s)
        test_eval_total += n_ev
        if h_s is not None:
            eval_hiddens.append(h_s)

    h_cat = torch.cat(eval_hiddens, dim=0) if eval_hiddens else None
    avg_class_il = sum(per_seg_acc) / max(1, len(per_seg_acc))
    old_ret = sum(per_seg_acc[:-1]) / max(1, len(per_seg_acc) - 1)
    macro_f1 = (
        compute_macro_f1(torch.cat(all_seg_preds, dim=0), torch.cat(all_seg_targets, dim=0), num_classes=num_out_classes)
        if all_seg_preds
        else 0.0
    )
    mem = compute_total_memory_kb(model, optimizer)
    act_spars = float((h_cat.abs() < 1e-4).float().mean().item()) if h_cat is not None else 0.0

    active_tr = torch.empty(total_train_in_stream)
    active_te = torch.empty(test_eval_total)
    stamp = audit_benchmark_run(
        model, active_tr, active_tr, active_te, active_te,
        epochs_per_segment, train_samples_seen, test_eval_total, last_loss,
    )
    del total_classes
    return {
        "class_il_avg": avg_class_il,
        "macro_f1": macro_f1,
        "old_tasks_ret": old_ret,
        "last_task_acc": per_seg_acc[-1],
        "ms_per_step": ms_per_step,
        "consolidation_ms": 0.0,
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
