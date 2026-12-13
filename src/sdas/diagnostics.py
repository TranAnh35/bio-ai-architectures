"""Diagnostic metrics, 4-axis Pareto profiling & statistical testing for Bio-AI experiments.

Mandatory Bio-AI diagnostics:
- Dormant unit ratio
- Effective rank (spectral entropy of activation matrix, Roy & Vetterli 2007)
- Total memory footprint (weights + auxiliary buffers + grads + optimizer states)
- NeuroBench Effective SynOps (sparsity-aware synaptic operations)
- Multi-seed statistical testing (Mean, Std, 95% CI, Welch's t-test p-value)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sized, Tuple

import torch
import torch.nn as nn


@torch.no_grad()
def compute_macro_f1(
    preds: torch.Tensor, targets: torch.Tensor, num_classes: Optional[int] = None
) -> float:
    """Unweighted Macro-F1 across all classes present in `targets` (handles imbalanced clinical datasets)."""
    p = preds.detach().long().reshape(-1)
    y = targets.detach().long().reshape(-1)
    if y.numel() == 0:
        return 0.0
    n_cls = int(num_classes) if num_classes is not None else int(max(int(p.max().item()), int(y.max().item())) + 1)
    f1s: List[float] = []
    for c in range(n_cls):
        y_c = y == c
        if not bool(y_c.any().item()):
            continue
        p_c = p == c
        tp = int((p_c & y_c).sum().item())
        fp = int((p_c & ~y_c).sum().item())
        fn = int((~p_c & y_c).sum().item())
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / float(denom)) if denom > 0 else 0.0)
    return float(sum(f1s) / max(1, len(f1s)))


@torch.no_grad()
def compute_dormant_ratio(activations: torch.Tensor, eps: float = 1e-2) -> float:
    """Fraction of hidden units whose mean absolute activation falls below eps."""
    if activations is None or activations.numel() == 0:
        return 0.0
    unit_means = activations.abs().mean(dim=0)
    return float((unit_means < eps).float().mean().item())


@torch.no_grad()
def compute_effective_rank(activations: torch.Tensor, eps: float = 1e-12) -> float:
    """Effective rank via exponential Shannon entropy of normalized singular values."""
    if activations is None or activations.ndim != 2 or min(activations.shape) < 2:
        return 0.0
    centered = activations.float() - activations.float().mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(centered)
    s_sum = s.sum()
    if s_sum <= eps:
        return 0.0
    p = (s / s_sum).clamp(min=eps)
    entropy = -(p * p.log()).sum()
    return float(torch.exp(entropy).item())


def compute_total_memory_kb(model: nn.Module, optimizer: torch.optim.Optimizer) -> Dict[str, float]:
    """Compute exact memory footprint in KB across weights, auxiliary buffers, grads, and optimizer states."""
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    grad_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())

    opt_bytes = 0
    for state in optimizer.state.values():
        for v in state.values():
            if isinstance(v, torch.Tensor):
                opt_bytes += v.numel() * v.element_size()
    if hasattr(optimizer, "extra_memory_bytes") and callable(optimizer.extra_memory_bytes):
        opt_bytes += int(optimizer.extra_memory_bytes())

    total_bytes = weight_bytes + grad_bytes + buffer_bytes + opt_bytes
    return {
        "weights_kb": weight_bytes / 1024.0,
        "buffers_kb": buffer_bytes / 1024.0,
        "opt_and_grad_kb": (grad_bytes + opt_bytes) / 1024.0,
        "total_kb": total_bytes / 1024.0,
    }


def compute_ci95(vals: List[float]) -> Tuple[float, float, float]:
    """Return (mean, std, half_width_95ci) using exact Student-t critical value for small n."""
    n = len(vals)
    if n == 0:
        return 0.0, 0.0, 0.0
    t_vals = torch.tensor(vals, dtype=torch.float64)
    mean = float(t_vals.mean().item())
    if n == 1:
        return mean, 0.0, 0.0
    std = float(t_vals.std(unbiased=True).item())
    # Two-sided 95% t critical values for df = 1..10, fallback 1.96
    t_crit_table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
    t_crit = t_crit_table.get(n - 1, 1.96)
    ci95 = t_crit * std / math.sqrt(n)
    return mean, std, ci95


def welch_t_test_pvalue(a: List[float], b: List[float]) -> float:
    """Two-sided Welch's t-test p-value (exact centered float64 moments + Welch-Satterthwaite df)."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 1.0
    ta = torch.tensor(a, dtype=torch.float64)
    tb = torch.tensor(b, dtype=torch.float64)
    ma = float(ta.mean().item())
    mb = float(tb.mean().item())
    va = float(((ta - ma) ** 2).sum().item()) / float(na - 1)
    vb = float(((tb - mb) ** 2).sum().item()) / float(nb - 1)
    sa = va / float(na)
    sb = vb / float(nb)
    se2 = sa + sb
    if se2 <= 1e-30:
        return 0.0 if abs(ma - mb) > 1e-12 else 1.0
    t_stat = abs(ma - mb) / math.sqrt(se2)
    denom = (sa * sa) / float(na - 1) + (sb * sb) / float(nb - 1)
    df = (se2 * se2) / max(denom, 1e-30)
    try:
        from scipy import stats  # type: ignore

        pval = float(2.0 * stats.t.sf(t_stat, df))
        return pval if not math.isnan(pval) else 1.0
    except Exception:
        return float(math.erfc(t_stat / math.sqrt(2.0)))


@dataclass(frozen=True)
class AuditStamp:
    """Immutable audit record capturing parameter/buffer counts, 100% data coverage & runtime invariants."""

    model_class: str
    trainable_params: int
    aux_buffers: int
    epochs_completed: int
    train_samples_seen: int
    train_dataset_size: int
    test_samples_eval: int
    test_dataset_size: int
    final_train_loss: float
    data_coverage_ok: bool
    finite_ok: bool = True
    spine_conservation_ok: bool = True


def audit_benchmark_run(
    model: nn.Module,
    X_tr: Sized,
    y_tr: Any,
    X_te: Sized,
    y_te: Any,
    epochs_completed: int,
    train_samples_seen: int,
    test_samples_eval: int,
    final_train_loss: float,
) -> AuditStamp:
    """Build an AuditStamp verifying full train/test sample coverage, finite state, and spine conservation."""
    del y_tr, y_te
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    aux_buffers = int(sum(b.numel() for b in model.buffers()))
    train_size = len(X_tr)
    test_size = len(X_te)
    coverage_ok = bool(
        train_samples_seen == epochs_completed * train_size
        and test_samples_eval == test_size
    )
    finite_ok = bool(
        math.isfinite(float(final_train_loss))
        and all(bool(torch.isfinite(p.detach()).all().item()) for p in model.parameters())
    )
    spine_conservation_ok = True
    for mod in model.modules():
        if hasattr(mod, "A_owner") and hasattr(mod, "S"):
            a_own = getattr(mod, "A_owner")
            if isinstance(a_own, torch.Tensor):
                col_sum = a_own.sum(dim=0)
                non_overlap = float(col_sum.max().item()) <= 1.0 + 1e-5
                alloc_plus_free = float(a_own.sum().item() + (1.0 - col_sum).clamp(min=0.0).sum().item())
                conserved = abs(alloc_plus_free - float(getattr(mod, "S"))) <= 1e-4
                if not (non_overlap and conserved):
                    spine_conservation_ok = False
                    break
    return AuditStamp(
        model_class=type(model).__name__,
        trainable_params=trainable_params,
        aux_buffers=aux_buffers,
        epochs_completed=int(epochs_completed),
        train_samples_seen=int(train_samples_seen),
        train_dataset_size=int(train_size),
        test_samples_eval=int(test_samples_eval),
        test_dataset_size=int(test_size),
        final_train_loss=float(final_train_loss),
        data_coverage_ok=coverage_ok,
        finite_ok=finite_ok,
        spine_conservation_ok=spine_conservation_ok,
    )


def evaluate_gates(
    iid_acc_mgdan: float,
    iid_acc_dense: float,
    ms_mgdan: float,
    ms_dense: float,
    ablation_deltas: Dict[str, float],
) -> Dict[str, object]:
    """Evaluate Gate 1 (IID parity) and Gate 2 (positive ablation deltas), listing failures first.

    Speed (`speed_ratio = ms_mgdan / ms_dense`) is reported as a Pareto metric, not a hard fail gate.
    """
    failures: List[str] = []

    acc_ok = iid_acc_mgdan >= iid_acc_dense - 0.01
    if not acc_ok:
        failures.append(
            f"Gate1-Accuracy FAIL: mgdan={iid_acc_mgdan*100:.2f}% < dense-1.0%={(iid_acc_dense - 0.01)*100:.2f}%"
        )

    speed_ratio = float(ms_mgdan / max(ms_dense, 1e-9))
    gate1_pass = bool(acc_ok)

    if len(ablation_deltas) == 0:
        failures.append("Gate2-Ablations FAIL: ablation_deltas is empty")
        gate2_pass = False
    else:
        ablation_ok = True
        for name, delta in ablation_deltas.items():
            if not (delta > 0.0):
                ablation_ok = False
                failures.append(f"Gate2-Ablation '{name}' FAIL: delta={delta*100:+.2f}% <= 0.0%")
        gate2_pass = bool(ablation_ok)

    return {
        "gate1_pass": gate1_pass,
        "gate2_pass": gate2_pass,
        "speed_ratio": speed_ratio,
        "failures": failures,
    }
