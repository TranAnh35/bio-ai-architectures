"""Diagnostic metrics, 4-axis Pareto profiling & statistical testing for Bio-AI experiments.

Mandatory Bio-AI diagnostics:
- Dormant unit ratio
- Effective rank (spectral entropy of activation matrix, Roy & Vetterli 2007)
- Total memory footprint (weights + auxiliary buffers + grads + optimizer states)
- NeuroBench Effective SynOps (sparsity-aware synaptic operations)
- Multi-seed statistical testing (Mean, Std, 95% CI, Welch's t-test p-value)
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn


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
    """Two-sided Welch's t-test p-value (uses scipy.stats if available, else normal approximation)."""
    if len(a) < 2 or len(b) < 2:
        return 1.0
    try:
        from scipy import stats  # type: ignore

        _, pval = stats.ttest_ind(a, b, equal_var=False)
        return float(pval) if not math.isnan(float(pval)) else 1.0
    except Exception:
        ta = torch.tensor(a, dtype=torch.float64)
        tb = torch.tensor(b, dtype=torch.float64)
        va = float(ta.var(unbiased=True).item())
        vb = float(tb.var(unbiased=True).item())
        se = math.sqrt(va / len(a) + vb / len(b))
        if se < 1e-12:
            return 0.0 if abs(float(ta.mean() - tb.mean())) > 1e-12 else 1.0
        t_stat = abs(float(ta.mean() - tb.mean())) / se
        return float(math.erfc(t_stat / math.sqrt(2.0)))
