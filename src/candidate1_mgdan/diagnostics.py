"""Diagnostic metrics & 4-axis Pareto profiling for Bio-AI experiments.

Mandatory Bio-AI diagnostics:
- Dormant unit ratio
- Effective rank (spectral entropy of activation matrix, Roy & Vetterli 2007)
- Total memory footprint (weights + auxiliary buffers + optimizer states)
- Wall-clock step time (CUDA synchronized when GPU is active)
"""

from __future__ import annotations

from typing import Dict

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
