"""Equal-parameter ML control baselines for TDAN Task 4 & Task 5 benchmarks (exempt from Bio ML Blacklist)."""

from __future__ import annotations

from .models import (
    DenseMLPBaseline,
    FastWeightsFiLMBaseline,
    SmallGRUBaseline,
    SoftMoEBaseline,
    build_matched_baselines,
)

__all__ = [
    "DenseMLPBaseline",
    "FastWeightsFiLMBaseline",
    "SmallGRUBaseline",
    "SoftMoEBaseline",
    "build_matched_baselines",
]
