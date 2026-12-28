"""Equal-parameter ML control baselines for TDAN Task 4 & Task 5 benchmarks (exempt from Bio ML Blacklist)."""

from __future__ import annotations

from .models import (
    CBPBaseline,
    DenseMLPBaseline,
    DenseMLPClassifierBaseline,
    EPropRSNNBaseline,
    EPropRSNNClassifierBaseline,
    EWCMLPBaseline,
    FastWeightsFiLMBaseline,
    FastWeightsFiLMClassifierBaseline,
    SmallGRUBaseline,
    SmallGRUClassifierBaseline,
    SoftMoEBaseline,
    build_extended_peer_baselines,
    build_matched_baselines,
    build_matched_ecg_baselines,
    build_matched_ecg_mlp,
    build_matched_plasticity_baselines,
    build_matched_sleep_baselines,
    warmup_cuda_baselines,
)
from .scaled_models import (
    ScaledDenseMLP,
    ScaledEPropRSNN,
    ScaledGRU,
    build_matched_scaled_baselines,
    match_scaled_width,
)

__all__ = [
    "CBPBaseline",
    "DenseMLPBaseline",
    "DenseMLPClassifierBaseline",
    "EPropRSNNBaseline",
    "EPropRSNNClassifierBaseline",
    "EWCMLPBaseline",
    "FastWeightsFiLMBaseline",
    "FastWeightsFiLMClassifierBaseline",
    "ScaledDenseMLP",
    "ScaledEPropRSNN",
    "ScaledGRU",
    "SmallGRUBaseline",
    "SmallGRUClassifierBaseline",
    "SoftMoEBaseline",
    "build_extended_peer_baselines",
    "build_matched_baselines",
    "build_matched_ecg_baselines",
    "build_matched_ecg_mlp",
    "build_matched_plasticity_baselines",
    "build_matched_scaled_baselines",
    "build_matched_sleep_baselines",
    "match_scaled_width",
    "warmup_cuda_baselines",
]
