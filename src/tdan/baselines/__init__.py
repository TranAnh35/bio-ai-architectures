"""Equal-parameter scaled ML control baselines for TDAN benchmarks (exempt from Bio ML Blacklist)."""

from __future__ import annotations

from .scaled_models import (
    ScaledDenseMLP,
    ScaledEPropRSNN,
    ScaledGRU,
    build_matched_scaled_baselines,
    match_scaled_width,
)

__all__ = [
    "ScaledDenseMLP",
    "ScaledEPropRSNN",
    "ScaledGRU",
    "build_matched_scaled_baselines",
    "match_scaled_width",
]
