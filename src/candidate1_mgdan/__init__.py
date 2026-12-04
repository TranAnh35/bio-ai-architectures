"""Candidate 1: Metabolically-Gated Dendritic-Astrocyte Dual-Substrate Network (MGDAN)."""

from .config import MGDANConfig
from .mgdan_layer import MGDANLayer

__all__ = ["MGDANConfig", "MGDANLayer"]
