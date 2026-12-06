"""Candidate 1: Cross-Layer Tripartite Astrocyte Syncytium (Tripartite-MGDAN)."""

from .models_dropin import MLPWithAstrocyte, ResNet1DWithAstrocyte, TransformerWithAstrocyte
from .models_native import DenseMLP, ResNet1D, StandardTransformer, TripartiteMGDANNet
from .syncytium import BioDivisiveNorm, TripartiteAstrocyteSyncytium

__all__ = [
    "BioDivisiveNorm",
    "TripartiteAstrocyteSyncytium",
    "TripartiteMGDANNet",
    "DenseMLP",
    "StandardTransformer",
    "ResNet1D",
    "MLPWithAstrocyte",
    "TransformerWithAstrocyte",
    "ResNet1DWithAstrocyte",
]
