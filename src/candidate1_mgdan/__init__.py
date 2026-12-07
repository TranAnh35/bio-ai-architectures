"""Candidate 1: Domain-Tiled Deep Dendritic-Astrocytic Network (Tripartite-MGDAN)."""

from .models_dropin import MLPWithAstrocyte, ResNet1DWithAstrocyte, TransformerWithAstrocyte
from .models_native import DenseMLP, ResNet1D, StandardTransformer, TripartiteMGDANNet
from .syncytium import (
    BioDivisiveNorm,
    BoundedEnergyReadout,
    HomeostaticBioAct,
    MetaplasticAdamW,
    TripartiteAstrocyteSyncytium,
    TripartiteDendriticBlock,
)

__all__ = [
    "BioDivisiveNorm",
    "HomeostaticBioAct",
    "TripartiteDendriticBlock",
    "TripartiteAstrocyteSyncytium",
    "BoundedEnergyReadout",
    "MetaplasticAdamW",
    "TripartiteMGDANNet",
    "DenseMLP",
    "StandardTransformer",
    "ResNet1D",
    "MLPWithAstrocyte",
    "TransformerWithAstrocyte",
    "ResNet1DWithAstrocyte",
]
