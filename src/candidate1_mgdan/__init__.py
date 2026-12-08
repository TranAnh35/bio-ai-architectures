"""Candidate 1: Dynamic-Spine Deep Dendritic-Astrocytic Network (Tripartite-MGDAN)."""

from .models_dropin import MLPWithAstrocyte, ResNet1DWithAstrocyte, TransformerWithAstrocyte
from .models_native import DenseMLP, ResNet1D, StandardTransformer, TripartiteMGDANNet
from .syncytium import (
    AstrocyticAssociativeReadout,
    BioDivisiveNorm,
    BoundedEnergyReadout,
    DynamicSpineSyncytiumLayer,
    HomeostaticBioAct,
    HomeostaticCascadeOptimizer,
    MetaplasticAdamW,
    TripartiteAstrocyteSyncytium,
    TripartiteDendriticBlock,
)

__all__ = [
    "BioDivisiveNorm",
    "HomeostaticBioAct",
    "HomeostaticCascadeOptimizer",
    "DynamicSpineSyncytiumLayer",
    "TripartiteDendriticBlock",
    "TripartiteAstrocyteSyncytium",
    "AstrocyticAssociativeReadout",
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
