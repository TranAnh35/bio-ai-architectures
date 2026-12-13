"""Candidate 1: Dynamic-Spine Dendritic-Astrocytic Network (Tripartite-MGDAN)."""

from .baselines_cl import ACIL
from .models_dropin import MLPWithAstrocyte, ResNet1DWithAstrocyte, TransformerWithAstrocyte
from .models_native import DenseMLP, ResNet1D, StandardTransformer, TripartiteMGDANNet
from .syncytium import (
    AstrocyticAssociativeReadout,
    BioDivisiveNorm,
    CascadeConfig,
    DynamicSpineSyncytiumLayer,
    HomeostaticBioAct,
    HomeostaticCascadeOptimizer,
    MetaplasticAdamW,
    TripartiteAstrocyteSyncytium,
    TripartiteDendriticBlock,
)

__all__ = [
    "BioDivisiveNorm",
    "CascadeConfig",
    "HomeostaticBioAct",
    "HomeostaticCascadeOptimizer",
    "DynamicSpineSyncytiumLayer",
    "TripartiteDendriticBlock",
    "TripartiteAstrocyteSyncytium",
    "AstrocyticAssociativeReadout",
    "MetaplasticAdamW",
    "TripartiteMGDANNet",
    "ACIL",
    "DenseMLP",
    "StandardTransformer",
    "ResNet1D",
    "MLPWithAstrocyte",
    "TransformerWithAstrocyte",
    "ResNet1DWithAstrocyte",
]
