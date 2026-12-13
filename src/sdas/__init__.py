"""SDAS: Superposed Dendrite-Astrocyte Syncytium."""

from .baselines_cl import ACIL, AGEM, CBP, DER, CosineNCM, LwF, OnlineEWC, RanPAC, SynapticIntelligenceWrapper
from .models_baselines import (
    ContinualModelBase,
    DenseMLP,
    DenseMLPWithTP,
    ResNet1D,
    StandardTransformer,
    match_mlp_hidden,
)
from .syncytium import SDASNet, SyncytiumLayer

__all__ = [
    "SyncytiumLayer",
    "SDASNet",
    "ContinualModelBase",
    "DenseMLP",
    "DenseMLPWithTP",
    "StandardTransformer",
    "ResNet1D",
    "match_mlp_hidden",
    "OnlineEWC",
    "SynapticIntelligenceWrapper",
    "CBP",
    "CosineNCM",
    "RanPAC",
    "ACIL",
    "LwF",
    "AGEM",
    "DER",
]
