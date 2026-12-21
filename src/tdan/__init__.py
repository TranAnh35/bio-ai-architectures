"""TDAN: Tripartite Dendrite-Astrocyte Network with Excitable Ca2+ Dynamics & 3-Factor Local Learning."""

from __future__ import annotations

from .astrocyte_ca import AstrocyteState, ExcitableAstrocyteSyncytium, build_cx43_laplacian
from .dendrite import BasalState, DendriticLayer, DendriticNMDAUnit, EIDivisiveNorm
from .network import TDANLayer, TDANNet
from .plasticity import (
    LayerPlasticityTrace,
    ThreeFactorSynapticPlasticity,
    capture_gate,
    sparse_apical_feedback,
)

__all__ = [
    "AstrocyteState",
    "BasalState",
    "DendriticLayer",
    "DendriticNMDAUnit",
    "EIDivisiveNorm",
    "ExcitableAstrocyteSyncytium",
    "LayerPlasticityTrace",
    "TDANLayer",
    "TDANNet",
    "ThreeFactorSynapticPlasticity",
    "build_cx43_laplacian",
    "capture_gate",
    "sparse_apical_feedback",
]
