"""TDAN: Tripartite Dendrite-Astrocyte Network with Excitable Ca2+ Dynamics & 3-Factor Local Learning."""

from __future__ import annotations

from .astrocyte_ca import AstrocyteState, ExcitableAstrocyteSyncytium, build_cx43_laplacian
from .dendrite import BasalState, DendriticLayer, DendriticNMDAUnit, EIDivisiveNorm

__all__ = [
    "AstrocyteState",
    "BasalState",
    "DendriticLayer",
    "DendriticNMDAUnit",
    "EIDivisiveNorm",
    "ExcitableAstrocyteSyncytium",
    "build_cx43_laplacian",
]
