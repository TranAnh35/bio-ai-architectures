"""TDAN: Tripartite Dendrite-Astrocyte Network with Excitable Ca2+ Dynamics & 3-Factor Local Learning."""

from __future__ import annotations

from .dendrite import BasalState, DendriticLayer, DendriticNMDAUnit, EIDivisiveNorm

__all__ = [
    "BasalState",
    "DendriticLayer",
    "DendriticNMDAUnit",
    "EIDivisiveNorm",
]
