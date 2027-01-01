"""TDAN: Single Active Zero-Magic-Number Canonical Tripartite Dendrite-Astrocyte Network (`src/tdan/`)."""

from __future__ import annotations

from .astrocyte_ca import (
    AstrocyteState,
    ExcitableAstrocyteSyncytium,
    HeterogeneousAstrocyteProfile,
    build_cx43_laplacian,
    build_heterogeneous_astrocyte_profile,
)
from .core import (
    CanonicalAstrocyte,
    TripartiteRecurrentLayer,
    TripartiteRecurrentNet,
    build_radial_chain_avg_matrix,
)
from .triton_kernels import (
    TRITON_AVAILABLE,
    can_use_triton_for,
    triton_core_astrocyte_step,
)

__all__ = [
    "AstrocyteState",
    "CanonicalAstrocyte",
    "ExcitableAstrocyteSyncytium",
    "HeterogeneousAstrocyteProfile",
    "TRITON_AVAILABLE",
    "TripartiteRecurrentLayer",
    "TripartiteRecurrentNet",
    "build_cx43_laplacian",
    "build_heterogeneous_astrocyte_profile",
    "build_radial_chain_avg_matrix",
    "can_use_triton_for",
    "triton_core_astrocyte_step",
]
