"""TDAN: Single Active Bio-Purified Tripartite Dendrite-Astrocyte Network (`src/tdan/`)."""

from __future__ import annotations

from .astrocyte_ca import (
    AstrocyteState,
    ExcitableAstrocyteSyncytium,
    HeterogeneousAstrocyteProfile,
    build_cx43_laplacian,
    build_heterogeneous_astrocyte_profile,
)
from .core import (
    SelfCalibratingAstrocyte,
    TripartiteRecurrentLayer,
    TripartiteRecurrentNet,
)
from .triton_kernels import (
    TRITON_AVAILABLE,
    can_use_triton_for,
    triton_core_astrocyte_step,
)

__all__ = [
    "AstrocyteState",
    "ExcitableAstrocyteSyncytium",
    "HeterogeneousAstrocyteProfile",
    "SelfCalibratingAstrocyte",
    "TRITON_AVAILABLE",
    "TripartiteRecurrentLayer",
    "TripartiteRecurrentNet",
    "build_cx43_laplacian",
    "build_heterogeneous_astrocyte_profile",
    "can_use_triton_for",
    "triton_core_astrocyte_step",
]
