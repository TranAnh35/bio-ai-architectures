"""TDAN: Single Active Tripartite Dendrite-Astrocyte Network Architecture (`src/tdan/`)."""

from __future__ import annotations

from .astrocyte_ca import (
    AstrocyteState,
    ExcitableAstrocyteSyncytium,
    HeterogeneousAstrocyteProfile,
    build_cx43_laplacian,
    build_heterogeneous_astrocyte_profile,
)
from .core import (
    MinimalDendriticLayer,
    SelfCalibratingAstrocyte,
    TDANCore,
    TDANCoreGraphRunner,
    TripartiteRecurrentNet,
)
from .triton_kernels import (
    TRITON_AVAILABLE,
    can_use_triton_for,
    triton_core_apical_feedback,
    triton_core_astrocyte_step,
    triton_core_branch_act,
    triton_core_branch_mod_update,
    triton_core_dendrite_fwd,
    triton_core_param_update,
    triton_core_trace_update,
)

__all__ = [
    "AstrocyteState",
    "ExcitableAstrocyteSyncytium",
    "HeterogeneousAstrocyteProfile",
    "MinimalDendriticLayer",
    "SelfCalibratingAstrocyte",
    "TDANCore",
    "TDANCoreGraphRunner",
    "TRITON_AVAILABLE",
    "TripartiteRecurrentNet",
    "build_cx43_laplacian",
    "build_heterogeneous_astrocyte_profile",
    "can_use_triton_for",
    "triton_core_apical_feedback",
    "triton_core_astrocyte_step",
    "triton_core_branch_act",
    "triton_core_branch_mod_update",
    "triton_core_dendrite_fwd",
    "triton_core_param_update",
    "triton_core_trace_update",
]
