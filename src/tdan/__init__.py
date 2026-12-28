"""TDAN: Tripartite Dendrite-Astrocyte Network with Excitable Ca2+ Dynamics & 3-Factor Local Learning."""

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
)
from .dendrite import BasalState, DendriticLayer, DendriticNMDAUnit, EIDivisiveNorm, QuadraticDivisiveSoftWTA
from .fused_runner import TRITON_AVAILABLE, TDANFusedRunner
from .in_silico_knockouts import (
    run_all_task7_in_silico_knockouts,
    run_apv_nmda_block_prediction,
    run_carbenoxolone_cx43_knockout_prediction,
    run_ip3r2_knockout_prediction,
    run_norepinephrine_modulation_prediction,
)
from .megf10_rewiring import LayerMEGF10State, MEGF10SynapticRewiring, dormant_branch_ratio, effective_rank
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
    "HeterogeneousAstrocyteProfile",
    "LayerMEGF10State",
    "LayerPlasticityTrace",
    "MEGF10SynapticRewiring",
    "MinimalDendriticLayer",
    "QuadraticDivisiveSoftWTA",
    "SelfCalibratingAstrocyte",
    "TDANCore",
    "TDANCoreGraphRunner",
    "TDANFusedRunner",
    "TDANLayer",
    "TDANNet",
    "TRITON_AVAILABLE",
    "ThreeFactorSynapticPlasticity",
    "build_cx43_laplacian",
    "build_heterogeneous_astrocyte_profile",
    "capture_gate",
    "dormant_branch_ratio",
    "effective_rank",
    "run_all_task7_in_silico_knockouts",
    "run_apv_nmda_block_prediction",
    "run_carbenoxolone_cx43_knockout_prediction",
    "run_ip3r2_knockout_prediction",
    "run_norepinephrine_modulation_prediction",
    "sparse_apical_feedback",
]
