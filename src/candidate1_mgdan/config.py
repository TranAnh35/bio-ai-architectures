"""Minimal configuration for Candidate 1 (MGDAN) and its Anti-Metaphor ablations."""

from dataclasses import dataclass


@dataclass
class MGDANConfig:
    # Dimensions
    d_in: int = 128
    d_hidden: int = 256
    d_out: int = 10

    # Dendritic & Astrocyte geometry
    num_branches: int = 16
    top_k_branches: int = 3        # Sparse k-WTA dendritic competition (no Task-ID)
    receptive_ratio: float = 1.0   # 1.0 -> single cuBLAS GEMM; <1.0 -> grouped Conv1d (zero gather copy)
    cache_rank: int = 4            # Low-rank fast synaptic cache rank r_c
    num_astrocytes: int = 4        # Low-rank astrocyte sheet domains R << B

    # Multi-timescale dynamics (boundary-free, task-ID-free)
    slow_update_every: int = 5     # Slow timescale stride (cuts CUDA kernel overhead 5x)
    tau_a: float = 10.0            # Slow astrocyte Ca2+ integration constant (in slow ticks)
    tau_u: float = 10.0            # Branch utility & active ratio EMA constant (in slow ticks)
    alpha_g: float = 10.0          # Steepness of metabolic plasticity gate
    delta_spare: float = -0.05     # Threshold offset so high-debt branches lock strongly
    alpha_spend: float = 0.08      # Metabolic budget depletion rate for high-utility active branches
    alpha_rec: float = 0.01        # Metabolic budget recovery rate for idle branches
    lambda_cache: float = 0.05     # Labile fast-cache decay rate
    kappa_cons: float = 0.04       # Max consolidation rate from fast cache to W_slow
    theta_rejuv: float = 0.10      # Relative utility threshold for targeted branch rejuvenation
    theta_load: float = 0.05       # Minimum astrocyte domain load to trigger rejuvenation
    rejuv_cooldown: int = 15       # Minimum slow ticks before a branch can be rejuvenated again
    eta_fast_scale: float = 2.0    # Relative gradient scaling for fast labile cache
    eps_dormant: float = 1e-2      # Activation threshold for dormant unit diagnostics

    # Clean ablation switches (strictly for Anti-Metaphor tests)
    use_metabolic_gate: bool = True
    use_fast_cache: bool = True
    shield_fast_cache: bool = True   # Gate fast cache by metabolic gate so locked branches don't leak forgetting
    use_astrocyte_sheet: bool = True
    use_rejuvenation: bool = True

    @property
    def d_branch(self) -> int:
        assert self.d_hidden % self.num_branches == 0, "d_hidden must be divisible by num_branches"
        return self.d_hidden // self.num_branches

    @property
    def d_subspace(self) -> int:
        return max(8, int(round(self.d_in * self.receptive_ratio)))
