"""Canonical configuration for Candidate 1 (MGDAN) and its Anti-Metaphor ablations."""

from dataclasses import dataclass


@dataclass
class MGDANConfig:
    # Dimensions
    d_in: int = 784
    d_hidden: int = 1024
    d_out: int = 10

    # Dual-substrate dendritic-astrocyte geometry
    num_branches: int = 28           # Consolidated MGDAN branches (28 * 32 = 896)
    d_plastic: int = 128             # Novelty-gated plastic residual width (896 + 128 = 1024 total)
    top_k_branches: int = 4
    route_temp: float = 15.0         # Sharpening temperature for cosine key routing
    meta_diversion: float = 1.2      # Astrocyte metabolic refractory bias during training
    use_branch_excitatory: bool = True   # Branch-local signed discriminability + ReLU(y_b) zero cross-task veto
    use_plastic_residual: bool = True    # Novelty-gated plastic pathway for post-saturation continual streams
    novelty_thresh: float = 0.65     # Fraction of locked_res_ema below which an input is deemed novel
    novelty_beta: float = 15.0       # Steepness of novelty gate sigmoid

    # Slow timescale & homeostatic syncytium dynamics (boundary-free, task-ID-free)
    slow_update_every: int = 5
    tau_u: float = 10.0
    key_ema_lr: float = 0.20         # Online Hebbian/EMA rate for associative keys K_b
    alpha_g: float = 12.0            # Steepness of metabolic plasticity lock
    delta_spare: float = -0.05       # Homeostatic offset
    alpha_spend: float = 0.045       # Metabolic depletion rate (calibrated for ~100 steps before lock)
    alpha_rec: float = 0.002         # Slow recovery so locked anchor branches stay protected
    theta_rejuv: float = 0.08        # Relative utility threshold for targeted branch rejuvenation
    rejuv_cooldown: int = 20
    eps_dormant: float = 1e-2

    # Clean Anti-Metaphor ablation switches
    use_metabolic_gate: bool = True
    use_rejuvenation: bool = True

    @property
    def d_mgdan_hidden(self) -> int:
        d_p = self.d_plastic if self.use_plastic_residual else 0
        rem = self.d_hidden - d_p
        assert rem > 0 and rem % self.num_branches == 0, (
            f"d_hidden - d_plastic ({rem}) must be positive and divisible by num_branches ({self.num_branches})"
        )
        return rem

    @property
    def d_branch(self) -> int:
        return self.d_mgdan_hidden // self.num_branches
