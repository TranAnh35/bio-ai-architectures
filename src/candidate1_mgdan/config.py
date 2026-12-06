"""Canonical configuration for MGDAN v3 (Unified Tripartite Architecture).

Strictly minimal (Rule 3): removes empirically harmful Cx43 syncytium offset and weak MEGF10
rejuvenation, and embeds the exact slow astrocyte Ca2+ integrator tau_a validated on Rupprecht 2024.
"""

from dataclasses import dataclass


@dataclass
class MGDANConfig:
    # Dimensions
    d_in: int = 784
    d_hidden: int = 1024
    d_out: int = 10

    # Dual-substrate dendritic-astrocyte geometry
    num_branches: int = 28           # Consolidated MGDAN branches (28 * 32 = 896)
    d_plastic: int = 128             # Optional post-saturation plastic residual width (0 to disable)
    top_k_branches: int = 4
    route_temp: float = 15.0         # Sharpening temperature for cosine key routing
    meta_diversion: float = 1.2      # Astrocyte metabolic refractory bias during training
    use_branch_excitatory: bool = True   # Branch-local signed discriminability + Softplus(y_b) zero veto
    use_plastic_residual: bool = True    # Novelty-gated plastic overflow for post-saturation streams
    novelty_thresh: float = 0.65     # Fraction of locked_res_ema below which input is novel
    novelty_beta: float = 15.0       # Steepness of novelty gate sigmoid

    # Unified slow-timescale astrocyte & competitive sub-manifold key dynamics
    slow_update_every: int = 5
    tau_a: float = 10.0              # Embedded slow astrocyte Ca2+ integrator (matches Rupprecht 2024!)
    tau_u: float = 10.0
    key_ema_lr: float = 0.20         # Online spherical centroid EMA rate
    key_repulsion: float = 0.08      # Lateral orthogonality repulsion among plastic keys
    key_rep_margin: float = 0.25     # Cosine margin above which plastic keys repel each other
    alpha_g: float = 12.0            # Steepness of local metabolic plasticity lock
    theta_e: float = 0.55            # Pure local metabolic lock threshold (no Cx43 E - E.mean())
    alpha_spend: float = 0.045       # Metabolic depletion rate driven by embedded astro_ca a_b(t)
    alpha_rec: float = 0.001         # Very slow idle recovery
    eps_dormant: float = 1e-2

    # Clean Anti-Metaphor ablation switch & v4 upgrades
    use_metabolic_gate: bool = True
    use_confidence_mod: bool = True  # Modulates metabolic spend by internal softmax certainty (0 labels/boundary)
    use_sparse_gemm: bool = True     # Active-branch-only GPU GEMM for W_slow (legacy basis_rank=0 path)
    activation: str = "silu"         # "silu" (default) or "relu" (for Dohare et al. Nature 2024 SGD+ReLU parity)
    basis_rank: int = 0              # >0 enables Factorized Zero-Sync Top-k (V_basis [r, d_in] + U_branch [B, d_b, r])
    is_hidden_layer: bool = False    # True for hidden layers l < L in DeepMGDANNet (signed readout)
    basis_lock_mode: bool = True     # Scales V_basis.grad by gamma.mean() in post_backward_gate()
    use_pop_centering: bool = False  # Frozen-Origin Homeostatic Population Centering (Lean 4 Theorems C1-C4)
    pop_warmup_steps: int = 20       # Online warmup steps before freezing population origin mu_hat
    use_neuromod_keys: bool = False  # Three-Factor Neuromodulatory Class-Pure Key Binding (Lean 4 B1, B5; 0 labels at eval)
    neuromod_boost: float = 2.0      # Phasic neuromodulatory routing boost during training
    use_bounded_readout: bool = False  # Local Bounded Somatic Readout [0, readout_scale] (Lean 4 B3, B4)
    readout_scale: float = 8.0       # Somatic saturation ceiling L_max
    use_lateral_whitening: bool = False  # PV+/SOM+ online lateral inhibitory whitening (Lean 4 W2, W3)
    whitening_lambda: float = 1.0    # Regularization lambda for (Sigma + lambda*I)^{-1/2}
    replenish_every: int = 0         # >0 enables Homeostatic Astrocyte Glycogen Replenishment (Lean 4 H1-H4)
    replenish_budget_floor: float = 0.15  # Mean metabolic budget below which 1 lowest-utility branch turns over

    @property
    def d_mgdan_hidden(self) -> int:
        d_p = self.d_plastic if (self.use_plastic_residual and self.d_plastic > 0) else 0
        rem = self.d_hidden - d_p
        assert rem > 0 and rem % self.num_branches == 0, (
            f"d_hidden - d_plastic ({rem}) must be positive and divisible by num_branches ({self.num_branches})"
        )
        return rem

    @property
    def d_branch(self) -> int:
        return self.d_mgdan_hidden // self.num_branches
