# SDAS Lean 4 Formalization — Scope & Core Theorems

Formal proofs for **SDAS (Superposed Dendrite–Astrocyte Syncytium)** on official Mathlib `ℝ` (`lake build`, 0 `sorry`, 0 custom `axiom`).

## Core Theorems (`MGDAN/SDASTheorems.lean`)

1. `SDAS_1_inter_task_logit_bias_impossibility`: WP × TP log-logit decomposition.
2. `SDAS_2_woodbury_exact_gamma_contraction`: Exact step-level Woodbury contraction (`gamma * dw`) under any optimizer.
3. `SDAS_3_syncytium_homeostatic_non_starvation`: Gap-junction equilibration guarantees `gamma_max = 1` as `t -> infinity`.
4. `SDAS_4_coverage_adaptive_wp_tp_blending`: Zero-parameter `cov_ema` blending stays in `[0, 1]`, fixes `1.0` on full-class batches, and contracts exponentially toward split-task coverage.
5. `SDAS_5_ip3r2_ko_attenuates_consolidation`: Attenuating intracellular astrocyte coupling (`alpha_ko < alpha`) strictly weakens metabolic locking on active modes.

## Explicit Scope Limits

Lean proves conditional mathematical properties of the SDAS equations on exact `ℝ`; it does not model SGD stochasticity, data distributions, or benchmark accuracy (which are verified empirically via the 5-layer pytest suite and 3-seed GPU benchmarks).
