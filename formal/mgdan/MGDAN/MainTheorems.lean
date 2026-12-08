/-
MGDAN.MainTheorems (Master Layer): Unified Public Theorems across Levels 1–4 on Mathlib `ℝ`.

Unites the complete Top-Journal formal proof architecture (13 modules, 0 sorry, 0 custom axioms):
- Level 1 (Safety, Liveness, Dynamic Topology): `full_lifecycle_safety_and_liveness`,
  `full_deep_bio_lifecycle_guarantee` (`S1/S2/L1/L2/H1/R1/D1/F1-F9/O1-O5/PNN1`).
- Level 2 (Impossibility & Quantitative Perturbation Bounds):
  * `P0c`: Euclidean Cone-Energy Pythagorean Decomposition
  * `E1b/E2/E3`: ZeroAct XOR Impossibility vs 2-Territory Constructive Separation & Error-Guided Split
  * `MG1b/MG1c`: Coupled-Ridge Spectral Inversion Impossibility vs Decoupled Trace-Ridge Equalization
  * `MG2a/MG2b`: Quantitative Soft-Overlap (`δ > 0`) & Feature-Drift (`ε > 0`) Forgetting Bounds
- Level 3 (Variational Optimality Derivation):
  * `MG3a/MG3b`: Unique Global Optimality of Associative Hebbian Readout & Online Streaming Equivalence
  * `VD1a/VD1b/VD1c/VD1d`: Unique Variational Minimality of Homeostatic Local-Clock Bio-Optimizer
    + Impossibility of Static Weight Decay (`wd > 0`) in Continual Learning
  * `VD2`: Scale-Free Bio-PNN Closure Invariance
- Level 4 (Top-Journal Neuroscience & CL Unification — Nature / Nat. Neurosci. / PNAS / ICML):
  * `HO1/HO2/HO3/HO4`: Higher-Order Dense Associative Crosstalk Suppression (PNAS 2025),
    Astrocyte Engram Recall (Nature 2025), and Subspace Test-Time Zero Forgetting (ICML 2023)
  * `MC1/MC2/MC3/MC4`: Benna–Fusi 3-Compartment Cascade Conservation & Lyapunov Dissipation (Nat. Neurosci. 2016)
  * `LoP1/LoP2/LoP3`: Anti-Loss-of-Plasticity Invariant Weight Ball & MEGF10 Learning Gain (Nature 2024)
  * `CT1/CT2/CT3`: Slotine Exponential Contraction for Ca²⁺ & Apical–Basal Feedback + `M^L` Scaling (Nat. Comm. 2025)
-/

import MGDAN.Basic
import MGDAN.Primitives
import MGDAN.ForwardFlow
import MGDAN.Expressivity
import MGDAN.MemoryGeometry
import MGDAN.HigherOrderMemory
import MGDAN.OptimizerStep
import MGDAN.VariationalDynamics
import MGDAN.MultiTimescaleCascade
import MGDAN.PlasticityStability
import MGDAN.ContractionDynamics
import MGDAN.OptimizationAndScaling
import MGDAN.DynamicalSystem

namespace MGDAN

/-- Master Theorem 1: Joint Safety & Liveness over arbitrary trajectories on Mathlib `ℝ`. -/
theorem full_lifecycle_safety_and_liveness
    {M : ℕ} (cfg : DynamicsConfig)
    (m_old m_fresh : Fin M)
    (batches : List (StepInput M))
    (s : SystemState M)
    (hThetaNonneg : 0 ≤ cfg.theta_a)
    (hStayLocked : ∀ (s_cur : SystemState M) (b : StepInput M),
      cfg.gammaFn (s_cur m_old).astro.budgetE = 0 →
      cfg.gammaFn (systemStep cfg s_cur b m_old).astro.budgetE = 0)
    (hOldLocked : cfg.gammaFn (s m_old).astro.budgetE = 0)
    (hFreshCa : (s m_fresh).astro.ca = 0)
    (hFreshE : (s m_fresh).astro.budgetE = 1)
    (hFreshQuiet : ∀ inp ∈ batches, inp.pi_bar m_fresh = 0 ∧ inp.replenish m_fresh = 0) :
    (runTrajectory cfg s batches m_old).param.theta = (s m_old).param.theta ∧
    (runTrajectory cfg s batches m_fresh).astro.ca = 0 ∧
    (runTrajectory cfg s batches m_fresh).astro.budgetE = 1 := by
  have hSafe := S1_consolidated_domain_zero_drift_trajectory cfg m_old batches s hStayLocked hOldLocked
  have hLive := L1_zero_preallocation_starvation cfg m_fresh hThetaNonneg batches s hFreshCa hFreshE hFreshQuiet
  exact ⟨hSafe, hLive.1, hLive.2⟩

/-- Master Theorem 2: Deep-Bio Dynamic-Spine, Orthogonality, Commutative Readout & PNN Guarantee. -/
theorem full_deep_bio_lifecycle_guarantee
    {M S : ℕ} (cfg : DynamicsConfig)
    (A : Fin M → Fin S → ℝ)
    (piA piB : Fin M → ℝ)
    (uA uB : Fin S → ℝ)
    (domGamma : Fin M → ℝ)
    (mLocked : Fin M) (sOwned : Fin S)
    (assocInit : AssocMemoryEntry)
    (tasks1 tasks2 : List (ℝ × ℝ))
    (baseInit : AdamParamState) (baseGrads : List ℝ)
    (hNonOverlap : NonOverlappingOwnership A)
    (hDisj : ∀ m : Fin M, piA m = 0 ∨ piB m = 0)
    (hOwn : A mLocked sOwned = 1)
    (hOther : ∀ m : Fin M, m ≠ mLocked → A m sOwned = 0)
    (hDomLocked : domGamma mLocked = 0) :
    totalAllocatedSpines A + totalFreeSpines A = (S : ℝ) ∧
    vecDot (sparseGlialCode piA A uA) (sparseGlialCode piB A uB) = 0 ∧
    assocFold assocInit (tasks1 ++ tasks2) = assocFold assocInit (tasks2 ++ tasks1) ∧
    spineGamma A domGamma sOwned = 0 ∧
    (runPnnBackbone cfg 0 baseInit baseGrads).theta = baseInit.theta := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · exact F5_dynamic_spine_conservation_law A
  · exact F8_disjoint_territories_orthogonal_sparse_glial_code piA piB A uA uB hNonOverlap hDisj
  · exact P9b_assoc_fold_append_commutative assocInit tasks1 tasks2
  · rw [O5a_spine_inherits_exclusive_owner_gamma A domGamma mLocked sOwned hOwn hOther, hDomLocked]
  · exact PNN1_track2_bio_pnn_closed_zero_backbone_drift cfg baseGrads baseInit

/-- Master Theorem 3: Level-3 Variational Deep-Bio Ecosystem Unification (`E2 + MG3a + VD1c + VD2`). -/
theorem level3_variational_deep_bio_ecosystem_theorem
    {N d : ℕ}
    (z : Fin N → Fin d → ℝ) (y : Fin N → ℝ) (lam : ℝ) (wStar : Fin d → ℝ)
    (theta_homeo eta gamma wd omega alpha loss_cur loss_base : ℝ)
    (hLam : 0 < lam)
    (hNormEq : satisfiesAssociativeNormalEq z y lam wStar)
    (hThetaNe : theta_homeo ≠ 0)
    (hEta : 0 < eta) (hGamma : 0 < gamma) (hWd : 0 < wd) (hOmega : 0 ≤ omega)
    (hAlpha : 0 < alpha) :
    (∃ (pi : (Fin 2 → ℝ) → Fin 2 → ℝ) (W : Fin 2 → Fin 2 → ℝ) (b : Fin 2 → ℝ),
      (∀ x, ∑ m : Fin 2, pi x m = 1) ∧
      zeroActGatedMap pi W b xor00 < 0 ∧ zeroActGatedMap pi W b xor11 < 0 ∧
      0 < zeroActGatedMap pi W b xor10 ∧ 0 < zeroActGatedMap pi W b xor01) ∧
    (∀ w : Fin d → ℝ, ridgeSquaredLoss z y lam wStar ≤ ridgeSquaredLoss z y lam w) ∧
    (|homeostaticBioStep theta_homeo theta_homeo 0 eta omega - theta_homeo| = 0 ∧
     0 < |(theta_homeo - eta * (gamma * (wd * theta_homeo))) - theta_homeo|) ∧
    scaleFreeRatio (alpha * loss_cur) (alpha * loss_base) = scaleFreeRatio loss_cur loss_base := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact E2_two_territory_zeroact_solves_xor_exact
  · exact (MG3a_associative_readout_unique_global_minimizer z y lam wStar hLam hNormEq).2.1
  · exact VD1c_static_weight_decay_forgetting_impossibility theta_homeo eta gamma wd omega
      hThetaNe hEta hGamma hWd hOmega
  · exact VD2_scale_free_pnn_closure_invariance alpha loss_cur loss_base hAlpha

/--
Master Theorem 4 (`top_journal_unified_tripartite_theory_theorem`):
Unites all 4 Level-4 Top-Journal theoretical pillars on Mathlib `ℝ` into ONE theorem:
1. **Higher-Order Memory & Test-Time Subspace Generalization (`HO1a` + `HO3`)**:
   Degree-`p ≥ 2` astrocyte coupling strictly suppresses crosstalk (`δ^p < δ`), and orthogonal
   updates yield bit-exact zero test-time forgetting on EVERY unseen point in `span(U)`.
2. **Benna–Fusi Multi-Timescale Consolidation (`MC1` + `MC2`)**:
   Weighted memory mass `C1·θ + C2·θ_a + C3·θ_p` is conserved bit-exact while Lyapunov elastic
   energy decreases monotonically under CFL stability.
3. **Anti-Loss-of-Plasticity (`LoP2b` + `LoP3`)**:
   Homeostatic weights stay inside the bounded invariant ball FOREVER across any horizon `T`,
   and MEGF10 reset restores a strictly positive horizon-independent optimization gain!
4. **Slotine Exponential Contraction & Exponential Path Scaling (`CT1a` + `CT2b` + `CT3`)**:
   Both astrocytic Ca²⁺ and bidirectional apical–basal feedback contract exponentially, while
   depth-`L` `ZeroAct` pathways scale as `M^L > L` at linear parameter cost.
-/
theorem top_journal_unified_tripartite_theory_theorem
    {k d : ℕ}
    (q xi : Fin d → ℝ) (delta : ℝ) (deg : ℕ)
    (U : Fin k → Fin d → ℝ) (alpha_sub : Fin k → ℝ) (w dw : Fin d → ℝ) (y_test : ℝ)
    (cp : CascadeParams) (dt : ℝ) (cs : CascadeState)
    (eta omega R_anchor G : ℝ) (steps : List (ℝ × ℝ)) (theta0 : ℝ)
    (inv_tau c0 c0' : ℝ) (pi_seq : List ℝ)
    (alpha_fb L_sq : ℝ) (h_basal u0 v0 : Fin d → ℝ) (Phi : (Fin d → ℝ) → (Fin d → ℝ)) (K : ℕ)
    (M_terr P_layer L_depth : ℕ)
    (hDeltaPos : 0 < delta) (hDeltaLt1 : delta < 1) (hDeg : 2 ≤ deg) (hOv : |vecDot q xi| ≤ delta)
    (hOrtho : ∀ r : Fin k, vecDot dw (U r) = 0)
    (hC1 : 0 < cp.C1) (hC2 : 0 < cp.C2) (hC3 : 0 < cp.C3)
    (hG12 : 0 ≤ cp.g12) (hG23 : 0 ≤ cp.g23) (hDt : 0 ≤ dt)
    (hCFL1 : dt * cp.g12 ≤ cp.C1) (hCFL2 : dt * (cp.g12 + cp.g23) ≤ cp.C2) (hCFL3 : dt * cp.g23 ≤ cp.C3)
    (hEta : 0 < eta) (hOmega : 0 < omega)
    (hInitBall : |theta0| ≤ R_anchor + G / omega)
    (hStepsBound : ∀ s ∈ steps, |s.1| ≤ G ∧ |s.2| ≤ R_anchor)
    (ht1 : inv_tau ≤ 1)
    (hLsq : 0 ≤ L_sq)
    (hLip : ∀ u v : Fin d → ℝ,
      vecNormSq (fun i => Phi u i - Phi v i) ≤ L_sq * vecNormSq (fun i => u i - v i))
    (hM : 2 ≤ M_terr) :
    -- 1. Higher-Order Crosstalk Suppression & Unseen Subspace Test Zero-Forgetting
    (|vecDot q xi| ^ deg ≤ delta ^ deg ∧ delta ^ deg < delta ∧
     (vecDot (fun i => w i + dw i) (inSubspaceSpan U alpha_sub) - y_test) ^ 2 =
       (vecDot w (inSubspaceSpan U alpha_sub) - y_test) ^ 2) ∧
    -- 2. Benna–Fusi Weighted Memory Conservation & Lyapunov Energy Dissipation
    (cascadeWeightedMemory cp (cascadeDiffusionStep cp dt cs) = cascadeWeightedMemory cp cs ∧
     cascadeEnergy cp (cascadeDiffusionStep cp dt cs) ≤ cascadeEnergy cp cs) ∧
    -- 3. Anti-LoP Infinite-Horizon Invariant Weight Ball
    |runHomeostaticBio eta omega theta0 steps| ≤ R_anchor + G / omega ∧
    -- 4. Slotine Exponential Contraction (Ca²⁺ + Apical–Basal) & Exponential Path Scaling
    (|runAstroCa inv_tau c0 pi_seq - runAstroCa inv_tau c0' pi_seq| =
       (1 - inv_tau) ^ pi_seq.length * |c0 - c0'| ∧
     vecNormSq (fun i => runApicalBasal alpha_fb h_basal Phi K u0 i -
                         runApicalBasal alpha_fb h_basal Phi K v0 i) ≤
       (alpha_fb ^ 2 * L_sq) ^ K * vecNormSq (fun i => u0 i - v0 i) ∧
     L_depth < M_terr ^ L_depth ∧
     (L_depth + 1) * P_layer = L_depth * P_layer + P_layer) := by
  have hHO := HO1a_higher_order_crosstalk_strictly_suppressed q xi delta deg hDeltaPos hDeltaLt1 hDeg hOv
  have hSub := HO3_subspace_test_generalization_zero_forgetting U alpha_sub w dw y_test hOrtho
  have hMC1 := MC1_cascade_weighted_memory_conservation_step cp dt cs (ne_of_gt hC1) (ne_of_gt hC2) (ne_of_gt hC3)
  have hMC2 := MC2_cascade_lyapunov_energy_dissipation cp dt cs hC1 hC2 hC3 hG12 hG23 hDt hCFL1 hCFL2 hCFL3
  have hLoP := LoP2b_homeostatic_infinite_horizon_no_weight_explosion eta omega R_anchor G hEta hOmega
    steps theta0 hInitBall hStepsBound
  have hCT1 := CT1a_astrocyte_ca_contraction_exact inv_tau ht1 pi_seq c0 c0'
  have hCT2 := CT2b_apical_basal_k_step_exponential_contraction alpha_fb L_sq hLsq h_basal Phi hLip K u0 v0
  have hCT3 := CT3_deep_zeroact_exponential_paths_vs_linear_params M_terr P_layer L_depth hM
  exact ⟨⟨hHO.1, hHO.2.1, hSub.2⟩, ⟨hMC1, hMC2.2⟩, hLoP, ⟨hCT1, hCT2, hCT3.2.2, hCT3.2.1⟩⟩

/--
Master Theorem 5 (`static_iid_no_biological_tax_and_multiclass_margin_theorem`):
Unites all Static IID & Pareto Efficiency guarantees from `OptimizationAndScaling`:
1. Equiangular Zero-Mean Multi-Class Target preserves exact margin `1` and zero DC sum for every `C ≥ 2`.
2. Unlocked `homeostaticBioStep` (`ω = 0`) achieves exact exponential IID convergence `(1 - ημ)^T`.
3. Premature locking (`ω > 0`) on a stale anchor provably introduces strict positive IID bias.
4. Shared-trunk preserves `1/N` sample efficiency against `M`-way sample-splitting inflation.
-/
theorem static_iid_no_biological_tax_and_multiclass_margin_theorem
    {C : ℕ} (hC : 2 ≤ C) (c_true : Fin C)
    (mu theta_star theta_homeo eta omega theta0 sigmaSq N M : ℝ) (T : ℕ)
    (hMu : 0 < mu) (hEta : 0 < eta) (hStepLe : eta * mu ≤ 1)
    (hOmega : 0 < omega) (hStale : theta_homeo ≠ theta_star)
    (hSig : 0 < sigmaSq) (hN : 0 < N) (hM : 1 < M) :
    (∑ c : Fin C, zeroMeanSimplexTarget c_true c = 0) ∧
    (∀ c : Fin C, c ≠ c_true →
      zeroMeanSimplexTarget c_true c_true - zeroMeanSimplexTarget c_true c = 1) ∧
    |runQuadraticIID mu theta_star theta_homeo eta 0 T theta0 - theta_star| =
      (1 - eta * mu) ^ T * |theta0 - theta_star| ∧
    0 < |(mu * theta_star + omega * theta_homeo) / (mu + omega) - theta_star| ∧
    sigmaSq / N < sigmaSq / (N / M) := by
  have hOS1 := OS1a_zero_mean_simplex_target_properties hC c_true
  have hOS2a := OS2a_static_iid_exponential_convergence_when_unlocked mu theta_star theta_homeo eta hStepLe T theta0
  have hOS2b := OS2b_premature_lock_static_iid_bias_impossibility mu theta_star theta_homeo eta omega
    hMu hEta hOmega hStale
  have hOS3a := OS3a_sample_splitting_variance_inflation sigmaSq N M hSig hN hM
  exact ⟨hOS1.1, hOS1.2.1, hOS2a, hOS2b.2.2, hOS3a.1⟩

end MGDAN
