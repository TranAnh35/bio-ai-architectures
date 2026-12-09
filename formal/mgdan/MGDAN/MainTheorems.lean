/-
MGDAN.MainTheorems (Master Layer): Unified Public Theorems across 1-to-1 Implemented Operators
and Closed-Loop Controllers on Official Mathlib `ℝ` (0 sorry, 0 custom axioms).

Every theorem aggregated here corresponds strictly 1-to-1 with mechanisms implemented in
`src/candidate1_mgdan/` (unimplemented abstractions & trivial 1-liners have been pruned):
- Master Theorem 1 (`full_lifecycle_safety_and_liveness`): `S1 + L1`
- Master Theorem 2 (`full_deep_bio_lifecycle_guarantee`): `F5 + F8 + P9b + O5a + PNN1`
- Master Theorem 3 (`variational_and_cascade_theory_theorem`):
  `E2 + MG3a + MG4 + VD1c + MC1 + MC2 + LoP2b + CT1a`
- Master Theorem 4 (`closed_loop_controller_guarantee`):
  `OS1a + CL1a + CL1b + CL2a + CL2b + CL3a` — discharges the runtime preconditions of `OS2a`
  (stationary IID never prematurely locks), `KO4` (IP3R2 Ca²⁺ causal necessity), `LoP3`
  (MEGF10 orthogonal `W_down` rebirth escapes rank-1 trap), and `MG2a` (anchored stream).
-/

import MGDAN.Basic
import MGDAN.Primitives
import MGDAN.ForwardFlow
import MGDAN.Expressivity
import MGDAN.MemoryGeometry
import MGDAN.OptimizerStep
import MGDAN.VariationalDynamics
import MGDAN.MultiTimescaleCascade
import MGDAN.PlasticityStability
import MGDAN.OptimizationAndScaling
import MGDAN.ClosedLoopControl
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

/--
Master Theorem 3 (`variational_and_cascade_theory_theorem`):
Unites the core implemented Level 2–4 Mathlib4 guarantees:
1. `E2`: 2-territory ZeroAct constructively solves XOR.
2. `MG3a + MG4`: Unique global optimality of Associative Readout & unseen subspace zero forgetting.
3. `VD1c`: Zero drift at anchor for Homeostatic Bio-Optimizer vs strict erosion for static AdamW wd.
4. `MC1 + MC2`: Benna–Fusi 3-stage weighted memory conservation & CFL Lyapunov energy dissipation.
5. `LoP2b + CT1a`: Infinite-horizon invariant weight ball & exact Ca²⁺ exponential contraction.
-/
theorem variational_and_cascade_theory_theorem
    {N k d : ℕ}
    (z : Fin N → Fin d → ℝ) (y : Fin N → ℝ) (lam : ℝ) (wStar : Fin d → ℝ)
    (U : Fin k → Fin d → ℝ) (alpha_sub : Fin k → ℝ) (w dw : Fin d → ℝ) (y_test : ℝ)
    (theta_homeo eta gamma wd omega : ℝ)
    (cp : CascadeParams) (dt : ℝ) (cs : CascadeState)
    (R_anchor G : ℝ) (steps : List (ℝ × ℝ)) (theta0 : ℝ)
    (inv_tau c0 c0' : ℝ) (pi_seq : List ℝ)
    (hLam : 0 < lam) (hNormEq : satisfiesAssociativeNormalEq z y lam wStar)
    (hOrtho : ∀ r : Fin k, vecDot dw (U r) = 0)
    (hThetaNe : theta_homeo ≠ 0) (hEta : 0 < eta) (hGamma : 0 < gamma)
    (hWd : 0 < wd) (hOmegaPos : 0 < omega)
    (hC1 : 0 < cp.C1) (hC2 : 0 < cp.C2) (hC3 : 0 < cp.C3)
    (hG12 : 0 ≤ cp.g12) (hG23 : 0 ≤ cp.g23) (hDt : 0 ≤ dt)
    (hCFL1 : dt * cp.g12 ≤ cp.C1) (hCFL2 : dt * (cp.g12 + cp.g23) ≤ cp.C2) (hCFL3 : dt * cp.g23 ≤ cp.C3)
    (hInitBall : |theta0| ≤ R_anchor + G / omega)
    (hStepsBound : ∀ s ∈ steps, |s.1| ≤ G ∧ |s.2| ≤ R_anchor)
    (ht1 : inv_tau ≤ 1) :
    (∃ (pi : (Fin 2 → ℝ) → Fin 2 → ℝ) (W : Fin 2 → Fin 2 → ℝ) (b : Fin 2 → ℝ),
      (∀ x, ∑ m : Fin 2, pi x m = 1) ∧
      zeroActGatedMap pi W b xor00 < 0 ∧ zeroActGatedMap pi W b xor11 < 0 ∧
      0 < zeroActGatedMap pi W b xor10 ∧ 0 < zeroActGatedMap pi W b xor01) ∧
    (∀ w' : Fin d → ℝ, ridgeSquaredLoss z y lam wStar ≤ ridgeSquaredLoss z y lam w') ∧
    (vecDot (fun i => w i + dw i) (inSubspaceSpan U alpha_sub) - y_test) ^ 2 =
      (vecDot w (inSubspaceSpan U alpha_sub) - y_test) ^ 2 ∧
    (|homeostaticBioStep theta_homeo theta_homeo 0 eta omega - theta_homeo| = 0 ∧
     0 < |(theta_homeo - eta * (gamma * (wd * theta_homeo))) - theta_homeo|) ∧
    (cascadeWeightedMemory cp (cascadeDiffusionStep cp dt cs) = cascadeWeightedMemory cp cs ∧
     cascadeEnergy cp (cascadeDiffusionStep cp dt cs) ≤ cascadeEnergy cp cs) ∧
    |runHomeostaticBio eta omega theta0 steps| ≤ R_anchor + G / omega ∧
    |runAstroCa inv_tau c0 pi_seq - runAstroCa inv_tau c0' pi_seq| =
      (1 - inv_tau) ^ pi_seq.length * |c0 - c0'| := by
  have hMG3 := (MG3a_associative_readout_unique_global_minimizer z y lam wStar hLam hNormEq).2.1
  have hMG4 := (MG4_subspace_test_generalization_zero_forgetting U alpha_sub w dw y_test hOrtho).2
  have hVD1c := VD1c_static_weight_decay_forgetting_impossibility theta_homeo eta gamma wd omega
    hThetaNe hEta hGamma hWd (le_of_lt hOmegaPos)
  have hMC1 := MC1_cascade_weighted_memory_conservation_step cp dt cs (ne_of_gt hC1) (ne_of_gt hC2) (ne_of_gt hC3)
  have hMC2 := MC2_cascade_lyapunov_energy_dissipation cp dt cs hC1 hC2 hC3 hG12 hG23 hDt hCFL1 hCFL2 hCFL3
  have hLoP := LoP2b_homeostatic_infinite_horizon_no_weight_explosion eta omega R_anchor G hEta hOmegaPos
    steps theta0 hInitBall hStepsBound
  have hCT1 := CT1a_astrocyte_ca_contraction_exact inv_tau ht1 pi_seq c0 c0'
  exact ⟨E2_two_territory_zeroact_solves_xor_exact, hMG3, hMG4, hVD1c, ⟨hMC1, hMC2.2⟩, hLoP, hCT1⟩

/--
Master Theorem 4 (`closed_loop_controller_guarantee`):
Directly discharges the closed-loop runtime preconditions that isolated theorems cannot guarantee:
1. `OS1a`: Zero-mean simplex targets maintain exact margin `1` and zero DC sum for every `C ≥ 2`.
2. `CL1a`: Shift-gated controller NEVER locks during stationary IID (`budgetE_T = 1`) and achieves
   exact exponential IID convergence `(1 - ημ)^T` with zero premature-lock bias.
3. `CL1b`: Genuine shift strictly consolidates active territories (`ca > θ_a`) while `KO4_IP3R2`
   (`ca ≤ θ_a`) blocks consolidation identically.
4. `CL2a + CL2b`: `W_up`-only MEGF10 pruning stays trapped at `0` gradient on orthogonal directions,
   whereas full rebirth (`W_up ← 0, W_down ← w_new`) preserves continuity AND restores `(∂L/∂W_up)^2 > 0`.
-/
theorem closed_loop_controller_guarantee
    {C d : ℕ} (hC : 2 ≤ C) (c_true : Fin C)
    (alpha_spend theta_a omega_scale mu theta_star theta_homeo eta theta0 : ℝ)
    (iid_steps : List (ℝ × ℝ))
    (budgetE ca_active ca_ko shift_gate : ℝ)
    (w_down v w_new x_orth : Fin d → ℝ) (c_col delta_L g_s : ℝ)
    (hStepLe : eta * mu ≤ 1)
    (hStationary : ∀ s ∈ iid_steps, s.2 = 0)
    (hAlpha : 0 < alpha_spend) (hBudgetPos : 0 < budgetE) (hShiftPos : 0 < shift_gate)
    (hActive : theta_a < ca_active) (hKo : ca_ko ≤ theta_a)
    (hCollapse : ∀ i : Fin d, w_down i = c_col * v i)
    (hOrth : vecDot v x_orth = 0)
    (hDelta : delta_L ≠ 0) (hGate : g_s ≠ 0) (hProj : vecDot w_new x_orth ≠ 0) :
    (∑ c : Fin C, zeroMeanSimplexTarget c_true c = 0) ∧
    (let final := runClosedLoopIID alpha_spend theta_a omega_scale mu theta_star theta_homeo eta 1 theta0 iid_steps
     final.1 = 1 ∧ |final.2 - theta_star| = (1 - eta * mu) ^ iid_steps.length * |theta0 - theta_star|) ∧
    (shiftGatedBudgetStep alpha_spend theta_a budgetE ca_active shift_gate < budgetE ∧
     shiftGatedBudgetStep alpha_spend theta_a budgetE ca_ko shift_gate = budgetE) ∧
    (spineWupGrad delta_L g_s w_down x_orth = 0 ∧
     spineOutput g_s w_new x_orth 0 = 0 ∧
     0 < (spineWupGrad delta_L g_s w_new x_orth) ^ 2) := by
  have hOS1 := (OS1a_zero_mean_simplex_target_properties hC c_true).1
  have hCL1a := CL1a_shift_gated_stationary_iid_closed_loop_convergence
    alpha_spend theta_a omega_scale mu theta_star theta_homeo eta hStepLe iid_steps theta0 hStationary
  have hCL1b := CL1b_shift_gated_consolidation_and_ip3r2_necessity
    alpha_spend theta_a budgetE ca_active ca_ko shift_gate hAlpha hBudgetPos hShiftPos hActive hKo
  have hCL2a := CL2a_megf10_wup_only_pruning_impossibility w_down v x_orth c_col delta_L g_s hCollapse hOrth
  have hCL2b := CL2b_megf10_full_rebirth_continuity_and_positive_gradient w_new x_orth delta_L g_s hDelta hGate hProj
  exact ⟨hOS1, hCL1a, hCL1b, ⟨hCL2a, hCL2b.1, hCL2b.2⟩⟩

end MGDAN
