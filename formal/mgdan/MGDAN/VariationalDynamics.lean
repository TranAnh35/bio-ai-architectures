/-
MGDAN.VariationalDynamics (Level 3 Mathlib Theory): Variational Derivation of the Local-Clock
Homeostatic Bio-Optimizer & Scale-Free Bio-PNN Closure Law.

Derives the optimal continual-learning optimizer and PNN trigger directly from first-principles
mathematics on Mathlib `ℝ` (eliminating static `CosineAnnealingLR`, global-clock AdamW,
static weight decay toward 0, and dataset-specific hard `mastery_thresh` constants!):
1. `VD1a_homeostatic_free_energy_unique_minimizer`: Proves the closed-form Homeostatic
   Bio-Optimizer update is the UNIQUE global minimizer of the Tripartite Free-Energy functional!
2. `VD1b_homeostatic_exact_zero_drift_at_anchor`: At `θ = θ_homeo` and `g = 0`, Homeostatic
   Bio-Optimizer incurs EXACT ZERO DRIFT for EVERY `ω ≥ 0` (even when `0 < γ < 1`!).
3. `VD1c_static_weight_decay_impossibility`: Proves that static AdamW weight decay (`wd > 0`)
   ALWAYS incurs strictly positive forgetting drift `η * γ * wd * |θ_homeo| > 0` whenever
   `θ_homeo ≠ 0` and `γ > 0` — formally proving why static weight decay must be replaced by
   homeostatic anchoring in Deep Bio continual learning!
4. `VD1d_local_clock_plasticity_schedule`: Formalizes endogenous spine-age learning rate
   `η_local(age, surprise) = η_0 * surprise / (1 + k * age)` — strictly positive, monotone
   decreasing in local spine age, independent of any static global `T_max`, and giving newly
   synaptogenized spines (`age = 0`) full plasticity regardless of global training step!
5. `VD2_scale_free_pnn_closure_invariance`: Proves positive scale-invariance of the normalized
   OOD loss-ratio PNN trigger across arbitrary loss scales (2-class, 100-class, or regression!).
-/

import MGDAN.Basic
import MGDAN.Primitives

namespace MGDAN

-- ============================================================================
-- Section 1: Level-3 Variational Derivation of Local-Clock Homeostatic Bio-Optimizer
-- ============================================================================

/-- Tripartite Free-Energy objective for a single spine parameter `θ' ∈ ℝ`:
    `J(θ') = g·(θ' - θ) + (1 / (2·η))·(θ' - θ)^2 + (ω / 2)·(θ' - θ_homeo)^2`
    balancing local gradient descent (`g`), proximal trust region (`η > 0`), and
    astrocytic homeostatic consolidation (`ω ≥ 0`) toward anchor `θ_homeo` (NOT `0`!). -/
noncomputable def tripartiteFreeEnergy
    (theta theta_homeo grad eta omega theta' : ℝ) : ℝ :=
  grad * (theta' - theta) +
  (1 / (2 * eta)) * (theta' - theta) ^ 2 +
  (omega / 2) * (theta' - theta_homeo) ^ 2

/-- Closed-form Homeostatic Bio-Optimizer update derived from `∇J(θ*) = 0`:
    `θ* = (θ - η·g + η·ω·θ_homeo) / (1 + η·ω)`. -/
noncomputable def homeostaticBioStep
    (theta theta_homeo grad eta omega : ℝ) : ℝ :=
  (theta - eta * grad + eta * omega * theta_homeo) / (1 + eta * omega)

/-- Effective metaplasticity gate induced by consolidation stiffness `ω ≥ 0`:
    `γ_eff = 1 / (1 + η·ω) ∈ (0, 1]`. -/
noncomputable def inducedPlasticityGate (eta omega : ℝ) : ℝ :=
  1 / (1 + eta * omega)

/--
Theorem VD1a (`homeostatic_free_energy_unique_minimizer`):
For ANY positive local learning rate `η > 0` and non-negative consolidation stiffness `ω ≥ 0`,
`homeostaticBioStep` is the UNIQUE global minimizer of `tripartiteFreeEnergy`, with exact
quadratic excess:
  `J(θ') = J(θ*) + ((1 + η·ω) / (2·η)) · (θ' - θ*)^2`!
-/
theorem VD1a_homeostatic_free_energy_unique_minimizer
    (theta theta_homeo grad eta omega : ℝ)
    (hEta : 0 < eta) (hOmega : 0 ≤ omega) :
    let thetaStar := homeostaticBioStep theta theta_homeo grad eta omega
    (∀ theta' : ℝ,
      tripartiteFreeEnergy theta theta_homeo grad eta omega theta' =
      tripartiteFreeEnergy theta theta_homeo grad eta omega thetaStar +
      ((1 + eta * omega) / (2 * eta)) * (theta' - thetaStar) ^ 2) ∧
    (∀ theta' : ℝ,
      tripartiteFreeEnergy theta theta_homeo grad eta omega thetaStar ≤
      tripartiteFreeEnergy theta theta_homeo grad eta omega theta') ∧
    (∀ theta' : ℝ,
      tripartiteFreeEnergy theta theta_homeo grad eta omega theta' =
      tripartiteFreeEnergy theta theta_homeo grad eta omega thetaStar →
      theta' = thetaStar) := by
  have hDenPos : 0 < 1 + eta * omega := by nlinarith
  have hDenNe : 1 + eta * omega ≠ 0 := ne_of_gt hDenPos
  have hEtaNe : eta ≠ 0 := ne_of_gt hEta
  have hCoeffPos : 0 < (1 + eta * omega) / (2 * eta) := div_pos hDenPos (by linarith)
  have hExcess : ∀ theta' : ℝ,
      tripartiteFreeEnergy theta theta_homeo grad eta omega theta' =
      tripartiteFreeEnergy theta theta_homeo grad eta omega
        (homeostaticBioStep theta theta_homeo grad eta omega) +
      ((1 + eta * omega) / (2 * eta)) *
        (theta' - homeostaticBioStep theta theta_homeo grad eta omega) ^ 2 := by
    intro theta'
    unfold tripartiteFreeEnergy homeostaticBioStep
    field_simp [hEtaNe, hDenNe]
    ring
  refine ⟨hExcess, ?_, ?_⟩
  · intro theta'
    have hE := hExcess theta'
    have hSq : 0 ≤ ((1 + eta * omega) / (2 * eta)) *
        (theta' - homeostaticBioStep theta theta_homeo grad eta omega) ^ 2 :=
      mul_nonneg (le_of_lt hCoeffPos) (sq_nonneg _)
    linarith
  · intro theta' hEq
    have hE := hExcess theta'
    have hZero : ((1 + eta * omega) / (2 * eta)) *
        (theta' - homeostaticBioStep theta theta_homeo grad eta omega) ^ 2 = 0 := by linarith
    have hSqZero : (theta' - homeostaticBioStep theta theta_homeo grad eta omega) ^ 2 = 0 :=
      (mul_eq_zero.mp hZero).resolve_left (ne_of_gt hCoeffPos)
    have hSub : theta' - homeostaticBioStep theta theta_homeo grad eta omega = 0 :=
      sq_eq_zero_iff.mp hSqZero
    linarith

/--
Theorem VD1b (`homeostatic_convex_decomposition_and_anchor_preservation`):
1. `homeostaticBioStep` equals exact convex interpolation between unconstrained descent
   `θ - η·g` and homeostatic anchor `θ_homeo` with weight `γ_eff = 1 / (1 + η·ω) ∈ (0, 1]`.
2. When `θ = θ_homeo` and `g = 0`, `homeostaticBioStep` has EXACT ZERO DRIFT for EVERY `ω ≥ 0`!
-/
theorem VD1b_homeostatic_convex_decomposition_and_anchor_preservation
    (theta theta_homeo grad eta omega : ℝ)
    (hEta : 0 < eta) (hOmega : 0 ≤ omega) :
    let gEff := inducedPlasticityGate eta omega
    (0 < gEff ∧ gEff ≤ 1) ∧
    homeostaticBioStep theta theta_homeo grad eta omega =
      gEff * (theta - eta * grad) + (1 - gEff) * theta_homeo ∧
    homeostaticBioStep theta_homeo theta_homeo 0 eta omega = theta_homeo := by
  have hDenPos : 0 < 1 + eta * omega := by nlinarith
  have hDenNe : 1 + eta * omega ≠ 0 := ne_of_gt hDenPos
  have hDenGe1 : 1 ≤ 1 + eta * omega := by nlinarith
  unfold inducedPlasticityGate homeostaticBioStep
  refine ⟨⟨div_pos (by norm_num) hDenPos, (div_le_one hDenPos).mpr hDenGe1⟩, ?_, ?_⟩
  · field_simp [hDenNe]; ring
  · field_simp [hDenNe]; ring

/--
Theorem VD1c (`static_weight_decay_forgetting_impossibility`):
Impossibility Theorem against Static Weight Decay (`wd > 0`) in Continual Learning:
When a consolidated spine rests at its learned optimum `θ = θ_homeo ≠ 0` with zero new gradient
(`g = 0`), any partially plastic step (`γ > 0, η > 0`) with static AdamW weight decay (`wd > 0`)
STRICTLY erodes the consolidated weight toward zero (`|θ_wd - θ_homeo| = η·γ·wd·|θ_homeo| > 0`),
whereas the Homeostatic Bio-Optimizer (`VD1b`) suffers EXACT ZERO DRIFT (`0`)!
-/
theorem VD1c_static_weight_decay_forgetting_impossibility
    (theta_homeo eta gamma wd omega : ℝ)
    (hThetaNe : theta_homeo ≠ 0)
    (hEta : 0 < eta) (hGamma : 0 < gamma) (hWd : 0 < wd) (hOmega : 0 ≤ omega) :
    let theta_wd := theta_homeo - eta * (gamma * (wd * theta_homeo))
    let theta_bio := homeostaticBioStep theta_homeo theta_homeo 0 eta omega
    |theta_bio - theta_homeo| = 0 ∧
    0 < |theta_wd - theta_homeo| := by
  dsimp only
  have hBio := (VD1b_homeostatic_convex_decomposition_and_anchor_preservation
    theta_homeo theta_homeo 0 eta omega hEta hOmega).2.2
  constructor
  · rw [hBio, sub_self, abs_zero]
  · have hSub : theta_homeo - eta * (gamma * (wd * theta_homeo)) - theta_homeo =
        -(eta * gamma * wd * theta_homeo) := by ring
    rw [hSub, abs_neg, abs_mul, abs_mul, abs_mul,
        abs_of_pos hEta, abs_of_pos hGamma, abs_of_pos hWd]
    have hAbsPos : 0 < |theta_homeo| := abs_pos.mpr hThetaNe
    positivity

-- ============================================================================
-- Section 2: Endogenous Spine-Age Local Clock (No Static Global `T_max`!)
-- ============================================================================

/-- Local biological learning rate driven solely by spine age `age ≥ 0` and local surprise `s > 0`
    (ZERO dependence on static global `T_max` or `CosineAnnealingLR`!). -/
noncomputable def localClockLR (eta0 decayK surprise age : ℝ) : ℝ :=
  eta0 * surprise / (1 + decayK * age)

/--
Theorem VD1d (`local_clock_new_spine_full_plasticity_and_monotone_maturation`):
1. A newly synaptogenized spine (`age = 0`) receives FULL plasticity `eta0 * surprise`,
   regardless of how late in global training it was created!
2. Learning rate decays monotonically as local biological age increases (`age1 ≤ age2`),
   remaining strictly positive forever (never freezing prematurely at a static `T_max`).
-/
theorem VD1d_local_clock_new_spine_full_plasticity_and_monotone_maturation
    (eta0 decayK surprise age1 age2 : ℝ)
    (hEta0 : 0 < eta0) (hK : 0 ≤ decayK) (hSurp : 0 < surprise)
    (hAge1 : 0 ≤ age1) (hAgeLe : age1 ≤ age2) :
    localClockLR eta0 decayK surprise 0 = eta0 * surprise ∧
    0 < localClockLR eta0 decayK surprise age2 ∧
    localClockLR eta0 decayK surprise age2 ≤ localClockLR eta0 decayK surprise age1 := by
  unfold localClockLR
  have hDen1 : 0 < 1 + decayK * age1 := by nlinarith
  have hDen2 : 0 < 1 + decayK * age2 := by nlinarith
  have hNum : 0 < eta0 * surprise := mul_pos hEta0 hSurp
  refine ⟨?_, div_pos hNum hDen2, ?_⟩
  · simp
  · exact div_le_div_of_nonneg_left (le_of_lt hNum) hDen1 (by nlinarith)

-- ============================================================================
-- Section 3: Scale-Free Bio-PNN Critical-Period Closure Law (`VD2`)
-- ============================================================================

/-- Dimensionless scale-free OOD shift ratio `ρ = L_cur / L_base` and relative mastery ratio
    `m = L_ema / L_init` (eliminates dataset-specific hard `mastery_thresh` constants!). -/
noncomputable def scaleFreeRatio (loss_num loss_den : ℝ) : ℝ :=
  loss_num / loss_den

/--
Theorem VD2 (`scale_free_pnn_closure_invariance`):
Multiplying ALL task losses by ANY positive scale factor `α > 0` (e.g., 2-class vs 100-class
cross-entropy, or MSE scaling) leaves BOTH the mastery ratio `L_ema / L_init` AND the OOD
regime-shift trigger `L_cur / L_base` BIT-EXACTLY INVARIANT!
-/
theorem VD2_scale_free_pnn_closure_invariance
    (alpha loss_cur loss_base : ℝ) (hAlpha : 0 < alpha) :
    scaleFreeRatio (alpha * loss_cur) (alpha * loss_base) =
    scaleFreeRatio loss_cur loss_base := by
  unfold scaleFreeRatio
  exact mul_div_mul_left loss_cur loss_base (ne_of_gt hAlpha)

end MGDAN
