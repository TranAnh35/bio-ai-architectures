/-
MGDAN.ScaleFreeControl (Phase 2 Lean-First Derivation on Official Mathlib `ℝ`):
Replaces ad-hoc magic thresholds (`theta_a = 0.04`, `alpha_spend = 5.0`, `loss_fast > 0.35`,
slow fixed `local_decay_k`) with provably M-invariant, positive-scale-invariant, and
Robbins–Monro-calibrated biological control laws (0 sorry, 0 custom axioms):

1. `SF1_m_invariant_threshold_existence`: For ANY territory count `M ≥ 1`, `c_theta < 1`, and
   probability simplex `∑ m, pi_bar m = 1`, there ALWAYS exists a territory exceeding
   `theta_a(M) = c_theta / M` (guarantees consolidation liveness at arbitrary `M`, unlike fixed `0.04`).
2. `SF2_m_invariant_one_shift_lock_dichotomy`: With M-normalized metabolic spend
   `spend_m = (alpha_norm * M) * relu(ca_m - c_theta / M) * shift_gate`:
   - Any active territory (`ca ≥ (c_theta + 1 / alpha_norm) / M`) locks cleanly in ONE shift
     (`budgetE' = 0 ∧ budgetGamma 0 = 0`).
   - Any quiet or IP3R2-KO attenuated territory (`ca ≤ c_theta / M`) incurs ZERO spend
     (`spend = 0 ∧ budgetE' = 1`).
3. `SF3_scale_free_loss_ratio_invariant`: Dimensionless structural-plasticity trigger
   `ratio * l_ref < l_cur` is strictly invariant to multiplying all losses by ANY `α > 0`.
4. `SF4_robbins_monro_local_clock_annealing`: Endogenous spine-age clock
   `localClockLR eta0 k 1 age = eta0 / (1 + k * age)` anneals below ANY target ratio `ρ ∈ (0, 1)`
   once `age ≥ (1/ρ - 1) / k` (eliminating static `CosineAnnealingLR(T_max)`), while fresh/reborn
   spines (`age = 0`) retain full plasticity `eta0`.
-/

import MGDAN.Basic
import MGDAN.Primitives
import MGDAN.VariationalDynamics
import MGDAN.DynamicalSystem

namespace MGDAN

-- ============================================================================
-- Section 1: M-Invariant Consolidation Threshold (`SF1`)
-- ============================================================================

/-- M-invariant astrocytic Ca²⁺ activation threshold `θ_a(M) = c_θ / M`. -/
noncomputable def mInvariantTheta (c_theta : ℝ) (M : ℕ) : ℝ :=
  c_theta / (M : ℝ)

/--
Theorem SF1 (`m_invariant_threshold_existence`):
For ANY `M ≥ 1`, any `c_theta < 1`, and any routing mass distribution `pi_bar : Fin M → ℝ`
summing to `1`, there ALWAYS exists at least one territory `m` with `mInvariantTheta c_theta M < pi_bar m`.
-/
theorem SF1_m_invariant_threshold_existence
    {M : ℕ} (hM : 0 < M) (c_theta : ℝ) (hC : c_theta < 1)
    (pi_bar : Fin M → ℝ) (hSum : ∑ m : Fin M, pi_bar m = 1) :
    ∃ m : Fin M, mInvariantTheta c_theta M < pi_bar m := by
  by_contra hAll
  push Not at hAll
  have hMPos : (0 : ℝ) < (M : ℝ) := by exact_mod_cast hM
  have hMNe : (M : ℝ) ≠ 0 := ne_of_gt hMPos
  have hSumLe : ∑ m : Fin M, pi_bar m ≤ ∑ _m : Fin M, mInvariantTheta c_theta M :=
    Finset.sum_le_sum (fun m _ => hAll m)
  have hConstSum : (∑ _m : Fin M, mInvariantTheta c_theta M) = c_theta := by
    unfold mInvariantTheta
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hMNe]
  rw [hSum, hConstSum] at hSumLe
  linarith

-- ============================================================================
-- Section 2: M-Normalized One-Shift Lock Dichotomy (`SF2`)
-- ============================================================================

/-- M-normalized metabolic spend: `(α_norm · M) · relu(ca - c_θ / M) · shift_gate`. -/
noncomputable def mNormalizedSpend (alpha_norm c_theta : ℝ) (M : ℕ) (ca shift_gate : ℝ) : ℝ :=
  (alpha_norm * (M : ℝ)) * relu (ca - mInvariantTheta c_theta M) * shift_gate

/--
Theorem SF2 (`m_invariant_one_shift_lock_dichotomy`):
For ANY `M ≥ 1`, `α_norm > 0`, `c_θ ≥ 0`, and regime shift `shift_gate ≥ 1`:
1. Active territory (`(c_θ + 1 / α_norm) / M ≤ ca_active`) locks cleanly in ONE shift:
   `budgetE' = 0` AND `budgetGamma 0 = 0`.
2. Quiet or IP3R2-KO attenuated territory (`ca_quiet ≤ c_θ / M`) suffers ZERO spend and
   retains full plasticity `budgetE' = 1`.
-/
theorem SF2_m_invariant_one_shift_lock_dichotomy
    (alpha_norm c_theta ca_active ca_quiet shift_gate : ℝ) (M : ℕ)
    (hM : 0 < M) (hAlpha : 0 < alpha_norm) (hShift : 1 ≤ shift_gate)
    (hActive : (c_theta + 1 / alpha_norm) / (M : ℝ) ≤ ca_active)
    (hQuiet : ca_quiet ≤ mInvariantTheta c_theta M) :
    (astroBudgetUpdate 1 (mNormalizedSpend alpha_norm c_theta M ca_active shift_gate) 0 = 0 ∧
     budgetGamma 0 = 0) ∧
    (mNormalizedSpend alpha_norm c_theta M ca_quiet shift_gate = 0 ∧
     astroBudgetUpdate 1 0 0 = 1) := by
  have hMPos : (0 : ℝ) < (M : ℝ) := by exact_mod_cast hM
  have hMNe : (M : ℝ) ≠ 0 := ne_of_gt hMPos
  have hAlphaNe : alpha_norm ≠ 0 := ne_of_gt hAlpha
  constructor
  · constructor
    · unfold astroBudgetUpdate mNormalizedSpend mInvariantTheta
      have hDiffGe : 1 / (alpha_norm * (M : ℝ)) ≤ ca_active - c_theta / (M : ℝ) := by
        have hEq : (c_theta + 1 / alpha_norm) / (M : ℝ) - c_theta / (M : ℝ) =
            1 / (alpha_norm * (M : ℝ)) := by
          field_simp [hMNe, hAlphaNe]
          ring
        linarith
      have hDiffNonneg : 0 ≤ ca_active - c_theta / (M : ℝ) := by
        have hPos : 0 < 1 / (alpha_norm * (M : ℝ)) := by positivity
        linarith
      rw [relu_eq_self_of_nonneg hDiffNonneg]
      have hProdGe1 : 1 ≤ alpha_norm * (M : ℝ) * (ca_active - c_theta / (M : ℝ)) := by
        have hMul := mul_le_mul_of_nonneg_left hDiffGe (le_of_lt (mul_pos hAlpha hMPos))
        have hOne : alpha_norm * (M : ℝ) * (1 / (alpha_norm * (M : ℝ))) = 1 := by
          field_simp [hMNe, hAlphaNe]
        linarith
      have hSpendGe1 : 1 ≤ alpha_norm * (M : ℝ) * (ca_active - c_theta / (M : ℝ)) * shift_gate := by
        nlinarith
      rw [add_zero]
      exact clipUnit_eq_zero_iff.mpr (by linarith)
    · exact (budgetGamma_eq_zero_iff 0).mpr (by norm_num)
  · constructor
    · unfold mNormalizedSpend
      have hNonpos : ca_quiet - mInvariantTheta c_theta M ≤ 0 := by linarith
      rw [relu_eq_zero_of_le_zero hNonpos]
      ring
    · unfold astroBudgetUpdate
      simpa using clipUnit_one

-- ============================================================================
-- Section 3: Scale-Free Loss-Ratio Structural Trigger (`SF3`)
-- ============================================================================

/-- Dimensionless loss-ratio trigger `ratio * l_ref < l_cur`. -/
def scaleFreeLossTrigger (l_cur l_ref ratio : ℝ) : Prop :=
  ratio * l_ref < l_cur

/--
Theorem SF3 (`scale_free_loss_ratio_invariant`):
Multiplying all losses by ANY positive scale factor `α > 0` leaves `scaleFreeLossTrigger`
strictly invariant (eliminating raw loss-scale constants like `loss_fast > 0.35`).
-/
theorem SF3_scale_free_loss_ratio_invariant
    (l_cur l_ref ratio alpha : ℝ) (hAlpha : 0 < alpha) :
    scaleFreeLossTrigger (alpha * l_cur) (alpha * l_ref) ratio ↔
    scaleFreeLossTrigger l_cur l_ref ratio := by
  unfold scaleFreeLossTrigger
  have hMul : ratio * (alpha * l_ref) = alpha * (ratio * l_ref) := by ring
  rw [hMul]
  constructor
  · intro h; nlinarith
  · intro h; nlinarith

-- ============================================================================
-- Section 4: Robbins–Monro Endogenous Local-Clock Annealing (`SF4`)
-- ============================================================================

/--
Theorem SF4 (`robbins_monro_local_clock_annealing`):
For ANY base LR `η0 > 0`, maturation rate `k > 0`, and target attenuation ratio `ρ ∈ (0, 1)`,
once a spine's local biological age reaches `age ≥ (1 / ρ - 1) / k`, its endogenous learning
rate `localClockLR eta0 k 1 age` is strictly positive AND annealed to `≤ ρ · η0` — without
any static global `T_max` schedule — while a newly reborn spine (`age = 0`) retains full `η0`.
-/
theorem SF4_robbins_monro_local_clock_annealing
    (eta0 k rho age : ℝ)
    (hEta0 : 0 < eta0) (hK : 0 < k)
    (hRho : rho ∈ Set.Ioo (0 : ℝ) 1)
    (hAge : (1 / rho - 1) / k ≤ age) :
    localClockLR eta0 k 1 0 = eta0 ∧
    0 < localClockLR eta0 k 1 age ∧
    localClockLR eta0 k 1 age ≤ rho * eta0 := by
  have hRhoPos : 0 < rho := hRho.1
  have hRhoNe : rho ≠ 0 := ne_of_gt hRhoPos
  have hKNe : k ≠ 0 := ne_of_gt hK
  have hKAge : 1 / rho - 1 ≤ k * age := by
    have hMul := mul_le_mul_of_nonneg_left hAge (le_of_lt hK)
    have hCancel : k * ((1 / rho - 1) / k) = 1 / rho - 1 := by field_simp [hKNe]
    linarith
  have hDenGe : 1 / rho ≤ 1 + k * age := by linarith
  have hDenPos : 0 < 1 + k * age := by
    have hInvPos : 0 < 1 / rho := div_pos (by norm_num) hRhoPos
    linarith
  unfold localClockLR
  refine ⟨by simp, ?_, ?_⟩
  · rw [mul_one]
    exact div_pos hEta0 hDenPos
  · rw [mul_one, div_le_iff₀ hDenPos]
    have h1 : 1 ≤ rho * (1 + k * age) := by
      have hMul := mul_le_mul_of_nonneg_left hDenGe (le_of_lt hRhoPos)
      have hCancel : rho * (1 / rho) = 1 := by field_simp [hRhoNe]
      linarith
    nlinarith

/-- Biological Hill-2 critical-period maturation clock `η(age) = η_0 / (1 + (k · age)^2)`
    (plateau near `η_0` during early learning, smooth annealing at late age, zero `T_max`). -/
noncomputable def hillClockLR (eta0 k age : ℝ) : ℝ :=
  eta0 / (1 + (k * age) ^ 2)

/--
Theorem SF4b (`hill_critical_period_clock`):
For ANY `η0 > 0`, `k > 0`, target attenuation `ρ ∈ (0, 1)`, and `age ≥ 0` with
`1 / ρ - 1 ≤ (k * age)^2`:
1. Newly formed/reborn spines (`age = 0`) receive FULL plasticity `η0`.
2. Strictly positive and annealed to `≤ ρ · η0` at maturation (no static `T_max`).
3. Monotone non-increasing for `0 ≤ age1 ≤ age2`.
-/
theorem SF4b_hill_critical_period_clock
    (eta0 k rho age age1 age2 : ℝ)
    (hEta0 : 0 < eta0) (hK : 0 < k)
    (hRho : rho ∈ Set.Ioo (0 : ℝ) 1)
    (hAge : 1 / rho - 1 ≤ (k * age) ^ 2)
    (hAge1 : 0 ≤ age1) (hAgeLe : age1 ≤ age2) :
    hillClockLR eta0 k 0 = eta0 ∧
    (0 < hillClockLR eta0 k age ∧ hillClockLR eta0 k age ≤ rho * eta0) ∧
    hillClockLR eta0 k age2 ≤ hillClockLR eta0 k age1 := by
  have hRhoPos : 0 < rho := hRho.1
  have hRhoNe : rho ≠ 0 := ne_of_gt hRhoPos
  have hDenPos : 0 < 1 + (k * age) ^ 2 := by positivity
  have hDen1Pos : 0 < 1 + (k * age1) ^ 2 := by positivity
  have hDenGe : 1 / rho ≤ 1 + (k * age) ^ 2 := by linarith
  unfold hillClockLR
  refine ⟨by simp, ⟨div_pos hEta0 hDenPos, ?_⟩, ?_⟩
  · rw [div_le_iff₀ hDenPos]
    have h1 : 1 ≤ rho * (1 + (k * age) ^ 2) := by
      have hMul := mul_le_mul_of_nonneg_left hDenGe (le_of_lt hRhoPos)
      have hCancel : rho * (1 / rho) = 1 := by field_simp [hRhoNe]
      linarith
    nlinarith
  · apply div_le_div_of_nonneg_left (le_of_lt hEta0) hDen1Pos
    have hK1 : 0 ≤ k * age1 := mul_nonneg (le_of_lt hK) hAge1
    have hKLe : k * age1 ≤ k * age2 := mul_le_mul_of_nonneg_left hAgeLe (le_of_lt hK)
    nlinarith

end MGDAN
