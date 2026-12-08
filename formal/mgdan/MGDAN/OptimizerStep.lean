/-
MGDAN.OptimizerStep (Layer 3): Per-Spine Metaplastic & Homeostatic Optimizer on Mathlib `ℝ`.

Formalizes BOTH the legacy LC-NE Metaplastic AdamW step (`O1`–`O5`) AND the Level-3 Variational
Local-Clock Homeostatic Bio-Optimizer (`VD1` in `VariationalDynamics.lean`) on official `ℝ`.
-/

import MGDAN.Basic
import MGDAN.Primitives
import MGDAN.ForwardFlow

namespace MGDAN

structure AdamParamState where
  theta : ℝ
  mom : ℝ
  var : ℝ

/-- Exact Metaplastic AdamW step with LC-NE state retention mask `keep = 1 - reset ∈ {0, 1}`. -/
def metaplasticAdamStep
    (beta1 beta2 eta wd inv_denom gamma keep grad : ℝ)
    (st : AdamParamState) : AdamParamState :=
  let mom0 := keep * st.mom
  let var0 := keep * st.var
  let mom' := gamma * (beta1 * mom0 + (1 - beta1) * grad)
  let var' := beta2 * var0 + (1 - beta2) * (grad * grad)
  let upd := mom' * inv_denom + wd * st.theta
  let theta' := st.theta - eta * (gamma * upd)
  { theta := theta', mom := mom', var := var' }

theorem O1_exact_zero_drift_with_momentum_and_wd
    (beta1 beta2 eta wd inv_denom keep grad : ℝ)
    (st : AdamParamState) :
    let st' := metaplasticAdamStep beta1 beta2 eta wd inv_denom 0 keep grad st
    st'.mom = 0 ∧ st'.theta = st.theta := by
  simp only [metaplasticAdamStep]
  constructor <;> ring

theorem O2_monotone_update_step_in_gamma
    (eta step_mag gamma1 gamma2 : ℝ)
    (hEta : 0 ≤ eta) (hStep : 0 ≤ step_mag) (hG : gamma1 ≤ gamma2) :
    eta * (gamma1 * step_mag) ≤ eta * (gamma2 * step_mag) :=
  mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hG hStep) hEta

theorem O3_bounded_energy_margin_no_recency_inflation
    (s_max z_old z_new : ℝ)
    (hOld0 : 0 ≤ z_old) (hNewMax : z_new ≤ s_max) :
    z_new - z_old ≤ s_max := by
  linarith

theorem O4_lc_ne_state_reset_clears_stale_curvature
    (beta1 beta2 eta wd inv_denom gamma grad : ℝ)
    (st : AdamParamState) :
    let st' := metaplasticAdamStep beta1 beta2 eta wd inv_denom gamma 0 grad st
    st'.mom = gamma * ((1 - beta1) * grad) ∧
    st'.var = (1 - beta2) * (grad * grad) := by
  simp only [metaplasticAdamStep]
  constructor <;> ring

-- ============================================================================
-- Theorem O5: Per-Spine Metaplastic Inheritance from Dynamic Ownership `A[m, s]`
-- ============================================================================

/-- Exact per-spine metaplasticity gate: `gamma_spine[s] = ∑_m A[m, s] * gamma_m + free_s`. -/
def spineGamma {M S : ℕ} (A : Fin M → Fin S → ℝ) (domGamma : Fin M → ℝ) (s : Fin S) : ℝ :=
  (∑ m : Fin M, A m s * domGamma m) + freeSpineIndicator A s

theorem O5a_spine_inherits_exclusive_owner_gamma
    {M S : ℕ} (A : Fin M → Fin S → ℝ) (domGamma : Fin M → ℝ)
    (mStar : Fin M) (s : Fin S)
    (hOwn : A mStar s = 1)
    (hOther : ∀ m : Fin M, m ≠ mStar → A m s = 0) :
    spineGamma A domGamma s = domGamma mStar := by
  unfold spineGamma freeSpineIndicator
  have hNum : ∑ m : Fin M, A m s * domGamma m = domGamma mStar := by
    rw [Finset.sum_eq_single mStar]
    · rw [hOwn, one_mul]
    · intro m _ hm; rw [hOther m hm, zero_mul]
    · intro hAbs; exact absurd (Finset.mem_univ mStar) hAbs
  have hSumA : ∑ m : Fin M, A m s = 1 := by
    rw [Finset.sum_eq_single mStar]
    · exact hOwn
    · intro m _ hm; exact hOther m hm
    · intro hAbs; exact absurd (Finset.mem_univ mStar) hAbs
  rw [hNum, hSumA]
  ring

theorem O5b_free_spine_retains_full_plasticity
    {M S : ℕ} (A : Fin M → Fin S → ℝ) (domGamma : Fin M → ℝ) (s : Fin S)
    (hFree : ∀ m : Fin M, A m s = 0) :
    spineGamma A domGamma s = 1 := by
  unfold spineGamma freeSpineIndicator
  have h1 : ∑ m : Fin M, A m s * domGamma m = 0 :=
    Finset.sum_eq_zero (fun m _ => by rw [hFree m, zero_mul])
  have h2 : ∑ m : Fin M, A m s = 0 :=
    Finset.sum_eq_zero (fun m _ => hFree m)
  rw [h1, h2]
  ring

end MGDAN
