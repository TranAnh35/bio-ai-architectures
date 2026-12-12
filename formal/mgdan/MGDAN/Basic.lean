/-
MGDAN.Basic: Official Mathlib `ℝ` & Finite-Dimensional Euclidean Inner-Product Foundation.

Zero custom ring axioms (`OrderedScalar` eliminated), zero `sorry`, zero custom `axiom`.
All theorems hold over the official Mathlib real number field `ℝ` and finite-dimensional
Euclidean spaces `Fin d → ℝ`.
-/

import Mathlib.Data.Real.Basic
import Mathlib.Tactic

namespace MGDAN

-- ============================================================================
-- Standard Non-Linearity & Clamping Primitives on Mathlib `ℝ`
-- ============================================================================

/-- Rectified linear unit `max 0 x` on `ℝ`. -/
def relu (x : ℝ) : ℝ := max 0 x

theorem relu_nonneg (x : ℝ) : 0 ≤ relu x := le_max_left 0 x

theorem relu_eq_zero_of_le_zero {x : ℝ} (hx : x ≤ 0) : relu x = 0 :=
  max_eq_left hx

theorem relu_eq_self_of_nonneg {x : ℝ} (hx : 0 ≤ x) : relu x = x :=
  max_eq_right hx

theorem relu_zero : relu 0 = 0 := relu_eq_zero_of_le_zero le_rfl

/-- Clip any real scalar into `[0, 1]`: `min 1 (max 0 x)`. -/
def clipUnit (x : ℝ) : ℝ := min 1 (max 0 x)

theorem clipUnit_mem_unit (x : ℝ) : 0 ≤ clipUnit x ∧ clipUnit x ≤ 1 := by
  unfold clipUnit
  constructor
  · exact le_min (by norm_num) (le_max_left 0 x)
  · exact min_le_left 1 (max 0 x)

theorem clipUnit_one : clipUnit 1 = 1 := by
  unfold clipUnit
  norm_num

theorem clipUnit_zero : clipUnit 0 = 0 := by
  unfold clipUnit
  norm_num

theorem clipUnit_ge_of_mem_unit {x y : ℝ} (hy1 : y ≤ 1) (hxy : y ≤ x) :
    y ≤ clipUnit x := by
  unfold clipUnit
  exact le_min hy1 (le_trans hxy (le_max_right 0 x))

theorem clipUnit_mono : Monotone clipUnit := by
  intro x y hxy
  exact min_le_min le_rfl (max_le_max le_rfl hxy)

theorem clipUnit_eq_zero_iff {x : ℝ} : clipUnit x = 0 ↔ x ≤ 0 := by
  unfold clipUnit
  constructor
  · intro h
    have hy0 : 0 ≤ max 0 x := le_max_left 0 x
    have hy : max 0 x = 0 := by
      by_contra hyne
      have hypos : 0 < max 0 x := lt_of_le_of_ne hy0 (Ne.symm hyne)
      have hpos : (0 : ℝ) < min 1 (max 0 x) := lt_min (by norm_num) hypos
      rw [h] at hpos
      exact absurd hpos (lt_irrefl _)
    have hx : x ≤ max 0 x := le_max_right 0 x
    rwa [hy] at hx
  · intro h
    rw [max_eq_left h, min_eq_right (by norm_num : (0 : ℝ) ≤ 1)]

theorem clipUnit_eq_one_iff {x : ℝ} : clipUnit x = 1 ↔ 1 ≤ x := by
  unfold clipUnit
  constructor
  · intro h
    by_contra hx
    push_neg at hx
    have hmax : max 0 x < 1 := max_lt (by norm_num) hx
    have hle : min 1 (max 0 x) ≤ max 0 x := min_le_right _ _
    linarith
  · intro h
    apply le_antisymm (min_le_left _ _)
    rw [le_min_iff]
    exact ⟨le_rfl, le_trans h (le_max_right _ _)⟩

/-- Convex combination of two elements in `[0, 1]` remains in `[0, 1]`. -/
theorem convex_comb_mem_unit {t a b : ℝ}
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1)
    (ha0 : 0 ≤ a) (ha1 : a ≤ 1)
    (hb0 : 0 ≤ b) (hb1 : b ≤ 1) :
    0 ≤ (1 - t) * a + t * b ∧ (1 - t) * a + t * b ≤ 1 := by
  constructor
  · nlinarith
  · nlinarith

-- ============================================================================
-- Finite-Dimensional Euclidean Inner Product & Quadratic Geometry on `ℝ`
-- ============================================================================

/-- Euclidean inner product `⟨u, v⟩ = ∑ i, u i * v i` in `ℝ^d`. -/
def vecDot {d : ℕ} (u v : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, u i * v i

/-- Squared Euclidean norm `‖u‖² = ∑ i, (u i)^2` in `ℝ^d`. -/
def vecNormSq {d : ℕ} (u : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, (u i) ^ 2

theorem vecDot_comm {d : ℕ} (u v : Fin d → ℝ) :
    vecDot u v = vecDot v u := by
  unfold vecDot
  refine Finset.sum_congr rfl (fun i _ => ?_)
  ring

theorem vecDot_self_eq_normSq {d : ℕ} (u : Fin d → ℝ) :
    vecDot u u = vecNormSq u := by
  unfold vecDot vecNormSq
  refine Finset.sum_congr rfl (fun i _ => ?_)
  ring

theorem vecNormSq_nonneg {d : ℕ} (u : Fin d → ℝ) :
    0 ≤ vecNormSq u := by
  unfold vecNormSq
  exact Finset.sum_nonneg (fun i _ => sq_nonneg (u i))

theorem vecNormSq_eq_zero_iff {d : ℕ} (u : Fin d → ℝ) :
    vecNormSq u = 0 ↔ ∀ i : Fin d, u i = 0 := by
  unfold vecNormSq
  rw [Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (u i))]
  constructor
  · intro h i
    exact sq_eq_zero_iff.mp (h i (Finset.mem_univ i))
  · intro h i _
    rw [h i, zero_pow (by norm_num)]

/-- Exact Euclidean expansion `‖u - v‖² = ‖u‖² - 2⟨u, v⟩ + ‖v‖²`. -/
theorem vecNormSq_sub {d : ℕ} (u v : Fin d → ℝ) :
    vecNormSq (fun i => u i - v i) =
    vecNormSq u - 2 * vecDot u v + vecNormSq v := by
  unfold vecNormSq vecDot
  have h1 : ∀ i : Fin d, (u i - v i) ^ 2 = (u i) ^ 2 - 2 * (u i * v i) + (v i) ^ 2 := by
    intro i; ring
  simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]

/-- Exact Euclidean expansion `‖u + v‖² = ‖u‖² + 2⟨u, v⟩ + ‖v‖²`. -/
theorem vecNormSq_add {d : ℕ} (u v : Fin d → ℝ) :
    vecNormSq (fun i => u i + v i) =
    vecNormSq u + 2 * vecDot u v + vecNormSq v := by
  unfold vecNormSq vecDot
  have h1 : ∀ i : Fin d, (u i + v i) ^ 2 = (u i) ^ 2 + 2 * (u i * v i) + (v i) ^ 2 := by
    intro i; ring
  simp_rw [h1, Finset.sum_add_distrib, ← Finset.mul_sum]

/-- Cauchy-Schwarz inequality on `ℝ^d`: `⟨u, v⟩^2 ≤ ‖u‖² * ‖v‖²` via Mathlib `sum_mul_sq_le_sq_mul_sq`. -/
theorem vecDot_sq_le_normSq {d : ℕ} (u v : Fin d → ℝ) :
    (vecDot u v) ^ 2 ≤ vecNormSq u * vecNormSq v := by
  unfold vecDot vecNormSq
  exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u v

/-- Scalar quadratic completion lemma (foundation for Level-3 Variational Optimality):
    For `a > 0`, `a * x^2 + b * x + c` attains its UNIQUE global minimum at `x* = -b / (2a)`. -/
theorem quadratic_completion (a b c x : ℝ) (ha : a ≠ 0) :
    let xStar := -b / (2 * a)
    a * x ^ 2 + b * x + c =
    (a * xStar ^ 2 + b * xStar + c) + a * (x - xStar) ^ 2 := by
  dsimp only
  field_simp [ha]
  ring

theorem quadratic_unique_global_minimizer (a b c : ℝ) (ha : 0 < a) :
    let xStar := -b / (2 * a)
    (∀ x : ℝ, a * xStar ^ 2 + b * xStar + c ≤ a * x ^ 2 + b * x + c) ∧
    (∀ x : ℝ, a * x ^ 2 + b * x + c = a * xStar ^ 2 + b * xStar + c → x = xStar) := by
  dsimp only
  have ha_ne : a ≠ 0 := ne_of_gt ha
  constructor
  · intro x
    have hEq := quadratic_completion a b c x ha_ne
    dsimp only at hEq
    have hSq : 0 ≤ a * (x - -b / (2 * a)) ^ 2 := mul_nonneg (le_of_lt ha) (sq_nonneg _)
    linarith
  · intro x hMin
    have hEq := quadratic_completion a b c x ha_ne
    dsimp only at hEq
    have hZero : a * (x - -b / (2 * a)) ^ 2 = 0 := by linarith
    have hSqZero : (x - -b / (2 * a)) ^ 2 = 0 := (mul_eq_zero.mp hZero).resolve_left ha_ne
    have hSub : x - -b / (2 * a) = 0 := sq_eq_zero_iff.mp hSqZero
    linarith

end MGDAN
