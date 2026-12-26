import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic
import TDAN.LocalPlasticity

/-!
# TDAN Phase 2 Formalization: Quadratic Divisive Soft-WTA Open-Simplex & Global Descent

Exact formal counterpart of `src/tdan/dendrite.py` (`QuadraticDivisiveSoftWTA`) and
`src/tdan/plasticity.py` (`ThreeFactorSynapticPlasticity`, `docs/tdan_master_spec.md` §2 & §7 Task 8 / Task 12):
  - Smooth positive algebraic firing rate (ZERO `exp`, ZERO `ReLU`):
      `q(ε_q, v_c) = ½ (v_c + √(v_c² + ε_q)) = ε_q / (2 (√(v_c² + ε_q) - v_c)) > 0`
  - Quadratic PV lateral-inhibition divisive normalization (ZERO `softmax`):
      `p_c(v) = q(ε_q, v_c)² / (σ_wta² + ∑_k q(ε_q, v_k)²)`
  - Divisive divergence objective for probability targets `y_i ≥ 0, ∑_i y_i = 1`:
      `L_div(v) = -∑_i y_i ln(p_i(v))`
  - Purely local algebraic somatic update rule:
      `δ_j^v(v, y) = (2 / √(v_j² + ε_q)) * (y_j - p_j(v))`

We prove (with `0 sorry`, `0 admit`, `0 custom axiom`):
1. `wtaRate_pos` & `wtaRate_rationalized_eq` & `wtaProb_open_simplex`:
   For all `ε_q > 0, σ_wta > 0` and all `v ∈ ℝ^C`, the cancellation-free rationalized branch used
   in `src/tdan/dendrite.py` equals `wtaRate` identically, and `p(v)` lies strictly inside the open
   simplex `Δ_C°`: `0 < p_c(v) < 1` for every `c` and `∑_c p_c(v) < 1`.
2. `wtaGain_compact_lower_bound`:
   On every compact box `[-M, M]` (including the entire negative orthant `v_c < 0`), the local
   algebraic gain `2 / √(v_j² + ε_q)` satisfies the uniform strictly positive lower bound
   `0 < 2 / √(M² + ε_q) ≤ 2 / √(v_j² + ε_q) ≤ 2 / √ε_q`, eliminating the negative-orthant dead-class trap.
3. `hasDerivAt_divisiveLoss_line` & `divisiveLoss_second_deriv_le`:
   From first principles via `HasDerivAt`, we prove the exact directional gradient identity
   `d/ds L_div(v + s h) = -⟨δ^v(v + s h, y), h⟩` AND derive the exact global second-derivative upper
   bound `d²/ds² L_div(v + s h) ≤ (5 / ε_q) ‖h‖₂²` for ALL `v, h ∈ ℝ^C, s ∈ ℝ` (NO external
   smoothness hypothesis assumed!).
4. `TDAN_Divisive_SoftWTA_Simplex_and_Descent`:
   Unified main theorem combining open-simplex invariance, compact uniform positive gain, exact
   algebraic gradient alignment, and strict monotone decrease
   `L_div(v + η δ^v) ≤ L_div(v) - η (1 - 5 η / (2 ε_q)) ‖δ^v‖₂² < L_div(v)` for every step size
   `0 < η < 2 ε_q / 5` whenever `δ^v ≠ 0`.
-/

namespace TDAN

open Finset

/-- Smooth positive algebraic firing rate `q(ε_q, x) = ½ (x + √(x² + ε_q))` (`src/tdan/dendrite.py`). -/
noncomputable def wtaRate (ε_q x : ℝ) : ℝ :=
  (x + Real.sqrt (x ^ 2 + ε_q)) / 2

/-- Cancellation-free rationalized expression `ε_q / (2 (√(x² + ε_q) - x))` used for `x < 0`. -/
noncomputable def wtaRateRationalized (ε_q x : ℝ) : ℝ :=
  (ε_q / 2) / (Real.sqrt (x ^ 2 + ε_q) - x)

/-- Quadratic PV divisive denominator `Z(σ, ε_q, v) = σ² + ∑_k q(ε_q, v_k)²`. -/
noncomputable def wtaDenom {C : ℕ} (σ ε_q : ℝ) (v : Fin C → ℝ) : ℝ :=
  σ ^ 2 + ∑ k : Fin C, (wtaRate ε_q (v k)) ^ 2

/-- Quadratic Divisive Soft-WTA output `p_c(v) = q(ε_q, v_c)² / (σ² + ∑_k q(ε_q, v_k)²)`. -/
noncomputable def wtaProb {C : ℕ} (σ ε_q : ℝ) (v : Fin C → ℝ) (c : Fin C) : ℝ :=
  (wtaRate ε_q (v c)) ^ 2 / wtaDenom σ ε_q v

/-- Exact algebraic local somatic update gain `2 / √(x² + ε_q)`. -/
noncomputable def wtaGain (ε_q x : ℝ) : ℝ :=
  2 / Real.sqrt (x ^ 2 + ε_q)

/-- Purely local divisive-entropy somatic update `δ_j^v = (2 / √(v_j² + ε_q)) * (y_j - p_j(v))`. -/
noncomputable def wtaLocalDelta {C : ℕ} (σ ε_q : ℝ) (v y : Fin C → ℝ) (j : Fin C) : ℝ :=
  wtaGain ε_q (v j) * (y j - wtaProb σ ε_q v j)

/-- Divisive divergence objective `L_div(v) = -∑_i y_i ln(p_i(v))`. -/
noncomputable def divisiveLoss {C : ℕ} (σ ε_q : ℝ) (y v : Fin C → ℝ) : ℝ :=
  -∑ i : Fin C, y i * Real.log (wtaProb σ ε_q v i)

/-- Strict positivity `√(x² + ε_q) > |x|` for every `ε_q > 0` and `x ∈ ℝ`. -/
lemma abs_lt_sqrt_sq_add {ε_q : ℝ} (hε : 0 < ε_q) (x : ℝ) :
    |x| < Real.sqrt (x ^ 2 + ε_q) := by
  have hlt : x ^ 2 < x ^ 2 + ε_q := by linarith
  have hsqrt := Real.sqrt_lt_sqrt (sq_nonneg x) hlt
  rwa [Real.sqrt_sq_eq_abs] at hsqrt

/-- Strict positivity of `wtaRate ε_q x > 0` for all `x ∈ ℝ`. -/
lemma wtaRate_pos {ε_q : ℝ} (hε : 0 < ε_q) (x : ℝ) : 0 < wtaRate ε_q x := by
  unfold wtaRate
  have habs := abs_lt_sqrt_sq_add hε x
  have h1 : -x ≤ |x| := neg_le_abs x
  linarith

/-- Exact algebraic equivalence between the direct and rationalized `v < 0` formula in `src/tdan/dendrite.py`. -/
lemma wtaRate_rationalized_eq {ε_q : ℝ} (hε : 0 < ε_q) (x : ℝ) :
    wtaRateRationalized ε_q x = wtaRate ε_q x := by
  unfold wtaRateRationalized wtaRate
  have habs := abs_lt_sqrt_sq_add hε x
  have hle : x ≤ |x| := le_abs_self x
  have hsub_pos : 0 < Real.sqrt (x ^ 2 + ε_q) - x := by linarith
  have hsq : Real.sqrt (x ^ 2 + ε_q) ^ 2 = x ^ 2 + ε_q := Real.sq_sqrt (by positivity)
  rw [div_eq_div_iff (ne_of_gt hsub_pos) (by norm_num : (2 : ℝ) ≠ 0)]
  nlinarith

/-- Strict positivity of the divisive denominator `Z > 0`. -/
lemma wtaDenom_pos {C : ℕ} {σ ε_q : ℝ} (hσ : 0 < σ) (v : Fin C → ℝ) :
    0 < wtaDenom σ ε_q v := by
  unfold wtaDenom
  have hsum : 0 ≤ ∑ k : Fin C, (wtaRate ε_q (v k)) ^ 2 := sum_nonneg fun k _ => sq_nonneg _
  have hσ2 : 0 < σ ^ 2 := sq_pos_of_pos hσ
  linarith

/-- Part (A): `QuadraticDivisiveSoftWTA` maps every `v ∈ ℝ^C` strictly into the open simplex `Δ_C°`. -/
theorem wtaProb_open_simplex {C : ℕ} {σ ε_q : ℝ} (hσ : 0 < σ) (hε : 0 < ε_q) (v : Fin C → ℝ) :
    (∀ c : Fin C, 0 < wtaProb σ ε_q v c ∧ wtaProb σ ε_q v c < 1) ∧
    (∑ c : Fin C, wtaProb σ ε_q v c) < 1 := by
  have hZ : 0 < wtaDenom σ ε_q v := wtaDenom_pos hσ v
  have hsum_eq : ∑ c : Fin C, wtaProb σ ε_q v c =
      (∑ c : Fin C, (wtaRate ε_q (v c)) ^ 2) / wtaDenom σ ε_q v := by
    unfold wtaProb
    rw [← sum_div]
  have hsum_lt : ∑ c : Fin C, wtaProb σ ε_q v c < 1 := by
    rw [hsum_eq, div_lt_one hZ]
    unfold wtaDenom
    linarith [sq_pos_of_pos hσ]
  refine ⟨fun c => ?_, hsum_lt⟩
  have hpc_pos : 0 < wtaProb σ ε_q v c :=
    div_pos (sq_pos_of_pos (wtaRate_pos hε (v c))) hZ
  have hpc_le_sum : wtaProb σ ε_q v c ≤ ∑ k : Fin C, wtaProb σ ε_q v k :=
    single_le_sum (fun k _ => le_of_lt (div_pos (sq_pos_of_pos (wtaRate_pos hε (v k))) hZ)) (mem_univ c)
  exact ⟨hpc_pos, lt_of_le_of_lt hpc_le_sum hsum_lt⟩

/-- Part (B): Uniform strictly positive lower & upper bounds on `wtaGain` on every compact box `[-M, M]`. -/
theorem wtaGain_compact_lower_bound {ε_q M x : ℝ} (hε : 0 < ε_q) (hM : 0 ≤ M) (hx : |x| ≤ M) :
    0 < 2 / Real.sqrt (M ^ 2 + ε_q) ∧
    2 / Real.sqrt (M ^ 2 + ε_q) ≤ wtaGain ε_q x ∧
    wtaGain ε_q x ≤ 2 / Real.sqrt ε_q := by
  have hsq_le : x ^ 2 ≤ M ^ 2 := by
    have habs : |x| ^ 2 ≤ M ^ 2 := by nlinarith [abs_nonneg x]
    simpa [sq_abs] using habs
  have hrt_eps : 0 < Real.sqrt ε_q := Real.sqrt_pos.mpr hε
  have hrt_x : 0 < Real.sqrt (x ^ 2 + ε_q) := Real.sqrt_pos.mpr (by positivity)
  have hrt_M : 0 < Real.sqrt (M ^ 2 + ε_q) := Real.sqrt_pos.mpr (by positivity)
  have hle1 : Real.sqrt ε_q ≤ Real.sqrt (x ^ 2 + ε_q) :=
    Real.sqrt_le_sqrt (by linarith [sq_nonneg x])
  have hle2 : Real.sqrt (x ^ 2 + ε_q) ≤ Real.sqrt (M ^ 2 + ε_q) :=
    Real.sqrt_le_sqrt (by linarith)
  refine ⟨div_pos (by norm_num) hrt_M, ?_, ?_⟩
  · unfold wtaGain
    exact div_le_div_of_nonneg_left (by norm_num) hrt_x hle2
  · unfold wtaGain
    exact div_le_div_of_nonneg_left (by norm_num) hrt_eps hle1

/-- Helper: affine line derivative `HasDerivAt (fun t => x₀ + t * h) h s`. -/
lemma hasDerivAt_affine_line (x₀ h s : ℝ) :
    HasDerivAt (fun t => x₀ + t * h) h s := by
  have hmul : HasDerivAt (fun t => t * h) h s := by
    have h1 := (hasDerivAt_id s).mul_const h
    have hval : (1 : ℝ) * h = h := one_mul h
    rwa [hval] at h1
  exact hmul.const_add x₀

/-- Exact derivative of `s ↦ √(x(s)² + ε_q)` along a line `x(s) = x₀ + s h`. -/
lemma hasDerivAt_sqrt_line {ε_q : ℝ} (hε : 0 < ε_q) (x₀ h s : ℝ) :
    HasDerivAt (fun t => Real.sqrt ((x₀ + t * h) ^ 2 + ε_q))
      ((x₀ + s * h) * h / Real.sqrt ((x₀ + s * h) ^ 2 + ε_q)) s := by
  have hlin := hasDerivAt_affine_line x₀ h s
  have hsq : HasDerivAt (fun t => (x₀ + t * h) ^ 2) (2 * (x₀ + s * h) * h) s := by
    have hm := hlin.fun_mul hlin
    have hfn : (fun t => (x₀ + t * h) * (x₀ + t * h)) = (fun t => (x₀ + t * h) ^ 2) := by
      funext t; ring
    have hval : h * (x₀ + s * h) + (x₀ + s * h) * h = 2 * (x₀ + s * h) * h := by ring
    rwa [hfn, hval] at hm
  have hinner : HasDerivAt (fun t => (x₀ + t * h) ^ 2 + ε_q) (2 * (x₀ + s * h) * h) s :=
    hsq.add_const ε_q
  have hy_pos : 0 < (x₀ + s * h) ^ 2 + ε_q := by positivity
  have hpos : (x₀ + s * h) ^ 2 + ε_q ≠ 0 := ne_of_gt hy_pos
  have hrpow := hinner.rpow_const (p := (1 : ℝ) / 2) (Or.inl hpos)
  have hfn : (fun t => ((x₀ + t * h) ^ 2 + ε_q) ^ ((1 : ℝ) / 2)) =
      (fun t => Real.sqrt ((x₀ + t * h) ^ 2 + ε_q)) := by
    funext t; exact (Real.sqrt_eq_rpow _).symm
  have hne : Real.sqrt ((x₀ + s * h) ^ 2 + ε_q) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hy_pos)
  have hexp_neg : ((x₀ + s * h) ^ 2 + ε_q) ^ ((1 : ℝ) / 2 - 1) =
      (Real.sqrt ((x₀ + s * h) ^ 2 + ε_q))⁻¹ := by
    have hhalf : (1 : ℝ) / 2 - 1 = -((1 : ℝ) / 2) := by norm_num
    rw [hhalf, Real.rpow_neg (le_of_lt hy_pos), ← Real.sqrt_eq_rpow]
  have hval : 2 * (x₀ + s * h) * h * ((1 : ℝ) / 2) * ((x₀ + s * h) ^ 2 + ε_q) ^ ((1 : ℝ) / 2 - 1) =
      (x₀ + s * h) * h / Real.sqrt ((x₀ + s * h) ^ 2 + ε_q) := by
    rw [hexp_neg]
    field_simp [hne]
  rw [hfn, hval] at hrpow
  exact hrpow

/-- Exact derivative of `q(x(s))`: `q'(x(s)) = q(x(s)) * h / √(x(s)² + ε_q)`. -/
lemma hasDerivAt_wtaRate_line {ε_q : ℝ} (hε : 0 < ε_q) (x₀ h s : ℝ) :
    HasDerivAt (fun t => wtaRate ε_q (x₀ + t * h))
      (wtaRate ε_q (x₀ + s * h) * h / Real.sqrt ((x₀ + s * h) ^ 2 + ε_q)) s := by
  have hlin := hasDerivAt_affine_line x₀ h s
  have hrt := hasDerivAt_sqrt_line hε x₀ h s
  have hsum := (hlin.fun_add hrt).div_const (2 : ℝ)
  have hne : Real.sqrt ((x₀ + s * h) ^ 2 + ε_q) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (by positivity))
  have hval : (h + (x₀ + s * h) * h / Real.sqrt ((x₀ + s * h) ^ 2 + ε_q)) / 2 =
      wtaRate ε_q (x₀ + s * h) * h / Real.sqrt ((x₀ + s * h) ^ 2 + ε_q) := by
    unfold wtaRate
    field_simp [hne]
    ring
  rw [hval] at hsum
  exact hsum

/-- Exact derivative of `q(x(s))²`: `d/ds [q²] = wtaGain * q² * h`. -/
lemma hasDerivAt_wtaRate_sq_line {ε_q : ℝ} (hε : 0 < ε_q) (x₀ h s : ℝ) :
    HasDerivAt (fun t => (wtaRate ε_q (x₀ + t * h)) ^ 2)
      (wtaGain ε_q (x₀ + s * h) * (wtaRate ε_q (x₀ + s * h)) ^ 2 * h) s := by
  have hq := hasDerivAt_wtaRate_line hε x₀ h s
  have hsq := hq.fun_mul hq
  have hfn : (fun t => wtaRate ε_q (x₀ + t * h) * wtaRate ε_q (x₀ + t * h)) =
      (fun t => (wtaRate ε_q (x₀ + t * h)) ^ 2) := by
    funext t; ring
  have hval :
      wtaRate ε_q (x₀ + s * h) * h / Real.sqrt ((x₀ + s * h) ^ 2 + ε_q) * wtaRate ε_q (x₀ + s * h) +
        wtaRate ε_q (x₀ + s * h) * (wtaRate ε_q (x₀ + s * h) * h / Real.sqrt ((x₀ + s * h) ^ 2 + ε_q)) =
      wtaGain ε_q (x₀ + s * h) * (wtaRate ε_q (x₀ + s * h)) ^ 2 * h := by
    unfold wtaGain
    ring
  rwa [hfn, hval] at hsq

/-- Exact derivative of `ln(q(x(s))²)`: `d/ds [ln(q²)] = wtaGain * h`. -/
lemma hasDerivAt_log_wtaRate_sq_line {ε_q : ℝ} (hε : 0 < ε_q) (x₀ h s : ℝ) :
    HasDerivAt (fun t => Real.log ((wtaRate ε_q (x₀ + t * h)) ^ 2))
      (wtaGain ε_q (x₀ + s * h) * h) s := by
  have hq2 := hasDerivAt_wtaRate_sq_line hε x₀ h s
  have hq_pos : 0 < wtaRate ε_q (x₀ + s * h) := wtaRate_pos hε _
  have hq2_pos : 0 < (wtaRate ε_q (x₀ + s * h)) ^ 2 := sq_pos_of_pos hq_pos
  have hlog := hq2.log (ne_of_gt hq2_pos)
  have hval : wtaGain ε_q (x₀ + s * h) * (wtaRate ε_q (x₀ + s * h)) ^ 2 * h /
      (wtaRate ε_q (x₀ + s * h)) ^ 2 = wtaGain ε_q (x₀ + s * h) * h := by
    field_simp [ne_of_gt hq_pos]
  rwa [hval] at hlog

/-- Decomposition of `L_div` when `∑ y_i = 1`: `L_div(v) = ln Z(v) - ∑ y_i ln(q_i²)`. -/
lemma divisiveLoss_eq_log_denom_sub {C : ℕ} {σ ε_q : ℝ} (hσ : 0 < σ) (hε : 0 < ε_q)
    {y : Fin C → ℝ} (hysum : ∑ i : Fin C, y i = 1) (v : Fin C → ℝ) :
    divisiveLoss σ ε_q y v =
      Real.log (wtaDenom σ ε_q v) - ∑ i : Fin C, y i * Real.log ((wtaRate ε_q (v i)) ^ 2) := by
  have hZ : 0 < wtaDenom σ ε_q v := wtaDenom_pos hσ v
  unfold divisiveLoss wtaProb
  have hterm : ∀ i : Fin C,
      y i * Real.log ((wtaRate ε_q (v i)) ^ 2 / wtaDenom σ ε_q v) =
      y i * Real.log ((wtaRate ε_q (v i)) ^ 2) - y i * Real.log (wtaDenom σ ε_q v) := by
    intro i
    rw [Real.log_div (ne_of_gt (sq_pos_of_pos (wtaRate_pos hε (v i)))) (ne_of_gt hZ)]
    ring
  simp_rw [hterm, sum_sub_distrib, ← sum_mul, hysum, one_mul]
  ring

/-- Exact directional derivative of `wtaDenom` along `v + s h`. -/
lemma hasDerivAt_wtaDenom_line {C : ℕ} {σ ε_q : ℝ} (hε : 0 < ε_q)
    (v h : Fin C → ℝ) (s : ℝ) :
    HasDerivAt (fun t => wtaDenom σ ε_q (fun j => v j + t * h j))
      (∑ k : Fin C, wtaGain ε_q (v k + s * h k) * (wtaRate ε_q (v k + s * h k)) ^ 2 * h k) s := by
  have hsum : HasDerivAt (fun t => ∑ k : Fin C, (wtaRate ε_q (v k + t * h k)) ^ 2)
      (∑ k : Fin C, wtaGain ε_q (v k + s * h k) * (wtaRate ε_q (v k + s * h k)) ^ 2 * h k) s :=
    HasDerivAt.fun_sum fun k _ => hasDerivAt_wtaRate_sq_line hε (v k) (h k) s
  exact hsum.const_add (σ ^ 2)

/-- Part (C1): Exact first directional derivative of `L_div(v + s h)` equals `-⟨δ^v(v + s h, y), h⟩`. -/
theorem hasDerivAt_divisiveLoss_line {C : ℕ} {σ ε_q : ℝ} (hσ : 0 < σ) (hε : 0 < ε_q)
    {y : Fin C → ℝ} (hysum : ∑ i : Fin C, y i = 1) (v h : Fin C → ℝ) (s : ℝ) :
    HasDerivAt (fun t => divisiveLoss σ ε_q y (fun j => v j + t * h j))
      (-vdot (wtaLocalDelta σ ε_q (fun j => v j + s * h j) y) h) s := by
  have hfn : (fun t => divisiveLoss σ ε_q y (fun j => v j + t * h j)) =
      (fun t => Real.log (wtaDenom σ ε_q (fun j => v j + t * h j)) -
        ∑ i : Fin C, y i * Real.log ((wtaRate ε_q (v i + t * h i)) ^ 2)) := by
    funext t
    exact divisiveLoss_eq_log_denom_sub hσ hε hysum (fun j => v j + t * h j)
  rw [hfn]
  have hZ := hasDerivAt_wtaDenom_line (σ := σ) hε v h s
  have hZpos : 0 < wtaDenom σ ε_q (fun j => v j + s * h j) := wtaDenom_pos hσ _
  have hlogZ := hZ.log (ne_of_gt hZpos)
  have hsumlog : HasDerivAt
      (fun t => ∑ i : Fin C, y i * Real.log ((wtaRate ε_q (v i + t * h i)) ^ 2))
      (∑ i : Fin C, y i * (wtaGain ε_q (v i + s * h i) * h i)) s :=
    HasDerivAt.fun_sum fun i _ => (hasDerivAt_log_wtaRate_sq_line hε (v i) (h i) s).const_mul (y i)
  have hsub := hlogZ.fun_sub hsumlog
  have hval :
      (∑ k : Fin C, wtaGain ε_q (v k + s * h k) * (wtaRate ε_q (v k + s * h k)) ^ 2 * h k) /
          wtaDenom σ ε_q (fun j => v j + s * h j) -
        ∑ i : Fin C, y i * (wtaGain ε_q (v i + s * h i) * h i) =
      -vdot (wtaLocalDelta σ ε_q (fun j => v j + s * h j) y) h := by
    rw [sum_div, ← sum_sub_distrib]
    unfold vdot wtaLocalDelta wtaProb
    rw [← sum_neg_distrib]
    refine sum_congr rfl fun j _ => ?_
    ring
  rwa [hval] at hsub

/-- Exact derivative of `wtaGain ε_q (x(s))` along a line. -/
lemma hasDerivAt_wtaGain_line {ε_q : ℝ} (hε : 0 < ε_q) (x₀ h s : ℝ) :
    HasDerivAt (fun t => wtaGain ε_q (x₀ + t * h))
      (-(2 * (x₀ + s * h) * h) / (((x₀ + s * h) ^ 2 + ε_q) * Real.sqrt ((x₀ + s * h) ^ 2 + ε_q))) s := by
  have hrt := hasDerivAt_sqrt_line hε x₀ h s
  have hrt_pos : 0 < Real.sqrt ((x₀ + s * h) ^ 2 + ε_q) := Real.sqrt_pos.mpr (by positivity)
  have hdiv := (hasDerivAt_const s (2 : ℝ)).fun_div hrt (ne_of_gt hrt_pos)
  have hsq : Real.sqrt ((x₀ + s * h) ^ 2 + ε_q) ^ 2 = (x₀ + s * h) ^ 2 + ε_q :=
    Real.sq_sqrt (by positivity)
  have hval : (0 * Real.sqrt ((x₀ + s * h) ^ 2 + ε_q) -
        2 * ((x₀ + s * h) * h / Real.sqrt ((x₀ + s * h) ^ 2 + ε_q))) /
      Real.sqrt ((x₀ + s * h) ^ 2 + ε_q) ^ 2 =
      -(2 * (x₀ + s * h) * h) / (((x₀ + s * h) ^ 2 + ε_q) * Real.sqrt ((x₀ + s * h) ^ 2 + ε_q)) := by
    rw [hsq]
    have hne1 : Real.sqrt ((x₀ + s * h) ^ 2 + ε_q) ≠ 0 := ne_of_gt hrt_pos
    have hne2 : (x₀ + s * h) ^ 2 + ε_q ≠ 0 := ne_of_gt (by positivity)
    field_simp [hne1, hne2]
    ring
  rw [hval] at hdiv
  exact hdiv

/-- Exact derivative of `wtaProb` along a line `v + s h`. -/
lemma hasDerivAt_wtaProb_line {C : ℕ} {σ ε_q : ℝ} (hσ : 0 < σ) (hε : 0 < ε_q)
    (v h : Fin C → ℝ) (j : Fin C) (s : ℝ) :
    HasDerivAt (fun t => wtaProb σ ε_q (fun i => v i + t * h i) j)
      (wtaGain ε_q (v j + s * h j) * wtaProb σ ε_q (fun i => v i + s * h i) j * h j -
        wtaProb σ ε_q (fun i => v i + s * h i) j *
          ∑ k : Fin C, wtaGain ε_q (v k + s * h k) * wtaProb σ ε_q (fun i => v i + s * h i) k * h k) s := by
  have hnum := hasDerivAt_wtaRate_sq_line hε (v j) (h j) s
  have hden := hasDerivAt_wtaDenom_line (σ := σ) hε v h s
  have hZpos : 0 < wtaDenom σ ε_q (fun i => v i + s * h i) := wtaDenom_pos hσ _
  have hdiv := hnum.fun_div hden (ne_of_gt hZpos)
  have hval :
      (wtaGain ε_q (v j + s * h j) * (wtaRate ε_q (v j + s * h j)) ^ 2 * h j *
          wtaDenom σ ε_q (fun i => v i + s * h i) -
        (wtaRate ε_q (v j + s * h j)) ^ 2 *
          ∑ k : Fin C, wtaGain ε_q (v k + s * h k) * (wtaRate ε_q (v k + s * h k)) ^ 2 * h k) /
        wtaDenom σ ε_q (fun i => v i + s * h i) ^ 2 =
      wtaGain ε_q (v j + s * h j) * wtaProb σ ε_q (fun i => v i + s * h i) j * h j -
        wtaProb σ ε_q (fun i => v i + s * h i) j *
          ∑ k : Fin C, wtaGain ε_q (v k + s * h k) * wtaProb σ ε_q (fun i => v i + s * h i) k * h k := by
    unfold wtaProb
    have hZne : wtaDenom σ ε_q (fun i => v i + s * h i) ≠ 0 := ne_of_gt hZpos
    have hsum_rew :
        (∑ k : Fin C, wtaGain ε_q (v k + s * h k) *
            ((wtaRate ε_q (v k + s * h k)) ^ 2 / wtaDenom σ ε_q (fun i => v i + s * h i)) * h k) =
        (∑ k : Fin C, wtaGain ε_q (v k + s * h k) * (wtaRate ε_q (v k + s * h k)) ^ 2 * h k) /
          wtaDenom σ ε_q (fun i => v i + s * h i) := by
      rw [sum_div]
      refine sum_congr rfl fun k _ => ?_
      ring
    rw [hsum_rew]
    field_simp [hZne]
  rw [hval] at hdiv
  exact hdiv

/-- AM-GM bound on `|2 x| / ((x² + ε_q) √(x² + ε_q)) ≤ 1 / ε_q`. -/
lemma gain_deriv_coeff_bound {ε_q : ℝ} (hε : 0 < ε_q) (x : ℝ) :
    |2 * x / ((x ^ 2 + ε_q) * Real.sqrt (x ^ 2 + ε_q))| ≤ 1 / ε_q := by
  have hden1 : 0 < x ^ 2 + ε_q := by positivity
  have hden2 : 0 < Real.sqrt (x ^ 2 + ε_q) := Real.sqrt_pos.mpr hden1
  have hden : 0 < (x ^ 2 + ε_q) * Real.sqrt (x ^ 2 + ε_q) := mul_pos hden1 hden2
  rw [abs_div, abs_of_pos hden, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  rw [div_le_div_iff₀ hden hε]
  have hrt_eps : 0 < Real.sqrt ε_q := Real.sqrt_pos.mpr hε
  have hrt_ge : Real.sqrt ε_q ≤ Real.sqrt (x ^ 2 + ε_q) :=
    Real.sqrt_le_sqrt (by linarith [sq_nonneg x])
  have hamgm : 2 * |x| * Real.sqrt ε_q ≤ x ^ 2 + ε_q := by
    have hsq : 0 ≤ (|x| - Real.sqrt ε_q) ^ 2 := sq_nonneg _
    have hs1 : |x| ^ 2 = x ^ 2 := sq_abs x
    have hs2 : Real.sqrt ε_q ^ 2 = ε_q := Real.sq_sqrt (le_of_lt hε)
    nlinarith
  have hmul : (2 * |x| * Real.sqrt ε_q) * Real.sqrt ε_q ≤ (x ^ 2 + ε_q) * Real.sqrt (x ^ 2 + ε_q) :=
    mul_le_mul hamgm hrt_ge (le_of_lt hrt_eps) (le_of_lt hden1)
  have hlhs : (2 * |x| * Real.sqrt ε_q) * Real.sqrt ε_q = 2 * |x| * ε_q := by
    have hs2 : Real.sqrt ε_q * Real.sqrt ε_q = ε_q := Real.mul_self_sqrt (le_of_lt hε)
    nlinarith
  linarith

/-- Part (C2): Exact global second-derivative bound `d²/ds² L_div(v + s h) ≤ (5 / ε_q) ‖h‖₂²`
    proved from first principles with ZERO external smoothness assumptions. -/
theorem divisiveLoss_second_deriv_le {C : ℕ} {σ ε_q : ℝ} (hσ : 0 < σ) (hε : 0 < ε_q)
    {y : Fin C → ℝ} (hy_nonneg : ∀ i, 0 ≤ y i) (hysum : ∑ i : Fin C, y i = 1)
    (v h : Fin C → ℝ) (s : ℝ) :
    ∃ d2 : ℝ,
      HasDerivAt (fun t => -vdot (wtaLocalDelta σ ε_q (fun j => v j + t * h j) y) h) d2 s ∧
      d2 ≤ (5 / ε_q) * sqNorm h := by
  let vt : ℝ → Fin C → ℝ := fun t j => v j + t * h j
  let g_fn : Fin C → ℝ → ℝ := fun j t => wtaGain ε_q (vt t j) * (wtaProb σ ε_q (vt t) j - y j) * h j
  let dg : Fin C → ℝ := fun j =>
    ((-(2 * vt s j * h j) / (((vt s j) ^ 2 + ε_q) * Real.sqrt ((vt s j) ^ 2 + ε_q))) *
        (wtaProb σ ε_q (vt s) j - y j) +
      wtaGain ε_q (vt s j) *
        (wtaGain ε_q (vt s j) * wtaProb σ ε_q (vt s) j * h j -
          wtaProb σ ε_q (vt s) j *
            ∑ k : Fin C, wtaGain ε_q (vt s k) * wtaProb σ ε_q (vt s) k * h k)) * h j
  have hterm_deriv : ∀ j : Fin C, HasDerivAt (g_fn j) (dg j) s := by
    intro j
    have hg := hasDerivAt_wtaGain_line hε (v j) (h j) s
    have hp := (hasDerivAt_wtaProb_line hσ hε v h j s).sub_const (y j)
    have hmul := (hg.fun_mul hp).mul_const (h j)
    exact hmul
  have hfn_eq : (fun t => -vdot (wtaLocalDelta σ ε_q (vt t) y) h) = (fun t => ∑ j : Fin C, g_fn j t) := by
    funext t
    unfold vdot wtaLocalDelta
    rw [← sum_neg_distrib]
    refine sum_congr rfl fun j _ => ?_
    dsimp [g_fn]; ring
  refine ⟨∑ j : Fin C, dg j, ?_, ?_⟩
  · rw [hfn_eq]
    exact HasDerivAt.fun_sum fun j _ => hterm_deriv j
  · -- Bound Term 1 by `(1 / ε_q) ‖h‖₂²` and Term 2 by `(4 / ε_q) ‖h‖₂²`
    let t1 : Fin C → ℝ := fun j =>
      (-(2 * vt s j * h j) / (((vt s j) ^ 2 + ε_q) * Real.sqrt ((vt s j) ^ 2 + ε_q))) *
        (wtaProb σ ε_q (vt s) j - y j) * h j
    let t2 : Fin C → ℝ := fun j =>
      wtaGain ε_q (vt s j) ^ 2 * wtaProb σ ε_q (vt s) j * h j ^ 2
    let t3 : Fin C → ℝ := fun j =>
      (wtaGain ε_q (vt s j) * wtaProb σ ε_q (vt s) j * h j) *
        (∑ k : Fin C, wtaGain ε_q (vt s k) * wtaProb σ ε_q (vt s) k * h k)
    have hdecomp : ∑ j : Fin C, dg j = (∑ j : Fin C, t1 j) + (∑ j : Fin C, t2 j) - (∑ j : Fin C, t3 j) := by
      rw [← sum_add_distrib, ← sum_sub_distrib]
      refine sum_congr rfl fun j _ => ?_
      dsimp [dg, t1, t2, t3]; ring
    have hsimp := wtaProb_open_simplex hσ hε (vt s)
    -- Bound ∑ t1 ≤ (1 / ε_q) ‖h‖₂²
    have ht1_le : ∑ j : Fin C, t1 j ≤ (1 / ε_q) * sqNorm h := by
      unfold sqNorm
      rw [mul_sum]
      refine sum_le_sum fun j _ => ?_
      have hy_le1 : y j ≤ 1 := by
        have hle := single_le_sum (fun i _ => hy_nonneg i) (mem_univ j)
        linarith
      have hdiff_abs : |wtaProb σ ε_q (vt s) j - y j| ≤ 1 := by
        have hp := hsimp.1 j
        rw [abs_le]
        constructor <;> linarith [hy_nonneg j]
      have hcoeff := gain_deriv_coeff_bound hε (vt s j)
      have ht1_rew : t1 j =
          -(2 * vt s j / (((vt s j) ^ 2 + ε_q) * Real.sqrt ((vt s j) ^ 2 + ε_q))) *
            (wtaProb σ ε_q (vt s) j - y j) * h j ^ 2 := by
        dsimp [t1]; ring
      rw [ht1_rew]
      have hprod_le :
          -(2 * vt s j / (((vt s j) ^ 2 + ε_q) * Real.sqrt ((vt s j) ^ 2 + ε_q))) *
            (wtaProb σ ε_q (vt s) j - y j) ≤ 1 / ε_q := by
        have habs : |-(2 * vt s j / (((vt s j) ^ 2 + ε_q) * Real.sqrt ((vt s j) ^ 2 + ε_q))) *
            (wtaProb σ ε_q (vt s) j - y j)| ≤ (1 / ε_q) * 1 := by
          rw [abs_mul, abs_neg]
          exact mul_le_mul hcoeff hdiff_abs (abs_nonneg _) (le_of_lt (div_pos (by norm_num) hε))
        have h1 := (abs_le.mp habs).2
        linarith
      exact mul_le_mul_of_nonneg_right hprod_le (sq_nonneg (h j))
    -- Bound ∑ t2 ≤ (4 / ε_q) ‖h‖₂²
    have ht2_le : ∑ j : Fin C, t2 j ≤ (4 / ε_q) * sqNorm h := by
      unfold sqNorm
      rw [mul_sum]
      refine sum_le_sum fun j _ => ?_
      have hgain_sq : wtaGain ε_q (vt s j) ^ 2 ≤ 4 / ε_q := by
        unfold wtaGain
        have hsq : Real.sqrt ((vt s j) ^ 2 + ε_q) ^ 2 = (vt s j) ^ 2 + ε_q :=
          Real.sq_sqrt (by positivity)
        rw [div_pow, hsq]
        have hden_ge : ε_q ≤ (vt s j) ^ 2 + ε_q := by linarith [sq_nonneg (vt s j)]
        have h4 : (2 : ℝ) ^ 2 = 4 := by norm_num
        rw [h4]
        exact div_le_div_of_nonneg_left (by norm_num) hε hden_ge
      have hp := hsimp.1 j
      have hprod : wtaGain ε_q (vt s j) ^ 2 * wtaProb σ ε_q (vt s) j ≤ 4 / ε_q := by
        have h1 : wtaGain ε_q (vt s j) ^ 2 * wtaProb σ ε_q (vt s) j ≤
            wtaGain ε_q (vt s j) ^ 2 * 1 :=
          mul_le_mul_of_nonneg_left (le_of_lt hp.2) (sq_nonneg _)
        linarith
      dsimp [t2]
      exact mul_le_mul_of_nonneg_right hprod (sq_nonneg (h j))
    -- Non-negativity of ∑ t3 = (∑ wtaGain * p * h)² ≥ 0
    have ht3_nonneg : 0 ≤ ∑ j : Fin C, t3 j := by
      have heq : ∑ j : Fin C, t3 j =
          (∑ k : Fin C, wtaGain ε_q (vt s k) * wtaProb σ ε_q (vt s) k * h k) ^ 2 := by
        dsimp [t3]
        rw [← sum_mul, sq]
      rw [heq]
      exact sq_nonneg _
    have hsum5 : (1 / ε_q) * sqNorm h + (4 / ε_q) * sqNorm h = (5 / ε_q) * sqNorm h := by ring
    rw [hdecomp]
    linarith

/-- Global quadratic upper bound for `L_div` along any ray `v + η h` (`η ≥ 0`), proved by double
    monotonicity without any external smoothness assumption. -/
theorem divisiveLoss_global_quadratic_bound {C : ℕ} {σ ε_q η : ℝ}
    (hσ : 0 < σ) (hε : 0 < ε_q) (hη : 0 ≤ η)
    {y : Fin C → ℝ} (hy_nonneg : ∀ i, 0 ≤ y i) (hysum : ∑ i : Fin C, y i = 1)
    (v h : Fin C → ℝ) :
    divisiveLoss σ ε_q y (fun j => v j + η * h j) ≤
      divisiveLoss σ ε_q y v - η * vdot (wtaLocalDelta σ ε_q v y) h +
        (5 / (2 * ε_q)) * sqNorm h * η ^ 2 := by
  let L_line : ℝ → ℝ := fun t => divisiveLoss σ ε_q y (fun j => v j + t * h j)
  let dL_line : ℝ → ℝ := fun t => -vdot (wtaLocalDelta σ ε_q (fun j => v j + t * h j) y) h
  let M : ℝ := (5 / ε_q) * sqNorm h
  let G : ℝ → ℝ := fun t => L_line 0 + t * dL_line 0 + (M / 2) * t ^ 2 - L_line t
  let G' : ℝ → ℝ := fun t => dL_line 0 + M * t - dL_line t
  have hG_deriv : ∀ t : ℝ, HasDerivAt G (G' t) t := by
    intro t
    have h1 : HasDerivAt (fun u => L_line 0 + u * dL_line 0) (dL_line 0) t :=
      hasDerivAt_affine_line (L_line 0) (dL_line 0) t
    have hsq_u : HasDerivAt (fun u : ℝ => u ^ 2) (2 * t) t := by
      have hm := (hasDerivAt_id t).fun_mul (hasDerivAt_id t)
      have hfn : (fun i : ℝ => id i * id i) = (fun u : ℝ => u ^ 2) := by funext u; simp [sq]
      have hval : (1 : ℝ) * id t + id t * 1 = 2 * t := by simp; ring
      rwa [hfn, hval] at hm
    have h2 : HasDerivAt (fun u => (M / 2) * u ^ 2) (M * t) t := by
      have hm := hsq_u.const_mul (M / 2)
      have hval : (M / 2) * (2 * t) = M * t := by ring
      rwa [hval] at hm
    have h3 : HasDerivAt L_line (dL_line t) t := hasDerivAt_divisiveLoss_line hσ hε hysum v h t
    exact (h1.fun_add h2).fun_sub h3
  have hG'_deriv : ∀ t : ℝ, ∃ d2 : ℝ, HasDerivAt G' (M - d2) t ∧ d2 ≤ M := by
    intro t
    obtain ⟨d2, hd2, hle⟩ := divisiveLoss_second_deriv_le hσ hε hy_nonneg hysum v h t
    have hlin : HasDerivAt (fun u => dL_line 0 + M * u) M t := by
      have hm : HasDerivAt (fun u => M * u) M t := by
        have h1 := (hasDerivAt_id t).const_mul M
        have hval : M * 1 = M := mul_one M
        rwa [hval] at h1
      exact hm.const_add (dL_line 0)
    exact ⟨d2, hlin.fun_sub hd2, hle⟩
  have hG'_mono : Monotone G' := by
    refine monotone_of_deriv_nonneg ?_ ?_
    · intro t
      obtain ⟨_, hd, _⟩ := hG'_deriv t
      exact hd.differentiableAt
    · intro t
      obtain ⟨d2, hd, hle⟩ := hG'_deriv t
      rw [hd.deriv]
      linarith
  have hG'_nonneg : ∀ t ∈ Set.Ici (0 : ℝ), 0 ≤ G' t := by
    intro t ht
    have hle := hG'_mono ht
    have h0 : G' 0 = 0 := by dsimp [G']; ring
    linarith
  have hG_mono_on : MonotoneOn G (Set.Ici (0 : ℝ)) :=
    monotoneOn_of_deriv_nonneg (convex_Ici 0)
      (fun t _ => (hG_deriv t).continuousAt.continuousWithinAt)
      (fun t _ => (hG_deriv t).differentiableAt.differentiableWithinAt)
      (fun t ht => by
        rw [(hG_deriv t).deriv]
        exact hG'_nonneg t (interior_subset ht))
  have hG_ge : G 0 ≤ G η := hG_mono_on (Set.mem_Ici.mpr (le_refl (0 : ℝ))) (Set.mem_Ici.mpr hη) hη
  have hG0 : G 0 = 0 := by dsimp [G]; ring
  have hL0 : L_line 0 = divisiveLoss σ ε_q y v := by
    dsimp [L_line]
    congr 1; funext j; ring
  have hdL0 : dL_line 0 = -vdot (wtaLocalDelta σ ε_q v y) h := by
    dsimp [dL_line]
    have harg : (fun j => v j + 0 * h j) = v := by funext j; ring
    rw [harg]
  have hGe : 0 ≤ G η := by linarith
  dsimp [G, M] at hGe
  rw [hL0, hdL0] at hGe
  have hrew : (5 / ε_q * sqNorm h / 2) * η ^ 2 = (5 / (2 * ε_q)) * sqNorm h * η ^ 2 := by ring
  dsimp [L_line] at hGe
  linarith

/-- **Theorem 5 (`TDAN_Divisive_SoftWTA_Simplex_and_Descent`):**
    Unified Phase 2 readout theorem for `QuadraticDivisiveSoftWTA` (`ε_q > 0, σ_wta > 0`, ZERO `exp`,
    ZERO `softmax`, ZERO `cross_entropy`):
    1. Every output `p(v)` lies strictly inside the open simplex `Δ_C°`: `0 < p_c(v) < 1` and `∑ p_c < 1`,
       and the rationalized negative-`v` formula `wtaRateRationalized` in `src/tdan/dendrite.py`
       equals `wtaRate` identically at every coordinate `v_j`.
    2. On every compact box `[-M, M]`, the local somatic gain `2 / √(v_j² + ε_q)` is uniformly bounded
       below by `2 / √(M² + ε_q) > 0` (eliminating negative-orthant dead classes).
    3. For any probability target (`y_i ≥ 0, ∑ y_i = 1`), the local update `δ^v(v, y)` is the exact
       steepest-descent direction of `L_div(v) = -∑ y_i ln p_i(v)` (`d/ds|_{s=0} L_div(v + s h) = -⟨δ^v, h⟩`),
       its second directional derivative satisfies the global bound `d²/ds² L_div(v + s h) ≤ (5 / ε_q) ‖h‖₂²`
       from first principles (zero external smoothness assumptions), and EVERY step size
       `0 < η < 2 ε_q / 5` guarantees strict monotone decrease in somatic potential space:
       `L_div(v + η δ^v) ≤ L_div(v) - η (1 - 5 η / (2 ε_q)) ‖δ^v‖₂² < L_div(v)` whenever `δ^v ≠ 0`. -/
theorem TDAN_Divisive_SoftWTA_Simplex_and_Descent {C : ℕ} {σ ε_q M η : ℝ}
    (hσ : 0 < σ) (hε : 0 < ε_q) (hM : 0 ≤ M)
    (hη_pos : 0 < η) (hη_lt : η < 2 * ε_q / 5)
    {v y : Fin C → ℝ}
    (hv_box : ∀ j, |v j| ≤ M)
    (hy_nonneg : ∀ i, 0 ≤ y i) (hysum : ∑ i : Fin C, y i = 1)
    (hdelta_nz : 0 < sqNorm (wtaLocalDelta σ ε_q v y)) :
    ((∀ c : Fin C, 0 < wtaProb σ ε_q v c ∧ wtaProb σ ε_q v c < 1) ∧
      (∑ c : Fin C, wtaProb σ ε_q v c) < 1) ∧
    (∀ j : Fin C, wtaRateRationalized ε_q (v j) = wtaRate ε_q (v j)) ∧
    (∀ j : Fin C, 0 < 2 / Real.sqrt (M ^ 2 + ε_q) ∧
      2 / Real.sqrt (M ^ 2 + ε_q) ≤ wtaGain ε_q (v j)) ∧
    (∀ h : Fin C → ℝ,
      HasDerivAt (fun t => divisiveLoss σ ε_q y (fun j => v j + t * h j))
        (-vdot (wtaLocalDelta σ ε_q v y) h) 0) ∧
    (∀ h : Fin C → ℝ, ∀ s : ℝ, ∃ d2 : ℝ,
      HasDerivAt (fun t => -vdot (wtaLocalDelta σ ε_q (fun j => v j + t * h j) y) h) d2 s ∧
      d2 ≤ (5 / ε_q) * sqNorm h) ∧
    (divisiveLoss σ ε_q y (fun j => v j + η * wtaLocalDelta σ ε_q v y j) ≤
      divisiveLoss σ ε_q y v - η * (1 - 5 * η / (2 * ε_q)) * sqNorm (wtaLocalDelta σ ε_q v y)) ∧
    divisiveLoss σ ε_q y (fun j => v j + η * wtaLocalDelta σ ε_q v y j) <
      divisiveLoss σ ε_q y v := by
  have hsimp := wtaProb_open_simplex hσ hε v
  have hrat : ∀ j : Fin C, wtaRateRationalized ε_q (v j) = wtaRate ε_q (v j) :=
    fun j => wtaRate_rationalized_eq hε (v j)
  have hgain : ∀ j : Fin C, 0 < 2 / Real.sqrt (M ^ 2 + ε_q) ∧
      2 / Real.sqrt (M ^ 2 + ε_q) ≤ wtaGain ε_q (v j) := fun j =>
    let hb := wtaGain_compact_lower_bound hε hM (hv_box j)
    ⟨hb.1, hb.2.1⟩
  have hgrad0 : ∀ h : Fin C → ℝ,
      HasDerivAt (fun t => divisiveLoss σ ε_q y (fun j => v j + t * h j))
        (-vdot (wtaLocalDelta σ ε_q v y) h) 0 := by
    intro h
    have hd := hasDerivAt_divisiveLoss_line hσ hε hysum v h 0
    have hv0 : (fun j => v j + 0 * h j) = v := by funext j; ring
    rwa [hv0] at hd
  have hd2_bound : ∀ h : Fin C → ℝ, ∀ s : ℝ, ∃ d2 : ℝ,
      HasDerivAt (fun t => -vdot (wtaLocalDelta σ ε_q (fun j => v j + t * h j) y) h) d2 s ∧
      d2 ≤ (5 / ε_q) * sqNorm h :=
    fun h s => divisiveLoss_second_deriv_le hσ hε hy_nonneg hysum v h s
  let δ := wtaLocalDelta σ ε_q v y
  have hquad := divisiveLoss_global_quadratic_bound hσ hε (le_of_lt hη_pos) hy_nonneg hysum v δ
  have hvdot_eq : vdot δ δ = sqNorm δ := by
    unfold vdot sqNorm
    refine sum_congr rfl fun j _ => by ring
  rw [hvdot_eq] at hquad
  have hdesc_eq :
      divisiveLoss σ ε_q y v - η * sqNorm δ + (5 / (2 * ε_q)) * sqNorm δ * η ^ 2 =
      divisiveLoss σ ε_q y v - η * (1 - 5 * η / (2 * ε_q)) * sqNorm δ := by ring
  have hdesc : divisiveLoss σ ε_q y (fun j => v j + η * δ j) ≤
      divisiveLoss σ ε_q y v - η * (1 - 5 * η / (2 * ε_q)) * sqNorm δ := by
    linarith
  have hcoeff_pos : 0 < 1 - 5 * η / (2 * ε_q) := by
    have hlt : 5 * η / (2 * ε_q) < 1 := by
      rw [div_lt_one (by linarith)]
      linarith
    linarith
  have hstrict_gap : 0 < η * (1 - 5 * η / (2 * ε_q)) * sqNorm δ :=
    mul_pos (mul_pos hη_pos hcoeff_pos) hdelta_nz
  exact ⟨hsimp, hrat, hgain, hgrad0, hd2_bound, hdesc, by linarith⟩

end TDAN
