import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic
import TDAN.DendriteExpressivity

/-!
# TDAN Phase 2 Formalization: Hybrid Basal NMDA + Resonant dCaAP Expressivity & Cooperativity

Exact formal counterpart of `src/tdan/dendrite.py` (`DendriticLayer._basal_nmda_from_scaled` &
hybrid `branch_nonlinearity`, `docs/tdan_master_spec.md` §2 & §7 Task 8 / Task 12):
  - Cooperative monotone Basal NMDA transfer (Polsky, Mel & Schiller, *Nat. Neurosci.* 2004):
      `d_mono(β, u) = tanh(u) * (1 - β / (1 + u²))`
      `d_mono'(β, u) = (1 - tanh²(u)) * (1 - β / (1 + u²)) + 2 β u tanh(u) / (1 + u²)²`
  - Hybrid soma combining a resonant dCaAP branch (`K_res = 1`) and a nonzero cooperative Basal NMDA
    branch (`K_mono = 1`) under the exact `1 / √2` branch normalization of `DendriticLayer`.

We prove (with `0 sorry`, `0 admit`, `0 custom axiom`):
1. `hasDerivAt_basalNMDA` & `basalNMDA_deriv_pos` & `basalNMDA_strictMono`:
   For every `β ∈ (1/4, 1)`, `basalNMDA β` has the exact analytical derivative implemented in
   `src/tdan/dendrite.py`, satisfies `basalNMDADeriv β u > 0` for all `u ∈ ℝ`, and is globally
   strictly monotone on `ℝ`.
2. `basalNMDA_subthreshold_supralinear`:
   Using the exact double-angle identity `tanh(2u) = 2 tanh(u) / (1 + tanh²(u))` and the proved
   bound `0 < tanh(u) ≤ u` for `u > 0`, every `β ∈ (1/4, 1)` exhibits strict sub-threshold
   supralinear cooperativity `basalNMDA β (2u) > 2 * basalNMDA β u` on the explicit non-empty
   interval `u ∈ (0, √((4β - 1) / 9))`.
3. `hybrid_neuron_solves_xor_with_nonzero_nmda`:
   For every `β ∈ (1/4, 1)`, there exists a Dale-compliant hybrid pyramidal unit with BOTH an
   active resonant dCaAP branch (`w_res = (1, 1) > 0`) AND a strictly nonzero Basal NMDA branch
   (`w_mono = (1/10, 1/10) > 0`) that strictly separates XOR, whereas a pure Basal NMDA single
   branch cannot separate XOR.
4. `TDAN_Hybrid_NMDA_Monotonicity_and_Cooperativity`: Unified main theorem combining (1), (2), (3).
-/

namespace TDAN

/-- Exact Polsky 2004 cooperative Basal NMDA branch transfer from `src/tdan/dendrite.py`. -/
noncomputable def basalNMDA (β u : ℝ) : ℝ :=
  Real.tanh u * (1 - β / (1 + u ^ 2))

/-- Exact analytical derivative `d/du [basalNMDA β u]` implemented in `src/tdan/dendrite.py`. -/
noncomputable def basalNMDADeriv (β u : ℝ) : ℝ :=
  (1 - Real.tanh u ^ 2) * (1 - β / (1 + u ^ 2)) + (2 * β) * u * Real.tanh u / (1 + u ^ 2) ^ 2

/-- Hybrid two-branch dendritic soma `v_basal = (dCaAP(a_res) + basalNMDA(a_mono)) / √2`. -/
noncomputable def hybridDendriteSoma (β w_res₁ w_res₂ w_mono₁ w_mono₂ x₁ x₂ : ℝ) : ℝ :=
  (dCaAP (w_res₁ * x₁ + w_res₂ * x₂) 1 (1 / 20) +
    basalNMDA β (w_mono₁ * x₁ + w_mono₂ * x₂)) / Real.sqrt 2

/-- Derivative of `Real.sinh` proved directly from `Real.sinh_eq` and `Real.hasDerivAt_exp`. -/
lemma hasDerivAt_sinh_real (u : ℝ) : HasDerivAt Real.sinh (Real.cosh u) u := by
  have he1 : HasDerivAt Real.exp (Real.exp u) u := Real.hasDerivAt_exp u
  have he2 : HasDerivAt (fun t => Real.exp (-t)) (-Real.exp (-u)) u := by
    have hcomp := (Real.hasDerivAt_exp (-u)).comp u (hasDerivAt_id u).neg
    have hval : Real.exp (-u) * (-1) = -Real.exp (-u) := by ring
    rwa [hval] at hcomp
  have hsub := (he1.fun_sub he2).div_const (2 : ℝ)
  have hfn : (fun t => (Real.exp t - Real.exp (-t)) / 2) = Real.sinh := by
    funext t; exact (Real.sinh_eq t).symm
  have hval : (Real.exp u - -Real.exp (-u)) / 2 = Real.cosh u := by
    rw [Real.cosh_eq]; ring
  rw [hfn, hval] at hsub
  exact hsub

/-- Derivative of `Real.cosh` proved directly from `Real.cosh_eq` and `Real.hasDerivAt_exp`. -/
lemma hasDerivAt_cosh_real (u : ℝ) : HasDerivAt Real.cosh (Real.sinh u) u := by
  have he1 : HasDerivAt Real.exp (Real.exp u) u := Real.hasDerivAt_exp u
  have he2 : HasDerivAt (fun t => Real.exp (-t)) (-Real.exp (-u)) u := by
    have hcomp := (Real.hasDerivAt_exp (-u)).comp u (hasDerivAt_id u).neg
    have hval : Real.exp (-u) * (-1) = -Real.exp (-u) := by ring
    rwa [hval] at hcomp
  have hadd := (he1.fun_add he2).div_const (2 : ℝ)
  have hfn : (fun t => (Real.exp t + Real.exp (-t)) / 2) = Real.cosh := by
    funext t; exact (Real.cosh_eq t).symm
  have hval : (Real.exp u + -Real.exp (-u)) / 2 = Real.sinh u := by
    rw [Real.sinh_eq]; ring
  rw [hfn, hval] at hadd
  exact hadd

/-- Derivative of `Real.tanh`: `HasDerivAt Real.tanh (1 - (Real.tanh u)^2) u`. -/
lemma hasDerivAt_tanh (u : ℝ) : HasDerivAt Real.tanh (1 - Real.tanh u ^ 2) u := by
  have hcosh_ne : Real.cosh u ≠ 0 := ne_of_gt (Real.cosh_pos u)
  have hdiv : HasDerivAt (fun t => Real.sinh t / Real.cosh t)
      ((Real.cosh u * Real.cosh u - Real.sinh u * Real.sinh u) / Real.cosh u ^ 2) u :=
    (hasDerivAt_sinh_real u).fun_div (hasDerivAt_cosh_real u) hcosh_ne
  have heq_fn : (fun t => Real.sinh t / Real.cosh t) = Real.tanh := by
    funext t
    exact (Real.tanh_eq_sinh_div_cosh t).symm
  rw [heq_fn] at hdiv
  have hval : (Real.cosh u * Real.cosh u - Real.sinh u * Real.sinh u) / Real.cosh u ^ 2 =
      1 - Real.tanh u ^ 2 := by
    rw [Real.tanh_eq_sinh_div_cosh]
    field_simp [hcosh_ne]
  rwa [hval] at hdiv

/-- Exact hyperbolic tangent double-angle identity `tanh(2u) = 2 tanh(u) / (1 + tanh²(u))`. -/
lemma tanh_two_mul (u : ℝ) : Real.tanh (2 * u) = 2 * Real.tanh u / (1 + Real.tanh u ^ 2) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.tanh_eq_sinh_div_cosh]
  have h2u : 2 * u = u + u := by ring
  rw [h2u, Real.sinh_add, Real.cosh_add]
  have hcosh_ne : Real.cosh u ≠ 0 := ne_of_gt (Real.cosh_pos u)
  have hden_pos : 0 < Real.cosh u * Real.cosh u + Real.sinh u * Real.sinh u := by
    have hc := sq_pos_of_pos (Real.cosh_pos u)
    have hs := sq_nonneg (Real.sinh u)
    nlinarith
  have hden_ne : Real.cosh u * Real.cosh u + Real.sinh u * Real.sinh u ≠ 0 := ne_of_gt hden_pos
  have hden2_pos : 0 < 1 + (Real.sinh u / Real.cosh u) ^ 2 := by positivity
  have hden2_ne : 1 + (Real.sinh u / Real.cosh u) ^ 2 ≠ 0 := ne_of_gt hden2_pos
  field_simp [hcosh_ne, hden_ne, hden2_ne]
  ring

/-- Universal bound `Real.tanh u ≤ u` for all `u ≥ 0`, proved via monotonicity of `t ↦ t - tanh t`. -/
lemma tanh_le_self_of_nonneg {u : ℝ} (hu : 0 ≤ u) : Real.tanh u ≤ u := by
  let g : ℝ → ℝ := fun t => t - Real.tanh t
  have hderiv : ∀ t : ℝ, HasDerivAt g (Real.tanh t ^ 2) t := by
    intro t
    have h1 := (hasDerivAt_id t).fun_sub (hasDerivAt_tanh t)
    have hval : 1 - (1 - Real.tanh t ^ 2) = Real.tanh t ^ 2 := by ring
    rwa [hval] at h1
  have hmono : Monotone g := monotone_of_deriv_nonneg
    (fun t => (hderiv t).differentiableAt)
    (fun t => by rw [(hderiv t).deriv]; exact sq_nonneg _)
  have hle : g 0 ≤ g u := hmono hu
  dsimp [g] at hle
  rw [Real.tanh_zero] at hle
  linarith

/-- Sign agreement `0 ≤ u * Real.tanh u` for all `u ∈ ℝ`. -/
lemma mul_tanh_nonneg (u : ℝ) : 0 ≤ u * Real.tanh u := by
  rcases lt_trichotomy u 0 with hneg | rfl | hpos
  · have hpos_neg : 0 < -u := by linarith
    have ht : 0 < Real.tanh (-u) := (tanh_bounds_pos hpos_neg).1
    rw [Real.tanh_neg] at ht
    nlinarith
  · simp
  · exact mul_nonneg (le_of_lt hpos) (le_of_lt (tanh_bounds_pos hpos).1)

/-- Strict upper bound `Real.tanh u ^ 2 < 1` for every `u ∈ ℝ`. -/
lemma tanh_sq_lt_one (u : ℝ) : Real.tanh u ^ 2 < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh]
  have hcosh_sq_pos : 0 < Real.cosh u ^ 2 := sq_pos_of_pos (Real.cosh_pos u)
  have hident : Real.cosh u ^ 2 - Real.sinh u ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq u
  rw [div_pow, div_lt_one hcosh_sq_pos]
  linarith

/-- Exact analytical derivative verification for `basalNMDA` matching `src/tdan/dendrite.py`. -/
theorem hasDerivAt_basalNMDA (β u : ℝ) :
    HasDerivAt (basalNMDA β) (basalNMDADeriv β u) u := by
  have hden_ne : 1 + u ^ 2 ≠ 0 := ne_of_gt (by positivity)
  have hsq : HasDerivAt (fun t : ℝ => t ^ 2) (2 * u) u := by
    have hmul := (hasDerivAt_id u).fun_mul (hasDerivAt_id u)
    have hfn : (fun i : ℝ => id i * id i) = (fun t : ℝ => t ^ 2) := by funext t; simp [sq]
    have hval : (1 : ℝ) * id u + id u * 1 = 2 * u := by simp; ring
    rwa [hfn, hval] at hmul
  have hdenom : HasDerivAt (fun t : ℝ => 1 + t ^ 2) (2 * u) u := hsq.const_add (1 : ℝ)
  have hfrac : HasDerivAt (fun t : ℝ => β / (1 + t ^ 2))
      (-(β * (2 * u)) / (1 + u ^ 2) ^ 2) u := by
    have hdiv := (hasDerivAt_const u β).fun_div hdenom hden_ne
    have hval : (0 * (1 + u ^ 2) - β * (2 * u)) / (1 + u ^ 2) ^ 2 =
        -(β * (2 * u)) / (1 + u ^ 2) ^ 2 := by ring
    rwa [hval] at hdiv
  have hfac : HasDerivAt (fun t : ℝ => 1 - β / (1 + t ^ 2))
      ((2 * β * u) / (1 + u ^ 2) ^ 2) u := by
    have hsub := (hasDerivAt_const u (1 : ℝ)).fun_sub hfrac
    have hval : 0 - -(β * (2 * u)) / (1 + u ^ 2) ^ 2 = (2 * β * u) / (1 + u ^ 2) ^ 2 := by ring
    rwa [hval] at hsub
  have hprod := (hasDerivAt_tanh u).fun_mul hfac
  have hval : (1 - Real.tanh u ^ 2) * (1 - β / (1 + u ^ 2)) +
      Real.tanh u * (2 * β * u / (1 + u ^ 2) ^ 2) = basalNMDADeriv β u := by
    unfold basalNMDADeriv
    ring
  rw [hval] at hprod
  exact hprod

/-- Part (A): Strictly positive derivative everywhere on `ℝ` for every `β ∈ (1/4, 1)`. -/
theorem basalNMDA_deriv_pos {β : ℝ} (hβ_lo : (1 / 4 : ℝ) < β) (hβ_hi : β < 1) (u : ℝ) :
    0 < basalNMDADeriv β u := by
  unfold basalNMDADeriv
  have hden_pos : 0 < 1 + u ^ 2 := by positivity
  have hsech_pos : 0 < 1 - Real.tanh u ^ 2 := by linarith [tanh_sq_lt_one u]
  have hfac_pos : 0 < 1 - β / (1 + u ^ 2) := by
    have hlt : β / (1 + u ^ 2) < 1 := by
      rw [div_lt_one hden_pos]
      nlinarith [sq_nonneg u]
    linarith
  have hterm1 : 0 < (1 - Real.tanh u ^ 2) * (1 - β / (1 + u ^ 2)) :=
    mul_pos hsech_pos hfac_pos
  have hterm2 : 0 ≤ (2 * β) * u * Real.tanh u / (1 + u ^ 2) ^ 2 := by
    have hmul : 0 ≤ (2 * β) * (u * Real.tanh u) :=
      mul_nonneg (by linarith) (mul_tanh_nonneg u)
    have hrew : (2 * β) * u * Real.tanh u = (2 * β) * (u * Real.tanh u) := by ring
    rw [hrew]
    exact div_nonneg hmul (sq_nonneg _)
  linarith

/-- Global strict monotonicity of `basalNMDA β` on `ℝ` for all `β ∈ (1/4, 1)`. -/
theorem basalNMDA_strictMono {β : ℝ} (hβ_lo : (1 / 4 : ℝ) < β) (hβ_hi : β < 1) :
    StrictMono (basalNMDA β) := by
  refine strictMono_of_deriv_pos fun u => ?_
  rw [(hasDerivAt_basalNMDA β u).deriv]
  exact basalNMDA_deriv_pos hβ_lo hβ_hi u

/-- Part (B): Explicit sub-threshold supralinear cooperativity `d_mono(2u) > 2 d_mono(u)`
    on the non-empty interval `u ∈ (0, √((4β - 1) / 9))` for every `β ∈ (1/4, 1)`. -/
theorem basalNMDA_subthreshold_supralinear {β u : ℝ}
    (hβ_lo : (1 / 4 : ℝ) < β) (hβ_hi : β < 1)
    (hu_pos : 0 < u) (hu_lt : u < Real.sqrt ((4 * β - 1) / 9)) :
    2 * basalNMDA β u < basalNMDA β (2 * u) := by
  have hrad_pos : 0 < (4 * β - 1) / 9 := by linarith
  have hu2_lt : u ^ 2 < (4 * β - 1) / 9 := by
    have hsq := mul_lt_mul hu_lt (le_of_lt hu_lt) hu_pos (le_of_lt (Real.sqrt_pos.mpr hrad_pos))
    rw [← sq, Real.mul_self_sqrt (le_of_lt hrad_pos)] at hsq
    exact hsq
  have hu2_lt_one : u ^ 2 < 1 := by linarith
  have hu2_pos : 0 < u ^ 2 := sq_pos_of_pos hu_pos
  have hu4_lt : u ^ 4 < u ^ 2 := by nlinarith
  have hpoly : (1 + 4 * u ^ 2) * (1 - β + u ^ 2) < 3 * β := by
    have h1 : (5 - 4 * β) * u ^ 2 < 4 * u ^ 2 := by nlinarith
    nlinarith
  have hd1 : 0 < 1 + u ^ 2 := by positivity
  have hd4 : 0 < 1 + 4 * u ^ 2 := by positivity
  have hnum_pos : 0 < 1 - β + u ^ 2 := by linarith
  have hdiff_gt : u ^ 2 * ((1 - β + u ^ 2) / (1 + u ^ 2)) <
      β / (1 + u ^ 2) - β / (1 + 4 * u ^ 2) := by
    have hrhs : β / (1 + u ^ 2) - β / (1 + 4 * u ^ 2) =
        3 * β * u ^ 2 / ((1 + u ^ 2) * (1 + 4 * u ^ 2)) := by
      field_simp [ne_of_gt hd1, ne_of_gt hd4]
      ring
    rw [hrhs]
    have hlhs : u ^ 2 * ((1 - β + u ^ 2) / (1 + u ^ 2)) =
        (u ^ 2 * (1 - β + u ^ 2) * (1 + 4 * u ^ 2)) / ((1 + u ^ 2) * (1 + 4 * u ^ 2)) := by
      field_simp [ne_of_gt hd1, ne_of_gt hd4]
    rw [hlhs, div_lt_div_iff_of_pos_right (mul_pos hd1 hd4)]
    have hmul : u ^ 2 * ((1 + 4 * u ^ 2) * (1 - β + u ^ 2)) < u ^ 2 * (3 * β) :=
      mul_lt_mul_of_pos_left hpoly hu2_pos
    linarith
  have ht_pos : 0 < Real.tanh u := (tanh_bounds_pos hu_pos).1
  have ht_le : Real.tanh u ≤ u := tanh_le_self_of_nonneg (le_of_lt hu_pos)
  have ht2_le : Real.tanh u ^ 2 ≤ u ^ 2 := by nlinarith
  have hfac_eq : 1 - β / (1 + u ^ 2) = (1 - β + u ^ 2) / (1 + u ^ 2) := by
    field_simp [ne_of_gt hd1]
    ring
  have hfac_pos : 0 < 1 - β / (1 + u ^ 2) := by
    rw [hfac_eq]
    exact div_pos hnum_pos hd1
  have htan_bound : Real.tanh u ^ 2 * (1 - β / (1 + u ^ 2)) <
      β / (1 + u ^ 2) - β / (1 + 4 * u ^ 2) := by
    have h1 : Real.tanh u ^ 2 * (1 - β / (1 + u ^ 2)) ≤
        u ^ 2 * (1 - β / (1 + u ^ 2)) :=
      mul_le_mul_of_nonneg_right ht2_le (le_of_lt hfac_pos)
    have h2 : u ^ 2 * (1 - β / (1 + u ^ 2)) < β / (1 + u ^ 2) - β / (1 + 4 * u ^ 2) := by
      rw [hfac_eq]
      exact hdiff_gt
    exact lt_of_le_of_lt h1 h2
  have hkey : (1 + Real.tanh u ^ 2) * (1 - β / (1 + u ^ 2)) < 1 - β / (1 + 4 * u ^ 2) := by
    linarith
  have hden_t : 0 < 1 + Real.tanh u ^ 2 := by positivity
  have hdiv : 1 - β / (1 + u ^ 2) < (1 - β / (1 + 4 * u ^ 2)) / (1 + Real.tanh u ^ 2) := by
    rw [lt_div_iff₀ hden_t]
    linarith
  have h2t_pos : 0 < 2 * Real.tanh u := by linarith
  have hfinal := mul_lt_mul_of_pos_left hdiv h2t_pos
  unfold basalNMDA
  rw [tanh_two_mul]
  have h4u : (2 * u) ^ 2 = 4 * u ^ 2 := by ring
  rw [h4u]
  have hrhs_eq : 2 * Real.tanh u * ((1 - β / (1 + 4 * u ^ 2)) / (1 + Real.tanh u ^ 2)) =
      2 * Real.tanh u / (1 + Real.tanh u ^ 2) * (1 - β / (1 + 4 * u ^ 2)) := by ring
  linarith

/-- Part (C): A Dale-compliant hybrid pyramidal unit with BOTH an active resonant dCaAP branch
    (`w_res = (1, 1) > 0`) AND a strictly nonzero cooperative Basal NMDA branch
    (`w_mono = (1/10, 1/10) > 0`) strictly separates XOR, whereas a pure Basal NMDA single branch
    cannot separate XOR. -/
theorem hybrid_neuron_solves_xor_with_nonzero_nmda {β : ℝ}
    (hβ_lo : (1 / 4 : ℝ) < β) (hβ_hi : β < 1) :
    SeparatesXOR (hybridDendriteSoma β 1 1 (1 / 10) (1 / 10)) ((3 / 5 : ℝ) / Real.sqrt 2) ∧
    (∀ w₁ w₂ b τ : ℝ, ¬ SeparatesXOR (fun x₁ x₂ => basalNMDA β (w₁ * x₁ + w₂ * x₂ + b)) τ) := by
  constructor
  · left
    have hsqrt_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
    have ht1 := tanh_bounds_pos (by norm_num : (0 : ℝ) < 1)
    have ht2 := tanh_bounds_pos (by norm_num : (0 : ℝ) < 2)
    have hexp2 := exp_neg_fifteen_fourths_lt
    -- Bounds on the Basal NMDA branch at u = 0, u = 1/10, and u = 1/5
    have hn0 : basalNMDA β 0 = 0 := by
      unfold basalNMDA
      norm_num [Real.tanh_zero]
    have hn_tenth_pos : 0 < basalNMDA β (1 / 10) := by
      have hsm := basalNMDA_strictMono hβ_lo hβ_hi (by norm_num : (0 : ℝ) < 1 / 10)
      linarith [hn0]
    have hn_fifth_lt : basalNMDA β (1 / 5) < 1 / 5 := by
      unfold basalNMDA
      have ht_le : Real.tanh (1 / 5) ≤ 1 / 5 := tanh_le_self_of_nonneg (by norm_num)
      have ht_pos : 0 < Real.tanh (1 / 5) := (tanh_bounds_pos (by norm_num : (0 : ℝ) < 1 / 5)).1
      have hden : (0 : ℝ) < 1 + (1 / 5 : ℝ) ^ 2 := by positivity
      have hfac_lt : 1 - β / (1 + (1 / 5 : ℝ) ^ 2) < 1 := by
        have hpos_div : 0 < β / (1 + (1 / 5 : ℝ) ^ 2) := div_pos (by linarith) hden
        linarith
      nlinarith
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- (0, 0): 0 / √2 < (3/5) / √2
      unfold hybridDendriteSoma dCaAP
      rw [div_lt_div_iff_of_pos_right hsqrt_pos]
      have harg1 : (1 * (0 : ℝ) + 1 * 0) = 0 := by ring
      have harg2 : (1 / 10 * (0 : ℝ) + 1 / 10 * 0) = 0 := by ring
      rw [harg1, harg2, hn0]
      norm_num [Real.tanh_zero]
    · -- (1, 1): (dCaAP(2) + basalNMDA(1/5)) / √2 < (0.292 + 0.2) / √2 < 0.6 / √2
      unfold hybridDendriteSoma dCaAP
      rw [div_lt_div_iff_of_pos_right hsqrt_pos]
      have harg1 : (1 * (1 : ℝ) + 1 * 1) / 1 = 2 := by norm_num
      have harg2 : (1 / 10 * (1 : ℝ) + 1 / 10 * 1) = 1 / 5 := by norm_num
      rw [harg1, harg2]
      have hpow : (1 - (2 : ℝ) ^ 4) / 4 = -(15 / 4 : ℝ) := by norm_num
      rw [hpow]
      linarith [ht2.2, hexp2, hn_fifth_lt]
    · -- (1, 0): (dCaAP(1) + basalNMDA(1/10)) / √2 > (1 + 0) / √2 > 0.6 / √2
      unfold hybridDendriteSoma dCaAP
      rw [div_lt_div_iff_of_pos_right hsqrt_pos]
      have harg1 : (1 * (1 : ℝ) + 1 * 0) / 1 = 1 := by norm_num
      have harg2 : (1 / 10 * (1 : ℝ) + 1 / 10 * 0) = 1 / 10 := by norm_num
      rw [harg1, harg2]
      have hpow : (1 - (1 : ℝ) ^ 4) / 4 = 0 := by norm_num
      rw [hpow, Real.exp_zero]
      linarith [ht1.1, hn_tenth_pos]
    · -- (0, 1): (dCaAP(1) + basalNMDA(1/10)) / √2 > (1 + 0) / √2 > 0.6 / √2
      unfold hybridDendriteSoma dCaAP
      rw [div_lt_div_iff_of_pos_right hsqrt_pos]
      have harg1 : (1 * (0 : ℝ) + 1 * 1) / 1 = 1 := by norm_num
      have harg2 : (1 / 10 * (0 : ℝ) + 1 / 10 * 1) = 1 / 10 := by norm_num
      rw [harg1, harg2]
      have hpow : (1 - (1 : ℝ) ^ 4) / 4 = 0 := by norm_num
      rw [hpow, Real.exp_zero]
      linarith [ht1.1, hn_tenth_pos]
  · intro w₁ w₂ b τ
    exact monotone_point_neuron_cannot_solve_xor (basalNMDA β)
      (Or.inl (basalNMDA_strictMono hβ_lo hβ_hi).monotone) w₁ w₂ b τ

/-- **Theorem 4 (`TDAN_Hybrid_NMDA_Monotonicity_and_Cooperativity`):**
    Unified Phase 2 dendritic theorem for every cooperative Basal NMDA gain `β ∈ (1/4, 1)`:
    1. `basalNMDA β` has the exact analytical derivative `basalNMDADeriv β u > 0` for all `u ∈ ℝ`
       and is globally strictly monotone (`StrictMono (basalNMDA β)`).
    2. On the explicit non-empty sub-threshold interval `u ∈ (0, √((4β - 1) / 9))`, `basalNMDA β`
       is strictly supralinear: `basalNMDA β (2u) > 2 * basalNMDA β u`.
    3. There exists a Dale-compliant hybrid pyramidal neuron with BOTH an active resonant dCaAP
       branch and a strictly nonzero Basal NMDA branch (`w_mono₁ > 0, w_mono₂ > 0`) separating XOR,
       while a pure Basal NMDA single branch cannot separate XOR (formalizing the Task 8 double
       dissociation). -/
theorem TDAN_Hybrid_NMDA_Monotonicity_and_Cooperativity {β : ℝ}
    (hβ_lo : (1 / 4 : ℝ) < β) (hβ_hi : β < 1) :
    (∀ u : ℝ, HasDerivAt (basalNMDA β) (basalNMDADeriv β u) u ∧ 0 < basalNMDADeriv β u) ∧
    StrictMono (basalNMDA β) ∧
    (0 < Real.sqrt ((4 * β - 1) / 9) ∧
      ∀ u : ℝ, 0 < u → u < Real.sqrt ((4 * β - 1) / 9) →
        2 * basalNMDA β u < basalNMDA β (2 * u)) ∧
    (∃ w_res₁ w_res₂ w_mono₁ w_mono₂ τ : ℝ,
      0 < w_res₁ ∧ 0 < w_res₂ ∧ 0 < w_mono₁ ∧ 0 < w_mono₂ ∧
      SeparatesXOR (hybridDendriteSoma β w_res₁ w_res₂ w_mono₁ w_mono₂) τ) ∧
    (∀ w₁ w₂ b τ : ℝ, ¬ SeparatesXOR (fun x₁ x₂ => basalNMDA β (w₁ * x₁ + w₂ * x₂ + b)) τ) := by
  have hrad_pos : 0 < (4 * β - 1) / 9 := by linarith
  have hhyb := hybrid_neuron_solves_xor_with_nonzero_nmda hβ_lo hβ_hi
  refine ⟨fun u => ⟨hasDerivAt_basalNMDA β u, basalNMDA_deriv_pos hβ_lo hβ_hi u⟩,
          basalNMDA_strictMono hβ_lo hβ_hi,
          ⟨Real.sqrt_pos.mpr hrad_pos, fun u hu1 hu2 =>
            basalNMDA_subthreshold_supralinear hβ_lo hβ_hi hu1 hu2⟩,
          ⟨1, 1, 1 / 10, 1 / 10, (3 / 5 : ℝ) / Real.sqrt 2,
            by norm_num, by norm_num, by norm_num, by norm_num, hhyb.1⟩,
          hhyb.2⟩

end TDAN
