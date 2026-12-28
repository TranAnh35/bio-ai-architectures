import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# TDAN Phase 3 Formalization: Asymmetric Li–Rinzel Refractory Invariance, Sharp Symmetric Ceiling & Crossover Law

Exact formal counterpart of `src/tdan/astrocyte_ca.py` (`ExcitableAstrocyteSyncytium`,
`refractory_mode="asymmetric"`, `docs/tdan_master_spec.md` §1.2 Pillar 2 & §8 Task 17):
  - Heterogeneous population of `A` astrocyte territories (`Fin A`) with per-node bilinear
    mass-action inactivation rate `k_inact_a ≥ 0` and recovery rate `k_rec_a > 0`:
        r_a(t + 1) = r_a(t) + dt * (k_inact_a * c_a(t) * (1 - r_a(t)) - k_rec_a * r_a(t))
  - Continuous-time forced pulse-gap separation (`c = 1` on `[0, T_p]`, `c = 0` on `[T_p, T_p + T_g]`)
    comparing symmetric refractory (`dr/dt = (c - r) / τ`) against asymmetric Li–Rinzel
    (`dr/dt = k_inact * c * (1 - r) - k_rec * r`).

We prove (with `0 sorry`, `0 admit`, `0 custom axiom`, verified by `#print axioms`):
1. `asymRef_convex_invariance_and_monotone_convergence`:
   Under per-node CFL `dt * (k_inact_a + k_rec_a) ≤ 1`, the unclipped Euler update preserves
   `[0, 1]` intrinsically and contracts monotonically/geometrically to `r_∞(c*) = (k_inact*c*) / (k_inact*c* + k_rec)`.
2. `sym_pulse_gap_unconstrained_ceiling` & `sym_pulse_gap_constrained_ceiling`:
   For ALL `T_p > 0, T_g > 0` (`R = T_g / T_p`) and ALL symmetric `τ > 0`, the end-of-gap residual is
   sharply bounded by `r_sym(T_p + T_g) ≤ R^R / (R + 1)^(R + 1)` (attained at `exp(-T_p/τ) = R/(R+1)`),
   and under `r_sym(T_p) ≥ α` with `R ≥ (1 - α)/α`, bounded by `α * (1 - α)^R`.
3. `asym_pulse_gap_constructive_achievability`:
   For ALL `T_p > 0, T_g > 0` and ALL `0 < β < α < 1`, the explicit rates
   `k_rec = log(α / β) / T_g` and `k_inact = max (2*α/(1-α) * k_rec) (log(2/(1-α)) / T_p)`
   simultaneously achieve `r_asym(T_p) ≥ α` AND `r_asym(T_p + T_g) ≥ β`.
4. `asym_saturation_noncollapse_and_crossover`:
   For all `c* ∈ [0, 1]` and `ρ = k_inact / k_rec > 0`, channel availability satisfies
   `1 - r_∞^asym(c*) ≥ 1 / (1 + ρ) > 0` (vs `1 - r_∞^sym(1) = 0`), and on `(0, 1)`:
   `1 - r_∞^asym(c*) > 1 - r_∞^sym(c*) ↔ c* > 1 - 1 / ρ`.
5. `TDAN_Asymmetric_LiRinzel_Invariance_and_Separation`: Unified main theorem combining (1)–(4).
-/

namespace TDAN

open Real

/-- Unclipped discrete explicit-Euler asymmetric Li–Rinzel refractory update (exact match to `astrocyte_ca.py`). -/
def asymRefStep (dt k_inact k_rec c r : ℝ) : ℝ :=
  r + dt * (k_inact * c * (1 - r) - k_rec * r)

/-- Steady-state asymmetric Li–Rinzel refractory occupancy `r_∞(c) = (k_inact * c) / (k_inact * c + k_rec)`. -/
noncomputable def asymRefSteady (k_inact k_rec c : ℝ) : ℝ :=
  (k_inact * c) / (k_inact * c + k_rec)

/-- Iterated discrete asymmetric refractory trajectory at constant Ca²⁺ level `c`. -/
def asymRefIter (dt k_inact k_rec c : ℝ) : ℕ → ℝ → ℝ
  | 0, r0 => r0
  | n + 1, r0 => asymRefStep dt k_inact k_rec c (asymRefIter dt k_inact k_rec c n r0)

/-- Continuous-time symmetric refractory state at end of pulse `[0, T_p]` (`c = 1, r(0) = 0`). -/
noncomputable def symPulseEnd (T_p tau : ℝ) : ℝ :=
  1 - Real.exp (-(T_p / tau))

/-- Continuous-time symmetric refractory state at end of gap `[T_p, T_p + T_g]` (`c = 0`). -/
noncomputable def symGapEnd (T_p T_g tau : ℝ) : ℝ :=
  symPulseEnd T_p tau * Real.exp (-(T_g / tau))

/-- Continuous-time asymmetric Li–Rinzel refractory state at end of pulse `[0, T_p]` (`c = 1, r(0) = 0`). -/
noncomputable def asymPulseEnd (T_p k_inact k_rec : ℝ) : ℝ :=
  (k_inact / (k_inact + k_rec)) * (1 - Real.exp (-((k_inact + k_rec) * T_p)))

/-- Continuous-time asymmetric Li–Rinzel refractory state at end of gap `[T_p, T_p + T_g]` (`c = 0`). -/
noncomputable def asymGapEnd (T_p T_g k_inact k_rec : ℝ) : ℝ :=
  asymPulseEnd T_p k_inact k_rec * Real.exp (-(k_rec * T_g))

/-- Steady-state channel availability `1 - r_∞^asym(c) = 1 / (1 + ρ c)` under ratio `ρ = k_inact / k_rec`. -/
noncomputable def asymAvailability (rho c : ℝ) : ℝ :=
  1 / (1 + rho * c)

/-- Steady-state symmetric channel availability `1 - r_∞^sym(c) = 1 - c`. -/
def symAvailability (c : ℝ) : ℝ :=
  1 - c

/-- Exact convex-combination identity for `asymRefStep` around `asymRefSteady`. -/
lemma asymRefStep_eq_convex (dt k_inact k_rec c r : ℝ)
    (hden : k_inact * c + k_rec ≠ 0) :
    asymRefStep dt k_inact k_rec c r =
      (1 - dt * (k_inact * c + k_rec)) * r +
        (dt * (k_inact * c + k_rec)) * asymRefSteady k_inact k_rec c := by
  unfold asymRefStep asymRefSteady
  field_simp [hden]
  ring

/-- Exact geometric error-contraction identity for one step of `asymRefStep`. -/
lemma asymRefStep_sub_steady (dt k_inact k_rec c r : ℝ)
    (hden : k_inact * c + k_rec ≠ 0) :
    asymRefStep dt k_inact k_rec c r - asymRefSteady k_inact k_rec c =
      (1 - dt * (k_inact * c + k_rec)) * (r - asymRefSteady k_inact k_rec c) := by
  rw [asymRefStep_eq_convex dt k_inact k_rec c r hden]
  ring

/-- Exact `n`-step geometric convergence formula for constant-`c` asymmetric Li–Rinzel Euler iteration. -/
lemma asymRefIter_sub_steady (dt k_inact k_rec c r0 : ℝ) (n : ℕ)
    (hden : k_inact * c + k_rec ≠ 0) :
    asymRefIter dt k_inact k_rec c n r0 - asymRefSteady k_inact k_rec c =
      (1 - dt * (k_inact * c + k_rec)) ^ n * (r0 - asymRefSteady k_inact k_rec c) := by
  induction n with
  | zero =>
      simp [asymRefIter]
  | succ k ih =>
      simp only [asymRefIter]
      rw [asymRefStep_sub_steady dt k_inact k_rec c _ hden, ih]
      ring

/-- Part 1: Intrinsic `[0, 1]` convex invariance and monotone contraction for heterogeneous populations (`Fin A`). -/
theorem asymRef_convex_invariance_and_monotone_convergence
    {A : ℕ} (dt : ℝ) (hdt : 0 < dt)
    (k_inact k_rec c r : Fin A → ℝ)
    (hki : ∀ a, 0 ≤ k_inact a)
    (hkr : ∀ a, 0 < k_rec a)
    (hc : ∀ a, 0 ≤ c a ∧ c a ≤ 1)
    (hr : ∀ a, 0 ≤ r a ∧ r a ≤ 1)
    (hcfl : ∀ a, dt * (k_inact a + k_rec a) ≤ 1) :
    ∀ a,
      (0 ≤ asymRefStep dt (k_inact a) (k_rec a) (c a) (r a) ∧
       asymRefStep dt (k_inact a) (k_rec a) (c a) (r a) ≤ 1) ∧
      (∀ n : ℕ,
        asymRefIter dt (k_inact a) (k_rec a) (c a) n (r a) - asymRefSteady (k_inact a) (k_rec a) (c a) =
          (1 - dt * (k_inact a * c a + k_rec a)) ^ n *
            (r a - asymRefSteady (k_inact a) (k_rec a) (c a))) ∧
      (0 ≤ 1 - dt * (k_inact a * c a + k_rec a) ∧
       1 - dt * (k_inact a * c a + k_rec a) < 1) ∧
      (r a ≤ asymRefSteady (k_inact a) (k_rec a) (c a) →
        r a ≤ asymRefStep dt (k_inact a) (k_rec a) (c a) (r a) ∧
        asymRefStep dt (k_inact a) (k_rec a) (c a) (r a) ≤ asymRefSteady (k_inact a) (k_rec a) (c a)) ∧
      (asymRefSteady (k_inact a) (k_rec a) (c a) ≤ r a →
        asymRefSteady (k_inact a) (k_rec a) (c a) ≤ asymRefStep dt (k_inact a) (k_rec a) (c a) (r a) ∧
        asymRefStep dt (k_inact a) (k_rec a) (c a) (r a) ≤ r a) := by
  intro a
  have hkc_nonneg : 0 ≤ k_inact a * c a := mul_nonneg (hki a) (hc a).1
  have hkc_le : k_inact a * c a ≤ k_inact a := by
    have h1 := mul_le_mul_of_nonneg_left (hc a).2 (hki a)
    linarith
  have hden_pos : 0 < k_inact a * c a + k_rec a := by linarith [hkr a]
  have hden_ne : k_inact a * c a + k_rec a ≠ 0 := ne_of_gt hden_pos
  have hlam_pos : 0 < dt * (k_inact a * c a + k_rec a) := mul_pos hdt hden_pos
  have hlam_le1 : dt * (k_inact a * c a + k_rec a) ≤ 1 := by
    have hsum : k_inact a * c a + k_rec a ≤ k_inact a + k_rec a := by linarith
    have hmul := mul_le_mul_of_nonneg_left hsum (le_of_lt hdt)
    linarith [hcfl a]
  have hone_sub_nonneg : 0 ≤ 1 - dt * (k_inact a * c a + k_rec a) := by linarith
  have hone_sub_lt1 : 1 - dt * (k_inact a * c a + k_rec a) < 1 := by linarith
  have hsteady_nonneg : 0 ≤ asymRefSteady (k_inact a) (k_rec a) (c a) := by
    unfold asymRefSteady
    exact div_nonneg hkc_nonneg (le_of_lt hden_pos)
  have hsteady_le1 : asymRefSteady (k_inact a) (k_rec a) (c a) ≤ 1 := by
    unfold asymRefSteady
    rw [div_le_one hden_pos]
    linarith [hkr a]
  have hconv := asymRefStep_eq_convex dt (k_inact a) (k_rec a) (c a) (r a) hden_ne
  have hsub := asymRefStep_sub_steady dt (k_inact a) (k_rec a) (c a) (r a) hden_ne
  refine ⟨?_, ?_, ⟨hone_sub_nonneg, hone_sub_lt1⟩, ?_, ?_⟩
  · constructor
    · rw [hconv]
      have t1 : 0 ≤ (1 - dt * (k_inact a * c a + k_rec a)) * r a := mul_nonneg hone_sub_nonneg (hr a).1
      have t2 : 0 ≤ (dt * (k_inact a * c a + k_rec a)) * asymRefSteady (k_inact a) (k_rec a) (c a) :=
        mul_nonneg (le_of_lt hlam_pos) hsteady_nonneg
      linarith
    · rw [hconv]
      have t1 : (1 - dt * (k_inact a * c a + k_rec a)) * r a ≤ 1 - dt * (k_inact a * c a + k_rec a) := by
        nlinarith [(hr a).2]
      have t2 : (dt * (k_inact a * c a + k_rec a)) * asymRefSteady (k_inact a) (k_rec a) (c a) ≤
          dt * (k_inact a * c a + k_rec a) := by
        nlinarith [hsteady_le1]
      linarith
  · intro n
    exact asymRefIter_sub_steady dt (k_inact a) (k_rec a) (c a) (r a) n hden_ne
  · intro hle
    constructor
    · rw [hconv]
      nlinarith
    · have hdiff : asymRefStep dt (k_inact a) (k_rec a) (c a) (r a) - asymRefSteady (k_inact a) (k_rec a) (c a) ≤ 0 := by
        rw [hsub]
        exact mul_nonpos_of_nonneg_of_nonpos hone_sub_nonneg (by linarith)
      linarith
  · intro hge
    constructor
    · have hdiff : 0 ≤ asymRefStep dt (k_inact a) (k_rec a) (c a) (r a) - asymRefSteady (k_inact a) (k_rec a) (c a) := by
        rw [hsub]
        exact mul_nonneg hone_sub_nonneg (by linarith)
      linarith
    · rw [hconv]
      nlinarith

/-- Elementary log-sum inequality proving the sharp universal ceiling `(1 - x) * x^R ≤ R^R / (R + 1)^(R + 1)`. -/
lemma pulse_gap_poly_ceiling {x R : ℝ} (hx0 : 0 < x) (hx1 : x < 1) (hR : 0 < R) :
    (1 - x) * x ^ R ≤ R ^ R / (R + 1) ^ (R + 1) := by
  have hR1 : 0 < R + 1 := by linarith
  have h1x : 0 < 1 - x := by linarith
  have hlhs_pos : 0 < (1 - x) * x ^ R := mul_pos h1x (Real.rpow_pos_of_pos hx0 R)
  have hrhs_pos : 0 < R ^ R / (R + 1) ^ (R + 1) :=
    div_pos (Real.rpow_pos_of_pos hR R) (Real.rpow_pos_of_pos hR1 (R + 1))
  rw [← Real.log_le_log_iff hlhs_pos hrhs_pos]
  have hlog_lhs : Real.log ((1 - x) * x ^ R) = Real.log (1 - x) + R * Real.log x := by
    rw [Real.log_mul (ne_of_gt h1x) (ne_of_gt (Real.rpow_pos_of_pos hx0 R)), Real.log_rpow hx0]
  have hlog_rhs : Real.log (R ^ R / (R + 1) ^ (R + 1)) = R * Real.log R - (R + 1) * Real.log (R + 1) := by
    rw [Real.log_div (ne_of_gt (Real.rpow_pos_of_pos hR R)) (ne_of_gt (Real.rpow_pos_of_pos hR1 (R + 1))),
      Real.log_rpow hR, Real.log_rpow hR1]
  rw [hlog_lhs, hlog_rhs]
  have hu1 : 0 < (R + 1) * (1 - x) := mul_pos hR1 h1x
  have hu2 : 0 < ((R + 1) / R) * x := mul_pos (div_pos hR1 hR) hx0
  have hle1 : Real.log ((R + 1) * (1 - x)) ≤ (R + 1) * (1 - x) - 1 := Real.log_le_sub_one_of_pos hu1
  have hle2 : Real.log (((R + 1) / R) * x) ≤ ((R + 1) / R) * x - 1 := Real.log_le_sub_one_of_pos hu2
  have hexp1 : Real.log ((R + 1) * (1 - x)) = Real.log (R + 1) + Real.log (1 - x) :=
    Real.log_mul (ne_of_gt hR1) (ne_of_gt h1x)
  have hexp2 : Real.log (((R + 1) / R) * x) = Real.log (R + 1) - Real.log R + Real.log x := by
    rw [Real.log_mul (ne_of_gt (div_pos hR1 hR)) (ne_of_gt hx0), Real.log_div (ne_of_gt hR1) (ne_of_gt hR)]
  rw [hexp1] at hle1
  rw [hexp2] at hle2
  have hle2_mul : R * (Real.log (R + 1) - Real.log R + Real.log x) ≤ R * (((R + 1) / R) * x - 1) :=
    mul_le_mul_of_nonneg_left hle2 (le_of_lt hR)
  have hcancel : R * (((R + 1) / R) * x - 1) = (R + 1) * x - R := by
    field_simp [ne_of_gt hR]
  rw [hcancel] at hle2_mul
  linarith

/-- Part 2a (Unconstrained Sharp Ceiling): For ALL `T_p, T_g > 0` (`R = T_g / T_p`) and ALL symmetric `τ > 0`,
`symGapEnd T_p T_g tau ≤ R^R / (R + 1)^(R + 1)`. -/
theorem sym_pulse_gap_unconstrained_ceiling {T_p T_g tau : ℝ}
    (hTp : 0 < T_p) (hTg : 0 < T_g) (htau : 0 < tau) :
    symGapEnd T_p T_g tau ≤ (T_g / T_p) ^ (T_g / T_p) / (T_g / T_p + 1) ^ (T_g / T_p + 1) := by
  unfold symGapEnd symPulseEnd
  set x := Real.exp (-(T_p / tau)) with hx_def
  set R := T_g / T_p with hR_def
  have hx0 : 0 < x := Real.exp_pos _
  have hx1 : x < 1 := by
    rw [hx_def, Real.exp_lt_one_iff]
    exact neg_lt_zero.mpr (div_pos hTp htau)
  have hR : 0 < R := div_pos hTg hTp
  have hpow : x ^ R = Real.exp (-(T_g / tau)) := by
    rw [hx_def, ← Real.exp_mul]
    congr 1
    rw [hR_def]
    field_simp [ne_of_gt hTp, ne_of_gt htau]
  rw [← hpow]
  exact pulse_gap_poly_ceiling hx0 hx1 hR

/-- Part 2a' (Constrained Ceiling): When `symPulseEnd T_p tau ≥ α` and `R = T_g / T_p ≥ (1 - α) / α`,
`symGapEnd T_p T_g tau ≤ α * (1 - α)^R`. -/
theorem sym_pulse_gap_constrained_ceiling {T_p T_g tau alpha : ℝ}
    (hTp : 0 < T_p) (hTg : 0 < T_g) (htau : 0 < tau)
    (ha0 : 0 < alpha) (ha1 : alpha < 1)
    (hpulse : alpha ≤ symPulseEnd T_p tau)
    (hR_ge : (1 - alpha) / alpha ≤ T_g / T_p) :
    symGapEnd T_p T_g tau ≤ alpha * (1 - alpha) ^ (T_g / T_p) := by
  unfold symGapEnd symPulseEnd at *
  set x := Real.exp (-(T_p / tau)) with hx_def
  set R := T_g / T_p with hR_def
  have hx0 : 0 < x := Real.exp_pos _
  have hx_le : x ≤ 1 - alpha := by linarith
  have h1a : 0 < 1 - alpha := by linarith
  have hR : 0 < R := div_pos hTg hTp
  have hpow : x ^ R = Real.exp (-(T_g / tau)) := by
    rw [hx_def, ← Real.exp_mul]
    congr 1
    rw [hR_def]
    field_simp [ne_of_gt hTp, ne_of_gt htau]
  rw [← hpow]
  -- Direct log-sum inequality (no calculus needed!):
  -- log((1-x)/α) + R * log(x/(1-α)) ≤ (1/α - R/(1-α)) * ((1-α) - x) ≤ 0 since x ≤ 1-α and R ≥ (1-α)/α.
  have h1x : 0 < 1 - x := by linarith
  have hlhs_pos : 0 < (1 - x) * x ^ R := mul_pos h1x (Real.rpow_pos_of_pos hx0 R)
  have hrhs_pos : 0 < alpha * (1 - alpha) ^ R := mul_pos ha0 (Real.rpow_pos_of_pos h1a R)
  rw [← Real.log_le_log_iff hlhs_pos hrhs_pos]
  have hlog_lhs : Real.log ((1 - x) * x ^ R) = Real.log (1 - x) + R * Real.log x := by
    rw [Real.log_mul (ne_of_gt h1x) (ne_of_gt (Real.rpow_pos_of_pos hx0 R)), Real.log_rpow hx0]
  have hlog_rhs : Real.log (alpha * (1 - alpha) ^ R) = Real.log alpha + R * Real.log (1 - alpha) := by
    rw [Real.log_mul (ne_of_gt ha0) (ne_of_gt (Real.rpow_pos_of_pos h1a R)), Real.log_rpow h1a]
  rw [hlog_lhs, hlog_rhs]
  have hle1 : Real.log ((1 - x) / alpha) ≤ (1 - x) / alpha - 1 :=
    Real.log_le_sub_one_of_pos (div_pos h1x ha0)
  have hle2 : Real.log (x / (1 - alpha)) ≤ x / (1 - alpha) - 1 :=
    Real.log_le_sub_one_of_pos (div_pos hx0 h1a)
  rw [Real.log_div (ne_of_gt h1x) (ne_of_gt ha0)] at hle1
  rw [Real.log_div (ne_of_gt hx0) (ne_of_gt h1a)] at hle2
  have hle2_mul : R * (Real.log x - Real.log (1 - alpha)) ≤ R * (x / (1 - alpha) - 1) :=
    mul_le_mul_of_nonneg_left hle2 (le_of_lt hR)
  have hsum_alg : ((1 - x) / alpha - 1) + R * (x / (1 - alpha) - 1) =
      (1 / alpha - R / (1 - alpha)) * ((1 - alpha) - x) := by
    field_simp [ne_of_gt ha0, ne_of_gt h1a]
    ring
  have hcoeff_nonpos : 1 / alpha - R / (1 - alpha) ≤ 0 := by
    have h1 : 1 - alpha ≤ R * alpha := (div_le_iff₀ ha0).mp hR_ge
    have h2 : 1 / alpha ≤ R / (1 - alpha) := by
      rw [div_le_div_iff₀ ha0 h1a]
      linarith
    linarith
  have hprod_nonpos : (1 / alpha - R / (1 - alpha)) * ((1 - alpha) - x) ≤ 0 :=
    mul_nonpos_of_nonpos_of_nonneg hcoeff_nonpos (by linarith)
  linarith

/-- Part 2b (Universal Constructive Asymmetric Achievability): For ALL `T_p, T_g > 0` and ALL `0 < β < α < 1`,
explicit asymmetric Li–Rinzel rates simultaneously achieve `asymPulseEnd ≥ α` AND `asymGapEnd ≥ β`. -/
theorem asym_pulse_gap_constructive_achievability {T_p T_g alpha beta : ℝ}
    (hTp : 0 < T_p) (hTg : 0 < T_g)
    (hbeta : 0 < beta) (hba : beta < alpha) (ha1 : alpha < 1) :
    let k_rec := Real.log (alpha / beta) / T_g
    let k_inact := max ((2 * alpha / (1 - alpha)) * k_rec) (Real.log (2 / (1 - alpha)) / T_p)
    0 < k_rec ∧ 0 < k_inact ∧
      alpha ≤ asymPulseEnd T_p k_inact k_rec ∧
      beta ≤ asymGapEnd T_p T_g k_inact k_rec := by
  intro k_rec k_inact
  have ha0 : 0 < alpha := lt_trans hbeta hba
  have h1a : 0 < 1 - alpha := by linarith
  have h1pa : 0 < 1 + alpha := by linarith
  have hab_gt1 : 1 < alpha / beta := (one_lt_div hbeta).mpr hba
  have hlog_ab : 0 < Real.log (alpha / beta) := Real.log_pos hab_gt1
  have hkr_pos : 0 < k_rec := div_pos hlog_ab hTg
  have h2_gt1 : 1 < 2 / (1 - alpha) := by
    rw [one_lt_div h1a]
    linarith
  have hlog_2 : 0 < Real.log (2 / (1 - alpha)) := Real.log_pos h2_gt1
  have hterm2_pos : 0 < Real.log (2 / (1 - alpha)) / T_p := div_pos hlog_2 hTp
  have hki_pos : 0 < k_inact := lt_of_lt_of_le hterm2_pos (le_max_right _ _)
  have hki_ge1 : (2 * alpha / (1 - alpha)) * k_rec ≤ k_inact := le_max_left _ _
  have hki_ge2 : Real.log (2 / (1 - alpha)) / T_p ≤ k_inact := le_max_right _ _
  have hsum_pos : 0 < k_inact + k_rec := by linarith
  -- Bound 1: k_inact / (k_inact + k_rec) ≥ 2α / (1 + α)
  have hfrac : 2 * alpha / (1 + alpha) ≤ k_inact / (k_inact + k_rec) := by
    rw [div_le_div_iff₀ h1pa hsum_pos]
    have hmul : 2 * alpha * k_rec ≤ (1 - alpha) * k_inact := by
      have h1 := mul_le_mul_of_nonneg_left hki_ge1 (le_of_lt h1a)
      have hsimp : (1 - alpha) * (2 * alpha / (1 - alpha) * k_rec) = 2 * alpha * k_rec := by
        field_simp [ne_of_gt h1a]
      linarith
    linarith
  -- Bound 2: 1 - exp(-(k_inact + k_rec) * T_p) ≥ (1 + α) / 2
  have hexp_le : Real.exp (-((k_inact + k_rec) * T_p)) ≤ (1 - alpha) / 2 := by
    have harg : Real.log (2 / (1 - alpha)) ≤ (k_inact + k_rec) * T_p := by
      have h1 : Real.log (2 / (1 - alpha)) ≤ k_inact * T_p := (div_le_iff₀ hTp).mp hki_ge2
      have h2 : 0 < k_rec * T_p := mul_pos hkr_pos hTp
      linarith
    have hneg : -((k_inact + k_rec) * T_p) ≤ -Real.log (2 / (1 - alpha)) := by linarith
    have he1 := Real.exp_le_exp.mpr hneg
    have he2 : Real.exp (-Real.log (2 / (1 - alpha))) = (1 - alpha) / 2 := by
      rw [Real.exp_neg, Real.exp_log (div_pos (by norm_num) h1a)]
      field_simp [ne_of_gt h1a]
    linarith
  have hfactor : (1 + alpha) / 2 ≤ 1 - Real.exp (-((k_inact + k_rec) * T_p)) := by linarith
  -- Combine Bound 1 and Bound 2: asymPulseEnd ≥ (2α/(1+α)) * ((1+α)/2) = α
  have hpulse : alpha ≤ asymPulseEnd T_p k_inact k_rec := by
    unfold asymPulseEnd
    have hprod : (2 * alpha / (1 + alpha)) * ((1 + alpha) / 2) ≤
        (k_inact / (k_inact + k_rec)) * (1 - Real.exp (-((k_inact + k_rec) * T_p))) :=
      mul_le_mul hfrac hfactor (by linarith) (div_nonneg (le_of_lt hki_pos) (le_of_lt hsum_pos))
    have hsimp : (2 * alpha / (1 + alpha)) * ((1 + alpha) / 2) = alpha := by
      field_simp [ne_of_gt h1pa]
    linarith
  -- Gap decay: exp(-k_rec * T_g) = β / α, hence asymGapEnd ≥ α * (β / α) = β
  have hgap : beta ≤ asymGapEnd T_p T_g k_inact k_rec := by
    unfold asymGapEnd
    have hkr_tg : k_rec * T_g = Real.log (alpha / beta) := by
      dsimp only [k_rec]
      field_simp [ne_of_gt hTg]
    have hexp_gap : Real.exp (-(k_rec * T_g)) = beta / alpha := by
      rw [hkr_tg, Real.exp_neg, Real.exp_log (div_pos ha0 hbeta)]
      field_simp [ne_of_gt ha0, ne_of_gt hbeta]
    rw [hexp_gap]
    have hmul := mul_le_mul_of_nonneg_right hpulse (le_of_lt (div_pos hbeta ha0))
    have hsimp : alpha * (beta / alpha) = beta := by
      field_simp [ne_of_gt ha0]
    linarith
  exact ⟨hkr_pos, hki_pos, hpulse, hgap⟩

/-- Part 3: Saturation non-collapse lower bound `1/(1 + ρ) > 0` and exact crossover law `c* > 1 - 1/ρ`. -/
theorem asym_saturation_noncollapse_and_crossover {rho c : ℝ} (hrho : 0 < rho)
    (hc0 : 0 ≤ c) (hc1 : c ≤ 1) :
    (0 < 1 / (1 + rho) ∧ 1 / (1 + rho) ≤ asymAvailability rho c ∧ symAvailability 1 = 0) ∧
    (0 < c → c < 1 → (symAvailability c < asymAvailability rho c ↔ 1 - 1 / rho < c)) := by
  have h1rho : 0 < 1 + rho := by linarith
  have h1rc : 0 < 1 + rho * c := by nlinarith
  constructor
  · refine ⟨div_pos one_pos h1rho, ?_, ?_⟩
    · unfold asymAvailability
      have hle : 1 + rho * c ≤ 1 + rho := by nlinarith
      exact one_div_le_one_div_of_le h1rc hle
    · unfold symAvailability
      ring
  · intro hc_pos hc_lt1
    unfold asymAvailability symAvailability
    rw [lt_div_iff₀ h1rc]
    constructor
    · intro hlt
      have hquad : 0 < c * (rho * c - (rho - 1)) := by nlinarith
      have hlin : 0 < rho * c - (rho - 1) := by
        by_contra hnot
        have hle : rho * c - (rho - 1) ≤ 0 := not_lt.mp hnot
        have hnp : c * (rho * c - (rho - 1)) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (le_of_lt hc_pos) hle
        linarith
      have hrc : rho - 1 < rho * c := by linarith
      have hdiv : (rho - 1) / rho < c := (div_lt_iff₀ hrho).mpr (by linarith)
      have hrew : (rho - 1) / rho = 1 - 1 / rho := by
        field_simp [ne_of_gt hrho]
      linarith
    · intro hcross
      have hrew : (rho - 1) / rho = 1 - 1 / rho := by
        field_simp [ne_of_gt hrho]
      have hdiv : (rho - 1) / rho < c := by linarith
      have hrc : rho - 1 < rho * c := by
        have h1 := (div_lt_iff₀ hrho).mp hdiv
        linarith
      have hquad : 0 < c * (rho * c - (rho - 1)) := mul_pos hc_pos (by linarith)
      nlinarith

/-- Unified Main Theorem #6 (`docs/tdan_master_spec.md` §8 Task 17):
Certifies simultaneously:
1. Heterogeneous convex `[0, 1]` invariance and monotone geometric convergence of `asymRefStep` under CFL;
2. Sharp universal symmetric pulse-gap ceiling `R^R / (R + 1)^(R + 1)` and constrained ceiling `α (1 - α)^R`;
3. Universal constructive asymmetric achievability for ALL `(T_p, T_g, α, β)` with `0 < β < α < 1`;
4. Saturation non-collapse lower bound `1 / (1 + ρ) > 0` and exact channel-availability crossover `c* > 1 - 1/ρ`. -/
theorem TDAN_Asymmetric_LiRinzel_Invariance_and_Separation :
    (∀ {A : ℕ} (dt : ℝ), 0 < dt →
      ∀ (k_inact k_rec c r : Fin A → ℝ),
        (∀ a, 0 ≤ k_inact a) → (∀ a, 0 < k_rec a) →
        (∀ a, 0 ≤ c a ∧ c a ≤ 1) → (∀ a, 0 ≤ r a ∧ r a ≤ 1) →
        (∀ a, dt * (k_inact a + k_rec a) ≤ 1) →
        ∀ a,
          (0 ≤ asymRefStep dt (k_inact a) (k_rec a) (c a) (r a) ∧
           asymRefStep dt (k_inact a) (k_rec a) (c a) (r a) ≤ 1) ∧
          (∀ n : ℕ,
            asymRefIter dt (k_inact a) (k_rec a) (c a) n (r a) - asymRefSteady (k_inact a) (k_rec a) (c a) =
              (1 - dt * (k_inact a * c a + k_rec a)) ^ n *
                (r a - asymRefSteady (k_inact a) (k_rec a) (c a))) ∧
          (0 ≤ 1 - dt * (k_inact a * c a + k_rec a) ∧
           1 - dt * (k_inact a * c a + k_rec a) < 1) ∧
          (r a ≤ asymRefSteady (k_inact a) (k_rec a) (c a) →
            r a ≤ asymRefStep dt (k_inact a) (k_rec a) (c a) (r a) ∧
            asymRefStep dt (k_inact a) (k_rec a) (c a) (r a) ≤ asymRefSteady (k_inact a) (k_rec a) (c a)) ∧
          (asymRefSteady (k_inact a) (k_rec a) (c a) ≤ r a →
            asymRefSteady (k_inact a) (k_rec a) (c a) ≤ asymRefStep dt (k_inact a) (k_rec a) (c a) (r a) ∧
            asymRefStep dt (k_inact a) (k_rec a) (c a) (r a) ≤ r a)) ∧
    (∀ (T_p T_g tau : ℝ), 0 < T_p → 0 < T_g → 0 < tau →
      symGapEnd T_p T_g tau ≤ (T_g / T_p) ^ (T_g / T_p) / (T_g / T_p + 1) ^ (T_g / T_p + 1)) ∧
    (∀ (T_p T_g tau alpha : ℝ), 0 < T_p → 0 < T_g → 0 < tau → 0 < alpha → alpha < 1 →
      alpha ≤ symPulseEnd T_p tau → (1 - alpha) / alpha ≤ T_g / T_p →
      symGapEnd T_p T_g tau ≤ alpha * (1 - alpha) ^ (T_g / T_p)) ∧
    (∀ (T_p T_g alpha beta : ℝ), 0 < T_p → 0 < T_g → 0 < beta → beta < alpha → alpha < 1 →
      ∃ k_inact k_rec : ℝ,
        0 < k_rec ∧ 0 < k_inact ∧
        alpha ≤ asymPulseEnd T_p k_inact k_rec ∧
        beta ≤ asymGapEnd T_p T_g k_inact k_rec) ∧
    (∀ (rho c : ℝ), 0 < rho → 0 ≤ c → c ≤ 1 →
      (0 < 1 / (1 + rho) ∧ 1 / (1 + rho) ≤ asymAvailability rho c ∧ symAvailability 1 = 0) ∧
      (0 < c → c < 1 → (symAvailability c < asymAvailability rho c ↔ 1 - 1 / rho < c))) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro A dt hdt k_inact k_rec c r hki hkr hc hr hcfl a
    exact asymRef_convex_invariance_and_monotone_convergence dt hdt k_inact k_rec c r hki hkr hc hr hcfl a
  · intro T_p T_g tau hTp hTg htau
    exact sym_pulse_gap_unconstrained_ceiling hTp hTg htau
  · intro T_p T_g tau alpha hTp hTg htau ha0 ha1 hpulse hR_ge
    exact sym_pulse_gap_constrained_ceiling hTp hTg htau ha0 ha1 hpulse hR_ge
  · intro T_p T_g alpha beta hTp hTg hbeta hba ha1
    have h := asym_pulse_gap_constructive_achievability hTp hTg hbeta hba ha1
    exact ⟨_, _, h⟩
  · intro rho c hrho hc0 hc1
    exact asym_saturation_noncollapse_and_crossover hrho hc0 hc1

end TDAN
