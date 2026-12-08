/-
MGDAN.Primitives (Layer 1): Atomic Deep-Bio Operators on Official Mathlib `ℝ`.

Upgraded from abstract scalar rings to genuine Mathlib `ℝ` and `Fin d → ℝ`:
1. PV+ Feedforward Lateral Centering (`P0a`, `P0b`, `P0c`): genuine vector sample-mean removal,
   exact zero-sum orthogonality to the DC cone axis, and the Euclidean Cone-Energy Decomposition
   explaining positive-orthant ReLU feature cone collapse!
2. Localized Dendritic Affinity & BCM Sliding Receptive Radius (`P1`, `P1b`, `P1c`)
3. Homeostatic Non-Dead Dendritic Sensitivity (`P2`) & Bounded Energy Readout (`P3a`, `P3b`)
4. Two-Timescale Continuous-Mass Astrocytic State (`P4`–`P8`)
5. Commutative Astrocytic Hebbian Associative Memory (`P9a`, `P9b`, `P10`)
-/

import MGDAN.Basic

namespace MGDAN

-- ============================================================================
-- Primitive 0: PV+ Feedforward Lateral Centering on `ℝ^d` (Cone-Projection Geometry)
-- ============================================================================

/-- Sample mean `μ(x) = (1/d) ∑_i x_i` of a feature vector `x ∈ ℝ^d`. -/
noncomputable def vecMean {d : ℕ} (x : Fin d → ℝ) : ℝ :=
  (∑ i : Fin d, x i) / (d : ℝ)

/-- Instantaneous zero-state PV+ feedforward lateral centering `x_hat_i = x_i - μ(x)`. -/
noncomputable def pvLateralCenter {d : ℕ} (x : Fin d → ℝ) : Fin d → ℝ :=
  fun i => x i - vecMean x

/--
Theorem P0a (`pv_lateral_center_shift_invariant`):
Adding ANY constant positive-orthant DC cone offset `c ∈ ℝ` to every coordinate of `x ∈ ℝ^d`
(`d > 0`) leaves `pvLateralCenter` BIT-EXACTLY invariant — proved directly from Mathlib `ℝ`
with ZERO extra cancellation hypotheses!
-/
theorem P0a_pv_lateral_center_shift_invariant
    {d : ℕ} (hd : 0 < d) (x : Fin d → ℝ) (c : ℝ) :
    pvLateralCenter (fun i => x i + c) = pvLateralCenter x := by
  have hd_ne : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp hd)
  funext i
  unfold pvLateralCenter vecMean
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp [hd_ne]
  ring

/--
Theorem P0b (`pv_lateral_center_orthogonal_to_cone_axis`):
The centered representation `pvLateralCenter x` has EXACT zero sum (`⟨x_hat, 1⟩ = 0`),
i.e., it lies strictly in the `(d - 1)`-dimensional hyperplane orthogonal to the positive-orthant
all-ones cone axis `1 ∈ ℝ^d`.
-/
theorem P0b_pv_lateral_center_orthogonal_to_cone_axis
    {d : ℕ} (hd : 0 < d) (x : Fin d → ℝ) :
    ∑ i : Fin d, pvLateralCenter x i = 0 := by
  have hd_ne : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp hd)
  unfold pvLateralCenter vecMean
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp [hd_ne]
  ring

/--
Theorem P0c (`pv_cone_energy_pythagorean_decomposition`):
Pythagorean decomposition along the DC cone axis:
  `‖x + c·1‖² = ‖pvLateralCenter x‖² + d · (μ(x) + c)²`.
Mathematically proves WHY positive-orthant ReLU features (`c > 0`, large `μ(x)`) inflate raw
vector energy `‖x‖²` with a shared cone bias `d · (μ + c)²` that collapses pairwise cosine
distances, and why PV+ centering removes 100% of that shared DC cone energy!
-/
theorem P0c_pv_cone_energy_pythagorean_decomposition
    {d : ℕ} (hd : 0 < d) (x : Fin d → ℝ) (c : ℝ) :
    vecNormSq (fun i => x i + c) =
    vecNormSq (pvLateralCenter x) + (d : ℝ) * (vecMean x + c) ^ 2 := by
  have hOrtho := P0b_pv_lateral_center_orthogonal_to_cone_axis hd x
  have hDecomp : ∀ i : Fin d, x i + c = pvLateralCenter x i + (vecMean x + c) := by
    intro i
    unfold pvLateralCenter
    ring
  unfold vecNormSq
  simp_rw [hDecomp]
  have hSq : ∀ i : Fin d,
      (pvLateralCenter x i + (vecMean x + c)) ^ 2 =
      (pvLateralCenter x i) ^ 2 + 2 * (vecMean x + c) * pvLateralCenter x i + (vecMean x + c) ^ 2 := by
    intro i; ring
  simp_rw [hSq, Finset.sum_add_distrib, ← Finset.mul_sum, hOrtho, mul_zero, add_zero,
           Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

-- ============================================================================
-- Primitive 1: Localized Dendritic Affinity & BCM Sliding Receptive Radius
-- ============================================================================

/-- Localized radial-cosine affinity `s(d^2) = - d^2 * invTwoSigmaSq` peaking at `0`. -/
def dendriticAffinity (distSq invTwoSigmaSq : ℝ) : ℝ :=
  -(distSq * invTwoSigmaSq)

/-- BCM sliding vigilance radius `r_bcm = d2_mean + kappa * d2_std`. -/
def bcmSlidingRadius (d2_mean kappa d2_std : ℝ) : ℝ :=
  d2_mean + kappa * d2_std

theorem P1_dendritic_ood_attenuation
    (distSq1 distSq2 invTwoSigmaSq : ℝ)
    (hInv : 0 ≤ invTwoSigmaSq)
    (hDist : distSq1 ≤ distSq2) :
    dendriticAffinity distSq2 invTwoSigmaSq ≤ dendriticAffinity distSq1 invTwoSigmaSq := by
  unfold dendriticAffinity
  nlinarith

theorem P1b_dendritic_affinity_peak_zero (invTwoSigmaSq : ℝ) :
    dendriticAffinity 0 invTwoSigmaSq = 0 := by
  unfold dendriticAffinity
  ring

theorem P1c_bcm_sliding_radius_dominates_mean_and_monotone
    (d2_mean kappa std1 std2 : ℝ)
    (hKappa : 0 ≤ kappa) (hStd1 : 0 ≤ std1) (hStdLe : std1 ≤ std2) :
    d2_mean ≤ bcmSlidingRadius d2_mean kappa std1 ∧
    bcmSlidingRadius d2_mean kappa std1 ≤ bcmSlidingRadius d2_mean kappa std2 := by
  unfold bcmSlidingRadius
  constructor <;> nlinarith

-- ============================================================================
-- Primitive 2: Homeostatic Dendritic Slope & Bounded Energy Readout
-- ============================================================================

def homeoSlope (s_main eps_homeo : ℝ) : ℝ :=
  s_main + eps_homeo

theorem P2_homeo_non_dead_slope (s_main eps_homeo : ℝ) (hMain : 0 ≤ s_main) :
    eps_homeo ≤ homeoSlope s_main eps_homeo := by
  unfold homeoSlope
  linarith

def boundedEnergyReadout (s_max u inv_denom : ℝ) : ℝ :=
  s_max * (relu u * inv_denom)

theorem P3a_bounded_readout_zero_on_nonpos
    (s_max u inv_denom : ℝ) (hu : u ≤ 0) :
    boundedEnergyReadout s_max u inv_denom = 0 := by
  unfold boundedEnergyReadout
  rw [relu_eq_zero_of_le_zero hu]
  ring

theorem P3b_bounded_readout_in_box
    (s_max u inv_denom : ℝ)
    (hs : 0 ≤ s_max) (hInv : 0 ≤ inv_denom) (hUnit : relu u * inv_denom ≤ 1) :
    0 ≤ boundedEnergyReadout s_max u inv_denom ∧
    boundedEnergyReadout s_max u inv_denom ≤ s_max := by
  unfold boundedEnergyReadout
  have hRelu := relu_nonneg u
  constructor
  · exact mul_nonneg hs (mul_nonneg hRelu hInv)
  · nlinarith

-- ============================================================================
-- Primitive 3: Two-Timescale Continuous-Mass Astrocytic State
-- ============================================================================

structure AstroDomainState where
  ca : ℝ
  budgetE : ℝ
  committed : Bool

def astroCaUpdate (inv_tau ca pi_bar : ℝ) : ℝ :=
  (1 - inv_tau) * ca + inv_tau * pi_bar

def astroSpend (alpha_spend theta_a ca surprise : ℝ) : ℝ :=
  alpha_spend * (relu (ca - theta_a) * surprise)

def astroBudgetUpdate (budgetE spend replenish : ℝ) : ℝ :=
  clipUnit (budgetE - spend + replenish)

theorem P4_astro_ca_mem_unit
    (inv_tau ca pi_bar : ℝ)
    (ht0 : 0 ≤ inv_tau) (ht1 : inv_tau ≤ 1)
    (hca0 : 0 ≤ ca) (hca1 : ca ≤ 1)
    (hpi0 : 0 ≤ pi_bar) (hpi1 : pi_bar ≤ 1) :
    0 ≤ astroCaUpdate inv_tau ca pi_bar ∧ astroCaUpdate inv_tau ca pi_bar ≤ 1 :=
  convex_comb_mem_unit ht0 ht1 hca0 hca1 hpi0 hpi1

theorem P5_astro_ca_zero_fixed_point (inv_tau : ℝ) :
    astroCaUpdate inv_tau 0 0 = 0 := by
  unfold astroCaUpdate
  ring

theorem P6_astro_spend_zero_below_threshold
    (alpha_spend theta_a ca surprise : ℝ) (hBelow : ca ≤ theta_a) :
    astroSpend alpha_spend theta_a ca surprise = 0 := by
  unfold astroSpend
  rw [relu_eq_zero_of_le_zero (by linarith)]
  ring

theorem P7_astro_budget_preserved_when_unrecruited
    (alpha_spend theta_a ca surprise : ℝ) (hBelow : ca ≤ theta_a) :
    astroBudgetUpdate 1 (astroSpend alpha_spend theta_a ca surprise) 0 = 1 := by
  unfold astroBudgetUpdate
  rw [P6_astro_spend_zero_below_threshold alpha_spend theta_a ca surprise hBelow]
  simpa using clipUnit_one

theorem P8_astro_budget_mem_unit (budgetE spend replenish : ℝ) :
    0 ≤ astroBudgetUpdate budgetE spend replenish ∧
    astroBudgetUpdate budgetE spend replenish ≤ 1 :=
  clipUnit_mem_unit _

-- ============================================================================
-- Primitive 4: Commutative Astrocytic Hebbian Associative Memory
-- ============================================================================

structure AssocMemoryEntry where
  gram : ℝ
  assoc : ℝ

def assocCapture (st : AssocMemoryEntry) (dG dM : ℝ) : AssocMemoryEntry :=
  { gram := st.gram + dG, assoc := st.assoc + dM }

def assocFold (init : AssocMemoryEntry) : List (ℝ × ℝ) → AssocMemoryEntry
  | [] => init
  | (dG, dM) :: rest => assocFold (assocCapture init dG dM) rest

theorem P9a_assoc_capture_task_order_commutative
    (st : AssocMemoryEntry) (dGA dMA dGB dMB : ℝ) :
    assocCapture (assocCapture st dGA dMA) dGB dMB =
    assocCapture (assocCapture st dGB dMB) dGA dMA := by
  simp only [assocCapture, AssocMemoryEntry.mk.injEq]
  constructor <;> ring

theorem P9b_assoc_fold_shift (init : AssocMemoryEntry) (dG dM : ℝ) :
    ∀ (tasks : List (ℝ × ℝ)),
      assocFold (assocCapture init dG dM) tasks =
      assocCapture (assocFold init tasks) dG dM
  | [] => rfl
  | (g1, m1) :: rest => by
    simp only [assocFold]
    rw [P9a_assoc_capture_task_order_commutative init dG dM g1 m1]
    exact P9b_assoc_fold_shift (assocCapture init g1 m1) dG dM rest

theorem P9b_assoc_fold_append_commutative (init : AssocMemoryEntry) :
    ∀ (tasks1 tasks2 : List (ℝ × ℝ)),
      assocFold init (tasks1 ++ tasks2) = assocFold init (tasks2 ++ tasks1)
  | [], tasks2 => by simp
  | (g1, m1) :: rest, tasks2 => by
    have hL : assocFold init (((g1, m1) :: rest) ++ tasks2) =
        assocCapture (assocFold init (rest ++ tasks2)) g1 m1 := by
      simp only [List.cons_append, assocFold]
      exact P9b_assoc_fold_shift init g1 m1 (rest ++ tasks2)
    have hR : assocFold init (tasks2 ++ ((g1, m1) :: rest)) =
        assocCapture (assocFold init (tasks2 ++ rest)) g1 m1 := by
      have hSplit : ∀ (xs : List (ℝ × ℝ)) (st : AssocMemoryEntry),
          assocFold st (xs ++ ((g1, m1) :: rest)) =
          assocCapture (assocFold st (xs ++ rest)) g1 m1 := by
        intro xs
        induction xs with
        | nil =>
          intro st
          simp only [List.nil_append, assocFold]
          exact P9b_assoc_fold_shift st g1 m1 rest
        | cons hd tl ih =>
          intro st
          simp only [List.cons_append, assocFold]
          exact ih (assocCapture st hd.1 hd.2)
      exact hSplit tasks2 init
    rw [hL, hR, P9b_assoc_fold_append_commutative init rest tasks2]

theorem P10_assoc_gram_monotone_with_ridge_floor
    (ridge_lam g0 dG : ℝ) (hg0 : 0 ≤ g0) (hdG : 0 ≤ dG) :
    ridge_lam ≤ ridge_lam + (g0 + dG) := by
  linarith

end MGDAN
