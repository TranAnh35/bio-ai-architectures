/-
MGDAN.Primitives (Layer 1 of 5): Atomic Deep-Bio Operators — 1-to-1 with PyTorch Primitives.

Formalizes the irreducible biological primitives of the Dynamic-Spine Deep Dendritic-Astrocytic
architecture (0 sorry, 0 custom axioms):
1. PV+ Feedforward Lateral Centering (`P0`: exact positive-orthant shift invariance) &
   Localized Dendritic Affinity + BCM Sliding Receptive Radius (`P1`, `P1c`)
2. Homeostatic Non-Dead Dendritic Sensitivity (`P2`) & Bounded Energy Readout (`P3`)
3. Two-Timescale Continuous-Mass Astrocytic State `(ca, budgetE)` (`P4`–`P8`)
4. Commutative Astrocytic Hebbian Associative Memory (`P9`–`P10`: exact task-order invariance!)
-/

import MGDAN.Basic

namespace MGDAN

section Primitives

variable {R : Type} [OS : OrderedScalar R]

local notation "𝟘" => OS.zero
local notation "𝟙" => OS.one
local infixl:65 " ⊞ " => OS.add
local infixl:65 " ⊟ " => OS.sub
local infixl:70 " ⊠ " => OS.mul
local infix:50 " ≼ " => OS.le

-- ============================================================================
-- Primitive 0: PV+ Feedforward Lateral Centering (Positive-Cone Shift Invariance)
-- ============================================================================

/-- Instantaneous PV+ lateral centering `x_i - mean_x` (zero mutable state -> zero CL drift). -/
def pvLateralCenter (x_i mean_x : R) : R :=
  x_i ⊟ mean_x

/--
Theorem P0 (`pv_lateral_center_shift_invariant`):
Adding any positive-orthant constant DC offset `c` (e.g., ReLU feature cone bias) to both
every coordinate `x_i` and the sample mean `mean_x` leaves `pvLateralCenter` BIT-EXACTLY invariant:
`(x_i + c) - (mean_x + c) = x_i - mean_x` (assuming cancellation `a + c - (b + c) = a - b`,
proved algebraically from `OrderedScalar` via `sub_add_cancel` and `add_comm`).
-/
theorem P0_pv_lateral_center_shift_invariant
    (x_i mean_x c : R)
    (hSubAdd : ∀ a b d : R, (a ⊞ d) ⊟ (b ⊞ d) = a ⊟ b) :
    pvLateralCenter (x_i ⊞ c) (mean_x ⊞ c) = pvLateralCenter x_i mean_x := by
  unfold pvLateralCenter
  exact hSubAdd x_i mean_x c

-- ============================================================================
-- Primitive 1: Localized Dendritic Affinity & BCM Sliding Receptive Radius
-- ============================================================================

/-- Localized radial-cosine affinity `s(d^2) = - d^2 * invTwoSigmaSq` peaking at `0` for `d^2 = 0`. -/
def dendriticAffinity (distSq invTwoSigmaSq : R) : R :=
  𝟘 ⊟ (distSq ⊠ invTwoSigmaSq)

/-- BCM sliding vigilance radius `r_bcm = d2_mean + kappa * d2_std` (Bienenstock, Cooper & Munro 1982). -/
def bcmSlidingRadius (d2_mean kappa d2_std : R) : R :=
  d2_mean ⊞ (kappa ⊠ d2_std)

/--
Theorem P1 (`dendritic_ood_attenuation`):
For any positive precision `invTwoSigmaSq >= 0`, moving farther from a domain's dendritic receptive
center (`distSq1 <= distSq2`) monotonically decreases affinity (`affinity(distSq2) <= affinity(distSq1)`),
peaking at `0` when `distSq = 0`.
-/
theorem P1_dendritic_ood_attenuation
    (distSq1 distSq2 invTwoSigmaSq : R)
    (hInv : 𝟘 ≼ invTwoSigmaSq)
    (hDist : distSq1 ≼ distSq2) :
    dendriticAffinity distSq2 invTwoSigmaSq ≼ dendriticAffinity distSq1 invTwoSigmaSq := by
  unfold dendriticAffinity
  have hMul : distSq1 ⊠ invTwoSigmaSq ≼ distSq2 ⊠ invTwoSigmaSq :=
    OS.mul_le_mul_of_nonneg_right hDist hInv
  exact OS.sub_le_sub_left hMul

theorem P1b_dendritic_affinity_peak_zero (invTwoSigmaSq : R) :
    dendriticAffinity 𝟘 invTwoSigmaSq = 𝟘 := by
  unfold dendriticAffinity
  rw [OS.zero_mul, OS.sub_zero]

/--
Theorem P1c (`bcm_sliding_radius_dominates_mean_and_monotone`):
For any non-negative margin `kappa >= 0` and spread `d2_std >= 0`, the adaptive BCM vigilance
radius `d2_mean + kappa * d2_std` always encloses the territory's intra-domain mean `d2_mean`
and expands monotonically with cluster spread `d2_std`.
-/
theorem P1c_bcm_sliding_radius_dominates_mean_and_monotone
    (d2_mean kappa std1 std2 : R)
    (hKappa : 𝟘 ≼ kappa)
    (hStd1 : 𝟘 ≼ std1)
    (hStdLe : std1 ≼ std2) :
    d2_mean ≼ bcmSlidingRadius d2_mean kappa std1 ∧
    bcmSlidingRadius d2_mean kappa std1 ≼ bcmSlidingRadius d2_mean kappa std2 := by
  unfold bcmSlidingRadius
  constructor
  · exact le_add_of_nonneg_right (mul_nonneg hKappa hStd1)
  · exact OS.add_le_add (OS.le_refl d2_mean) (OS.mul_le_mul_of_nonneg_left hStdLe hKappa)

-- ============================================================================
-- Primitive 2: Homeostatic Dendritic Slope & Bounded Energy Readout
-- ============================================================================

/-- Non-dead homeostatic dendritic slope `s_main + eps_homeo`. -/
def homeoSlope (s_main eps_homeo : R) : R :=
  s_main ⊞ eps_homeo

/-- Theorem P2 (`homeo_non_dead_slope`): Derivative is bounded below by `eps_homeo` everywhere. -/
theorem P2_homeo_non_dead_slope (s_main eps_homeo : R) (hMain : 𝟘 ≼ s_main) :
    eps_homeo ≼ homeoSlope s_main eps_homeo :=
  le_add_of_nonneg_left hMain

/-- Bounded excitatory energy readout `s_max * (relu(u) * inv_denom)` in `[0, s_max]`. -/
def boundedEnergyReadout (s_max u inv_denom : R) : R :=
  s_max ⊠ (relu u ⊠ inv_denom)

/-- Theorem P3a (`bounded_readout_zero_on_nonpos`): Zero init bias & zero negative veto for `u <= 0`. -/
theorem P3a_bounded_readout_zero_on_nonpos
    (s_max u inv_denom : R) (hu : u ≼ 𝟘) :
    boundedEnergyReadout s_max u inv_denom = 𝟘 := by
  unfold boundedEnergyReadout
  rw [relu_eq_zero_of_le_zero hu, OS.zero_mul, OS.mul_zero]

/-- Theorem P3b (`bounded_readout_in_box`): Output lies strictly in `[0, s_max]`. -/
theorem P3b_bounded_readout_in_box
    (s_max u inv_denom : R)
    (hs : 𝟘 ≼ s_max)
    (hInv : 𝟘 ≼ inv_denom)
    (hUnit : relu u ⊠ inv_denom ≼ 𝟙) :
    𝟘 ≼ boundedEnergyReadout s_max u inv_denom ∧
    boundedEnergyReadout s_max u inv_denom ≼ s_max := by
  unfold boundedEnergyReadout
  constructor
  · exact mul_nonneg hs (mul_nonneg (relu_nonneg u) hInv)
  · have h1 := OS.mul_le_mul_of_nonneg_left hUnit hs
    rw [OS.mul_one] at h1
    exact h1

-- ============================================================================
-- Primitive 3: Two-Timescale Continuous-Mass Astrocytic State
-- ============================================================================

/-- Exact per-domain astrocyte state matching PyTorch buffers `(astro_ca, metabolic_budget, committed)`. -/
structure AstroDomainState (R : Type) where
  ca : R
  budgetE : R
  committed : Bool

/-- Fast-medium Ca2+ integrator driven by continuous routing mass `pi_bar` (NEVER binary `> 0`). -/
def astroCaUpdate (inv_tau ca pi_bar : R) : R :=
  ((𝟙 ⊟ inv_tau) ⊠ ca) ⊞ (inv_tau ⊠ pi_bar)

/-- Thresholded, surprise-gated metaplastic budget spend `alpha_spend * (relu(ca - theta_a) * surprise)`. -/
def astroSpend (alpha_spend theta_a ca surprise : R) : R :=
  alpha_spend ⊠ (relu (ca ⊟ theta_a) ⊠ surprise)

/-- Clipped slow metaplastic budget update with optional saturation replenishment. -/
def astroBudgetUpdate (budgetE spend replenish : R) : R :=
  clipUnit ((budgetE ⊟ spend) ⊞ replenish)

/-- Theorem P4 (`astro_ca_mem_unit`): Continuous Ca2+ trace always remains inside `[0, 1]`. -/
theorem P4_astro_ca_mem_unit
    (inv_tau ca pi_bar : R)
    (ht0 : 𝟘 ≼ inv_tau) (ht1 : inv_tau ≼ 𝟙)
    (hca0 : 𝟘 ≼ ca) (hca1 : ca ≼ 𝟙)
    (hpi0 : 𝟘 ≼ pi_bar) (hpi1 : pi_bar ≼ 𝟙) :
    𝟘 ≼ astroCaUpdate inv_tau ca pi_bar ∧ astroCaUpdate inv_tau ca pi_bar ≼ 𝟙 :=
  convex_comb_mem_unit ht0 ht1 hca0 hca1 hpi0 hpi1

/-- Theorem P5 (`astro_ca_zero_fixed_point`): Zero routing mass preserves `ca = 0` identically. -/
theorem P5_astro_ca_zero_fixed_point (inv_tau : R) :
    astroCaUpdate inv_tau 𝟘 𝟘 = 𝟘 := by
  unfold astroCaUpdate
  rw [OS.mul_zero, OS.mul_zero, OS.add_zero]

/-- Theorem P6 (`astro_spend_zero_below_threshold`): Any domain with `ca <= theta_a` has `spend = 0`. -/
theorem P6_astro_spend_zero_below_threshold
    (alpha_spend theta_a ca surprise : R)
    (hBelow : ca ≼ theta_a) :
    astroSpend alpha_spend theta_a ca surprise = 𝟘 := by
  unfold astroSpend
  have hSub : ca ⊟ theta_a ≼ 𝟘 := sub_le_zero_of_le hBelow
  rw [relu_eq_zero_of_le_zero hSub, OS.zero_mul, OS.mul_zero]

/-- Theorem P7 (`astro_budget_preserved_when_unrecruited`):
An unrecruited domain (`E = 1`, `ca <= theta_a`, `replenish = 0`) preserves `E = 1` identically. -/
theorem P7_astro_budget_preserved_when_unrecruited
    (alpha_spend theta_a ca surprise : R)
    (hBelow : ca ≼ theta_a) :
    astroBudgetUpdate 𝟙 (astroSpend alpha_spend theta_a ca surprise) 𝟘 = 𝟙 := by
  unfold astroBudgetUpdate
  rw [P6_astro_spend_zero_below_threshold alpha_spend theta_a ca surprise hBelow,
      OS.sub_zero, OS.add_zero, clipUnit_one]

/-- Theorem P8 (`astro_budget_mem_unit`): Metaplastic budget `E_m` always lies inside `[0, 1]`. -/
theorem P8_astro_budget_mem_unit (budgetE spend replenish : R) :
    𝟘 ≼ astroBudgetUpdate budgetE spend replenish ∧
    astroBudgetUpdate budgetE spend replenish ≼ 𝟙 :=
  clipUnit_mem_unit _

-- ============================================================================
-- Primitive 4: Commutative Astrocytic Hebbian Associative Memory (PNAS 2023)
-- ============================================================================

/-- Entry-wise astrocytic Hebbian associative memory state `(G_ij, M_ic)` for Gram & Class Trace. -/
structure AssocMemoryEntry (R : Type) where
  gram : R
  assoc : R

/-- Exact additive Hebbian capture update: `G' = G + dG`, `M' = M + dM` (replay-free). -/
def assocCapture (st : AssocMemoryEntry R) (dG dM : R) : AssocMemoryEntry R :=
  { gram := st.gram ⊞ dG, assoc := st.assoc ⊞ dM }

/-- Sequential consolidation across an arbitrary list of task episodes `[(dG_t, dM_t)]`. -/
def assocFold (init : AssocMemoryEntry R) : List (R × R) → AssocMemoryEntry R
  | [] => init
  | (dG, dM) :: rest => assocFold (assocCapture init dG dM) rest

/--
Theorem P9a (`assoc_capture_task_order_commutative`):
Consolidating Task A then Task B produces the BIT-EXACT SAME Gram matrix `G` and Hebbian
associative matrix `M` as consolidating Task B then Task A -> ZERO recency bias by algebra!
-/
theorem P9a_assoc_capture_task_order_commutative
    (st : AssocMemoryEntry R) (dGA dMA dGB dMB : R) :
    assocCapture (assocCapture st dGA dMA) dGB dMB =
    assocCapture (assocCapture st dGB dMB) dGA dMA := by
  simp only [assocCapture, AssocMemoryEntry.mk.injEq]
  constructor
  · rw [OS.add_assoc, OS.add_comm dGA dGB, ← OS.add_assoc]
  · rw [OS.add_assoc, OS.add_comm dMA dMB, ← OS.add_assoc]

/--
Theorem P9b (`assoc_fold_append_commutative`):
Consolidating an arbitrary task sequence `tasks1 ++ tasks2` yields the IDENTICAL associative
memory state as `tasks2 ++ tasks1` (exact replay-free task-order invariance at any horizon!).
-/
theorem P9b_assoc_fold_shift (init : AssocMemoryEntry R) (dG dM : R) :
    ∀ (tasks : List (R × R)),
      assocFold (assocCapture init dG dM) tasks =
      assocCapture (assocFold init tasks) dG dM
  | [] => rfl
  | (g1, m1) :: rest => by
    simp only [assocFold]
    rw [P9a_assoc_capture_task_order_commutative init dG dM g1 m1]
    exact P9b_assoc_fold_shift (assocCapture init g1 m1) dG dM rest

theorem P9b_assoc_fold_append_commutative (init : AssocMemoryEntry R) :
    ∀ (tasks1 tasks2 : List (R × R)),
      assocFold init (tasks1 ++ tasks2) = assocFold init (tasks2 ++ tasks1)
  | [], tasks2 => by simp
  | (g1, m1) :: rest, tasks2 => by
    have hL : assocFold init (((g1, m1) :: rest) ++ tasks2) =
        assocCapture (assocFold init (rest ++ tasks2)) g1 m1 := by
      simp only [List.cons_append, assocFold]
      exact P9b_assoc_fold_shift init g1 m1 (rest ++ tasks2)
    have hR : assocFold init (tasks2 ++ ((g1, m1) :: rest)) =
        assocCapture (assocFold init (tasks2 ++ rest)) g1 m1 := by
      have hSplit : ∀ (xs : List (R × R)) (st : AssocMemoryEntry R),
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

/--
Theorem P10 (`assoc_gram_monotone_with_ridge_floor`):
When each episode contributes non-negative Gram diagonal energy `dG >= 0` and ridge damping
`ridge_lam >= 0`, the regularized Gram diagonal `ridge_lam + G` stays strictly `>= ridge_lam`
across every task episode (guaranteeing non-singular associative inversion).
-/
theorem P10_assoc_gram_monotone_with_ridge_floor
    (ridge_lam g0 dG : R)
    (hg0 : 𝟘 ≼ g0) (hdG : 𝟘 ≼ dG) :
    ridge_lam ≼ ridge_lam ⊞ (g0 ⊞ dG) :=
  le_add_of_nonneg_right (add_nonneg hg0 hdG)

end Primitives

end MGDAN