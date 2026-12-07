/-
MGDAN.Primitives (Layer 1 of 5): Atomic Bio-Operators — 1-to-1 with PyTorch Primitives.

Formalizes the three irreducible atomic primitives of the Domain-Tiled Deep Dendritic-Astrocytic
architecture:
1. Localized Dendritic Receptive Affinity (band-pass / radial-cosine OOD attenuation, Gidon Science 2020)
2. Homeostatic Non-Dead Dendritic Sensitivity & Bounded Energy Readout (zero init bias, zero scale explosion)
3. Two-Timescale Astrocytic State `(ca, budgetE)` driven strictly by continuous routing mass `pi_bar`
   (mathematically blocking Pre-Allocation Starvation).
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
-- Primitive 1: Localized Dendritic Affinity (OOD Attenuation)
-- ============================================================================

/-- Localized radial-cosine affinity `s(d^2) = - d^2 * invTwoSigmaSq` peaking at `0` for `d^2 = 0`. -/
def dendriticAffinity (distSq invTwoSigmaSq : R) : R :=
  𝟘 ⊟ (distSq ⊠ invTwoSigmaSq)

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

end Primitives

end MGDAN
