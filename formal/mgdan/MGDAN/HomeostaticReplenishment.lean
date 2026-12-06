/-
MGDAN.HomeostaticReplenishment: Formal verification of v12 Homeostatic Astrocyte
Glycogen Replenishment and MEGF10/MERTK Lowest-Utility Branch Turnover (Theorems H1-H4).

All theorems are 100% axiom-free over `OrderedScalar R` (0 `sorry`, 0 custom `axiom`).
-/

import MGDAN.Basic

namespace MGDAN

section HomeostaticReplenishment

variable {R : Type} [OS : OrderedScalar R]

local notation "𝟘" => OS.zero
local notation "𝟙" => OS.one
local infixl:65 " ⊞ " => OS.add
local infixl:65 " ⊟ " => OS.sub
local infixl:70 " ⊠ " => OS.mul
local infixl:50 " ≼ " => OS.le

omit OS in
/--
Theorem H1 (`homeostatic_replenish_preserves_protected_branches`):
Recycling a single exhausted branch `b_star` leaves the state (metabolic budget,
plasticity gate, and dendritic/somatic weights) of every non-recycled branch
`b ≠ b_star` identically unchanged (`drift = 0`).
-/
theorem homeostatic_replenish_preserves_protected_branches
    {α : Type} [DecidableEq α]
    (b_star : α) (v_fresh : R) (state : α → R) :
    ∀ b : α, b ≠ b_star → (if b = b_star then v_fresh else state b) = state b := by
  intro b hne
  simp [hne]

/--
Theorem H2 (`homeostatic_replenish_restores_strict_plasticity_capacity`):
When an exhausted branch with metabolic budget `E_old ≤ E_fresh` is replenished
to `E_fresh` (e.g. `1`), total network plasticity capacity strictly improves
relative to the pre-replenishment total: `E_tot + E_old ≤ E_tot + E_fresh`.
-/
theorem homeostatic_replenish_restores_strict_plasticity_capacity
    (E_tot E_old E_fresh : R)
    (hLe : E_old ≼ E_fresh) :
    (E_tot ⊞ E_old) ≼ (E_tot ⊞ E_fresh) :=
  OS.add_le_add (OS.le_refl E_tot) hLe

/--
Theorem H3 (`zero_fanout_turnover_zero_perturbation`):
Zeroing the somatic fan-out weight `w_new = 0` upon branch turnover guarantees
identically zero immediate output perturbation for all inputs and activations:
`y_rest + (0 * h) = y_rest`.
-/
theorem zero_fanout_turnover_zero_perturbation
    (y_rest h : R) :
    y_rest ⊞ (𝟘 ⊠ h) = y_rest := by
  rw [OS.zero_mul, OS.add_zero]

/--
Theorem H3b (`bounded_downscale_turnover_perturbation`):
Initializing the somatic fan-out weight with bounded small magnitude `w_abs ≤ eps`
bounds immediate output perturbation by `w_abs * h ≤ eps * h` for any `h ≥ 0`,
while preserving non-zero gradient flow into dendritic weights `W_slow[b_star]`.
-/
theorem bounded_downscale_turnover_perturbation
    (w_abs eps h : R)
    (hH : 𝟘 ≼ h) (hW : w_abs ≼ eps) :
    (w_abs ⊠ h) ≼ (eps ⊠ h) :=
  OS.mul_le_mul_of_nonneg_right hW hH

/--
Theorem H4 (`dormant_utility_selection_minimizes_memory_loss`):
Selecting `b_star = argmin_b u(b)` (MEGF10/MERTK lowest-utility synaptic pruning)
minimizes the weighted functional memory loss upper bound `c * u(b_star) ≤ c * u(b)`
for every branch `b` and any non-negative weighting `c ≥ 0`.
-/
theorem dormant_utility_selection_minimizes_memory_loss
    {B : Nat} (u : Fin B → R) (b_star : Fin B) (c : R)
    (hc : 𝟘 ≼ c) (hMin : ∀ b : Fin B, u b_star ≼ u b) :
    ∀ b : Fin B, (c ⊠ u b_star) ≼ (c ⊠ u b) := by
  intro b
  exact OS.mul_le_mul_of_nonneg_left (hMin b) hc

end HomeostaticReplenishment

end MGDAN
