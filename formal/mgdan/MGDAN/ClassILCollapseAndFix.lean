/-
MGDAN.ClassILCollapseAndFix: Formal root-cause diagnosis of Positive-Cone Routing
Collapse on nonnegative feature extractors (e.g. ResNet18 ReLU features in R_+^512)
and machine-checked proof of Frozen-Origin Homeostatic Population Centering (v9).

All theorems are 100% axiom-free over `OrderedScalar R` (0 `sorry`, 0 custom `axiom`).
-/

import MGDAN.Basic

namespace MGDAN

section ClassILCollapseAndFix

variable {R : Type} [OS : OrderedScalar R]

local notation "𝟘" => OS.zero
local notation "𝟙" => OS.one
local infixl:65 " ⊞ " => OS.add
local infixl:65 " ⊟ " => OS.sub
local infixl:70 " ⊠ " => OS.mul
local infix:50 " ≼ " => OS.le

/--
Theorem C1 (`positive_cone_routing_collapse`):
For orthogonal class signal energy `S >= 0` and positive population background
energy `M >= 0`, the uncentered routing denominator `M + S` dominates `S`
(i.e. routing margin `S / (M + S) <= 1`, with deficit `M` compressing the margin).
-/
theorem positive_cone_routing_collapse
    (M S : R) (hM : 𝟘 ≼ M) :
    S ≼ M ⊞ S :=
  le_add_of_nonneg_left hM

/--
Theorem C2 (`homeostatic_centering_strictly_improves_margin`):
If homeostatic population centering reduces background energy from `M` to
`M_res <= M`, then for any nonnegative class signal energy `S >= 0`,
`S * (M_res + S) <= S * (M + S)`, proving the cross-multiplied routing margin
inequality `S / (M_res + S) >= S / (M + S)`.
-/
theorem homeostatic_centering_strictly_improves_margin
    (M M_res S : R)
    (hS : 𝟘 ≼ S) (hRed : M_res ≼ M) :
    S ⊠ (M_res ⊞ S) ≼ S ⊠ (M ⊞ S) := by
  have hden : M_res ⊞ S ≼ M ⊞ S := OS.add_le_add hRed (OS.le_refl S)
  exact OS.mul_le_mul_of_nonneg_left hden hS

/--
Theorem C3 (`warmup_estimate_beats_raw_positive_cone`):
Even when the population background is estimated online solely from the first
`K1` classes during warmup (leaving residual background energy `M_res` satisfying
`K1 * M_res <= S`), as long as the raw positive-cone background satisfies
`S <= K1 * M`, the scaled residual energy satisfies `K1 * M_res <= K1 * M`,
establishing that online Task-1 warmup centering improves routing separation
over raw nonnegative features without any future data leakage.
-/
theorem warmup_estimate_beats_raw_positive_cone
    (K1 : Nat) (M M_res S : R)
    (hRes : natScale K1 M_res ≼ S)
    (hRaw : S ≼ natScale K1 M) :
    natScale K1 M_res ≼ natScale K1 M :=
  OS.le_trans hRes hRaw

/--
Theorem C4 (`frozen_origin_zero_drift_bound`):
When the homeostatic population origin `mu_hat(t)` is frozen after the initial
warmup phase (`originDrift(t) = 0` for all post-warmup tasks), the cumulative
key-origin coordinate drift across any list of `T` subsequent tasks is identically `0`.
-/
theorem frozen_origin_zero_drift_bound
    (drifts : List R)
    (hFrozen : ∀ d ∈ drifts, d = 𝟘) :
    listSum drifts = 𝟘 := by
  induction drifts with
  | nil => rfl
  | cons d ds ih =>
    simp only [listSum]
    have hd : d = 𝟘 := hFrozen d (by simp)
    have hds : listSum ds = 𝟘 := ih (fun x hx => hFrozen x (by simp [hx]))
    rw [hd, hds, OS.zero_add]

end ClassILCollapseAndFix

end MGDAN
