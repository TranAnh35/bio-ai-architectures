/-
MGDAN.OptimizerStep (Layer 3 of 5): Per-Spine Co-Designed Metaplastic AdamW with LC-NE State Reset.

Upgrades Layer 3 to match the Dynamic-Spine Deep Bio architecture 1-to-1:
- O1: Bit-exact zero drift (`gamma = 0 -> mom' = 0 /\ theta' = theta`) even with nonzero momentum & wd.
- O2: Monotone step size in metaplastic gate `gamma`.
- O3: Bounded energy margin (no recency scale inflation).
- O4: LC-NE Fast State Reset (`keep = 0 ->` completely erases BOTH stale `mom` AND stale 693-step `var`!).
- O5: Dynamic Per-Spine Metaplastic Inheritance (`spineGamma`: owned spines inherit owner's `gamma_m*`
      bit-exact; free spines retain full plasticity `1`).
-/

import MGDAN.Basic
import MGDAN.Primitives
import MGDAN.ForwardFlow

namespace MGDAN

section OptimizerStep

variable {R : Type} [OS : OrderedScalar R]

local notation "𝟘" => OS.zero
local notation "𝟙" => OS.one
local infixl:65 " ⊞ " => OS.add
local infixl:65 " ⊟ " => OS.sub
local infixl:70 " ⊠ " => OS.mul
local infix:50 " ≼ " => OS.le

/-- Full per-parameter AdamW state `(theta, mom, var)` matching PyTorch `FastZeroSyncMetaplasticAdamW` 1-to-1. -/
structure AdamParamState (R : Type) where
  theta : R
  mom : R
  var : R

/-- Exact Metaplastic AdamW step with LC-NE state retention mask `keep = 1 - reset` in `{0, 1}`. -/
def metaplasticAdamStep
    (beta1 beta2 eta wd inv_denom gamma keep grad : R)
    (st : AdamParamState R) : AdamParamState R :=
  let mom0 := keep ⊠ st.mom
  let var0 := keep ⊠ st.var
  let mom' := gamma ⊠ ((beta1 ⊠ mom0) ⊞ ((𝟙 ⊟ beta1) ⊠ grad))
  let var' := (beta2 ⊠ var0) ⊞ ((𝟙 ⊟ beta2) ⊠ (grad ⊠ grad))
  let upd := (mom' ⊠ inv_denom) ⊞ (wd ⊠ st.theta)
  let theta' := st.theta ⊟ (eta ⊠ (gamma ⊠ upd))
  { theta := theta', mom := mom', var := var' }

/--
Theorem O1 (`exact_zero_drift_with_momentum_and_wd`):
When `gamma = 0`, BOTH `mom' = 0` AND `theta' = theta` bit-exact — EVEN when prior momentum,
incoming gradient, weight decay, and `keep` are all nonzero!
-/
theorem O1_exact_zero_drift_with_momentum_and_wd
    (beta1 beta2 eta wd inv_denom keep grad : R)
    (st : AdamParamState R) :
    let st' := metaplasticAdamStep beta1 beta2 eta wd inv_denom 𝟘 keep grad st
    st'.mom = 𝟘 ∧ st'.theta = st.theta := by
  simp only [metaplasticAdamStep]
  constructor
  · exact OS.zero_mul _
  · rw [OS.zero_mul, OS.mul_zero, OS.sub_zero]

/--
Theorem O2 (`monotone_update_step_in_gamma`):
Lowering the metaplastic plasticity gate `gamma1 <= gamma2` monotonically reduces the effective weight step.
-/
theorem O2_monotone_update_step_in_gamma
    (eta step_mag gamma1 gamma2 : R)
    (hEta : 𝟘 ≼ eta) (hStep : 𝟘 ≼ step_mag) (hG : gamma1 ≼ gamma2) :
    eta ⊠ (gamma1 ⊠ step_mag) ≼ eta ⊠ (gamma2 ⊠ step_mag) :=
  OS.mul_le_mul_of_nonneg_left (OS.mul_le_mul_of_nonneg_right hG hStep) hEta

/--
Theorem O3 (`bounded_energy_margin_no_recency_inflation`):
When readout energies lie in `[0, s_max]`, recency margin `z_new - z_old <= s_max`.
-/
theorem O3_bounded_energy_margin_no_recency_inflation
    (s_max z_old z_new : R)
    (hOld0 : 𝟘 ≼ z_old)
    (hNewMax : z_new ≼ s_max) :
    z_new ⊟ z_old ≼ s_max := by
  have h1 : z_new ⊟ z_old ≼ z_new ⊟ 𝟘 := OS.sub_le_sub_left hOld0
  rw [OS.sub_zero] at h1
  exact OS.le_trans h1 hNewMax

/--
Theorem O4 (`lc_ne_state_reset_clears_stale_curvature`):
When LC-NE replenishment or MEGF10 pruning triggers (`keep = 0`, i.e., `reset = 1`),
BOTH stale momentum `st.mom` AND stale second-moment variance `st.var` are completely erased
before incorporating the fresh task gradient (eliminating 693-step `beta2` lag on Permuted MNIST!).
-/
theorem O4_lc_ne_state_reset_clears_stale_curvature
    (beta1 beta2 eta wd inv_denom gamma grad : R)
    (st : AdamParamState R) :
    let st' := metaplasticAdamStep beta1 beta2 eta wd inv_denom gamma 𝟘 grad st
    st'.mom = gamma ⊠ ((𝟙 ⊟ beta1) ⊠ grad) ∧
    st'.var = (𝟙 ⊟ beta2) ⊠ (grad ⊠ grad) := by
  simp only [metaplasticAdamStep]
  constructor
  · rw [OS.zero_mul, OS.mul_zero, OS.zero_add]
  · rw [OS.zero_mul, OS.mul_zero, OS.zero_add]

-- ============================================================================
-- Theorem O5: Per-Spine Metaplastic Inheritance from Dynamic Ownership `A[m, s]`
-- ============================================================================

/-- Helper: finite sum of a function that vanishes everywhere except at a single index `m*`. -/
theorem finSum_eq_single : ∀ {M : Nat} (f : Fin M → R) (mStar : Fin M),
    (∀ m : Fin M, m ≠ mStar → f m = 𝟘) →
    finSum f = f mStar
  | 0, _, mStar, _ => Fin.elim0 mStar
  | n + 1, f, ⟨0, _⟩, hZero => by
    simp only [finSum]
    have hRest : finSum (fun i : Fin n => f i.succ) = 𝟘 := by
      apply finSum_eq_zero_of_all_zero
      intro i
      exact hZero i.succ (by intro h; cases h)
    rw [hRest, OS.add_zero]
  | n + 1, f, ⟨k + 1, hk⟩, hZero => by
    simp only [finSum]
    have hHead : f ⟨0, Nat.zero_lt_succ n⟩ = 𝟘 :=
      hZero ⟨0, Nat.zero_lt_succ n⟩ (by intro h; cases h)
    have hTail := finSum_eq_single (fun i : Fin n => f i.succ) ⟨k, Nat.lt_of_succ_lt_succ hk⟩
      (fun i hi => hZero i.succ (by
        intro hEq
        apply hi
        cases hEq
        rfl))
    rw [hHead, OS.zero_add, hTail]
    rfl

/-- Exact per-spine metaplasticity gate: `gamma_spine[s] = sum_m (A[m, s] * gamma_m) + free_s`. -/
def spineGamma {M S : Nat} (A : Fin M → Fin S → R) (domGamma : Fin M → R) (s : Fin S) : R :=
  finSum (fun m => A m s ⊠ domGamma m) ⊞ freeSpineIndicator A s

/--
Theorem O5a (`spine_inherits_exclusive_owner_gamma`):
If spine `s` is exclusively owned by astrocyte territory `m*` (`A m* s = 1` and `A m s = 0` for
`m ≠ m*`), then `spineGamma A domGamma s = domGamma m*` IDENTICALLY!
Therefore locking territory `m*` (`domGamma m* = 0`) locks ALL `r_{m*}(t)` dynamically owned
spines bit-exact under `O1`!
-/
theorem O5a_spine_inherits_exclusive_owner_gamma
    {M S : Nat} (A : Fin M → Fin S → R) (domGamma : Fin M → R)
    (mStar : Fin M) (s : Fin S)
    (hOwn : A mStar s = 𝟙)
    (hOther : ∀ m : Fin M, m ≠ mStar → A m s = 𝟘) :
    spineGamma A domGamma s = domGamma mStar := by
  unfold spineGamma freeSpineIndicator
  have hNum : finSum (fun m => A m s ⊠ domGamma m) = domGamma mStar := by
    rw [finSum_eq_single (fun m => A m s ⊠ domGamma m) mStar
      (fun m hm => by rw [hOther m hm, OS.zero_mul])]
    rw [hOwn, OS.one_mul]
  have hSumA : finSum (fun m => A m s) = 𝟙 := by
    rw [finSum_eq_single (fun m => A m s) mStar hOther, hOwn]
  rw [hNum, hSumA, OS.sub_self, OS.add_zero]

/--
Theorem O5b (`free_spine_retains_full_plasticity`):
Any unallocated spine `s` in the free cortical pool (`∀ m, A m s = 0`) retains full
plasticity `spineGamma A domGamma s = 1`!
-/
theorem O5b_free_spine_retains_full_plasticity
    {M S : Nat} (A : Fin M → Fin S → R) (domGamma : Fin M → R) (s : Fin S)
    (hFree : ∀ m : Fin M, A m s = 𝟘) :
    spineGamma A domGamma s = 𝟙 := by
  unfold spineGamma freeSpineIndicator
  have h1 : finSum (fun m => A m s ⊠ domGamma m) = 𝟘 := by
    apply finSum_eq_zero_of_all_zero
    intro m
    rw [hFree m, OS.zero_mul]
  have h2 : finSum (fun m => A m s) = 𝟘 :=
    finSum_eq_zero_of_all_zero hFree
  rw [h1, h2, OS.sub_zero, OS.zero_add]

end OptimizerStep

end MGDAN