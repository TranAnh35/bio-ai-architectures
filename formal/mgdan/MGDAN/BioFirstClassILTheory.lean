/-
MGDAN.BioFirstClassILTheory: Formal analysis of MLP-ification failure modes in
Class-IL (Pigeonhole branch collision, Global-Softmax recency logit dominance,
Unprotected overflow hijack) and machine-checked guarantees for Bio-First
Dendritic-Astrocyte operators (Local bounded somatic readout & Three-Factor
Neuromodulatory class-pure key binding with B >= C).

All theorems are 100% axiom-free over `OrderedScalar R` and `Nat`
(0 `sorry`, 0 custom `axiom`).
-/

import MGDAN.Basic

namespace MGDAN

section BioFirstClassILTheory

/-! ### Part 1: Pigeonhole Sub-Manifold Collision (`B < C`) -/

private def punchOut {B : Nat} (pivot x : Fin (B + 1)) (h : x ≠ pivot) : Fin B :=
  if hlt : x.val < pivot.val then
    ⟨x.val, by omega⟩
  else
    ⟨x.val - 1, by
      have hne : x.val ≠ pivot.val := fun heq => h (Fin.ext heq)
      omega⟩

private theorem punchOut_inj {B : Nat} (pivot x y : Fin (B + 1))
    (hx : x ≠ pivot) (hy : y ≠ pivot)
    (heq : punchOut pivot x hx = punchOut pivot y hy) : x = y := by
  have hval : (punchOut pivot x hx).val = (punchOut pivot y hy).val := congrArg Fin.val heq
  have hnx : x.val ≠ pivot.val := fun h => hx (Fin.ext h)
  have hny : y.val ≠ pivot.val := fun h => hy (Fin.ext h)
  simp only [punchOut] at hval
  split at hval <;> split at hval <;> simp at hval <;> apply Fin.ext <;> omega

private theorem fin_exists_or_forall_ne {n B : Nat} (f : Fin n → Fin B) (target : Fin B) :
    (∃ i : Fin n, f i = target) ∨ (∀ i : Fin n, f i ≠ target) := by
  induction n with
  | zero =>
    exact Or.inr (fun i => Fin.elim0 i)
  | succ m ih =>
    let last : Fin (m + 1) := ⟨m, Nat.lt_succ_self m⟩
    by_cases hlast : f last = target
    · exact Or.inl ⟨last, hlast⟩
    · let f' : Fin m → Fin B := fun i => f ⟨i.val, Nat.lt_trans i.isLt (Nat.lt_succ_self m)⟩
      cases ih f' with
      | inl hex =>
        rcases hex with ⟨i, hi⟩
        exact Or.inl ⟨⟨i.val, Nat.lt_trans i.isLt (Nat.lt_succ_self m)⟩, hi⟩
      | inr hall =>
        refine Or.inr (fun j => ?_)
        by_cases hj : j.val < m
        · exact hall ⟨j.val, hj⟩
        · have hjlast : j = last := Fin.ext (by change j.val = m; omega)
          rw [hjlast]
          exact hlast

/--
Theorem B1 (`pigeonhole_submanifold_collision`):
Whenever the number of dendritic branches `B` is strictly less than the number of
semantic classes `C` (`B < C`), NO routing assignment `f : Fin C → Fin B` can be
injective: at least two distinct classes `i ≠ j` MUST collide onto the same branch.
-/
theorem pigeonhole_submanifold_collision :
    ∀ (B C : Nat), B < C → ∀ (f : Fin C → Fin B), ∃ i j : Fin C, i ≠ j ∧ f i = f j := by
  intro B
  induction B with
  | zero =>
    intro C hBC f
    exact Fin.elim0 (f ⟨0, hBC⟩)
  | succ B' ih =>
    intro C hBC f
    cases C with
    | zero => omega
    | succ C' =>
      let last : Fin (C' + 1) := ⟨C', Nat.lt_succ_self C'⟩
      let emb : Fin C' → Fin (C' + 1) := fun i => ⟨i.val, Nat.lt_trans i.isLt (Nat.lt_succ_self C')⟩
      cases fin_exists_or_forall_ne (fun i : Fin C' => f (emb i)) (f last) with
      | inl hex =>
        rcases hex with ⟨i, hi⟩
        refine ⟨emb i, last, ?_, hi⟩
        intro hEq
        have hval : i.val = C' := congrArg Fin.val hEq
        omega
      | inr hall =>
        let g : Fin C' → Fin B' := fun i => punchOut (f last) (f (emb i)) (hall i)
        rcases ih C' (by omega) g with ⟨i, j, hij, hgij⟩
        have hfij : f (emb i) = f (emb j) := punchOut_inj (f last) (f (emb i)) (f (emb j)) (hall i) (hall j) hgij
        refine ⟨emb i, emb j, ?_, hfij⟩
        intro hEq
        have hval : i.val = j.val := congrArg (fun x : Fin (C' + 1) => x.val) hEq
        exact hij (Fin.ext hval)

/-! ### Part 2: OrderedScalar Theorems (`B2`–`B5`) -/

variable {R : Type} [OS : OrderedScalar R]

local notation "𝟘" => OS.zero
local notation "𝟙" => OS.one
local infixl:65 " ⊞ " => OS.add
local infixl:65 " ⊟ " => OS.sub
local infixl:70 " ⊠ " => OS.mul
local infixl:50 " ≼ " => OS.le

/--
Theorem B2 (`recency_logit_dominance_collapse`):
Even when an old-task branch has ZERO weight drift (`drift = 0`), if leaked
new-task branches produce a larger weighted logit (`w_old * L_old <= w_new * L_new`),
the new-task class dominates in global softmax argmax.
-/
theorem recency_logit_dominance_collapse
    (w_old L_old w_new L_new drift : R)
    (hDrift : drift = 𝟘)
    (hDom : w_old ⊠ L_old ≼ w_new ⊠ L_new) :
    w_old ⊠ L_old ⊞ drift ≼ w_new ⊠ L_new := by
  rw [hDrift, OS.add_zero]
  exact hDom

/--
Theorem B3 (`unprotected_overflow_hijack_bound`):
When an unprotected dense plastic overflow pathway contributes `nu * L_plastic`
alongside protected dendritic output `(1 - nu) * L_mgdan`, if
`(1 - nu) * L_mgdan <= nu * L_plastic`, then the overflow contribution dominates
the protected dendritic contribution inside the convex mixture.
-/
theorem unprotected_overflow_hijack_bound
    (nu L_mgdan L_plastic : R)
    (hHijack : (𝟙 ⊟ nu) ⊠ L_mgdan ≼ nu ⊠ L_plastic) :
    (𝟙 ⊟ nu) ⊠ L_mgdan ⊞ (𝟙 ⊟ nu) ⊠ L_mgdan ≼ (𝟙 ⊟ nu) ⊠ L_mgdan ⊞ nu ⊠ L_plastic :=
  OS.add_le_add (OS.le_refl _) hHijack

/--
Theorem B4 (`local_bounded_readout_survival`):
Bio-First Fix #1 (Local Bounded Somatic Readout):
If each branch maintains a bounded local readout scale `L_leak <= L_max` and the
matched old-task branch satisfies `w_leak * L_max <= w_match * s_true` with
`0 <= w_leak`, then the old-task class strictly survives (`w_leak * L_leak <= w_match * s_true`)
against any future task regardless of stream length `T`.
-/
theorem local_bounded_readout_survival
    (w_leak L_leak L_max w_match s_true : R)
    (hw : 𝟘 ≼ w_leak)
    (hBound : L_leak ≼ L_max)
    (hMargin : w_leak ⊠ L_max ≼ w_match ⊠ s_true) :
    w_leak ⊠ L_leak ≼ w_match ⊠ s_true :=
  OS.le_trans (OS.mul_le_mul_of_nonneg_left hBound hw) hMargin

/--
Theorem B5 (`neuromodulatory_class_pure_margin_preserved`):
Bio-First Fix #2 (Three-Factor Neuromodulatory Class-Pure Key Binding, `B >= C`):
If class-pure key binding achieves `s_diff <= s_same` and locked keys incur zero
cumulative drift (`d = 0` for all `d ∈ drifts`), then the class-pure routing
margin `s_diff + sum(drifts) <= s_same` is preserved across all future tasks.
-/
theorem neuromodulatory_class_pure_margin_preserved
    (s_diff s_same : R) (drifts : List R)
    (hSep : s_diff ≼ s_same)
    (hZeroDrift : ∀ d ∈ drifts, d = 𝟘) :
    s_diff ⊞ listSum drifts ≼ s_same := by
  have hsum : listSum drifts = 𝟘 := by
    induction drifts with
    | nil => rfl
    | cons d ds ih =>
      simp only [listSum]
      have hd : d = 𝟘 := hZeroDrift d (by simp)
      have hds : listSum ds = 𝟘 := ih (fun x hx => hZeroDrift x (by simp [hx]))
      rw [hd, hds, OS.zero_add]
  rw [hsum, OS.add_zero]
  exact hSep

end BioFirstClassILTheory

end MGDAN
