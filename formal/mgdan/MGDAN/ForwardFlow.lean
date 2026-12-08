/-
MGDAN.ForwardFlow (Layer 2): Dynamic-Spine Pool, Multi-Layer Sparse Glial Space,
Inter-Laminar Combinatorial Coupling & Type-Level No-Shortcut Guarantees on Mathlib `ℝ`.
-/

import MGDAN.Basic
import MGDAN.Primitives

namespace MGDAN

-- ============================================================================
-- Core Forward Operators on Mathlib `ℝ` (Zero `targets` in Type Signature!)
-- ============================================================================

/-- Spine gate computed strictly from astrocyte ownership `A : Fin M → Fin S → ℝ`. -/
def spineGate {M S : ℕ} (pi : Fin M → ℝ) (A : Fin M → Fin S → ℝ) (s : Fin S) : ℝ :=
  ∑ m : Fin M, pi m * A m s

/-- Sparse astrocyte-gated dendritic code `z_glia[s] = spineGate(s) * u[s]` in `ℝ^S`. -/
def sparseGlialCode {M S : ℕ} (pi : Fin M → ℝ) (A : Fin M → Fin S → ℝ)
    (u : Fin S → ℝ) (s : Fin S) : ℝ :=
  spineGate pi A s * u s

/-- Dynamic-spine cortical residual layer over `S` spines owned by `M` territories. -/
def dynamicSpineLayer
    {M S : ℕ}
    (norm : ℝ → ℝ)
    (alpha_res : ℝ)
    (route : ℝ → Fin M → ℝ)
    (A : Fin M → Fin S → ℝ)
    (u_fn : ℝ → Fin S → ℝ)
    (w_up : Fin S → ℝ)
    (h : ℝ) : ℝ :=
  let pi := route h
  norm (h + alpha_res * ∑ s : Fin S, sparseGlialCode pi A (u_fn h) s * w_up s)

/-- Recursive L-layer dynamic-spine deep forward pass (ZERO `targets` argument). -/
def deepDynamicForward
    {M S : ℕ}
    (norm : ℝ → ℝ) (alpha_res : ℝ)
    (routes : ℕ → ℝ → Fin M → ℝ)
    (owners : ℕ → Fin M → Fin S → ℝ)
    (u_fns : ℕ → ℝ → Fin S → ℝ)
    (w_ups : ℕ → Fin S → ℝ) : ℕ → ℝ → ℝ
  | 0, h => h
  | l + 1, h =>
    let h_prev := deepDynamicForward norm alpha_res routes owners u_fns w_ups l h
    dynamicSpineLayer norm alpha_res (routes l) (owners l) (u_fns l) (w_ups l) h_prev

def staticResidualBackbone (norm : ℝ → ℝ) : ℕ → ℝ → ℝ
  | 0, h => h
  | l + 1, h => norm (staticResidualBackbone norm l h)

def trainForward
    {M S : ℕ}
    (norm : ℝ → ℝ) (alpha_res : ℝ)
    (routes : ℕ → ℝ → Fin M → ℝ)
    (owners : ℕ → Fin M → Fin S → ℝ)
    (u_fns : ℕ → ℝ → Fin S → ℝ)
    (w_ups : ℕ → Fin S → ℝ)
    (L : ℕ) (x : ℝ) : ℝ :=
  deepDynamicForward norm alpha_res routes owners u_fns w_ups L x

def evalForward
    {M S : ℕ}
    (norm : ℝ → ℝ) (alpha_res : ℝ)
    (routes : ℕ → ℝ → Fin M → ℝ)
    (owners : ℕ → Fin M → Fin S → ℝ)
    (u_fns : ℕ → ℝ → Fin S → ℝ)
    (w_ups : ℕ → Fin S → ℝ)
    (L : ℕ) (x : ℝ) : ℝ :=
  deepDynamicForward norm alpha_res routes owners u_fns w_ups L x

/-- Theorem F1: Type-level identity `trainForward = evalForward` (`rfl`, zero target leakage). -/
theorem F1_train_eval_bit_exact_identity
    {M S : ℕ}
    (norm : ℝ → ℝ) (alpha_res : ℝ)
    (routes : ℕ → ℝ → Fin M → ℝ)
    (owners : ℕ → Fin M → Fin S → ℝ)
    (u_fns : ℕ → ℝ → Fin S → ℝ)
    (w_ups : ℕ → Fin S → ℝ)
    (L : ℕ) (x : ℝ) :
    trainForward norm alpha_res routes owners u_fns w_ups L x =
    evalForward norm alpha_res routes owners u_fns w_ups L x :=
  rfl

/-- Theorem F2: Depth-L zero-init static equivalence. -/
theorem F2_multilayer_zero_init_static_equiv
    {M S : ℕ}
    (norm : ℝ → ℝ) (alpha_res : ℝ)
    (routes : ℕ → ℝ → Fin M → ℝ)
    (owners : ℕ → Fin M → Fin S → ℝ)
    (u_fns : ℕ → ℝ → Fin S → ℝ)
    (w_ups : ℕ → Fin S → ℝ)
    (hZeroUp : ∀ l s, w_ups l s = 0)
    (x : ℝ) :
    ∀ L : ℕ,
      deepDynamicForward norm alpha_res routes owners u_fns w_ups L x =
      staticResidualBackbone norm L x
  | 0 => rfl
  | l + 1 => by
    simp only [deepDynamicForward, staticResidualBackbone, dynamicSpineLayer]
    have ih := F2_multilayer_zero_init_static_equiv norm alpha_res routes owners u_fns w_ups hZeroUp x l
    have hSumZero :
        ∑ s : Fin S,
          sparseGlialCode (routes l (deepDynamicForward norm alpha_res routes owners u_fns w_ups l x))
            (owners l) (u_fns l (deepDynamicForward norm alpha_res routes owners u_fns w_ups l x)) s *
          w_ups l s = 0 := by
      refine Finset.sum_eq_zero (fun s _ => ?_)
      rw [hZeroUp, mul_zero]
    rw [hSumZero, mul_zero, add_zero, ih]

/-- Theorem F3a: Disjoint routing -> exact zero overlap. -/
theorem F3a_disjoint_domain_routing_zero_overlap
    {M : ℕ} (piA piB : Fin M → ℝ)
    (hDisj : ∀ m : Fin M, piA m = 0 ∨ piB m = 0) :
    vecDot piA piB = 0 := by
  unfold vecDot
  refine Finset.sum_eq_zero (fun m _ => ?_)
  cases hDisj m with
  | inl hA => rw [hA, zero_mul]
  | inr hB => rw [hB, mul_zero]

/-- Theorem F3b: Soft routing tail `≤ eps` -> overlap `≤ 2 * eps`. -/
theorem F3b_soft_domain_routing_overlap_bound
    {M : ℕ} (piA piB : Fin M → ℝ) (eps : ℝ)
    (hA : ∀ m, 0 ≤ piA m) (hB : ∀ m, 0 ≤ piB m) (hEps : 0 ≤ eps)
    (hSep : ∀ m, piA m ≤ eps ∨ piB m ≤ eps)
    (hSumA : ∑ m : Fin M, piA m = 1) (hSumB : ∑ m : Fin M, piB m = 1) :
    vecDot piA piB ≤ 2 * eps := by
  unfold vecDot
  have hBound : ∑ m : Fin M, piA m * piB m ≤ ∑ m : Fin M, (eps * piB m + eps * piA m) := by
    refine Finset.sum_le_sum (fun m _ => ?_)
    have hmA := hA m
    have hmB := hB m
    cases hSep m with
    | inl h1 => nlinarith
    | inr h2 => nlinarith
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hSumB, hSumA] at hBound
  linarith

-- ============================================================================
-- Theorems F5–F8: Dynamic Spine Pool Conservation, Continuity & Orthogonality
-- ============================================================================

def dynamicRank {M S : ℕ} (A : Fin M → Fin S → ℝ) (m : Fin M) : ℝ :=
  ∑ s : Fin S, A m s

def totalAllocatedSpines {M S : ℕ} (A : Fin M → Fin S → ℝ) : ℝ :=
  ∑ m : Fin M, dynamicRank A m

def freeSpineIndicator {M S : ℕ} (A : Fin M → Fin S → ℝ) (s : Fin S) : ℝ :=
  1 - ∑ m : Fin M, A m s

def totalFreeSpines {M S : ℕ} (A : Fin M → Fin S → ℝ) : ℝ :=
  ∑ s : Fin S, freeSpineIndicator A s

/-- Theorem F5: Exact spine conservation law `∑_m r_m(t) + r_free(t) = S` on Mathlib `ℝ`. -/
theorem F5_dynamic_spine_conservation_law {M S : ℕ} (A : Fin M → Fin S → ℝ) :
    totalAllocatedSpines A + totalFreeSpines A = (S : ℝ) := by
  unfold totalAllocatedSpines totalFreeSpines dynamicRank freeSpineIndicator
  rw [Finset.sum_comm, ← Finset.sum_add_distrib]
  have hPoint : ∀ s : Fin S, (∑ m : Fin M, A m s) + (1 - ∑ m : Fin M, A m s) = 1 := by
    intro s; ring
  simp_rw [hPoint, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]

/-- Theorem F6: Zero-init synaptogenesis continuity (claiming a free spine with `w_up = 0`). -/
theorem F6_zero_init_synaptogenesis_continuity
    {M S : ℕ} (pi : Fin M → ℝ) (A A' : Fin M → Fin S → ℝ)
    (u w_up : Fin S → ℝ) (s_new : Fin S)
    (hSameOther : ∀ m s, s ≠ s_new → A' m s = A m s)
    (hZeroUpNew : w_up s_new = 0) :
    ∑ s : Fin S, sparseGlialCode pi A' u s * w_up s =
    ∑ s : Fin S, sparseGlialCode pi A u s * w_up s := by
  refine Finset.sum_congr rfl (fun s _ => ?_)
  by_cases hs : s = s_new
  · subst hs; rw [hZeroUpNew, mul_zero, mul_zero]
  · unfold sparseGlialCode spineGate
    have hGate : ∑ m : Fin M, pi m * A' m s = ∑ m : Fin M, pi m * A m s :=
      Finset.sum_congr rfl (fun m _ => by rw [hSameOther m s hs])
    rw [hGate]

/-- Theorem F7: Strict free-spine silence (zero filopodia leakage across tasks). -/
theorem F7_strict_free_spine_silence
    {M S : ℕ} (pi : Fin M → ℝ) (A : Fin M → Fin S → ℝ) (u : Fin S → ℝ) (s : Fin S)
    (hFree : ∀ m : Fin M, A m s = 0) :
    spineGate pi A s = 0 ∧ sparseGlialCode pi A u s = 0 := by
  have hGate : spineGate pi A s = 0 := by
    unfold spineGate
    exact Finset.sum_eq_zero (fun m _ => by rw [hFree m, mul_zero])
  exact ⟨hGate, by unfold sparseGlialCode; rw [hGate, zero_mul]⟩

/-- Theorem F8: Disjoint territories + non-overlapping `A` -> exact orthogonal sparse glial codes. -/
theorem F8_disjoint_territories_orthogonal_sparse_glial_code
    {M S : ℕ} (piA piB : Fin M → ℝ) (A : Fin M → Fin S → ℝ) (uA uB : Fin S → ℝ)
    (hNonOverlap : ∀ s : Fin S, ∀ m1 m2 : Fin M, m1 ≠ m2 → A m1 s = 0 ∨ A m2 s = 0)
    (hDisj : ∀ m : Fin M, piA m = 0 ∨ piB m = 0) :
    vecDot (sparseGlialCode piA A uA) (sparseGlialCode piB A uB) = 0 := by
  unfold vecDot sparseGlialCode
  refine Finset.sum_eq_zero (fun s _ => ?_)
  have hGateProd : spineGate piA A s * spineGate piB A s = 0 := by
    unfold spineGate
    rw [Finset.sum_mul]
    refine Finset.sum_eq_zero (fun m1 _ => ?_)
    rw [Finset.mul_sum]
    refine Finset.sum_eq_zero (fun m2 _ => ?_)
    by_cases hm : m1 = m2
    · subst hm
      cases hDisj m1 with
      | inl hA => rw [hA]; ring
      | inr hB => rw [hB]; ring
    · cases hNonOverlap s m1 m2 hm with
      | inl hA1 => rw [hA1]; ring
      | inr hA2 => rw [hA2]; ring
  calc
    spineGate piA A s * uA s * (spineGate piB A s * uB s)
        = (spineGate piA A s * spineGate piB A s) * (uA s * uB s) := by ring
    _ = 0 := by rw [hGateProd, zero_mul]

-- ============================================================================
-- Theorems F4 & F9: Parameter Parity, Sparse Compute & Combinatorial Pathways
-- ============================================================================

theorem F4a_spine_pool_parameter_parity (S d : ℕ) (hEq : S = d) :
    2 * S * d = 2 * d * d := by rw [hEq]

theorem F4b_sparse_active_spines_strictly_less_than_dense
    (S_act d : ℕ) (hd : 0 < d) (hSparse : S_act < d) :
    2 * S_act * d < 2 * d * d := by
  nlinarith

theorem F9_inter_laminar_combinatorial_pathway_expansion
    (M1 M2 : ℕ) (h1 : 2 ≤ M1) (h2 : 2 ≤ M2) :
    M1 + M2 - 1 < M1 * M2 := by
  have hLe : M1 + M2 ≤ M1 * M2 := by nlinarith
  omega

end MGDAN
