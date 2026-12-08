/-
MGDAN.ForwardFlow (Layer 2 of 5): Dynamic-Spine Pool, Multi-Layer Sparse Glial Space,
Inter-Laminar Combinatorial Coupling & Type-Level No-Shortcut Guarantees.

Upgrades the static fixed-rank (`M * r = d`) formalization to the full Deep-Bio topology:
- F1: `trainForward = evalForward` by type-level construction (`rfl`, ZERO `targets` argument).
- F2: Depth-L zero-init static equivalence (Drop-In Track 2 zero-perturbation start).
- F3: Disjoint & soft territory routing overlap bounds.
- F4: Spine-pool parameter parity (`2 * S * d = 2 * d * d`) & sparse active compute bound.
- F5: Dynamic Spine Pool Conservation Law (`sum_m r_m(t) + r_free(t) = S`, NO fixed `r = 16`!).
- F6: Zero-Init Synaptogenesis Continuity (claiming a free spine with `W_up = 0` causes 0 output jump).
- F7: Strict Free-Spine Silence (`spine_gate = pi @ A_owner` -> 0 free-filopodia leakage across tasks).
- F8: Multi-Layer Sparse Glial Orthogonality (disjoint territories + non-overlapping `A` -> 0 inner product!).
- F9: Inter-Laminar Combinatorial Pathways (`M1 * M2 > M1 + M2 - 1` for `M1, M2 >= 2`).
-/

import MGDAN.Basic
import MGDAN.Primitives

namespace MGDAN

section ForwardFlow

variable {R : Type} [OS : OrderedScalar R]

local notation "𝟘" => OS.zero
local notation "𝟙" => OS.one
local infixl:65 " ⊞ " => OS.add
local infixl:65 " ⊟ " => OS.sub
local infixl:70 " ⊠ " => OS.mul
local infix:50 " ≼ " => OS.le

-- ============================================================================
-- Helper: Double Finite Sum Commutativity (`sum_m sum_s f m s = sum_s sum_m f m s`)
-- ============================================================================

theorem finSum_swap : ∀ {M S : Nat} (f : Fin M → Fin S → R),
    finSum (fun m => finSum (fun s => f m s)) =
    finSum (fun s => finSum (fun m => f m s))
  | 0, _, _ => (finSum_zero).symm
  | m + 1, S, f => by
    simp only [finSum]
    rw [finSum_swap (fun i s => f i.succ s), ← finSum_add]

-- ============================================================================
-- Core Forward Operators (Zero `targets` in Type Signature!)
-- ============================================================================

/-- Spine gate computed strictly from astrocyte ownership `A : Fin M → Fin S → R` (ZERO free_mask leak!). -/
def spineGate {M S : Nat} (pi : Fin M → R) (A : Fin M → Fin S → R) (s : Fin S) : R :=
  finSum (fun m => pi m ⊠ A m s)

/-- Sparse astrocyte-gated dendritic code `z_glia[s] = spineGate(s) * u[s]` in `R^S`. -/
def sparseGlialCode {M S : Nat} (pi : Fin M → R) (A : Fin M → Fin S → R) (u : Fin S → R) (s : Fin S) : R :=
  spineGate pi A s ⊠ u s

/-- Dynamic-spine cortical residual layer over `S` spines owned by `M` astrocyte territories. -/
def dynamicSpineLayer
    {M S : Nat}
    (norm : R → R)
    (alpha_res : R)
    (route : R → Fin M → R)
    (A : Fin M → Fin S → R)
    (u_fn : R → Fin S → R)
    (w_up : Fin S → R)
    (h : R) : R :=
  let pi := route h
  norm (h ⊞ (alpha_res ⊠ finSum (fun s => sparseGlialCode pi A (u_fn h) s ⊠ w_up s)))

/-- Recursive L-layer dynamic-spine deep forward pass (ZERO `targets` argument in type signature!). -/
def deepDynamicForward
    {M S : Nat}
    (norm : R → R)
    (alpha_res : R)
    (routes : Nat → R → Fin M → R)
    (owners : Nat → Fin M → Fin S → R)
    (u_fns : Nat → R → Fin S → R)
    (w_ups : Nat → Fin S → R) : Nat → R → R
  | 0, h => h
  | l + 1, h =>
    let h_prev := deepDynamicForward norm alpha_res routes owners u_fns w_ups l h
    dynamicSpineLayer norm alpha_res (routes l) (owners l) (u_fns l) (w_ups l) h_prev

/-- Recursive L-layer static backbone (exact residual identity + norm when `W_up = 0`). -/
def staticResidualBackbone (norm : R → R) : Nat → R → R
  | 0, h => h
  | l + 1, h => norm (staticResidualBackbone norm l h)

def trainForward
    {M S : Nat}
    (norm : R → R) (alpha_res : R)
    (routes : Nat → R → Fin M → R)
    (owners : Nat → Fin M → Fin S → R)
    (u_fns : Nat → R → Fin S → R)
    (w_ups : Nat → Fin S → R)
    (L : Nat) (x : R) : R :=
  deepDynamicForward norm alpha_res routes owners u_fns w_ups L x

def evalForward
    {M S : Nat}
    (norm : R → R) (alpha_res : R)
    (routes : Nat → R → Fin M → R)
    (owners : Nat → Fin M → Fin S → R)
    (u_fns : Nat → R → Fin S → R)
    (w_ups : Nat → Fin S → R)
    (L : Nat) (x : R) : R :=
  deepDynamicForward norm alpha_res routes owners u_fns w_ups L x

/--
Theorem F1 (`train_eval_bit_exact_identity`):
Because `deepDynamicForward` takes NO `targets` argument at the type level, training and
evaluation forward passes are bit-identical (`rfl`), ruling out train-eval shortcuts.
-/
theorem F1_train_eval_bit_exact_identity
    {M S : Nat}
    (norm : R → R) (alpha_res : R)
    (routes : Nat → R → Fin M → R)
    (owners : Nat → Fin M → Fin S → R)
    (u_fns : Nat → R → Fin S → R)
    (w_ups : Nat → Fin S → R)
    (L : Nat) (x : R) :
    trainForward norm alpha_res routes owners u_fns w_ups L x =
    evalForward norm alpha_res routes owners u_fns w_ups L x :=
  rfl

/--
Theorem F2 (`multilayer_zero_init_static_equiv`):
By induction on depth `L`, when outgoing spine weights are zero-initialized (`w_ups l s = 0`),
the L-layer dynamic-spine network recovers the exact static residual backbone at arbitrary depth `L`.
-/
theorem F2_multilayer_zero_init_static_equiv
    {M S : Nat}
    (norm : R → R) (alpha_res : R)
    (routes : Nat → R → Fin M → R)
    (owners : Nat → Fin M → Fin S → R)
    (u_fns : Nat → R → Fin S → R)
    (w_ups : Nat → Fin S → R)
    (hZeroUp : ∀ l s, w_ups l s = 𝟘)
    (x : R) :
    ∀ L : Nat,
      deepDynamicForward norm alpha_res routes owners u_fns w_ups L x =
      staticResidualBackbone norm L x
  | 0 => rfl
  | l + 1 => by
    simp only [deepDynamicForward, staticResidualBackbone, dynamicSpineLayer]
    have ih := F2_multilayer_zero_init_static_equiv norm alpha_res routes owners u_fns w_ups hZeroUp x l
    have hSumZero :
        finSum (fun s =>
          sparseGlialCode (routes l (deepDynamicForward norm alpha_res routes owners u_fns w_ups l x))
            (owners l) (u_fns l (deepDynamicForward norm alpha_res routes owners u_fns w_ups l x)) s ⊠
          w_ups l s) = 𝟘 := by
      apply finSum_eq_zero_of_all_zero
      intro s
      rw [hZeroUp, OS.mul_zero]
    rw [hSumZero, OS.mul_zero, OS.add_zero, ih]

/-- Theorem F3a (`disjoint_domain_routing_zero_overlap`): Disjoint routing -> 0 overlap. -/
theorem F3a_disjoint_domain_routing_zero_overlap
    {M : Nat} (piA piB : Fin M → R)
    (hDisj : ∀ m : Fin M, piA m = 𝟘 ∨ piB m = 𝟘) :
    finSum (fun m => piA m ⊠ piB m) = 𝟘 := by
  apply finSum_eq_zero_of_all_zero
  intro m
  cases hDisj m with
  | inl hA => rw [hA, OS.zero_mul]
  | inr hB => rw [hB, OS.mul_zero]

/-- Theorem F3b (`soft_domain_routing_overlap_bound`): Soft tail `<= eps` -> overlap `<= 2 * eps`. -/
theorem F3b_soft_domain_routing_overlap_bound
    {M : Nat} (piA piB : Fin M → R) (eps : R)
    (hA : ∀ m, 𝟘 ≼ piA m) (hB : ∀ m, 𝟘 ≼ piB m) (hEps : 𝟘 ≼ eps)
    (hSep : ∀ m, piA m ≼ eps ∨ piB m ≼ eps)
    (hSumA : finSum piA = 𝟙) (hSumB : finSum piB = 𝟙) :
    finSum (fun m => piA m ⊠ piB m) ≼ eps ⊞ eps := by
  have hBound : finSum (fun m => piA m ⊠ piB m) ≼ (eps ⊠ finSum piB) ⊞ (eps ⊠ finSum piA) := by
    rw [finSum_mul_left, finSum_mul_left, ← finSum_add]
    apply finSum_le_finSum
    intro m
    cases hSep m with
    | inl hAm =>
      have h1 : piA m ⊠ piB m ≼ eps ⊠ piB m := OS.mul_le_mul_of_nonneg_right hAm (hB m)
      have h2 : 𝟘 ≼ eps ⊠ piA m := mul_nonneg hEps (hA m)
      exact OS.le_trans h1 (le_add_of_nonneg_right h2)
    | inr hBm =>
      have h1 : piA m ⊠ piB m ≼ eps ⊠ piA m := by
        rw [OS.mul_comm (piA m) (piB m)]
        exact OS.mul_le_mul_of_nonneg_right hBm (hA m)
      have h2 : 𝟘 ≼ eps ⊠ piB m := mul_nonneg hEps (hB m)
      exact OS.le_trans h1 (le_add_of_nonneg_left h2)
  rw [hSumA, hSumB, OS.mul_one] at hBound
  exact hBound

-- ============================================================================
-- Theorems F5–F8: Dynamic Spine Pool Conservation, Continuity & Orthogonality
-- ============================================================================

/-- Dynamic effective rank `r_m(t) = sum_s A[m, s]` of astrocyte territory `m`. -/
def dynamicRank {M S : Nat} (A : Fin M → Fin S → R) (m : Fin M) : R :=
  finSum (fun s => A m s)

/-- Total allocated spines across all `M` territories: `sum_m r_m(t)`. -/
def totalAllocatedSpines {M S : Nat} (A : Fin M → Fin S → R) : R :=
  finSum (fun m => dynamicRank A m)

/-- Unallocated free-pool indicator for spine `s`: `1 - sum_m A[m, s]`. -/
def freeSpineIndicator {M S : Nat} (A : Fin M → Fin S → R) (s : Fin S) : R :=
  𝟙 ⊟ finSum (fun m => A m s)

/-- Total unallocated spines in the free cortical pool: `r_free(t) = sum_s (1 - sum_m A[m, s])`. -/
def totalFreeSpines {M S : Nat} (A : Fin M → Fin S → R) : R :=
  finSum (fun s => freeSpineIndicator A s)

/--
Theorem F5 (`dynamic_spine_conservation_law`):
For ANY dynamic astrocyte ownership matrix `A : Fin M → Fin S → R`, the sum of all territories'
dynamic ranks `sum_m r_m(t)` plus the free pool `r_free(t)` equals the total pool capacity
`sum_{s : Fin S} 1` (`= S`) IDENTICALLY!
-/
theorem F5_dynamic_spine_conservation_law {M S : Nat} (A : Fin M → Fin S → R) :
    totalAllocatedSpines A ⊞ totalFreeSpines A = finSum (fun _ : Fin S => (𝟙 : R)) := by
  unfold totalAllocatedSpines totalFreeSpines dynamicRank freeSpineIndicator
  rw [finSum_swap A, ← finSum_add]
  have hPoint : ∀ s : Fin S, finSum (fun m => A m s) ⊞ (𝟙 ⊟ finSum (fun m => A m s)) = 𝟙 := by
    intro s
    rw [OS.add_comm, OS.sub_add_cancel]
  have hEq : (fun s : Fin S => finSum (fun m => A m s) ⊞ (𝟙 ⊟ finSum (fun m => A m s))) =
             (fun _ : Fin S => (𝟙 : R)) := funext hPoint
  rw [hEq]

/--
Theorem F6 (`zero_init_synaptogenesis_continuity`):
When a demanding territory claims a free spine `s*` whose outgoing weight is zero-initialized
(`w_up s* = 0`), changing ownership `A → A'` ONLY at spine `s*` produces ZERO discontinuous
jump in the layer's forward output!
-/
theorem F6_zero_init_synaptogenesis_continuity
    {M S : Nat} (pi : Fin M → R) (A A' : Fin M → Fin S → R)
    (u w_up : Fin S → R) (s_new : Fin S)
    (hSameOther : ∀ m s, s ≠ s_new → A' m s = A m s)
    (hZeroUpNew : w_up s_new = 𝟘) :
    finSum (fun s => sparseGlialCode pi A' u s ⊠ w_up s) =
    finSum (fun s => sparseGlialCode pi A u s ⊠ w_up s) := by
  have hPoint : ∀ s : Fin S,
      sparseGlialCode pi A' u s ⊠ w_up s = sparseGlialCode pi A u s ⊠ w_up s := by
    intro s
    by_cases hs : s = s_new
    · subst hs
      rw [hZeroUpNew, OS.mul_zero, OS.mul_zero]
    · unfold sparseGlialCode spineGate
      have hFun : (fun m => pi m ⊠ A' m s) = (fun m => pi m ⊠ A m s) := by
        funext m
        rw [hSameOther m s hs]
      rw [hFun]
  have hEq : (fun s => sparseGlialCode pi A' u s ⊠ w_up s) =
             (fun s => sparseGlialCode pi A u s ⊠ w_up s) := funext hPoint
  rw [hEq]

/--
Theorem F7 (`strict_free_spine_silence`):
For any unallocated free-pool spine `s` (`∀ m, A m s = 0`), BOTH its `spineGate` AND its
sparse glial readout coordinate `z_glia[s]` are IDENTICALLY `0` — mathematically ruling out
cross-task free-filopodia leakage!
-/
theorem F7_strict_free_spine_silence
    {M S : Nat} (pi : Fin M → R) (A : Fin M → Fin S → R) (u : Fin S → R) (s : Fin S)
    (hFree : ∀ m : Fin M, A m s = 𝟘) :
    spineGate pi A s = 𝟘 ∧ sparseGlialCode pi A u s = 𝟘 := by
  have hGate : spineGate pi A s = 𝟘 := by
    unfold spineGate
    apply finSum_eq_zero_of_all_zero
    intro m
    rw [hFree m, OS.mul_zero]
  constructor
  · exact hGate
  · unfold sparseGlialCode
    rw [hGate, OS.zero_mul]

/--
Theorem F8 (`disjoint_territories_orthogonal_sparse_glial_code`):
Under non-overlapping astrocyte spine ownership (each spine `s` belongs to at most one
territory: `∀ m1 m2, m1 ≠ m2 → A m1 s = 0 ∨ A m2 s = 0`), if two tasks activate disjoint
subsets of territories (`∀ m, piA m = 0 ∨ piB m = 0`), then their sparse glial readout
vectors `z_glia_A, z_glia_B ∈ R^S` are STRICTLY ORTHOGONAL (`sum_s z_A[s] * z_B[s] = 0`)!
-/
theorem F8_disjoint_territories_orthogonal_sparse_glial_code
    {M S : Nat} (piA piB : Fin M → R) (A : Fin M → Fin S → R) (uA uB : Fin S → R)
    (hNonOverlap : ∀ s : Fin S, ∀ m1 m2 : Fin M, m1 ≠ m2 → A m1 s = 𝟘 ∨ A m2 s = 𝟘)
    (hDisj : ∀ m : Fin M, piA m = 𝟘 ∨ piB m = 𝟘) :
    finSum (fun s => sparseGlialCode piA A uA s ⊠ sparseGlialCode piB A uB s) = 𝟘 := by
  apply finSum_eq_zero_of_all_zero
  intro s
  -- Prove spineGate piA A s = 0 ∨ spineGate piB A s = 0 via product = 0? Direct proof by cases:
  -- Either every m has A m s = 0, OR there exists a unique owner m* with A m s = 0 for m ≠ m*!
  unfold sparseGlialCode
  have hGateProd : spineGate piA A s ⊠ spineGate piB A s = 𝟘 := by
    unfold spineGate
    rw [finSum_mul_right]
    apply finSum_eq_zero_of_all_zero
    intro m1
    rw [finSum_mul_left]
    apply finSum_eq_zero_of_all_zero
    intro m2
    by_cases hm : m1 = m2
    · subst hm
      cases hDisj m1 with
      | inl hA => rw [hA, OS.zero_mul, OS.zero_mul]
      | inr hB => rw [hB, OS.zero_mul, OS.mul_zero]
    · cases hNonOverlap s m1 m2 hm with
      | inl hA1 => rw [hA1, OS.mul_zero, OS.zero_mul]
      | inr hA2 => rw [hA2, OS.mul_zero, OS.mul_zero]
  calc
    (spineGate piA A s ⊠ uA s) ⊠ (spineGate piB A s ⊠ uB s)
        = (spineGate piA A s ⊠ spineGate piB A s) ⊠ (uA s ⊠ uB s) := by
          rw [OS.mul_assoc, ← OS.mul_assoc (uA s), OS.mul_comm (uA s) (spineGate piB A s),
              OS.mul_assoc (spineGate piB A s), ← OS.mul_assoc]
    _ = 𝟘 := by rw [hGateProd, OS.zero_mul]

end ForwardFlow

-- ============================================================================
-- Theorems F4 & F9: Parameter Parity, Sparse Compute & Combinatorial Pathways (Nat)
-- ============================================================================

/-- Theorem F4a (`spine_pool_parameter_parity`): When `S = d`, pool weights `2 * S * d = 2 * d * d`. -/
theorem F4a_spine_pool_parameter_parity (S d : Nat) (hEq : S = d) :
    2 * S * d = 2 * d * d := by
  rw [hEq]

/-- Theorem F4b (`sparse_active_spines_strictly_less_than_dense`): Active spines `S_act < d` -> FLOPs `< 2*d*d`. -/
theorem F4b_sparse_active_spines_strictly_less_than_dense
    (S_act d : Nat) (hd : 0 < d) (hSparse : S_act < d) :
    2 * S_act * d < 2 * d * d := by
  have h1 : 2 * S_act < 2 * d := Nat.mul_lt_mul_of_pos_left hSparse (by omega)
  exact Nat.mul_lt_mul_of_pos_right h1 hd

/--
Theorem F9 (`inter_laminar_combinatorial_pathway_expansion`):
For any two coupled cortical laminae with `M1 >= 2` and `M2 >= 2` astrocyte territories,
inter-laminar coupling yields `M1 * M2` pathways — strictly exceeding flat single-map silos
`M1 + M2 - 1` (and growing exponentially as `M^L` across depth `L`)!
-/
theorem F9_inter_laminar_combinatorial_pathway_expansion
    (M1 M2 : Nat) (h1 : 2 ≤ M1) (h2 : 2 ≤ M2) :
    M1 + M2 - 1 < M1 * M2 := by
  have hProd : (M1 - 1) * (M2 - 1) ≥ 1 := Nat.mul_pos (by omega) (by omega)
  have hExp : (M1 - 1) * (M2 - 1) + M1 + M2 - 1 = M1 * M2 := by
    have hM1 : M1 - 1 + 1 = M1 := by omega
    have hM2 : M2 - 1 + 1 = M2 := by omega
    have hA : (M1 - 1) * (M2 - 1) + (M2 - 1) = M1 * (M2 - 1) := by
      calc
        (M1 - 1) * (M2 - 1) + (M2 - 1) = (M1 - 1) * (M2 - 1) + 1 * (M2 - 1) := by rw [Nat.one_mul]
        _ = (M1 - 1 + 1) * (M2 - 1) := (Nat.add_mul _ _ _).symm
        _ = M1 * (M2 - 1) := by rw [hM1]
    have hB : M1 * (M2 - 1) + M1 = M1 * M2 := by
      calc
        M1 * (M2 - 1) + M1 = M1 * (M2 - 1) + M1 * 1 := by rw [Nat.mul_one]
        _ = M1 * (M2 - 1 + 1) := (Nat.mul_add _ _ _).symm
        _ = M1 * M2 := by rw [hM2]
    omega
  omega

end MGDAN