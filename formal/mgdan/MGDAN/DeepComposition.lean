/-
MGDAN.DeepComposition (Phase 2 Lean-First Derivation on Official Mathlib `ℝ`):
Closes Roadmap Gap `G4` (L-layer Lipschitz + soft-overlap drift compounding) AND formalizes
Territory-Local Block-Diagonal Astrocytic Associative Memory (0 sorry, 0 custom axioms):

1. `DC1a_multilayer_drift_recursion_monotone`: Monotonicity of the recursive L-layer
   perturbation bound `ε_{l+1} = K_l · ε_l + δ_l`.
2. `DC1b_uniform_lipschitz_deep_drift_closed_bound`: Closed-form L-layer compounding bound
   `ε_L ≤ K^L · ε_0 + δ · ∑_{j<L} K^j` for arbitrary depth `L`.
3. `DC2_locked_deep_pathway_zero_drift`: When input is anchored (`ε_0 = 0`) and every active
   layer along the pathway is metabolically locked (`δ_l = 0`), deep output drift is
   IDENTICALLY `0` at arbitrary depth `L`.
4. `DC3_block_diagonal_territory_associative_guarantees`: Formalizes Territory-Local
   Block-Diagonal Associative Memory (`M` independent `[r, r]` Gram blocks):
   - (a) Decoupled per-territory global optimality (zero cross-territory eigenvalue inversion).
   - (b) Exact per-territory streaming = batch consolidation equivalence.
   - (c) Strict `M`-fold Gram memory reduction: `M · r^2 < (M · r)^2` for `M ≥ 2, r ≥ 1`.
-/

import MGDAN.Basic
import MGDAN.Primitives
import MGDAN.MemoryGeometry

namespace MGDAN

-- ============================================================================
-- Section 1: L-Layer Lipschitz & Soft-Overlap Drift Compounding (Gap `G4`)
-- ============================================================================

/-- Recursive L-layer representation drift bound `ε_{l+1} = K_l · ε_l + δ_l`. -/
def deepDriftBound : List (ℝ × ℝ) → ℝ → ℝ
  | [], eps0 => eps0
  | (K, delta) :: rest, eps0 => deepDriftBound rest (K * eps0 + delta)

/-- Geometric series `∑_{j=0}^{n-1} K^j` defined recursively. -/
def geomSum (K : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => 1 + K * geomSum K n

/--
Theorem DC1a (`multilayer_drift_recursion_monotone`):
For any list of layers with nonnegative Lipschitz constants `K_l ≥ 0`, `deepDriftBound` is
monotone in the initial representation drift `ε_0`.
-/
theorem DC1a_multilayer_drift_recursion_monotone :
    ∀ (layers : List (ℝ × ℝ)) (eps0 eps0' : ℝ),
      (∀ p ∈ layers, 0 ≤ p.1) →
      eps0 ≤ eps0' →
      deepDriftBound layers eps0 ≤ deepDriftBound layers eps0'
  | [], _, _, _, hLe => hLe
  | (K, delta) :: rest, eps0, eps0', hAll, hLe => by
    simp only [deepDriftBound]
    have hK : 0 ≤ K := hAll (K, delta) (List.Mem.head rest)
    have hTail : ∀ p ∈ rest, 0 ≤ p.1 := fun p hp => hAll p (List.Mem.tail _ hp)
    have hStep : K * eps0 + delta ≤ K * eps0' + delta := by nlinarith
    exact DC1a_multilayer_drift_recursion_monotone rest (K * eps0 + delta) (K * eps0' + delta) hTail hStep

/--
Theorem DC1b (`uniform_lipschitz_deep_drift_closed_bound` — Closes Gap `G4`):
If every layer `(K_l, δ_l)` in an arbitrary-depth network satisfies `0 ≤ K_l ≤ K` and
`0 ≤ δ_l ≤ δ` (with `0 ≤ K, 0 ≤ ε_0`), then the compounded L-layer output drift obeys:
  `deepDriftBound layers eps0 ≤ K^L · eps0 + δ · geomSum K L`.
-/
theorem DC1b_uniform_lipschitz_deep_drift_closed_bound
    (K delta : ℝ) (hK : 0 ≤ K) (hDelta : 0 ≤ delta) :
    ∀ (layers : List (ℝ × ℝ)) (eps0 : ℝ),
      0 ≤ eps0 →
      (∀ p ∈ layers, 0 ≤ p.1 ∧ p.1 ≤ K ∧ 0 ≤ p.2 ∧ p.2 ≤ delta) →
      deepDriftBound layers eps0 ≤ K ^ layers.length * eps0 + delta * geomSum K layers.length
  | [], eps0, _, _ => by
    simp [deepDriftBound, geomSum]
  | (K_l, d_l) :: rest, eps0, hEps0, hAll => by
    simp only [deepDriftBound, List.length_cons]
    have hHead := hAll (K_l, d_l) (List.Mem.head rest)
    have hTail : ∀ p ∈ rest, 0 ≤ p.1 ∧ p.1 ≤ K ∧ 0 ≤ p.2 ∧ p.2 ≤ delta :=
      fun p hp => hAll p (List.Mem.tail _ hp)
    have hNextNonneg : 0 ≤ K_l * eps0 + d_l := by nlinarith
    have ih := DC1b_uniform_lipschitz_deep_drift_closed_bound K delta hK hDelta
      rest (K_l * eps0 + d_l) hNextNonneg hTail
    have hStepLe : K_l * eps0 + d_l ≤ K * eps0 + delta := by nlinarith
    have hPowNonneg : 0 ≤ K ^ rest.length := pow_nonneg hK _
    have hGeom : K ^ rest.length * (K * eps0 + delta) + delta * geomSum K rest.length =
        K ^ (rest.length + 1) * eps0 + delta * geomSum K (rest.length + 1) := by
      have hGeomShift : ∀ n : ℕ, K ^ n + geomSum K n = geomSum K (n + 1) := by
        intro n
        induction n with
        | zero => simp [geomSum]
        | succ m ihm =>
          simp only [geomSum, pow_succ] at ihm ⊢
          nlinarith
      have hG := hGeomShift rest.length
      rw [pow_succ]
      nlinarith
    nlinarith

/--
Theorem DC2 (`locked_deep_pathway_zero_drift`):
When input drift is zero (`ε_0 = 0`) and every active layer along the pathway is metabolically
locked (`δ_l = 0`), the L-layer compounded drift is IDENTICALLY `0` at arbitrary depth `L`.
-/
theorem DC2_locked_deep_pathway_zero_drift :
    ∀ (layers : List (ℝ × ℝ)),
      (∀ p ∈ layers, p.2 = 0) →
      deepDriftBound layers 0 = 0
  | [], _ => rfl
  | (K, delta) :: rest, hAll => by
    have hHead : delta = 0 := hAll (K, delta) (List.Mem.head rest)
    have hTail : ∀ p ∈ rest, p.2 = 0 := fun p hp => hAll p (List.Mem.tail _ hp)
    simp only [deepDriftBound, hHead, mul_zero, add_zero]
    exact DC2_locked_deep_pathway_zero_drift rest hTail

-- ============================================================================
-- Section 2: Territory-Local Block-Diagonal Associative Memory (`DC3`)
-- ============================================================================

/-- Decoupled per-territory normal equation across all `M` non-overlapping astrocyte domains. -/
def blockDiagNormalEq {M N r : ℕ}
    (z : Fin M → Fin N → Fin r → ℝ) (y : Fin N → ℝ)
    (lam : Fin M → ℝ) (W : Fin M → Fin r → ℝ) : Prop :=
  ∀ m : Fin M, satisfiesAssociativeNormalEq (z m) y (lam m) (W m)

/-- Total block-diagonal ridge loss summed across all `M` independent astrocyte territories. -/
def blockDiagLoss {M N r : ℕ}
    (z : Fin M → Fin N → Fin r → ℝ) (y : Fin N → ℝ)
    (lam : Fin M → ℝ) (W : Fin M → Fin r → ℝ) : ℝ :=
  ∑ m : Fin M, ridgeSquaredLoss (z m) y (lam m) (W m)

/--
Theorem DC3 (`block_diagonal_territory_associative_guarantees`):
For `M` non-overlapping astrocyte territories each maintaining its OWN local `[r, r]` Gram
matrix `(G_m, M_m)`:
1. **Decoupled Global Optimality:** Solving each territory's independent normal equation
   `(G_m + λ_m I) w_m* = m_m` yields the global minimizer of `blockDiagLoss` with ZERO
   cross-territory eigenvalue inversion.
2. **Exact Per-Territory Streaming = Batch Consolidation:** Online mini-batch Hebbian
   accumulation matches full-task consolidation bit-identically on every territory `m`.
3. **Strict `M`-Fold Memory Reduction:** For `M ≥ 2` and `r ≥ 1`, total block-diagonal Gram
   entries `M · r^2` are strictly smaller than global dense `(M · r)^2`.
-/
theorem DC3_block_diagonal_territory_associative_guarantees
    {M N N1 N2 r : ℕ}
    (hM : 2 ≤ M) (hR : 1 ≤ r)
    (z : Fin M → Fin N → Fin r → ℝ) (y : Fin N → ℝ)
    (lam : Fin M → ℝ) (WStar : Fin M → Fin r → ℝ)
    (hLam : ∀ m : Fin M, 0 < lam m)
    (hNormEq : blockDiagNormalEq z y lam WStar)
    (z1 : Fin M → Fin N1 → Fin r → ℝ) (y1 : Fin N1 → ℝ)
    (z2 : Fin M → Fin N2 → Fin r → ℝ) (y2 : Fin N2 → ℝ) :
    (∀ W : Fin M → Fin r → ℝ,
      blockDiagLoss z y lam WStar ≤ blockDiagLoss z y lam W) ∧
    (∀ (m : Fin M) (i j : Fin r),
      (∑ n : Fin N1 ⊕ Fin N2, Sum.elim (z1 m) (z2 m) n i * Sum.elim (z1 m) (z2 m) n j) =
        hebbianGram (z1 m) i j + hebbianGram (z2 m) i j ∧
      (∑ n : Fin N1 ⊕ Fin N2, Sum.elim (z1 m) (z2 m) n i * Sum.elim y1 y2 n) =
        hebbianTrace (z1 m) y1 i + hebbianTrace (z2 m) y2 i) ∧
    M * r ^ 2 < (M * r) ^ 2 := by
  refine ⟨?_, ?_, ?_⟩
  · intro W
    unfold blockDiagLoss
    refine Finset.sum_le_sum (fun m _ => ?_)
    exact (MG3a_associative_readout_unique_global_minimizer (z m) y (lam m) (WStar m) (hLam m) (hNormEq m)).2.1 (W m)
  · intro m i j
    exact MG3b_online_streaming_hebbian_equals_batch_consolidation (z1 m) y1 (z2 m) y2 i j
  · have hEq : (M * r) ^ 2 = M * (M * r ^ 2) := by ring
    have hPos : 0 < M * r ^ 2 := by nlinarith
    rw [hEq]
    nlinarith

end MGDAN
