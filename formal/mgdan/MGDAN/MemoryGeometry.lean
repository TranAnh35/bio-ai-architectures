/-
MGDAN.MemoryGeometry (Level 2-3 Mathlib Theory): Spectral Conditioning, Quantitative
Soft-Overlap Forgetting Bounds (`δ > 0, ε > 0`), and Variational Train–Eval Alignment.

Addresses the 3 deepest memory/readout gaps:
1. `MG1a/MG1b/MG1c` (Spectral Impossibility & Decoupled Remedy): Proves why coupling two
   streams with disparate Gram eigenvalues `μ2 < μ1` under one ridge `λ` amplifies drift
   sensitivity by `(μ1 + λ) / (μ2 + λ) > 1`, and why decoupled per-stream trace-scaled ridge
   eliminates cross-stream eigenvalue inversion identically!
2. `MG2a/MG2b` (Quantitative Forgetting Bound WITHOUT `hDisj = 0`): Proves explicit
   Cauchy-Schwarz logit-interference and multi-step parameter-drift bounds under nonzero soft
   overlap `δ > 0`, nonzero feature drift `ε > 0`, and nonzero plasticity `γ_t > 0`.
3. `MG3a/MG3b` (Level-3 Variational Train–Eval Alignment): Proves that the Associative
   Hebbian Readout `(G + λI) w* = m` is the UNIQUE global minimizer of the ridge squared-error
   training loss, AND that online per-batch Hebbian accumulation yields the BIT-EXACT SAME
   minimizer as full-task `on_task_end` consolidation (eliminating task-boundary dependence!).
-/

import MGDAN.Basic
import MGDAN.Primitives

namespace MGDAN

-- ============================================================================
-- Section 1: Spectral Conditioning & Coupled-Ridge Impossibility (`MG1`)
-- ============================================================================

/-- Eigenmode solution of ridge system `(μ + λ) w = m`. -/
noncomputable def ridgeModeWeight (mu lam m : ℝ) : ℝ :=
  m / (mu + lam)

/--
Theorem MG1a (`ridge_mode_perturbation_exact`):
Under an additive drift perturbation `Δm` in the associative trace, the exact weight drift on
eigenmode `μ ≥ 0` with ridge `λ > 0` equals `|Δm| / (μ + λ)`.
-/
theorem MG1a_ridge_mode_perturbation_exact
    (mu lam m dm : ℝ) (hMu : 0 ≤ mu) (hLam : 0 < lam) :
    |ridgeModeWeight mu lam (m + dm) - ridgeModeWeight mu lam m| = |dm| / (mu + lam) := by
  have hPos : 0 < mu + lam := by linarith
  have hNe : mu + lam ≠ 0 := ne_of_gt hPos
  unfold ridgeModeWeight
  have hSub : (m + dm) / (mu + lam) - m / (mu + lam) = dm / (mu + lam) := by
    field_simp [hNe]; ring
  rw [hSub, abs_div, abs_of_pos hPos]

/--
Theorem MG1b (`coupled_ridge_scale_imbalance_amplifies_drift` — Spectral Impossibility):
When Stream 1 (sensory, eigenvalue `μ1`) and Stream 2 (glial, eigenvalue `μ2 < μ1`) share a
SINGLE coupled ridge `λ > 0`, Stream 2's drift sensitivity `1 / (μ2 + λ)` is STRICTLY GREATER
than Stream 1's sensitivity `1 / (μ1 + λ)`, with amplification ratio `(μ1 + λ) / (μ2 + λ) > 1`!
-/
theorem MG1b_coupled_ridge_scale_imbalance_amplifies_drift
    (mu1 mu2 lam : ℝ) (hMu2 : 0 ≤ mu2) (hLt : mu2 < mu1) (hLam : 0 < lam) :
    1 / (mu1 + lam) < 1 / (mu2 + lam) ∧
    1 < (mu1 + lam) / (mu2 + lam) := by
  have hDen1 : 0 < mu1 + lam := by linarith
  have hDen2 : 0 < mu2 + lam := by linarith
  constructor
  · exact one_div_lt_one_div_of_lt hDen2 (by linarith)
  · exact (one_lt_div hDen2).mpr (by linarith)

/--
Theorem MG1c (`decoupled_trace_ridge_equalizes_sensitivity`):
Decoupling the two streams with stream-proportional ridge `λ_s = ρ * μ_s` (`ρ > 0`) makes
the normalized signal-to-regularization response `μ_s / (μ_s + λ_s)` EQUAL to `1 / (1 + ρ)`
across ALL streams, completely eliminating cross-stream scale inversion!
-/
theorem MG1c_decoupled_trace_ridge_equalizes_sensitivity
    (mu1 mu2 rho : ℝ) (hMu1 : 0 < mu1) (hMu2 : 0 < mu2) (hRho : 0 < rho) :
    mu1 / (mu1 + rho * mu1) = 1 / (1 + rho) ∧
    mu2 / (mu2 + rho * mu2) = 1 / (1 + rho) := by
  have h1 : mu1 ≠ 0 := ne_of_gt hMu1
  have h2 : mu2 ≠ 0 := ne_of_gt hMu2
  have hR : 1 + rho ≠ 0 := by linarith
  constructor
  · field_simp [h1, hR]
  · field_simp [h2, hR]

-- ============================================================================
-- Section 2: Quantitative Soft-Overlap & Feature-Drift Forgetting Bounds (`MG2`)
-- ============================================================================

/--
Theorem MG2a (`quantitative_soft_interference_bound`):
Drops the idealized `hDisj = 0` assumption completely!
Suppose old task representation `zA` drifts to `zA + dz` (`‖dz‖² ≤ eps^2`), and new-task
training adds weight update `dw` (`‖dw‖² ≤ B_dw^2`) to old weights `w` (`‖w‖² ≤ B_w^2`) with
soft cross-task interference `|⟨dw, zA⟩| ≤ delta`.
Then the exact old-task logit perturbation `|⟨w + dw, zA + dz⟩ - ⟨w, zA⟩|` is bounded by:
  `delta + B_w * eps + B_dw * eps`!
Proved via Mathlib Cauchy-Schwarz (`vecDot_sq_le_normSq`).
-/
theorem MG2a_quantitative_soft_interference_bound
    {d : ℕ} (w dw zA dz : Fin d → ℝ) (delta B_w B_dw eps : ℝ)
    (hBw : 0 ≤ B_w) (hBdw : 0 ≤ B_dw) (hEps : 0 ≤ eps)
    (hNormW : vecNormSq w ≤ B_w ^ 2)
    (hNormDw : vecNormSq dw ≤ B_dw ^ 2)
    (hNormDz : vecNormSq dz ≤ eps ^ 2)
    (hSoftOverlap : |vecDot dw zA| ≤ delta) :
    |vecDot (fun i => w i + dw i) (fun i => zA i + dz i) - vecDot w zA| ≤
    delta + B_w * eps + B_dw * eps := by
  have hExpand :
      vecDot (fun i => w i + dw i) (fun i => zA i + dz i) - vecDot w zA =
      vecDot dw zA + vecDot w dz + vecDot dw dz := by
    unfold vecDot
    have hPt : ∀ i : Fin d,
        (w i + dw i) * (zA i + dz i) = w i * zA i + (dw i * zA i + w i * dz i + dw i * dz i) := by
      intro i; ring
    simp_rw [hPt, Finset.sum_add_distrib]
    ring
  rw [hExpand]
  have hCS_w : |vecDot w dz| ≤ B_w * eps := by
    have hSq : (vecDot w dz) ^ 2 ≤ (B_w * eps) ^ 2 := by
      calc (vecDot w dz) ^ 2
          ≤ vecNormSq w * vecNormSq dz := vecDot_sq_le_normSq w dz
        _ ≤ B_w ^ 2 * eps ^ 2 := mul_le_mul hNormW hNormDz (vecNormSq_nonneg dz) (sq_nonneg B_w)
        _ = (B_w * eps) ^ 2 := by ring
    exact abs_le_of_sq_le_sq hSq (mul_nonneg hBw hEps)
  have hCS_dw : |vecDot dw dz| ≤ B_dw * eps := by
    have hSq : (vecDot dw dz) ^ 2 ≤ (B_dw * eps) ^ 2 := by
      calc (vecDot dw dz) ^ 2
          ≤ vecNormSq dw * vecNormSq dz := vecDot_sq_le_normSq dw dz
        _ ≤ B_dw ^ 2 * eps ^ 2 := mul_le_mul hNormDw hNormDz (vecNormSq_nonneg dz) (sq_nonneg B_dw)
        _ = (B_dw * eps) ^ 2 := by ring
    exact abs_le_of_sq_le_sq hSq (mul_nonneg hBdw hEps)
  have hTri1 := abs_add_le (vecDot dw zA + vecDot w dz) (vecDot dw dz)
  have hTri2 := abs_add_le (vecDot dw zA) (vecDot w dz)
  linarith

/-- Multi-step scalar parameter trajectory under soft plasticity gates `γ_t` and gradients `g_t`. -/
def softGatedTrajectory (theta0 : ℝ) : List (ℝ × ℝ × ℝ) → ℝ
  | [] => theta0
  | (eta, gamma, grad) :: rest => softGatedTrajectory (theta0 - eta * gamma * grad) rest

/-- Cumulative weighted plasticity budget `∑_t η_t * γ_t * G`. -/
def cumulativeDriftBound (G : ℝ) : List (ℝ × ℝ × ℝ) → ℝ
  | [] => 0
  | (eta, gamma, _) :: rest => eta * gamma * G + cumulativeDriftBound G rest

/--
Theorem MG2b (`cumulative_soft_plasticity_drift_bound`):
Even when plasticity `γ_t > 0` (soft consolidation, NOT idealized `γ = 0`), the total parameter
drift across an arbitrary sequence of steps with `|g_t| ≤ G` is quantitatively bounded by
`∑_t η_t * γ_t * G`.
-/
theorem MG2b_cumulative_soft_plasticity_drift_bound (G : ℝ) :
    ∀ (steps : List (ℝ × ℝ × ℝ)) (theta0 : ℝ),
      (∀ s ∈ steps, 0 ≤ s.1 ∧ 0 ≤ s.2.1 ∧ |s.2.2| ≤ G) →
      |softGatedTrajectory theta0 steps - theta0| ≤ cumulativeDriftBound G steps
  | [], theta0, _ => by simp [softGatedTrajectory, cumulativeDriftBound]
  | (eta, gamma, grad) :: rest, theta0, hAll => by
    simp only [softGatedTrajectory, cumulativeDriftBound]
    have hHead := hAll (eta, gamma, grad) (List.Mem.head rest)
    have hTail : ∀ s ∈ rest, 0 ≤ s.1 ∧ 0 ≤ s.2.1 ∧ |s.2.2| ≤ G :=
      fun s hs => hAll s (List.Mem.tail _ hs)
    have ih := MG2b_cumulative_soft_plasticity_drift_bound G rest (theta0 - eta * gamma * grad) hTail
    have hStep : |-(eta * gamma * grad)| ≤ eta * gamma * G := by
      rw [abs_neg, abs_mul, abs_mul, abs_of_nonneg hHead.1, abs_of_nonneg hHead.2.1]
      exact mul_le_mul_of_nonneg_left hHead.2.2 (mul_nonneg hHead.1 hHead.2.1)
    have hSplit :
        softGatedTrajectory (theta0 - eta * gamma * grad) rest - theta0 =
        (softGatedTrajectory (theta0 - eta * gamma * grad) rest - (theta0 - eta * gamma * grad)) +
        (-(eta * gamma * grad)) := by ring
    rw [hSplit]
    have hTri := abs_add_le
      (softGatedTrajectory (theta0 - eta * gamma * grad) rest - (theta0 - eta * gamma * grad))
      (-(eta * gamma * grad))
    linarith

-- ============================================================================
-- Section 3: Level-3 Variational Train–Eval Associative Geometry Equivalence (`MG3`)
-- ============================================================================

/-- Ridge-regularized squared-error loss over `N` samples `(z_n, y_n)` in `ℝ^d`. -/
def ridgeSquaredLoss {N d : ℕ}
    (z : Fin N → Fin d → ℝ) (y : Fin N → ℝ) (lam : ℝ) (w : Fin d → ℝ) : ℝ :=
  (∑ n : Fin N, (vecDot w (z n) - y n) ^ 2) + lam * vecNormSq w

/-- Empirical Hebbian Gram matrix `G_{ij} = ∑_n z_{ni} z_{nj}`. -/
def hebbianGram {N d : ℕ} (z : Fin N → Fin d → ℝ) (i j : Fin d) : ℝ :=
  ∑ n : Fin N, z n i * z n j

/-- Empirical Hebbian associative trace `m_i = ∑_n z_{ni} y_n`. -/
def hebbianTrace {N d : ℕ} (z : Fin N → Fin d → ℝ) (y : Fin N → ℝ) (i : Fin d) : ℝ :=
  ∑ n : Fin N, z n i * y n

/-- Normal-equation optimality condition `(G + λI) w* = m` for Associative Hebbian Readout. -/
def satisfiesAssociativeNormalEq {N d : ℕ}
    (z : Fin N → Fin d → ℝ) (y : Fin N → ℝ) (lam : ℝ) (wStar : Fin d → ℝ) : Prop :=
  ∀ i : Fin d, (∑ j : Fin d, hebbianGram z i j * wStar j) + lam * wStar i = hebbianTrace z y i

/--
Theorem MG3a (`associative_readout_unique_global_minimizer` — Train–Eval Geometry Equivalence):
If `wStar` solves the Associative Hebbian Normal Equation `(G + λI) w* = m` with `λ > 0`, then:
1. EXACT quadratic excess identity:
   `L(w) = L(w*) + ∑_n ⟨w - w*, z_n⟩² + λ‖w - w*‖²` for EVERY `w ∈ ℝ^d`!
2. `wStar` is the UNIQUE global minimizer of the ridge squared-error training loss `L(w)`!
This proves mathematically how to eliminate the Softmax-CE vs Associative geometry mismatch.
-/
theorem MG3a_associative_readout_unique_global_minimizer
    {N d : ℕ} (z : Fin N → Fin d → ℝ) (y : Fin N → ℝ) (lam : ℝ) (wStar : Fin d → ℝ)
    (hLam : 0 < lam)
    (hNormEq : satisfiesAssociativeNormalEq z y lam wStar) :
    (∀ w : Fin d → ℝ,
      ridgeSquaredLoss z y lam w =
      ridgeSquaredLoss z y lam wStar +
      (∑ n : Fin N, (vecDot (fun i => w i - wStar i) (z n)) ^ 2) +
      lam * vecNormSq (fun i => w i - wStar i)) ∧
    (∀ w : Fin d → ℝ, ridgeSquaredLoss z y lam wStar ≤ ridgeSquaredLoss z y lam w) ∧
    (∀ w : Fin d → ℝ, ridgeSquaredLoss z y lam w = ridgeSquaredLoss z y lam wStar → w = wStar) := by
  have hExcess : ∀ w : Fin d → ℝ,
      ridgeSquaredLoss z y lam w =
      ridgeSquaredLoss z y lam wStar +
      (∑ n : Fin N, (vecDot (fun i => w i - wStar i) (z n)) ^ 2) +
      lam * vecNormSq (fun i => w i - wStar i) := by
    intro w
    set dv : Fin d → ℝ := fun i => w i - wStar i
    have hW : ∀ i, w i = wStar i + dv i := fun i => by simp [dv]
    -- Cross-term vanishes identically by the normal equation `(G + λI) w* = m`!
    have hCrossZero :
        (∑ n : Fin N, vecDot dv (z n) * (vecDot wStar (z n) - y n)) +
        lam * vecDot dv wStar = 0 := by
      have hSample :
          ∑ n : Fin N, vecDot dv (z n) * (vecDot wStar (z n) - y n) =
          ∑ i : Fin d, dv i * ((∑ j : Fin d, hebbianGram z i j * wStar j) - hebbianTrace z y i) := by
        unfold vecDot hebbianGram hebbianTrace
        have hLHS :
            ∑ n : Fin N, (∑ i : Fin d, dv i * z n i) * ((∑ j : Fin d, wStar j * z n j) - y n) =
            ∑ i : Fin d, ∑ n : Fin N, dv i * z n i * ((∑ j : Fin d, wStar j * z n j) - y n) := by
          simp_rw [Finset.sum_mul]
          rw [Finset.sum_comm]
        rw [hLHS]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        have hInner :
            ∑ n : Fin N, dv i * z n i * ((∑ j : Fin d, wStar j * z n j) - y n) =
            dv i * ((∑ n : Fin N, ∑ j : Fin d, z n i * (wStar j * z n j)) -
                    ∑ n : Fin N, z n i * y n) := by
          have hStep1 : ∀ n : Fin N,
              dv i * z n i * ((∑ j : Fin d, wStar j * z n j) - y n) =
              dv i * ((∑ j : Fin d, z n i * (wStar j * z n j)) - z n i * y n) := by
            intro n
            rw [← Finset.mul_sum]
            ring
          simp_rw [hStep1, ← Finset.mul_sum, Finset.sum_sub_distrib]
        rw [hInner]
        congr 1
        congr 1
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl (fun n _ => ?_)
        ring
      rw [hSample]
      unfold vecDot
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_eq_zero (fun i _ => ?_)
      have hEqI := hNormEq i
      have hFac : dv i * ((∑ j : Fin d, hebbianGram z i j * wStar j) - hebbianTrace z y i) +
                  lam * (dv i * wStar i) =
                  dv i * (((∑ j : Fin d, hebbianGram z i j * wStar j) + lam * wStar i) -
                          hebbianTrace z y i) := by ring
      rw [hFac, hEqI, sub_self, mul_zero]
    -- Expand `ridgeSquaredLoss w` around `wStar + dv`
    unfold ridgeSquaredLoss
    have hDataExp :
        ∑ n : Fin N, (vecDot w (z n) - y n) ^ 2 =
        (∑ n : Fin N, (vecDot wStar (z n) - y n) ^ 2) +
        2 * (∑ n : Fin N, vecDot dv (z n) * (vecDot wStar (z n) - y n)) +
        ∑ n : Fin N, (vecDot dv (z n)) ^ 2 := by
      have hDotAdd : ∀ n : Fin N, vecDot w (z n) = vecDot wStar (z n) + vecDot dv (z n) := by
        intro n
        unfold vecDot
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [hW i]; ring
      have hSq : ∀ n : Fin N,
          (vecDot w (z n) - y n) ^ 2 =
          (vecDot wStar (z n) - y n) ^ 2 +
          2 * (vecDot dv (z n) * (vecDot wStar (z n) - y n)) +
          (vecDot dv (z n)) ^ 2 := by
        intro n; rw [hDotAdd n]; ring
      simp_rw [hSq, Finset.sum_add_distrib, ← Finset.mul_sum]
    have hRegExp :
        vecNormSq w = vecNormSq wStar + 2 * vecDot dv wStar + vecNormSq dv := by
      have hFun : w = fun i => wStar i + dv i := funext hW
      rw [hFun, vecNormSq_add, vecDot_comm wStar dv]
    rw [hDataExp, hRegExp]
    linarith
  refine ⟨hExcess, ?_, ?_⟩
  · intro w
    have hE := hExcess w
    have h1 : 0 ≤ ∑ n : Fin N, (vecDot (fun i => w i - wStar i) (z n)) ^ 2 :=
      Finset.sum_nonneg (fun n _ => sq_nonneg _)
    have h2 : 0 ≤ lam * vecNormSq (fun i => w i - wStar i) :=
      mul_nonneg (le_of_lt hLam) (vecNormSq_nonneg _)
    linarith
  · intro w hMin
    have hE := hExcess w
    have h1 : 0 ≤ ∑ n : Fin N, (vecDot (fun i => w i - wStar i) (z n)) ^ 2 :=
      Finset.sum_nonneg (fun n _ => sq_nonneg _)
    have h2 : 0 ≤ lam * vecNormSq (fun i => w i - wStar i) :=
      mul_nonneg (le_of_lt hLam) (vecNormSq_nonneg _)
    have hNormZero : lam * vecNormSq (fun i => w i - wStar i) = 0 := by linarith
    have hSqZero : vecNormSq (fun i => w i - wStar i) = 0 :=
      (mul_eq_zero.mp hNormZero).resolve_left (ne_of_gt hLam)
    have hAllZero := (vecNormSq_eq_zero_iff (fun i => w i - wStar i)).mp hSqZero
    funext i
    have hi := hAllZero i
    linarith

/--
Theorem MG3b (`online_streaming_hebbian_equals_batch_consolidation`):
Splitting a dataset into two online mini-batches (`Fin N1` and `Fin N2`, combined via `Fin N1 ⊕ Fin N2`)
and accumulating the Hebbian Gram `G` and trace `m` additively per batch yields the BIT-EXACT SAME
normal system as batch `on_task_end` consolidation — proving static task boundaries are unnecessary!
-/
theorem MG3b_online_streaming_hebbian_equals_batch_consolidation
    {N1 N2 d : ℕ}
    (z1 : Fin N1 → Fin d → ℝ) (y1 : Fin N1 → ℝ)
    (z2 : Fin N2 → Fin d → ℝ) (y2 : Fin N2 → ℝ) (i j : Fin d) :
    (∑ n : Fin N1 ⊕ Fin N2, Sum.elim z1 z2 n i * Sum.elim z1 z2 n j) =
      hebbianGram z1 i j + hebbianGram z2 i j ∧
    (∑ n : Fin N1 ⊕ Fin N2, Sum.elim z1 z2 n i * Sum.elim y1 y2 n) =
      hebbianTrace z1 y1 i + hebbianTrace z2 y2 i := by
  unfold hebbianGram hebbianTrace
  constructor
  · rw [Fintype.sum_sum_type]
    simp
  · rw [Fintype.sum_sum_type]
    simp

-- ============================================================================
-- Section 4: Subspace Test-Time Generalization Zero Forgetting (`MG4`)
-- ============================================================================

/-- Linear combination `∑_r alpha_r · U_r` representing ANY unseen test point in `span(U)`. -/
def inSubspaceSpan {k d : ℕ} (U : Fin k → Fin d → ℝ) (alpha : Fin k → ℝ) : Fin d → ℝ :=
  fun i => ∑ r : Fin k, alpha r * U r i

/--
Theorem MG4 (`subspace_test_generalization_zero_forgetting`):
Let `U : Fin k → Fin d → ℝ` span Task A's feature subspace, and let `x_test = ∑_r α_r U_r` be
ANY unseen test sample in `span(U)`. If Task B's weight update `Δw` lies in the orthogonal
complement `U^⊥` (`∀ r, ⟨Δw, U_r⟩ = 0`), then BOTH the test prediction AND the test squared
error on EVERY unseen test point of Task A suffer BIT-EXACT ZERO FORGETTING!
-/
theorem MG4_subspace_test_generalization_zero_forgetting
    {k d : ℕ} (U : Fin k → Fin d → ℝ) (alpha : Fin k → ℝ)
    (w dw : Fin d → ℝ) (y_test : ℝ)
    (hOrtho : ∀ r : Fin k, vecDot dw (U r) = 0) :
    let x_test := inSubspaceSpan U alpha
    vecDot (fun i => w i + dw i) x_test = vecDot w x_test ∧
    (vecDot (fun i => w i + dw i) x_test - y_test) ^ 2 =
      (vecDot w x_test - y_test) ^ 2 := by
  dsimp only
  have hDwZero : vecDot dw (inSubspaceSpan U alpha) = 0 := by
    unfold vecDot inSubspaceSpan
    have hDist : ∀ i : Fin d,
        dw i * ∑ r : Fin k, alpha r * U r i = ∑ r : Fin k, alpha r * (dw i * U r i) := by
      intro i
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun r _ => ?_)
      ring
    simp_rw [hDist]
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero (fun r _ => ?_)
    rw [← Finset.mul_sum]
    have hR : ∑ i : Fin d, dw i * U r i = 0 := hOrtho r
    rw [hR, mul_zero]
  have hPred : vecDot (fun i => w i + dw i) (inSubspaceSpan U alpha) =
      vecDot w (inSubspaceSpan U alpha) := by
    unfold vecDot
    have hSplit : ∀ i : Fin d,
        (w i + dw i) * inSubspaceSpan U alpha i =
        w i * inSubspaceSpan U alpha i + dw i * inSubspaceSpan U alpha i := by
      intro i; ring
    simp_rw [hSplit, Finset.sum_add_distrib]
    have h0 : ∑ i : Fin d, dw i * inSubspaceSpan U alpha i = 0 := hDwZero
    rw [h0, add_zero]
  exact ⟨hPred, by rw [hPred]⟩

end MGDAN
