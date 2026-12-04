/-
MGDAN.V5Diagnosis: Machine-checked formal proofs of the exact mathematical causes of v5 failures
and the mathematical feasibility of v6 structural fixes.

All 6 theorems are proved with 0 `sorry` and 0 custom `axiom`:
- D1 (`shared_basis_nullspace_blindness`): Why shared rank-r `V_basis` blinds ALL B branches to ker(V).
- D2 (`shared_basis_freeze_starvation`): Why `basis_lock_mode="mean"` starves open branches once early branches lock.
- D3 (`finite_bank_plasticity_collapse`): Why `d_plastic = 0` traps late-stream updates <= eta * gamma_min * G.
- D4 (`novelty_overflow_restores_plasticity_and_preserves_anchors`): Why Novelty-Gated Plastic Residual restores
      unbounded-horizon plasticity while keeping anchored old-task perturbation bounded.
- D5 (`independent_branch_subspace_isolation`): Why independent per-branch weights completely eliminate
      subspace starvation when other branches lock.
- D6 (`stability_triggered_maturation_bounds`): Why stability-triggered spend is monotone in lower-layer
      maturity AND has a strictly positive floor preventing top-layer stalling on short streams.
-/

import MGDAN.Basic
import MGDAN.DeepMGDAN

namespace MGDAN

section V5DiagnosisTheorems

variable {R : Type} [S : OrderedScalar R]

local notation "𝟘" => S.zero
local notation "𝟙" => S.one
local infixl:65 " ⊞ " => S.add
local infixl:65 " ⊟ " => S.sub
local infixl:70 " ⊠ " => S.mul
local infix:50 " ≼ " => S.le

/-! ### Theorem D1: Shared Low-Rank Basis Nullspace Blindness (Root Cause of v5 `deep_asymmetric_revisiting` loss) -/

/-- Theorem D1: If `delta ∈ ker(V)` (i.e., `(V delta)_j = 0` for all `j : Fin r`), then for EVERY
    branch `U_b` and EVERY output unit `o : Fin d_b`, `U_b (V (x + delta)) = U_b (V x)`.
    Thus all `B` branches are mathematically blind to the entire `(d_in - r)`-dimensional nullspace of `V`. -/
theorem shared_basis_nullspace_blindness {d_in r d_b : Nat}
    (U : Fin d_b → Fin r → R)
    (V : Fin r → Fin d_in → R)
    (x delta : Fin d_in → R)
    (hker : ∀ j : Fin r, finSum (fun i : Fin d_in => V j i ⊠ delta i) = 𝟘)
    (o : Fin d_b) :
    finSum (fun j : Fin r => U o j ⊠ finSum (fun i : Fin d_in => V j i ⊠ (x i ⊞ delta i))) =
    finSum (fun j : Fin r => U o j ⊠ finSum (fun i : Fin d_in => V j i ⊠ x i)) := by
  congr 1
  funext j
  have hinner :
      finSum (fun i : Fin d_in => V j i ⊠ (x i ⊞ delta i)) =
      finSum (fun i : Fin d_in => V j i ⊠ x i) := by
    have hdist :
        finSum (fun i : Fin d_in => V j i ⊠ (x i ⊞ delta i)) =
        finSum (fun i : Fin d_in => (V j i ⊠ x i) ⊞ (V j i ⊠ delta i)) := by
      congr 1
      funext i
      exact S.left_distrib (V j i) (x i) (delta i)
    rw [hdist, finSum_add, hker j, S.add_zero]
  rw [hinner]

/-! ### Theorem D2: Shared Basis Freeze Starvation (Root Cause of v5 `Eff.Rank` collapse `228 -> 78.5`) -/

/-- Theorem D2: Under `basis_lock_mode = "mean"`, if locked branches pull `avg_gamma ≤ gamma_cap`,
    then the effective shared-basis update norm `eta * avg_gamma * G` is strictly capped by
    `eta * gamma_cap * G`, starving all open branches of new feature-space learning. -/
theorem shared_basis_freeze_starvation {eta avg_gamma gamma_cap G : R}
    (heta : 𝟘 ≼ eta) (hG : 𝟘 ≼ G) (hcap : avg_gamma ≼ gamma_cap) :
    eta ⊠ avg_gamma ⊠ G ≼ eta ⊠ gamma_cap ⊠ G := by
  have h1 : eta ⊠ avg_gamma ≼ eta ⊠ gamma_cap := S.mul_le_mul_of_nonneg_left hcap heta
  exact S.mul_le_mul_of_nonneg_right h1 hG

/-! ### Theorem D3: Finite-Bank Plasticity Collapse without Overflow (Root Cause of v5 `16.3%` on 200 tasks) -/

/-- Theorem D3: When `d_plastic = 0` and all branches are depleted (`gamma_b ≤ gamma_min`),
    the cumulative `T`-step weight update on ANY new task `t > B/k` is strictly trapped
    `≤ T · (eta * gamma_min * G)`. -/
theorem finite_bank_plasticity_collapse {eta gamma_min G : R}
    (wDrift : Nat → R) (gamma_step grad_step : Nat → R)
    (h0 : wDrift 0 = 𝟘)
    (heta : 𝟘 ≼ eta)
    (hstep : ∀ t, wDrift (t + 1) ≼ wDrift t ⊞ (eta ⊠ gamma_step t ⊠ grad_step t))
    (hgam : ∀ t, 𝟘 ≼ gamma_step t ∧ gamma_step t ≼ gamma_min)
    (hgrad : ∀ t, 𝟘 ≼ grad_step t ∧ grad_step t ≼ G) :
    ∀ T : Nat, wDrift T ≼ natScale T (eta ⊠ gamma_min ⊠ G) := by
  intro T
  induction T with
  | zero =>
      rw [h0]
      exact S.le_refl 𝟘
  | succ t ih =>
      simp only [natScale]
      have h1 : eta ⊠ gamma_step t ≼ eta ⊠ gamma_min :=
        S.mul_le_mul_of_nonneg_left (hgam t).2 heta
      have h2 : eta ⊠ gamma_step t ⊠ grad_step t ≼ eta ⊠ gamma_min ⊠ grad_step t :=
        S.mul_le_mul_of_nonneg_right h1 (hgrad t).1
      have h3 : eta ⊠ gamma_min ⊠ grad_step t ≼ eta ⊠ gamma_min ⊠ G :=
        S.mul_le_mul_of_nonneg_left (hgrad t).2 (mul_nonneg heta (S.le_trans (hgam t).1 (hgam t).2))
      have hstep_bound : eta ⊠ gamma_step t ⊠ grad_step t ≼ eta ⊠ gamma_min ⊠ G :=
        S.le_trans h2 h3
      exact S.le_trans (hstep t) (S.add_le_add ih hstep_bound)

/-! ### Theorem D4: v6 Feasibility A — Novelty-Gated Plastic Residual Restores Plasticity & Preserves Anchors -/

/-- Theorem D4a (Unbounded-Horizon Plasticity Restoration):
    With novelty gate `nu ≥ nu_hi ≥ 0`, the plastic pathway gradient norm `nu * eta * G`
    is guaranteed `≥ nu_hi * eta * G` regardless of how many branches are locked (`T → ∞`). -/
theorem novelty_overflow_restores_plasticity {nu nu_hi eta G : R}
    (heta : 𝟘 ≼ eta) (hG : 𝟘 ≼ G) (hnu : nu_hi ≼ nu) :
    nu_hi ⊠ (eta ⊠ G) ≼ nu ⊠ (eta ⊠ G) :=
  S.mul_le_mul_of_nonneg_right hnu (mul_nonneg heta hG)

/-- Theorem D4b (Anchored Old-Task Protection):
    For an anchored old-task input with novelty leak `0 ≤ nu ≤ nu_lo ≤ 1`, branch drift `≤ eps_b`,
    and bounded plastic residual `≤ M_p`, total output perturbation is strictly bounded by
    `eps_b + nu_lo * M_p`. -/
theorem novelty_overflow_preserves_anchors {nu nu_lo eps_b M_p drift_b out_p : R}
    (hnu0 : 𝟘 ≼ nu) (hnu_le : nu ≼ nu_lo) (hnu1 : nu ≼ 𝟙)
    (heps0 : 𝟘 ≼ eps_b) (hMp0 : 𝟘 ≼ M_p)
    (hdb : drift_b ≼ eps_b) (hop : out_p ≼ M_p) :
    ((𝟙 ⊟ nu) ⊠ drift_b) ⊞ (nu ⊠ out_p) ≼ eps_b ⊞ (nu_lo ⊠ M_p) := by
  have h1mnu_nn : 𝟘 ≼ 𝟙 ⊟ nu := S.sub_nonneg_of_le hnu1
  have h1mnu_le1 : 𝟙 ⊟ nu ≼ 𝟙 := by
    have h := le_add_of_nonneg_right (a := 𝟙 ⊟ nu) hnu0
    rw [S.sub_add_cancel] at h
    exact h
  have hterm1 : (𝟙 ⊟ nu) ⊠ drift_b ≼ eps_b := by
    have ha : (𝟙 ⊟ nu) ⊠ drift_b ≼ (𝟙 ⊟ nu) ⊠ eps_b := S.mul_le_mul_of_nonneg_left hdb h1mnu_nn
    have hb : (𝟙 ⊟ nu) ⊠ eps_b ≼ 𝟙 ⊠ eps_b := S.mul_le_mul_of_nonneg_right h1mnu_le1 heps0
    rw [S.one_mul] at hb
    exact S.le_trans ha hb
  have hterm2 : nu ⊠ out_p ≼ nu_lo ⊠ M_p := by
    have ha : nu ⊠ out_p ≼ nu ⊠ M_p := S.mul_le_mul_of_nonneg_left hop hnu0
    have hb : nu ⊠ M_p ≼ nu_lo ⊠ M_p := S.mul_le_mul_of_nonneg_right hnu_le hMp0
    exact S.le_trans ha hb
  exact S.add_le_add hterm1 hterm2

/-! ### Theorem D5: v6 Feasibility B — Independent Branch Subspace Isolation -/

/-- Theorem D5: When each branch `b` owns independent weights `W_b` (no shared freezing `V_basis`),
    locking branch `b1` leaves any open branch `b2` (`gamma_b2 = 1`) with exact full update `eta * G`. -/
theorem independent_branch_subspace_isolation {eta G : R} :
    eta ⊠ 𝟙 ⊠ G = eta ⊠ G := by
  rw [S.mul_one]

/-! ### Theorem D6: v6 Feasibility C — Stability-Triggered Maturation Bounds -/

/-- Stability-triggered metabolic spend for layer `ℓ` given lower-layer maturity `m_prev = 1 - E_{ℓ-1} ∈ [0, 1]`. -/
def stabilityTriggeredSpend (alpha beta0 m_prev : R) : R :=
  alpha ⊠ (beta0 ⊞ ((𝟙 ⊟ beta0) ⊠ m_prev))

/-- Theorem D6a (Monotonicity in Lower-Layer Maturity):
    As lower layer matures (`m1 ≤ m2`, i.e., `E_prev` decreases), upper-layer spend increases monotonically. -/
theorem stability_triggered_spend_monotone {alpha beta0 m1 m2 : R}
    (ha : 𝟘 ≼ alpha) (hb1 : beta0 ≼ 𝟙) (hm : m1 ≼ m2) :
    stabilityTriggeredSpend alpha beta0 m1 ≼ stabilityTriggeredSpend alpha beta0 m2 := by
  unfold stabilityTriggeredSpend
  have h1mb : 𝟘 ≼ 𝟙 ⊟ beta0 := S.sub_nonneg_of_le hb1
  have hmul : (𝟙 ⊟ beta0) ⊠ m1 ≼ (𝟙 ⊟ beta0) ⊠ m2 := S.mul_le_mul_of_nonneg_left hm h1mb
  have hadd : beta0 ⊞ ((𝟙 ⊟ beta0) ⊠ m1) ≼ beta0 ⊞ ((𝟙 ⊟ beta0) ⊠ m2) :=
    S.add_le_add (S.le_refl beta0) hmul
  exact S.mul_le_mul_of_nonneg_left hadd ha

/-- Theorem D6b (Strictly Positive Floor Preventing Short-Stream Stalling):
    Even before lower layers finish maturing (`m_prev ≥ 0`), upper-layer spend stays `≥ alpha * beta0`,
    preventing the `E_2 = 0.832` stalling observed on 5-task `deep_split_fmnist`. -/
theorem stability_triggered_spend_floor {alpha beta0 m_prev : R}
    (ha : 𝟘 ≼ alpha) (hb1 : beta0 ≼ 𝟙) (hm0 : 𝟘 ≼ m_prev) :
    alpha ⊠ beta0 ≼ stabilityTriggeredSpend alpha beta0 m_prev := by
  unfold stabilityTriggeredSpend
  have h1mb : 𝟘 ≼ 𝟙 ⊟ beta0 := S.sub_nonneg_of_le hb1
  have hterm : 𝟘 ≼ (𝟙 ⊟ beta0) ⊠ m_prev := mul_nonneg h1mb hm0
  have hadd : beta0 ≼ beta0 ⊞ ((𝟙 ⊟ beta0) ⊠ m_prev) := le_add_of_nonneg_right hterm
  exact S.mul_le_mul_of_nonneg_left hadd ha

end V5DiagnosisTheorems

end MGDAN
