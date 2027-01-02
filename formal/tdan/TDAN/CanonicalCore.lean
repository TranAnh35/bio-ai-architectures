import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# TDAN `ADR-009` Formal Certification: Zero-Magic-Number Canonical Core

Exact formal counterpart of the zero-magic-number canonical operators in `src/tdan/core.py`
(`CanonicalAstrocyte` and `TripartiteRecurrentLayer`, `docs/tdan_master_spec.md` §2 & `ADR-009`):

## Theorem 7 — `TDAN_CanonicalAstrocyte_Invariance_Stability_and_Chain_Dissipation`
1. **Tetrameric IP₃R2 Hill-4 Gate** `hill4(z, θ) = z⁴ / (θ⁴ + z⁴)` (`θ > 0, z ≥ 0`):
   - Strictly bounded in `[0, 1)`, exact resting value `hill4(0, θ) = 0`, and exact resting
     derivative `HasDerivAt (fun z => hill4 z θ) 0 0` (unconditional zero-input stability
     without `gamma_cap` or `s0` magic constants).
2. **Exact Removable-Singularity Exponential-Euler Refractory Step**
   `r' = exp(-s) * r + (k_in * c) * phi1(s)` (`s = k_in * c + k_rec`, `phi1(s) = (1 - exp(-s))/s`):
   - Exact analytic Taylor sandwich `1 - s/2 ≤ phi1(s) ≤ 1` for all `s > 0` (certifying
     removable singularity `phi1(0⁺) = 1` and Taylor accuracy).
   - Unconditional `[0, 1]` convex invariance for ALL `k_in ≥ 0, k_rec > 0, c ∈ [0, 1], r ∈ [0, 1]`
     with **ZERO clamping and ZERO CFL step-size restriction**.
3. **1D Radial Chain Cx43 Diffusion (`0 ↔ 1 ↔ ... ↔ A - 1`)**:
   - Exact `[0, 1]` invariance for all `κ ∈ [0, 1]`.
   - Exact **Reversible Weighted L² Energy Dissipation**: under the exact stationary degree
     weights `w(0) = w(A-1) = 1`, `w(a) = 2` for `0 < a < A-1`, the weighted quadratic energy
     `E(c) = ∑ a, w(a) * (c a)²` is strictly non-increasing under `chainDiffuse` for ALL `c : Fin A → ℝ`
     and ALL `κ ∈ [0, 1]`.
4. **Full Coupled 2-Variable Step**: maps `[0, 1]^A × [0, 1]^A → [0, 1]^A × [0, 1]^A` without
   clamping, with `(0, 0)` an exact resting fixed point under zero drive.

## Theorem 8 — `TDAN_Shunting_Spectral_Contraction_and_Resonant_Dendrite_Separation`
1. **Smooth Carandini–Heeger E/I Shunting** `h(v) = v / S(v)`, `S(v) = √(1 + (1/H) ∑ v_j²)` (`H ≥ 1`):
   - Strict RMS contraction `(1/H) ∑ h(v)_j² = mean(v²) / (1 + mean(v²)) < 1` for ALL `v ∈ ℝ^H`.
   - Exact adjoint/Jacobian operator `(J_v u)_i = u_i / S - v_i * ((1/H) ∑ v_j u_j) / S³`:
     - Exact radial eigenvalue `J_v v = (1 / S³) • v` and orthogonal eigenvalue `J_v u = (1 / S) • u`.
     - Exact global spectral contraction bounds for ALL `v, u ∈ ℝ^H`:
       `(1 / S³) * ‖u‖₂² ≤ ⟨u, J_v u⟩ ≤ (1 / S) * ‖u‖₂²` (strictly positive-definite, contractive,
       zero vanishing/exploding norm without `LayerNorm`/`RMSNorm`).
2. **Unit-Slope Resonant Basal Dendrite** `resDendrite(u) = u / (1 + u⁴)`:
   - Exact `resDendrite(0) = 0`, oddness `resDendrite(-u) = -resDendrite(u)`, and exact unit
     resting slope `HasDerivAt resDendrite 1 0` (matching `tanh'(0) = 1`, zero magic constants).
   - A single 3-parameter Dale-compliant (`w₁ = w₂ = 1 > 0, b = 0`) resonant branch strictly
     separates Boolean XOR (`τ = 1/3`), whereas NO monotone or antitone point neuron can.

Verified with `0 sorry`, `0 admit`, `0 custom axiom` (`#print axioms` clean).
-/

namespace TDAN

open Real Finset

-- ============================================================================
-- Part 1: CanonicalAstrocyte (Hill-4 + Exact Exp-Euler + 1D Radial Chain Cx43)
-- ============================================================================

/-- Tetrameric IP₃R2 Hill-4 activation `z⁴ / (θ⁴ + z⁴)` (`src/tdan/core.py`). -/
noncomputable def hill4 (z θ : ℝ) : ℝ :=
  z ^ 4 / (θ ^ 4 + z ^ 4)

/-- Exact removable-singularity exponential-Euler basis `phi1(s) = (1 - exp(-s)) / s` (`1` at `0`). -/
noncomputable def expEulerPhi1 (s : ℝ) : ℝ :=
  if s = 0 then 1 else (1 - Real.exp (-s)) / s

/-- Exact unclipped exponential-Euler asymmetric refractory update (`src/tdan/core.py`). -/
noncomputable def expEulerRefStep (k_in k_rec c r : ℝ) : ℝ :=
  let s := k_in * c + k_rec
  Real.exp (-s) * r + (k_in * c) * expEulerPhi1 s

/-- Stationary degree weights for the 1D reflecting radial chain `0 ↔ 1 ↔ ... ↔ A - 1`. -/
def chainWeight (A : ℕ) (a : Fin A) : ℝ :=
  if a.val = 0 ∨ a.val + 1 = A then 1 else 2

/-- Column-stochastic 1D radial chain neighbor average matching `build_radial_chain_avg_matrix`. -/
noncomputable def chainNbrAvg {A : ℕ} (hA : 2 ≤ A) (c : Fin A → ℝ) (a : Fin A) : ℝ :=
  if h0 : a.val = 0 then
    c ⟨1, by omega⟩
  else if hlast : a.val + 1 = A then
    c ⟨A - 2, by omega⟩
  else
    (c ⟨a.val - 1, by omega⟩ + c ⟨a.val + 1, by omega⟩) / 2

/-- 1D radial chain Cx43 convex diffusion step `c_diff = (1 - κ) c + κ c_nbr`. -/
noncomputable def chainDiffuse {A : ℕ} (hA : 2 ≤ A) (κ : ℝ) (c : Fin A → ℝ) (a : Fin A) : ℝ :=
  (1 - κ) * c a + κ * chainNbrAvg hA c a

/-- Full unclipped `CanonicalAstrocyte` Ca²⁺ update on 1D radial chain (`src/tdan/core.py`). -/
noncomputable def canonicalCaStep {A : ℕ} (hA : 2 ≤ A) (lam_c κ θ γ : ℝ)
    (I c r : Fin A → ℝ) (a : Fin A) : ℝ :=
  (1 - lam_c) * chainDiffuse hA κ c a + lam_c * (1 - r a) * hill4 (I a + γ * c a) θ

/-- Weighted L² diffusion energy `E(c) = ∑ a, w(a) * (c a)²` on the 1D radial chain. -/
def chainEnergy {A : ℕ} (c : Fin A → ℝ) : ℝ :=
  ∑ a : Fin A, chainWeight A a * (c a) ^ 2

/-- Hill-4 lies strictly in `[0, 1)` for all `z ∈ ℝ` and `θ > 0`. -/
lemma hill4_mem_unit (z θ : ℝ) (hθ : 0 < θ) : 0 ≤ hill4 z θ ∧ hill4 z θ < 1 := by
  unfold hill4
  have hθ4 : 0 < θ ^ 4 := pow_pos hθ 4
  have hz4 : 0 ≤ z ^ 4 := by
    have : z ^ 4 = (z ^ 2) ^ 2 := by ring
    rw [this]
    exact sq_nonneg _
  have hden : 0 < θ ^ 4 + z ^ 4 := by linarith
  constructor
  · exact div_nonneg hz4 (le_of_lt hden)
  · rw [div_lt_one hden]
    linarith

/-- Hill-4 vanishes at `z = 0` with exact zero derivative `φ'(0) = 0` (unconditional resting stability). -/
lemma hill4_zero_and_deriv_zero (θ : ℝ) (hθ : 0 < θ) :
    hill4 0 θ = 0 ∧ HasDerivAt (fun z => hill4 z θ) 0 0 := by
  have hθ4 : θ ^ 4 ≠ 0 := ne_of_gt (pow_pos hθ 4)
  constructor
  · unfold hill4
    simp
  · unfold hill4
    have hnum : HasDerivAt (fun z : ℝ => z ^ 4) (4 * (0 : ℝ) ^ 3) 0 := by
      simpa using (hasDerivAt_pow 4 (0 : ℝ))
    have hden : HasDerivAt (fun z : ℝ => θ ^ 4 + z ^ 4) (0 + 4 * (0 : ℝ) ^ 3) 0 :=
      (hasDerivAt_const (0 : ℝ) (θ ^ 4)).add hnum
    have hdiv := hnum.div hden (by simpa using hθ4)
    convert hdiv using 1
    ring

/-- Analytic Taylor lower & upper sandwich `1 - s/2 ≤ (1 - exp(-s))/s ≤ 1` for all `s > 0`. -/
lemma expEulerPhi1_sandwich {s : ℝ} (hs : 0 < s) :
    1 - s / 2 ≤ expEulerPhi1 s ∧ expEulerPhi1 s ≤ 1 := by
  unfold expEulerPhi1
  have hne : s ≠ 0 := ne_of_gt hs
  simp only [hne, ↓reduceIte]
  constructor
  · rw [le_div_iff₀ hs]
    have h_exp_lb : 1 + s + s ^ 2 / 2 ≤ Real.exp s := by
      have hsum := Real.sum_le_exp_of_nonneg (le_of_lt hs) 3
      simp [Finset.sum_range_succ, Nat.factorial] at hsum
      linarith
    have h_pos_lb : 0 < 1 + s + s ^ 2 / 2 := by nlinarith
    have h_exp_neg : Real.exp (-s) ≤ 1 / (1 + s + s ^ 2 / 2) := by
      rw [Real.exp_neg, inv_eq_one_div]
      exact one_div_le_one_div_of_le h_pos_lb h_exp_lb
    have h_alg : 1 / (1 + s + s ^ 2 / 2) ≤ 1 - s + s ^ 2 / 2 := by
      rw [div_le_iff₀ h_pos_lb]
      have hprod : (1 - s + s ^ 2 / 2) * (1 + s + s ^ 2 / 2) = 1 + s ^ 4 / 4 := by ring
      rw [hprod]
      have hs4 : 0 ≤ s ^ 4 := by
        have : s ^ 4 = (s ^ 2) ^ 2 := by ring
        rw [this]
        exact sq_nonneg _
      linarith
    linarith
  · rw [div_le_iff₀ hs]
    have h1 := Real.add_one_le_exp (-s)
    linarith

/-- Unconditional `[0, 1]` invariance of exact exponential-Euler refractory step (ZERO clamps, ZERO CFL). -/
theorem expEulerRefStep_mem_unit (k_in k_rec c r : ℝ)
    (hkin : 0 ≤ k_in) (hkrec : 0 < k_rec)
    (hc0 : 0 ≤ c) (hr0 : 0 ≤ r) (hr1 : r ≤ 1) :
    0 ≤ expEulerRefStep k_in k_rec c r ∧ expEulerRefStep k_in k_rec c r ≤ 1 := by
  unfold expEulerRefStep
  set s := k_in * c + k_rec
  have hkc : 0 ≤ k_in * c := mul_nonneg hkin hc0
  have hs : 0 < s := by dsimp [s]; linarith
  have hes_pos : 0 < Real.exp (-s) := Real.exp_pos (-s)
  have hes_lt1 : Real.exp (-s) < 1 := by
    rw [Real.exp_lt_one_iff]
    linarith
  have hphi_eq : expEulerPhi1 s = (1 - Real.exp (-s)) / s := by
    unfold expEulerPhi1
    have hne : s ≠ 0 := ne_of_gt hs
    simp only [hne, ↓reduceIte]
  have hphi_nonneg : 0 ≤ expEulerPhi1 s := by
    rw [hphi_eq]
    exact div_nonneg (by linarith) (le_of_lt hs)
  constructor
  · have h1 : 0 ≤ Real.exp (-s) * r := mul_nonneg (le_of_lt hes_pos) hr0
    have h2 : 0 ≤ (k_in * c) * expEulerPhi1 s := mul_nonneg hkc hphi_nonneg
    linarith
  · have h1 : Real.exp (-s) * r ≤ Real.exp (-s) := by nlinarith
    have hkc_le_s : k_in * c ≤ s := by dsimp [s]; linarith
    have h2 : (k_in * c) * expEulerPhi1 s ≤ 1 - Real.exp (-s) := by
      rw [hphi_eq]
      have hmul : (k_in * c) * ((1 - Real.exp (-s)) / s) = ((k_in * c) / s) * (1 - Real.exp (-s)) := by ring
      rw [hmul]
      have hfrac : (k_in * c) / s ≤ 1 := (div_le_one hs).mpr hkc_le_s
      nlinarith
    linarith

/-- Convex `[0, 1]` invariance of 1D radial chain Cx43 diffusion. -/
lemma chainDiffuse_mem_unit {A : ℕ} (hA : 2 ≤ A) {κ : ℝ} (hκ0 : 0 ≤ κ) (hκ1 : κ ≤ 1)
    {c : Fin A → ℝ} (hc : ∀ a, 0 ≤ c a ∧ c a ≤ 1) (a : Fin A) :
    0 ≤ chainDiffuse hA κ c a ∧ chainDiffuse hA κ c a ≤ 1 := by
  have hnbr : 0 ≤ chainNbrAvg hA c a ∧ chainNbrAvg hA c a ≤ 1 := by
    unfold chainNbrAvg
    split_ifs with h0 hlast
    · exact hc ⟨1, by omega⟩
    · exact hc ⟨A - 2, by omega⟩
    · have hl := hc ⟨a.val - 1, by omega⟩
      have hr := hc ⟨a.val + 1, by omega⟩
      constructor <;> linarith
  unfold chainDiffuse
  have hca := hc a
  constructor <;> nlinarith

/-- Edge decomposition of weighted L² energy on `Fin (n + 2)`. -/
lemma chainEnergy_eq_edge_sum (n : ℕ) (c : Fin (n + 2) → ℝ) :
    chainEnergy c =
      (∑ i : Fin (n + 1), (c i.castSucc) ^ 2) + (∑ i : Fin (n + 1), (c i.succ) ^ 2) := by
  unfold chainEnergy
  have hsplit : ∀ a : Fin (n + 2),
      chainWeight (n + 2) a * (c a) ^ 2 =
      (if a.val + 1 < n + 2 then (c a) ^ 2 else 0) + (if 0 < a.val then (c a) ^ 2 else 0) := by
    intro a
    unfold chainWeight
    by_cases h0 : a.val = 0
    · have hlt : a.val + 1 < n + 2 := by omega
      have hng : ¬(0 < a.val) := by omega
      split_ifs <;> first | omega | ring
    · by_cases hlast : a.val + 1 = n + 2
      · have hnl : ¬(a.val + 1 < n + 2) := by omega
        have hg : 0 < a.val := by omega
        split_ifs <;> first | omega | ring
      · have hlt : a.val + 1 < n + 2 := by omega
        have hg : 0 < a.val := by omega
        split_ifs <;> first | omega | ring
  simp_rw [hsplit, Finset.sum_add_distrib]
  have h1 : (∑ a : Fin (n + 2), if a.val + 1 < n + 2 then (c a) ^ 2 else 0) =
      ∑ i : Fin (n + 1), (c i.castSucc) ^ 2 := by
    rw [Fin.sum_univ_castSucc]
    have hlast : ¬((Fin.last (n + 1)).val + 1 < n + 2) := by simp
    simp only [hlast, ↓reduceIte, add_zero]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    have hlt : i.castSucc.val + 1 < n + 2 := by simp; omega
    simp only [hlt, ↓reduceIte]
  have h2 : (∑ a : Fin (n + 2), if 0 < a.val then (c a) ^ 2 else 0) =
      ∑ i : Fin (n + 1), (c i.succ) ^ 2 := by
    rw [Fin.sum_univ_succ]
    simp only [Fin.val_zero, lt_self_iff_false, ↓reduceIte, zero_add]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    have hpos : 0 < i.succ.val := by simp
    simp only [hpos, ↓reduceIte]
  rw [h1, h2]

/-- Weighted L² contraction of 1D chain neighbor averaging: `∑ w(a) (c_nbr a)² ≤ E(c)`. -/
lemma chainNbrAvg_energy_le {A : ℕ} (hA : 2 ≤ A) (c : Fin A → ℝ) :
    ∑ a : Fin A, chainWeight A a * (chainNbrAvg hA c a) ^ 2 ≤ chainEnergy c := by
  obtain ⟨n, rfl⟩ : ∃ n, A = n + 2 := ⟨A - 2, by omega⟩
  have hpt : ∀ a : Fin (n + 2),
      chainWeight (n + 2) a * (chainNbrAvg hA c a) ^ 2 ≤
      (if hlt : a.val + 1 < n + 2 then (c ⟨a.val + 1, hlt⟩) ^ 2 else 0) +
      (if hgt : 0 < a.val then (c ⟨a.val - 1, by omega⟩) ^ 2 else 0) := by
    intro a
    unfold chainWeight chainNbrAvg
    by_cases h0 : a.val = 0
    · have hlt : a.val + 1 < n + 2 := by omega
      have hng : ¬(0 < a.val) := by omega
      have hidx : (⟨a.val + 1, hlt⟩ : Fin (n + 2)) = ⟨1, by omega⟩ := by
        apply Fin.ext
        simp [h0]
      split_ifs <;> first | omega | (rw [hidx]; linarith)
    · by_cases hlast : a.val + 1 = n + 2
      · have hnl : ¬(a.val + 1 < n + 2) := by omega
        have hgt : 0 < a.val := by omega
        have hidx : (⟨a.val - 1, by omega⟩ : Fin (n + 2)) = ⟨n + 2 - 2, by omega⟩ := by
          apply Fin.ext
          simp
          omega
        split_ifs <;> first | omega | (rw [hidx]; linarith)
      · have hlt : a.val + 1 < n + 2 := by omega
        have hgt : 0 < a.val := by omega
        split_ifs <;> first | omega | nlinarith [sq_nonneg (c ⟨a.val - 1, by omega⟩ - c ⟨a.val + 1, hlt⟩)]
  have hsum_le := Finset.sum_le_sum (fun a (_ : a ∈ Finset.univ) => hpt a)
  rw [Finset.sum_add_distrib] at hsum_le
  have h1 : (∑ a : Fin (n + 2), if hlt : a.val + 1 < n + 2 then (c ⟨a.val + 1, hlt⟩) ^ 2 else 0) =
      ∑ i : Fin (n + 1), (c i.succ) ^ 2 := by
    rw [Fin.sum_univ_castSucc]
    have hlast : ¬((Fin.last (n + 1)).val + 1 < n + 2) := by simp
    simp only [hlast, ↓reduceDIte, add_zero]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    have hlt : i.castSucc.val + 1 < n + 2 := by simp; omega
    simp only [hlt, ↓reduceDIte]
    have heq : (⟨i.castSucc.val + 1, hlt⟩ : Fin (n + 2)) = i.succ := by
      apply Fin.ext
      simp
    rw [heq]
  have h2 : (∑ a : Fin (n + 2), if hgt : 0 < a.val then (c ⟨a.val - 1, by omega⟩) ^ 2 else 0) =
      ∑ i : Fin (n + 1), (c i.castSucc) ^ 2 := by
    rw [Fin.sum_univ_succ]
    simp only [Fin.val_zero, lt_self_iff_false, ↓reduceDIte, zero_add]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    have hpos : 0 < i.succ.val := by simp
    simp only [hpos, ↓reduceDIte]
    have heq : (⟨i.succ.val - 1, by omega⟩ : Fin (n + 2)) = i.castSucc := by
      apply Fin.ext
      simp
    rw [heq]
  rw [h1, h2] at hsum_le
  rw [chainEnergy_eq_edge_sum n c]
  linarith

/-- Reversible weighted L² energy dissipation of 1D radial chain Cx43 diffusion for ALL `κ ∈ [0, 1]`. -/
theorem chainDiffuse_energy_nonincreasing {A : ℕ} (hA : 2 ≤ A) {κ : ℝ}
    (hκ0 : 0 ≤ κ) (hκ1 : κ ≤ 1) (c : Fin A → ℝ) :
    chainEnergy (chainDiffuse hA κ c) ≤ chainEnergy c := by
  have hpt : ∀ a : Fin A,
      chainWeight A a * (chainDiffuse hA κ c a) ^ 2 ≤
      (1 - κ) * (chainWeight A a * (c a) ^ 2) + κ * (chainWeight A a * (chainNbrAvg hA c a) ^ 2) := by
    intro a
    unfold chainDiffuse
    have hw : 0 ≤ chainWeight A a := by
      unfold chainWeight
      split_ifs <;> norm_num
    have hconv : ((1 - κ) * c a + κ * chainNbrAvg hA c a) ^ 2 ≤
        (1 - κ) * (c a) ^ 2 + κ * (chainNbrAvg hA c a) ^ 2 := by
      have hdiff : (1 - κ) * (c a) ^ 2 + κ * (chainNbrAvg hA c a) ^ 2 -
          ((1 - κ) * c a + κ * chainNbrAvg hA c a) ^ 2 =
          κ * (1 - κ) * (c a - chainNbrAvg hA c a) ^ 2 := by ring
      have hnn : 0 ≤ κ * (1 - κ) * (c a - chainNbrAvg hA c a) ^ 2 :=
        mul_nonneg (mul_nonneg hκ0 (by linarith)) (sq_nonneg _)
      linarith
    nlinarith
  have hsum := Finset.sum_le_sum (fun a (_ : a ∈ Finset.univ) => hpt a)
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at hsum
  have hnbr := chainNbrAvg_energy_le hA c
  unfold chainEnergy at hnbr ⊢
  nlinarith

/-- Unified Theorem 7 (`ADR-009`): Complete invariance, resting stability, Taylor regularity & chain dissipation. -/
theorem TDAN_CanonicalAstrocyte_Invariance_Stability_and_Chain_Dissipation
    {A : ℕ} (hA : 2 ≤ A)
    (lam_c κ θ γ k_in k_rec : ℝ)
    (hl0 : 0 ≤ lam_c) (hl1 : lam_c ≤ 1)
    (hκ0 : 0 ≤ κ) (hκ1 : κ ≤ 1)
    (hθ : 0 < θ) (hkin : 0 ≤ k_in) (hkrec : 0 < k_rec) :
    -- (1) Exact resting stability: Hill-4 vanishes with zero slope at 0
    (hill4 0 θ = 0 ∧ HasDerivAt (fun z => hill4 z θ) 0 0) ∧
    -- (2) Exact Taylor sandwich for exp-Euler removable singularity
    (∀ s > 0, 1 - s / 2 ≤ expEulerPhi1 s ∧ expEulerPhi1 s ≤ 1) ∧
    -- (3) Exact unclipped [0, 1]^2 invariance for ANY drive I and any state in [0, 1]^2
    (∀ (I c r : Fin A → ℝ),
      (∀ a, 0 ≤ c a ∧ c a ≤ 1) → (∀ a, 0 ≤ r a ∧ r a ≤ 1) →
      (∀ a, 0 ≤ canonicalCaStep hA lam_c κ θ γ I c r a ∧ canonicalCaStep hA lam_c κ θ γ I c r a ≤ 1) ∧
      (∀ a, 0 ≤ expEulerRefStep k_in k_rec (c a) (r a) ∧ expEulerRefStep k_in k_rec (c a) (r a) ≤ 1)) ∧
    -- (4) Exact resting fixed point (0, 0) under zero input
    ((∀ a, canonicalCaStep hA lam_c κ θ γ (fun _ => 0) (fun _ => 0) (fun _ => 0) a = 0) ∧
     (∀ _a : Fin A, expEulerRefStep k_in k_rec 0 0 = 0)) ∧
    -- (5) Exact reversible weighted L² energy dissipation of 1D Cx43 chain diffusion
    (∀ c : Fin A → ℝ, chainEnergy (chainDiffuse hA κ c) ≤ chainEnergy c) := by
  refine ⟨hill4_zero_and_deriv_zero θ hθ, fun s hs => expEulerPhi1_sandwich hs, ?_, ?_,
    fun c => chainDiffuse_energy_nonincreasing hA hκ0 hκ1 c⟩
  · intro I c r hc hr
    constructor
    · intro a
      unfold canonicalCaStep
      have hd := chainDiffuse_mem_unit hA hκ0 hκ1 hc a
      have hh := hill4_mem_unit (I a + γ * c a) θ hθ
      have hra := hr a
      have hterm0 : 0 ≤ (1 - r a) * hill4 (I a + γ * c a) θ :=
        mul_nonneg (by linarith) hh.1
      have hterm1 : (1 - r a) * hill4 (I a + γ * c a) θ ≤ 1 := by
        nlinarith
      constructor <;> nlinarith
    · intro a
      exact expEulerRefStep_mem_unit k_in k_rec (c a) (r a) hkin hkrec (hc a).1 (hr a).1 (hr a).2
  · constructor
    · intro a
      unfold canonicalCaStep chainDiffuse chainNbrAvg hill4
      split_ifs <;> simp
    · intro _
      unfold expEulerRefStep
      simp

-- ============================================================================
-- Part 2: Smooth Carandini-Heeger Shunting & Unit-Slope Resonant Dendrite
-- ============================================================================

/-- Mean-square activity `(1/H) ∑ v_j²` for `v : Fin H → ℝ`. -/
noncomputable def rmsSq {H : ℕ} (v : Fin H → ℝ) : ℝ :=
  (∑ j : Fin H, (v j) ^ 2) / (H : ℝ)

/-- Smooth Carandini–Heeger E/I shunting denominator `S(v) = √(1 + mean(v²))` (`src/tdan/core.py`). -/
noncomputable def shuntScale {H : ℕ} (v : Fin H → ℝ) : ℝ :=
  Real.sqrt (1 + rmsSq v)

/-- Smooth Carandini–Heeger E/I shunting activation `h(v)_i = v_i / S(v)`. -/
noncomputable def shuntAct {H : ℕ} (v : Fin H → ℝ) (i : Fin H) : ℝ :=
  v i / shuntScale v

/-- Exact shunting Jacobian action `(J_v u)_i = u_i / S - v_i * ((1/H) ∑ v_j u_j) / S³` (`src/tdan/core.py`). -/
noncomputable def shuntJac {H : ℕ} (v u : Fin H → ℝ) (i : Fin H) : ℝ :=
  u i / shuntScale v - v i * ((∑ j : Fin H, v j * u j) / (H : ℝ)) / (shuntScale v) ^ 3

/-- Canonical unit-slope resonant basal dendrite `d_res(u) = u / (1 + u⁴)` (`src/tdan/core.py`). -/
noncomputable def resDendrite (u : ℝ) : ℝ :=
  u / (1 + u ^ 4)

/-- `shuntScale v ≥ 1` and `shuntScale v ^ 2 = 1 + rmsSq v` for every `H ≥ 1` and `v : Fin H → ℝ`. -/
lemma shuntScale_ge_one {H : ℕ} (hH : 1 ≤ H) (v : Fin H → ℝ) :
    1 ≤ shuntScale v ∧ (shuntScale v) ^ 2 = 1 + rmsSq v := by
  have hHpos : (0 : ℝ) < (H : ℝ) := Nat.cast_pos.mpr (by omega)
  have hrms : 0 ≤ rmsSq v := div_nonneg (Finset.sum_nonneg (fun j _ => sq_nonneg (v j))) (le_of_lt hHpos)
  unfold shuntScale
  constructor
  · calc
      (1 : ℝ) = Real.sqrt 1 := Real.sqrt_one.symm
      _ ≤ Real.sqrt (1 + rmsSq v) := Real.sqrt_le_sqrt (by linarith)
  · exact Real.sq_sqrt (by linarith)

/-- Strict RMS contraction: `mean(h(v)²) = mean(v²) / (1 + mean(v²)) < 1` for ALL `v ∈ ℝ^H`. -/
theorem shuntAct_rms_lt_one {H : ℕ} (hH : 1 ≤ H) (v : Fin H → ℝ) :
    rmsSq (shuntAct v) = rmsSq v / (1 + rmsSq v) ∧ rmsSq (shuntAct v) < 1 := by
  have hHpos : (0 : ℝ) < (H : ℝ) := Nat.cast_pos.mpr (by omega)
  have hrms : 0 ≤ rmsSq v := div_nonneg (Finset.sum_nonneg (fun j _ => sq_nonneg (v j))) (le_of_lt hHpos)
  have hS := shuntScale_ge_one hH v
  have heq : rmsSq (shuntAct v) = rmsSq v / (1 + rmsSq v) := by
    change (∑ i : Fin H, (v i / shuntScale v) ^ 2) / (H : ℝ) = rmsSq v / (1 + rmsSq v)
    simp_rw [div_pow]
    rw [← Finset.sum_div, div_div, mul_comm ((shuntScale v) ^ 2) (H : ℝ), ← div_div, hS.2]
    rfl
  constructor
  · exact heq
  · rw [heq, div_lt_one (by linarith)]
    linarith

/-- Exact eigenstructure & global spectral contraction of the shunting Jacobian `J_v`. -/
theorem shuntJac_eigen_and_spectral_bounds {H : ℕ} (hH : 1 ≤ H) (v u : Fin H → ℝ) :
    -- (a) Exact radial eigenvalue `1 / S³` along `v`
    (∀ i, shuntJac v v i = v i / (shuntScale v) ^ 3) ∧
    -- (b) Exact orthogonal eigenvalue `1 / S` when `∑ v_j u_j = 0`
    ((∑ j : Fin H, v j * u j) = 0 → ∀ i, shuntJac v u i = u i / shuntScale v) ∧
    -- (c) Exact global spectral contraction bounds `(1/S³) ‖u‖² ≤ ⟨u, J_v u⟩ ≤ (1/S) ‖u‖²`
    ((∑ i : Fin H, (u i) ^ 2) / (shuntScale v) ^ 3 ≤ ∑ i : Fin H, u i * shuntJac v u i ∧
     ∑ i : Fin H, u i * shuntJac v u i ≤ (∑ i : Fin H, (u i) ^ 2) / shuntScale v) := by
  have hHpos : (0 : ℝ) < (H : ℝ) := Nat.cast_pos.mpr (by omega)
  have hS := shuntScale_ge_one hH v
  have hSpos : 0 < shuntScale v := by linarith
  have hS3pos : 0 < (shuntScale v) ^ 3 := pow_pos hSpos 3
  refine ⟨?_, ?_, ?_⟩
  · intro i
    unfold shuntJac
    have hvv : (∑ j : Fin H, v j * v j) / (H : ℝ) = rmsSq v := by
      unfold rmsSq
      congr 1
      refine Finset.sum_congr rfl (fun j _ => by ring)
    rw [hvv]
    have hS2 : (shuntScale v) ^ 2 = 1 + rmsSq v := hS.2
    field_simp [ne_of_gt hSpos]
    rw [hS2]
    ring
  · intro horth i
    unfold shuntJac
    rw [horth]
    simp
  · have hquad : ∑ i : Fin H, u i * shuntJac v u i =
        (∑ i : Fin H, (u i) ^ 2) / shuntScale v -
        ((∑ j : Fin H, v j * u j) ^ 2 / (H : ℝ)) / (shuntScale v) ^ 3 := by
      unfold shuntJac
      have hterm : ∀ i : Fin H,
          u i * (u i / shuntScale v - v i * ((∑ j : Fin H, v j * u j) / (H : ℝ)) / (shuntScale v) ^ 3) =
          (u i) ^ 2 / shuntScale v -
          (v i * u i) * (((∑ j : Fin H, v j * u j) / (H : ℝ)) / (shuntScale v) ^ 3) := by
        intro i
        ring
      simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.sum_div, ← Finset.sum_mul]
      ring
    have hcs : (∑ j : Fin H, v j * u j) ^ 2 ≤
        (∑ j : Fin H, (v j) ^ 2) * (∑ j : Fin H, (u j) ^ 2) :=
      Finset.sum_mul_sq_le_sq_mul_sq Finset.univ v u
    have hcs_div : (∑ j : Fin H, v j * u j) ^ 2 / (H : ℝ) ≤
        rmsSq v * (∑ j : Fin H, (u j) ^ 2) := by
      unfold rmsSq
      rw [div_mul_eq_mul_div]
      exact div_le_div_of_nonneg_right hcs (le_of_lt hHpos)
    have hdot_nn : 0 ≤ ((∑ j : Fin H, v j * u j) ^ 2 / (H : ℝ)) / (shuntScale v) ^ 3 :=
      div_nonneg (div_nonneg (sq_nonneg _) (le_of_lt hHpos)) (le_of_lt hS3pos)
    rw [hquad]
    constructor
    · have hdiv_cs : ((∑ j : Fin H, v j * u j) ^ 2 / (H : ℝ)) / (shuntScale v) ^ 3 ≤
          (rmsSq v * (∑ j : Fin H, (u j) ^ 2)) / (shuntScale v) ^ 3 :=
        div_le_div_of_nonneg_right hcs_div (le_of_lt hS3pos)
      have hid : (∑ i : Fin H, (u i) ^ 2) / shuntScale v -
          (rmsSq v * (∑ j : Fin H, (u j) ^ 2)) / (shuntScale v) ^ 3 =
          (∑ i : Fin H, (u i) ^ 2) / (shuntScale v) ^ 3 := by
        have hS2 : (shuntScale v) ^ 2 = 1 + rmsSq v := hS.2
        field_simp [ne_of_gt hSpos]
        rw [hS2]
        ring
      linarith
    · linarith

/-- Canonical unit-slope resonant basal dendrite `u / (1 + u⁴)`: zero, odd, and exact unit slope `d'(0) = 1`. -/
lemma resDendrite_zero_odd_unit_slope :
    resDendrite 0 = 0 ∧
    (∀ u : ℝ, resDendrite (-u) = -resDendrite u) ∧
    HasDerivAt resDendrite 1 0 := by
  refine ⟨by unfold resDendrite; norm_num, ?_, ?_⟩
  · intro u
    unfold resDendrite
    ring
  · unfold resDendrite
    have hnum : HasDerivAt (fun u : ℝ => u) 1 0 := hasDerivAt_id (0 : ℝ)
    have hpow : HasDerivAt (fun u : ℝ => u ^ 4) (4 * (0 : ℝ) ^ 3) 0 := by
      simpa using (hasDerivAt_pow 4 (0 : ℝ))
    have hden : HasDerivAt (fun u : ℝ => 1 + u ^ 4) (0 + 4 * (0 : ℝ) ^ 3) 0 :=
      (hasDerivAt_const (0 : ℝ) (1 : ℝ)).add hpow
    have hdiv := hnum.div hden (by norm_num)
    convert hdiv using 1
    ring

/-- Strict separation of Boolean XOR (`(0,0), (1,1)` on one side of `τ`; `(1,0), (0,1)` on the other). -/
def SeparatesXOR (g : ℝ → ℝ → ℝ) (τ : ℝ) : Prop :=
  (g 0 0 < τ ∧ g 1 1 < τ ∧ τ < g 1 0 ∧ τ < g 0 1) ∨
  (τ < g 0 0 ∧ τ < g 1 1 ∧ g 1 0 < τ ∧ g 0 1 < τ)

/-- No monotone or antitone point neuron `f(w₁ x₁ + w₂ x₂ + b)` can strictly separate Boolean XOR. -/
theorem monotone_point_neuron_cannot_solve_xor
    (f : ℝ → ℝ) (hf : Monotone f ∨ Antitone f) (w₁ w₂ b τ : ℝ) :
    ¬ SeparatesXOR (fun x₁ x₂ => f (w₁ * x₁ + w₂ * x₂ + b)) τ := by
  intro hsep
  have hquad : ∀ (m : ℝ → ℝ) (t : ℝ), Monotone m →
      ¬ ((m b < t ∧ m (w₁ + w₂ + b) < t ∧ t < m (w₁ + b) ∧ t < m (w₂ + b)) ∨
         (t < m b ∧ t < m (w₁ + w₂ + b) ∧ m (w₁ + b) < t ∧ m (w₂ + b) < t)) := by
    intro m t hm h
    rcases h with ⟨h00, h11, h10, h01⟩ | ⟨h00, h11, h10, h01⟩
    · rcases le_total w₁ 0 with hw1 | hw1
      · have : m (w₁ + b) ≤ m b := hm (by linarith)
        linarith
      · have : m (w₂ + b) ≤ m (w₁ + w₂ + b) := hm (by linarith)
        linarith
    · rcases le_total w₁ 0 with hw1 | hw1
      · have : m (w₁ + w₂ + b) ≤ m (w₂ + b) := hm (by linarith)
        linarith
      · have : m b ≤ m (w₁ + b) := hm (by linarith)
        linarith
  have hsimp : SeparatesXOR (fun x₁ x₂ => f (w₁ * x₁ + w₂ * x₂ + b)) τ ↔
      ((f b < τ ∧ f (w₁ + w₂ + b) < τ ∧ τ < f (w₁ + b) ∧ τ < f (w₂ + b)) ∨
       (τ < f b ∧ τ < f (w₁ + w₂ + b) ∧ f (w₁ + b) < τ ∧ f (w₂ + b) < τ)) := by
    unfold SeparatesXOR
    ring_nf
  rw [hsimp] at hsep
  rcases hf with hm | ha
  · exact hquad f τ hm hsep
  · have hm_neg : Monotone (fun z => -f z) := fun a c hac => neg_le_neg (ha hac)
    have hsep_neg :
        ((-f b < -τ ∧ -f (w₁ + w₂ + b) < -τ ∧ -τ < -f (w₁ + b) ∧ -τ < -f (w₂ + b)) ∨
         (-τ < -f b ∧ -τ < -f (w₁ + w₂ + b) ∧ -f (w₁ + b) < -τ ∧ -f (w₂ + b) < -τ)) := by
      rcases hsep with ⟨h1, h2, h3, h4⟩ | ⟨h1, h2, h3, h4⟩
      · exact Or.inr ⟨by linarith, by linarith, by linarith, by linarith⟩
      · exact Or.inl ⟨by linarith, by linarith, by linarith, by linarith⟩
    exact hquad (fun z => -f z) (-τ) hm_neg hsep_neg

/-- A single 3-parameter Dale-compliant (`w₁ = w₂ = 1 > 0, b = 0`) unit-slope resonant dendrite solves XOR. -/
theorem single_resDendrite_solves_xor_dale :
    SeparatesXOR (fun x₁ x₂ => resDendrite (1 * x₁ + 1 * x₂ + 0)) (1 / 3) := by
  left
  unfold resDendrite
  refine ⟨by norm_num, by norm_num, by norm_num, by norm_num⟩

/-- Unified Theorem 8 (`ADR-009`): Smooth shunting spectral contraction + unit-slope resonant dendrite XOR separation. -/
theorem TDAN_Shunting_Spectral_Contraction_and_Resonant_Dendrite_Separation :
    -- (1) Smooth Carandini–Heeger shunting: strict RMS < 1 & contractive positive-definite Jacobian [S⁻³, S⁻¹]
    (∀ {H : ℕ} (_hH : 1 ≤ H) (v u : Fin H → ℝ),
      rmsSq (shuntAct v) < 1 ∧
      (∑ i : Fin H, (u i) ^ 2) / (shuntScale v) ^ 3 ≤ ∑ i : Fin H, u i * shuntJac v u i ∧
      ∑ i : Fin H, u i * shuntJac v u i ≤ (∑ i : Fin H, (u i) ^ 2) / shuntScale v) ∧
    -- (2) Unit-slope resonant dendrite `u / (1 + u^4)` has `d(0) = 0`, oddness, `d'(0) = 1`, and solves XOR
    (resDendrite 0 = 0 ∧ (∀ u, resDendrite (-u) = -resDendrite u) ∧ HasDerivAt resDendrite 1 0 ∧
      SeparatesXOR (fun x₁ x₂ => resDendrite (1 * x₁ + 1 * x₂ + 0)) (1 / 3)) ∧
    -- (3) Strict separation: NO monotone or antitone point neuron can solve XOR
    (∀ (f : ℝ → ℝ), (Monotone f ∨ Antitone f) → ∀ w₁ w₂ b τ : ℝ,
      ¬ SeparatesXOR (fun x₁ x₂ => f (w₁ * x₁ + w₂ * x₂ + b)) τ) := by
  refine ⟨?_, ?_, fun f hf w₁ w₂ b τ => monotone_point_neuron_cannot_solve_xor f hf w₁ w₂ b τ⟩
  · intro H hH v u
    have hrms := (shuntAct_rms_lt_one hH v).2
    have hsp := (shuntJac_eigen_and_spectral_bounds hH v u).2.2
    exact ⟨hrms, hsp.1, hsp.2⟩
  · have hz := resDendrite_zero_odd_unit_slope
    exact ⟨hz.1, hz.2.1, hz.2.2, single_resDendrite_solves_xor_dale⟩

#print axioms TDAN_CanonicalAstrocyte_Invariance_Stability_and_Chain_Dissipation
#print axioms TDAN_Shunting_Spectral_Contraction_and_Resonant_Dendrite_Separation

end TDAN
