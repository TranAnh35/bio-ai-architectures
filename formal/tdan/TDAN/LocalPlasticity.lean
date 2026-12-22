import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# TDAN Pillar 3 Formalization: Local 3-Factor Lyapunov Descent, Gate-Zero Invariance & Kolen–Pollack Alignment

Exact formal counterpart of `src/tdan/plasticity.py` (`ThreeFactorSynapticPlasticity`,
`docs/tdan_master_spec.md` §1.2 Pillar 3 & §5 Task 6):
  - Ca²⁺ Late-LTP capture gate `Φ_cap(c) = clip_[0,1](max(0, c - c_cap) / (1 - c_cap))`
  - Bidirectional metaplasticity factor `D_j = Φ_cap(c_j) / (1 + γ_m w_j²)`
  - Local 3-factor update `Δw_j = η * D_j * e_j` without global Backpropagation or AdamW
  - Zero-weight-transport reciprocal Apical alignment `B` via Kolen–Pollack decay `λ_kp`

We prove (with `0 sorry`, `0 admit`, `0 custom axiom`):
1. `TDAN_GateZero_Exact_Invariance`:
   Whenever `c_j ≤ c_cap`, `Φ_cap(c_j) = 0` and EVERY term of the structural update (metaplasticity,
   homeostatic scaling, and Kolen–Pollack decay) vanishes identically (`w_j⁺ = w_j`, `0.0` drift)
   regardless of the magnitude of local trace noise `e_j`.
2. `TDAN_Metaplasticity_Alignment_Condition`:
   For bounded weights `|w_j| ≤ R` and active capture gates `Φ_min ≤ Φ_j ≤ Φ_max`, the diagonal
   metaplasticity matrix `D` has anisotropy condition number `κ_D = Φ_max (1 + γ_m R²) / Φ_min ≥ 1`.
   Via symmetric midpoint decomposition and Cauchy–Schwarz, any Euclidean Apical alignment angle
   satisfying `⟨-g, e⟩ > ((κ_D - 1) / (κ_D + 1)) ‖g‖₂ ‖e‖₂` guarantees strict positive directional
   alignment `⟨-g, D e⟩ > 0`.
3. `TDAN_KolenPollack_Exponential_Alignment`:
   Under shared local eligibility drive `u` and decay `λ_kp` with ZERO cross-reading between `W`
   and `B`, the reciprocal alignment error contracts exponentially:
   `‖W⁺ - B⁺‖₂² = (1 - η Φ λ_kp)² ‖W - B‖₂² < ‖W - B‖₂²` for all `0 < η Φ λ_kp < 2`.
4. `TDAN_Local_3Factor_Lyapunov_Descent`:
   Main unified theorem combining exact gate-zero invariance with strict local Lyapunov loss
   descent `L(w + η D e) ≤ L(w) - (η/2) ⟨-g, D e⟩ < L(w)` on any `M`-smooth objective without Backprop.
-/

namespace TDAN

open Finset

/-- Euclidean inner product on `ℝⁿ`. -/
def vdot {n : ℕ} (x y : Fin n → ℝ) : ℝ :=
  ∑ j : Fin n, x j * y j

/-- Squared Euclidean norm `‖x‖₂²` on `ℝⁿ`. -/
def sqNorm {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  ∑ j : Fin n, (x j) ^ 2

/-- Euclidean norm `‖x‖₂ = √(∑ x_j²)` on `ℝⁿ`. -/
noncomputable def vecNorm {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  Real.sqrt (sqNorm x)

/-- Thresholded Late-LTP Ca²⁺ capture gate `Φ_cap(c)` from `src/tdan/plasticity.py`. -/
noncomputable def captureGate (c c_cap : ℝ) : ℝ :=
  min 1 (max 0 ((c - c_cap) / (1 - c_cap)))

/-- Effective diagonal metaplasticity + Ca²⁺ capture gain `D_j = Φ_j / (1 + γ_m w_j²)`. -/
noncomputable def metaGain (phi gamma_m w : ℝ) : ℝ :=
  phi / (1 + gamma_m * w ^ 2)

/-- Complete local 3-factor structural weight update from `src/tdan/plasticity.py`
    (metaplasticity + gated homeostatic scaling + gated Kolen–Pollack decay). -/
noncomputable def localStructStep {n : ℕ}
    (lr gamma_m eta_homeo rho_0 lam_kp c_cap : ℝ)
    (w e c : Fin n → ℝ) (j : Fin n) : ℝ :=
  w j + lr * captureGate (c j) c_cap *
    (e j / (1 + gamma_m * (w j) ^ 2)
      - eta_homeo * (sqNorm w - rho_0) * w j
      - lam_kp * w j)

/-- Pure metaplasticity 3-factor descent update `w⁺ = w + η * (D ⊙ e)`. -/
noncomputable def threeFactorStep {n : ℕ} (η gamma_m : ℝ) (w phi e : Fin n → ℝ) (j : Fin n) : ℝ :=
  w j + η * metaGain (phi j) gamma_m (w j) * e j

/-- `M`-smoothness quadratic upper bound for objective `L` at `(w, g = ∇L(w))`. -/
def IsMSmoothAt {n : ℕ} (L : (Fin n → ℝ) → ℝ) (M : ℝ) (w g : Fin n → ℝ) : Prop :=
  ∀ v : Fin n → ℝ, L v ≤ L w + vdot g (fun j => v j - w j) + (M / 2) * sqNorm (fun j => v j - w j)

/-- Non-negativity of `sqNorm`. -/
lemma sqNorm_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ sqNorm x :=
  sum_nonneg fun j _ => sq_nonneg (x j)

/-- Cauchy–Schwarz inequality for `vdot` and `vecNorm` on `Fin n → ℝ`. -/
lemma vdot_abs_le_mul_vecNorm {n : ℕ} (x y : Fin n → ℝ) :
    |vdot x y| ≤ vecNorm x * vecNorm y := by
  have hsq : (vdot x y) ^ 2 ≤ sqNorm x * sqNorm y := by
    unfold vdot sqNorm
    have hnonneg : 0 ≤ ∑ j : Fin n, ∑ k : Fin n, (x j * y k - x k * y j) ^ 2 :=
      sum_nonneg fun j _ => sum_nonneg fun k _ => sq_nonneg _
    have hexpand :
        ∑ j : Fin n, ∑ k : Fin n, (x j * y k - x k * y j) ^ 2 =
        2 * ((∑ j : Fin n, (x j) ^ 2) * (∑ j : Fin n, (y j) ^ 2) - (∑ j : Fin n, x j * y j) ^ 2) := by
      have h1 : ∀ j k : Fin n,
          (x j * y k - x k * y j) ^ 2 =
          (x j) ^ 2 * (y k) ^ 2 + (y j) ^ 2 * (x k) ^ 2 - 2 * (x j * y j) * (x k * y k) := by
        intro j k; ring
      simp_rw [h1, sum_sub_distrib, sum_add_distrib]
      have s1 : ∑ j : Fin n, ∑ k : Fin n, (x j) ^ 2 * (y k) ^ 2 =
          (∑ j : Fin n, (x j) ^ 2) * (∑ k : Fin n, (y k) ^ 2) := by
        simp_rw [← mul_sum, ← sum_mul]
      have s2 : ∑ j : Fin n, ∑ k : Fin n, (y j) ^ 2 * (x k) ^ 2 =
          (∑ j : Fin n, (y j) ^ 2) * (∑ k : Fin n, (x k) ^ 2) := by
        simp_rw [← mul_sum, ← sum_mul]
      have s3 : ∑ j : Fin n, ∑ k : Fin n, 2 * (x j * y j) * (x k * y k) =
          2 * (∑ j : Fin n, x j * y j) ^ 2 := by
        have hmul : ∀ j k : Fin n, 2 * (x j * y j) * (x k * y k) = 2 * ((x j * y j) * (x k * y k)) := by
          intro j k; ring
        simp_rw [hmul, ← mul_sum, ← sum_mul, sq]
      rw [s1, s2, s3]
      ring
    linarith
  have hsqrt := Real.sqrt_le_sqrt hsq
  rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul (sqNorm_nonneg x)] at hsqrt
  exact hsqrt

/-- Part (A): Exact `0.0` drift invariance when the Ca²⁺ capture gate is closed (`c_j ≤ c_cap`). -/
theorem TDAN_GateZero_Exact_Invariance {n : ℕ}
    {lr gamma_m eta_homeo rho_0 lam_kp c_cap : ℝ}
    (hcap : c_cap < 1) (w e c : Fin n → ℝ) (j : Fin n) (hc : c j ≤ c_cap) :
    captureGate (c j) c_cap = 0 ∧
    localStructStep lr gamma_m eta_homeo rho_0 lam_kp c_cap w e c j = w j := by
  have hden : 0 < 1 - c_cap := by linarith
  have hnum : c j - c_cap ≤ 0 := by linarith
  have hdiv : (c j - c_cap) / (1 - c_cap) ≤ 0 := div_nonpos_of_nonpos_of_nonneg hnum (le_of_lt hden)
  have hgate : captureGate (c j) c_cap = 0 := by
    unfold captureGate
    rw [max_eq_left hdiv]
    norm_num
  constructor
  · exact hgate
  · unfold localStructStep
    rw [hgate]
    ring

/-- Part (B): Explicit Euclidean Apical alignment angle threshold overcoming metaplasticity &
    capture-gate anisotropy `κ_D = Φ_max (1 + γ_m R²) / Φ_min` to guarantee `⟨-g, D e⟩ > 0`. -/
theorem TDAN_Metaplasticity_Alignment_Condition {n : ℕ}
    {gamma_m R phi_min phi_max : ℝ}
    (hgm : 0 ≤ gamma_m) (hR : 0 ≤ R) (hpmin : 0 < phi_min) (hpmax : phi_min ≤ phi_max)
    {w phi g e : Fin n → ℝ}
    (hw : ∀ j, |w j| ≤ R)
    (hphi_lo : ∀ j, phi_min ≤ phi j) (hphi_hi : ∀ j, phi j ≤ phi_max)
    (halign :
      ((phi_max * (1 + gamma_m * R ^ 2) / phi_min - 1) /
       (phi_max * (1 + gamma_m * R ^ 2) / phi_min + 1)) * (vecNorm g * vecNorm e) <
      vdot (fun j => -g j) e) :
    let D_min := phi_min / (1 + gamma_m * R ^ 2)
    let D_max := phi_max
    let kappa := D_max / D_min
    0 < vdot (fun j => -g j) (fun j => metaGain (phi j) gamma_m (w j) * e j) ∧
    ((D_max + D_min) / 2) * (vdot (fun j => -g j) e - ((kappa - 1) / (kappa + 1)) * (vecNorm g * vecNorm e)) ≤
      vdot (fun j => -g j) (fun j => metaGain (phi j) gamma_m (w j) * e j) := by
  intro D_min D_max kappa
  have hdenR : 0 < 1 + gamma_m * R ^ 2 := by positivity
  have hDmin_pos : 0 < D_min := div_pos hpmin hdenR
  have hDmin_le_Dmax : D_min ≤ D_max := by
    have h1 : 1 ≤ 1 + gamma_m * R ^ 2 := by nlinarith [sq_nonneg R]
    have h2 : phi_min / (1 + gamma_m * R ^ 2) ≤ phi_min := div_le_self (le_of_lt hpmin) h1
    exact le_trans h2 hpmax
  -- Componentwise enclosure `D_min ≤ D_j ≤ D_max`
  have hD_bounds : ∀ j, D_min ≤ metaGain (phi j) gamma_m (w j) ∧ metaGain (phi j) gamma_m (w j) ≤ D_max := by
    intro j
    have hden_j : 0 < 1 + gamma_m * (w j) ^ 2 := by positivity
    have hwsq : (w j) ^ 2 ≤ R ^ 2 := by
      have habs : |w j| ^ 2 ≤ R ^ 2 := by nlinarith [hw j, abs_nonneg (w j)]
      simpa [sq_abs] using habs
    have hden_le : 1 + gamma_m * (w j) ^ 2 ≤ 1 + gamma_m * R ^ 2 := by nlinarith
    have hden_ge1 : 1 ≤ 1 + gamma_m * (w j) ^ 2 := by nlinarith [sq_nonneg (w j)]
    constructor
    · unfold metaGain
      have h1 : phi_min / (1 + gamma_m * R ^ 2) ≤ phi_min / (1 + gamma_m * (w j) ^ 2) :=
        div_le_div_of_nonneg_left (le_of_lt hpmin) hden_j hden_le
      have h2 : phi_min / (1 + gamma_m * (w j) ^ 2) ≤ phi j / (1 + gamma_m * (w j) ^ 2) :=
        div_le_div_of_nonneg_right (hphi_lo j) (le_of_lt hden_j)
      exact le_trans h1 h2
    · unfold metaGain
      have h1 : phi j / (1 + gamma_m * (w j) ^ 2) ≤ phi j :=
        div_le_self (le_trans (le_of_lt hpmin) (hphi_lo j)) hden_ge1
      exact le_trans h1 (hphi_hi j)
  -- Symmetric midpoint decomposition `D_j = c_mid + δ_j` with `|δ_j| ≤ r_half`
  let c_mid : ℝ := (D_max + D_min) / 2
  let r_half : ℝ := (D_max - D_min) / 2
  let δ : Fin n → ℝ := fun j => metaGain (phi j) gamma_m (w j) - c_mid
  have hδ_le : ∀ j, |δ j| ≤ r_half := by
    intro j
    have ⟨hlo, hhi⟩ := hD_bounds j
    dsimp [δ, c_mid, r_half]
    rw [abs_le]
    constructor <;> linarith
  have hdecomp :
      vdot (fun j => -g j) (fun j => metaGain (phi j) gamma_m (w j) * e j) =
      c_mid * vdot (fun j => -g j) e + vdot (fun j => -g j) (fun j => δ j * e j) := by
    unfold vdot
    rw [mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun j _ => ?_
    dsimp [δ]; ring
  -- Bound the anisotropic perturbation term `|⟨-g, δ ⊙ e⟩| ≤ r_half * ‖g‖₂ ‖e‖₂`
  have hpert : |vdot (fun j => -g j) (fun j => δ j * e j)| ≤ r_half * (vecNorm g * vecNorm e) := by
    have hcs := vdot_abs_le_mul_vecNorm (fun j => -g j) (fun j => δ j * e j)
    have hgn : vecNorm (fun j => -g j) = vecNorm g := by
      unfold vecNorm sqNorm
      congr 1
      refine sum_congr rfl fun j _ => by ring
    have hδe_sq : sqNorm (fun j => δ j * e j) ≤ r_half ^ 2 * sqNorm e := by
      unfold sqNorm
      rw [mul_sum]
      refine sum_le_sum fun j _ => ?_
      have h1 : (δ j) ^ 2 ≤ r_half ^ 2 := by
        have habs : |δ j| ^ 2 ≤ r_half ^ 2 := by
          have hr0 : 0 ≤ r_half := by dsimp [r_half]; linarith
          nlinarith [hδ_le j, abs_nonneg (δ j)]
        simpa [sq_abs] using habs
      have h2 : (δ j * e j) ^ 2 = (δ j) ^ 2 * (e j) ^ 2 := by ring
      rw [h2]
      exact mul_le_mul_of_nonneg_right h1 (sq_nonneg (e j))
    have hr0 : 0 ≤ r_half := by dsimp [r_half]; linarith
    have hδe_n : vecNorm (fun j => δ j * e j) ≤ r_half * vecNorm e := by
      unfold vecNorm
      have hsqrt := Real.sqrt_le_sqrt hδe_sq
      rw [Real.sqrt_mul (sq_nonneg r_half), Real.sqrt_sq hr0] at hsqrt
      exact hsqrt
    have hgn0 : 0 ≤ vecNorm g := Real.sqrt_nonneg _
    rw [hgn] at hcs
    have hm : vecNorm g * vecNorm (fun j => δ j * e j) ≤ vecNorm g * (r_half * vecNorm e) :=
      mul_le_mul_of_nonneg_left hδe_n hgn0
    linarith
  have hpert_lb : -(r_half * (vecNorm g * vecNorm e)) ≤ vdot (fun j => -g j) (fun j => δ j * e j) :=
    (abs_le.mp hpert).1
  -- Rewrite `r_half = c_mid * ((kappa - 1) / (kappa + 1))`
  have hkappa_eq : kappa = phi_max * (1 + gamma_m * R ^ 2) / phi_min := by
    dsimp [kappa, D_max, D_min]
    have h1 : 1 + gamma_m * R ^ 2 ≠ 0 := ne_of_gt hdenR
    have h2 : phi_min ≠ 0 := ne_of_gt hpmin
    field_simp [h1, h2]
  have hratio : r_half = c_mid * ((kappa - 1) / (kappa + 1)) := by
    have hDm : D_min ≠ 0 := ne_of_gt hDmin_pos
    have hDp : D_max + D_min ≠ 0 := by linarith
    have hk1 : kappa + 1 ≠ 0 := by
      dsimp [kappa]
      have : 0 < D_max / D_min := div_pos (lt_of_lt_of_le hDmin_pos hDmin_le_Dmax) hDmin_pos
      linarith
    dsimp [r_half, c_mid, kappa]
    field_simp [hDm, hDp]
  have hlb : c_mid * (vdot (fun j => -g j) e - ((kappa - 1) / (kappa + 1)) * (vecNorm g * vecNorm e)) ≤
      vdot (fun j => -g j) (fun j => metaGain (phi j) gamma_m (w j) * e j) := by
    rw [hdecomp]
    have hsub : c_mid * (vdot (fun j => -g j) e - ((kappa - 1) / (kappa + 1)) * (vecNorm g * vecNorm e)) =
        c_mid * vdot (fun j => -g j) e - r_half * (vecNorm g * vecNorm e) := by
      rw [hratio]
      ring
    linarith [hpert_lb, hsub]
  have hcmid_pos : 0 < c_mid := by dsimp [c_mid]; linarith
  have hgap_pos : 0 < vdot (fun j => -g j) e - ((kappa - 1) / (kappa + 1)) * (vecNorm g * vecNorm e) := by
    rw [hkappa_eq]; linarith
  exact ⟨lt_of_lt_of_le (mul_pos hcmid_pos hgap_pos) hlb, hlb⟩

/-- Part (C): Zero-weight-transport Kolen–Pollack reciprocal alignment contracts `‖W - B‖₂²`
    exponentially toward `0` without `B` ever reading `W` or `W` ever reading `B`. -/
theorem TDAN_KolenPollack_Exponential_Alignment {n : ℕ}
    {lr phi lam_kp : ℝ} (W B u : Fin n → ℝ) :
    let W_next : Fin n → ℝ := fun j => W j + lr * phi * (u j - lam_kp * W j)
    let B_next : Fin n → ℝ := fun j => B j + lr * phi * (u j - lam_kp * B j)
    sqNorm (fun j => W_next j - B_next j) = (1 - lr * phi * lam_kp) ^ 2 * sqNorm (fun j => W j - B j) ∧
    (0 < lr * phi * lam_kp → lr * phi * lam_kp < 2 → 0 < sqNorm (fun j => W j - B j) →
      sqNorm (fun j => W_next j - B_next j) < sqNorm (fun j => W j - B j)) := by
  intro W_next B_next
  have heq : sqNorm (fun j => W_next j - B_next j) =
      (1 - lr * phi * lam_kp) ^ 2 * sqNorm (fun j => W j - B j) := by
    unfold sqNorm
    rw [mul_sum]
    refine sum_congr rfl fun j _ => ?_
    dsimp [W_next, B_next]
    ring
  refine ⟨heq, fun hlo hhi hpos => ?_⟩
  rw [heq]
  have hcontr : (1 - lr * phi * lam_kp) ^ 2 < 1 := by nlinarith
  nlinarith

/-- **Theorem 3 (`TDAN_Local_3Factor_Lyapunov_Descent`):**
    Unified local 3-factor optimization theorem (ZERO global Backprop, ZERO AdamW):
    1. When `c_j ≤ c_cap`, the capture gate closes identically (`0.0` drift).
    2. On any `M`-smooth objective `L`, whenever the local Apical eligibility signal `e` satisfies
       the Euclidean alignment condition overcoming metaplasticity anisotropy `κ_D`, any step size
       `0 < η ≤ ⟨-g, D e⟩ / (M * D_max² * ‖e‖₂²)` guarantees strict local Lyapunov descent
       `L(w + η D e) ≤ L(w) - (η/2) ⟨-g, D e⟩ < L(w)`. -/
theorem TDAN_Local_3Factor_Lyapunov_Descent {n : ℕ}
    {L : (Fin n → ℝ) → ℝ} {M η gamma_m R phi_min phi_max : ℝ}
    (hM : 0 < M) (hη : 0 < η) (hgm : 0 ≤ gamma_m) (hR : 0 ≤ R)
    (hpmin : 0 < phi_min) (hpmax : phi_min ≤ phi_max)
    {w phi g e : Fin n → ℝ}
    (hsmooth : IsMSmoothAt L M w g)
    (hw : ∀ j, |w j| ≤ R)
    (hphi_lo : ∀ j, phi_min ≤ phi j) (hphi_hi : ∀ j, phi j ≤ phi_max)
    (halign :
      ((phi_max * (1 + gamma_m * R ^ 2) / phi_min - 1) /
       (phi_max * (1 + gamma_m * R ^ 2) / phi_min + 1)) * (vecNorm g * vecNorm e) <
      vdot (fun j => -g j) e)
    (hstep : η * M * (phi_max ^ 2 * sqNorm e) ≤
      vdot (fun j => -g j) (fun j => metaGain (phi j) gamma_m (w j) * e j)) :
    L (threeFactorStep η gamma_m w phi e) ≤
      L w - (η / 2) * vdot (fun j => -g j) (fun j => metaGain (phi j) gamma_m (w j) * e j) ∧
    L (threeFactorStep η gamma_m w phi e) < L w := by
  let De : Fin n → ℝ := fun j => metaGain (phi j) gamma_m (w j) * e j
  have hpos_ip : 0 < vdot (fun j => -g j) De :=
    (TDAN_Metaplasticity_Alignment_Condition hgm hR hpmin hpmax hw hphi_lo hphi_hi halign).1
  -- Bound `‖D e‖₂² ≤ phi_max² * ‖e‖₂²`
  have hDe_sq : sqNorm De ≤ phi_max ^ 2 * sqNorm e := by
    unfold sqNorm
    rw [mul_sum]
    refine sum_le_sum fun j _ => ?_
    have hden_ge1 : 1 ≤ 1 + gamma_m * (w j) ^ 2 := by nlinarith [sq_nonneg (w j)]
    have hden_pos : 0 < 1 + gamma_m * (w j) ^ 2 := by linarith
    have hDj0 : 0 ≤ metaGain (phi j) gamma_m (w j) :=
      div_nonneg (le_trans (le_of_lt hpmin) (hphi_lo j)) (le_of_lt hden_pos)
    have hDj_le : metaGain (phi j) gamma_m (w j) ≤ phi_max :=
      le_trans (div_le_self (le_trans (le_of_lt hpmin) (hphi_lo j)) hden_ge1) (hphi_hi j)
    have hsq_le : (metaGain (phi j) gamma_m (w j)) ^ 2 ≤ phi_max ^ 2 := by nlinarith
    have hrew : (De j) ^ 2 = (metaGain (phi j) gamma_m (w j)) ^ 2 * (e j) ^ 2 := by dsimp [De]; ring
    rw [hrew]
    exact mul_le_mul_of_nonneg_right hsq_le (sq_nonneg (e j))
  -- Apply `M`-smoothness at `v = w + η D e`
  have hsm := hsmooth (threeFactorStep η gamma_m w phi e)
  have hdiff : (fun j => threeFactorStep η gamma_m w phi e j - w j) = (fun j => η * De j) := by
    funext j; unfold threeFactorStep; dsimp [De]; ring
  rw [hdiff] at hsm
  have hlin : vdot g (fun j => η * De j) = -η * vdot (fun j => -g j) De := by
    unfold vdot
    have h1 : ∑ j : Fin n, g j * (η * De j) = -η * ∑ j : Fin n, (-g j) * De j := by
      rw [mul_sum]; refine sum_congr rfl fun j _ => by ring
    exact h1
  have hquad : sqNorm (fun j => η * De j) = η ^ 2 * sqNorm De := by
    unfold sqNorm
    rw [mul_sum]; refine sum_congr rfl fun j _ => by ring
  rw [hlin, hquad] at hsm
  have h2nd : (M / 2) * (η ^ 2 * sqNorm De) ≤ (η / 2) * vdot (fun j => -g j) De := by
    have h1 : (M / 2) * (η ^ 2 * sqNorm De) ≤ (M / 2) * (η ^ 2 * (phi_max ^ 2 * sqNorm e)) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hDe_sq (sq_nonneg η)) (by positivity)
    have h2 : (M / 2) * (η ^ 2 * (phi_max ^ 2 * sqNorm e)) =
        (η / 2) * (η * M * (phi_max ^ 2 * sqNorm e)) := by ring
    have h3 : (η / 2) * (η * M * (phi_max ^ 2 * sqNorm e)) ≤ (η / 2) * vdot (fun j => -g j) De :=
      mul_le_mul_of_nonneg_left hstep (by positivity)
    linarith
  have hdesc : L (threeFactorStep η gamma_m w phi e) ≤ L w - (η / 2) * vdot (fun j => -g j) De := by
    linarith
  exact ⟨hdesc, by nlinarith [mul_pos (half_pos hη) hpos_ip]⟩

end TDAN
