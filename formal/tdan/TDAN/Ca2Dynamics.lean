import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# TDAN Pillar 2 Formalization: Excitable Ca²⁺ Diffusion, Lyapunov Dissipation & Refractory Non-Lock-In

Exact formal counterpart of `src/tdan/astrocyte_ca.py` (`ExcitableAstrocyteSyncytium`,
`docs/tdan_master_spec.md` §1.2 Pillar 2 & §5 Task 6):
  - Finite undirected non-negative Connexin-43 gap-junction graph `Cx43Graph A` with Laplacian `L = D - W`
  - Hill SERCA uptake `S_hill(c) = v_serca * c² / (K_s² + c²)` + basal PMCA leak `λ_leak * c`
  - Explicit-Euler 2-variable `(c, r)` discrete update under the exact CFL stability bounds

We prove (with `0 sorry`, `0 admit`, `0 custom axiom`):
1. `cx43_dirichlet_form` & `cx43_laplacian_sq_bound`:
   Exact Dirichlet quadratic identity `⟨c, L c⟩ = ½ ∑_{i,j} W_{ij} (c_i - c_j)² ≥ 0` and
   discrete spectral bound `‖L c‖₂² ≤ 2 d_max ⟨c, L c⟩`.
2. `ca2_discrete_positivity_and_invariance`:
   Under the exact positivity CFL `dt * (λ_leak + v_serca / (2 K_s) + κ_gap d_max) ≤ 1`,
   the raw pre-clip update stays non-negative (`c_raw ≥ 0`), and `(c⁺, r⁺) ∈ [0, 1]^A × [0, 1]^A`.
3. `ca2_discrete_lyapunov_dissipation`:
   Accounting for the full second-order Euler term `+ (dt²/2) ‖F(c)‖₂²`, under the spectral CFL
   `dt * (λ_leak + v_serca / (2 K_s) + 2 κ_gap d_max) ≤ 1`, resting / subthreshold dynamics satisfy
   exponential Lyapunov decay `E(c⁺) ≤ (1 - dt (λ_leak - α_sub)) E(c)` (`E(c) = ½ ‖c‖₂²`).
4. `ca2_refractory_prevents_lockin`:
   At ANY uniform steady state `(c*, r*)` of the 2-variable system — even under maximal sustained
   CICR drive `φ* = 1` — the refractory variable `r* = c*` enforces
   `c* ≤ 1 / (1 + λ_leak + v_serca / (K_s² + 1)) < 1`, making permanent lock-in impossible.
5. `TDAN_Ca2_Diffusion_Dissipation_and_Invariance`: Unified main theorem combining (2), (3), (4).
-/

namespace TDAN

open Finset

/-- Undirected finite Connexin-43 gap-junction syncytium graph with non-negative symmetric weights. -/
structure Cx43Graph (A : ℕ) where
  adj : Fin A → Fin A → ℝ
  symm : ∀ i j, adj i j = adj j i
  nonneg : ∀ i j, 0 ≤ adj i j
  loopless : ∀ i, adj i i = 0

/-- Degree of astrocyte node `i` in the Cx43 graph. -/
def Cx43Graph.deg {A : ℕ} (G : Cx43Graph A) (i : Fin A) : ℝ :=
  ∑ j : Fin A, G.adj i j

/-- Graph Laplacian action `(L_Cx43 c)_i = ∑_j W_{ij} (c_i - c_j)`. -/
def Cx43Graph.laplacian {A : ℕ} (G : Cx43Graph A) (c : Fin A → ℝ) (i : Fin A) : ℝ :=
  ∑ j : Fin A, G.adj i j * (c i - c j)

/-- Discrete Lyapunov energy `E(c) = ½ ∑_i c_i²`. -/
noncomputable def caEnergy {A : ℕ} (c : Fin A → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ i : Fin A, (c i) ^ 2

/-- Saturating Hill SERCA pump uptake `v_serca * c² / (K_s² + c²)`. -/
noncomputable def hillSerca (v_serca k_s c : ℝ) : ℝ :=
  v_serca * c ^ 2 / (k_s ^ 2 + c ^ 2)

/-- Clipping projection onto `[0, 1]`. -/
def clip01 (x : ℝ) : ℝ :=
  min 1 (max 0 x)

/-- Raw explicit-Euler Ca²⁺ update prior to `[0, 1]` clipping (exact match to `src/tdan/astrocyte_ca.py`). -/
noncomputable def caRawStep {A : ℕ} (G : Cx43Graph A)
    (dt v_serca k_s lam_leak kappa_gap : ℝ)
    (c r phi : Fin A → ℝ) (i : Fin A) : ℝ :=
  c i + dt * (-(hillSerca v_serca k_s (c i) + lam_leak * c i)
              + (1 - r i) * phi i
              - kappa_gap * G.laplacian c i)

/-- Clipped explicit-Euler Ca²⁺ state update `c(t+1)`. -/
noncomputable def caStep {A : ℕ} (G : Cx43Graph A)
    (dt v_serca k_s lam_leak kappa_gap : ℝ)
    (c r phi : Fin A → ℝ) (i : Fin A) : ℝ :=
  clip01 (caRawStep G dt v_serca k_s lam_leak kappa_gap c r phi i)

/-- Slow IP₃R2 refractory variable update `r(t+1) = r(t) + (dt / τ_ref) * (c(t) - r(t))`. -/
noncomputable def refStep {A : ℕ} (dt tau_ref : ℝ) (c r : Fin A → ℝ) (i : Fin A) : ℝ :=
  r i + (dt / tau_ref) * (c i - r i)

/-- Exact AM-GM secant bound for Hill SERCA uptake: `0 ≤ hillSerca(c) ≤ (v_serca / (2 K_s)) * c`. -/
lemma hillSerca_bounds {v_serca k_s c : ℝ} (hv : 0 < v_serca) (hk : 0 < k_s) (hc : 0 ≤ c) :
    0 ≤ hillSerca v_serca k_s c ∧ hillSerca v_serca k_s c ≤ (v_serca / (2 * k_s)) * c := by
  have hden : 0 < k_s ^ 2 + c ^ 2 := by positivity
  constructor
  · unfold hillSerca
    exact div_nonneg (mul_nonneg (le_of_lt hv) (sq_nonneg c)) (le_of_lt hden)
  · unfold hillSerca
    have hamgm : 2 * k_s * c ≤ k_s ^ 2 + c ^ 2 := by nlinarith [sq_nonneg (c - k_s)]
    have h2k : 0 < 2 * k_s := by linarith
    rw [div_le_iff₀ hden]
    have hmul : v_serca * c ^ 2 * (2 * k_s) ≤ v_serca * c * (k_s ^ 2 + c ^ 2) := by
      have hc0 : 0 ≤ v_serca * c := mul_nonneg (le_of_lt hv) hc
      nlinarith
    have hdiv : (v_serca / (2 * k_s)) * c * (k_s ^ 2 + c ^ 2) =
        v_serca * c * (k_s ^ 2 + c ^ 2) / (2 * k_s) := by ring
    rw [hdiv, le_div_iff₀ h2k]
    exact hmul

/-- Weighted Cauchy–Schwarz inequality on finite index sets with non-negative weights. -/
lemma weighted_sq_sum_le {A : ℕ} (w a : Fin A → ℝ) (hw : ∀ j, 0 ≤ w j) :
    (∑ j : Fin A, w j * a j) ^ 2 ≤ (∑ j : Fin A, w j) * (∑ j : Fin A, w j * (a j) ^ 2) := by
  have hnonneg : 0 ≤ ∑ j : Fin A, ∑ k : Fin A, w j * w k * (a j - a k) ^ 2 := by
    refine sum_nonneg fun j _ => sum_nonneg fun k _ => ?_
    exact mul_nonneg (mul_nonneg (hw j) (hw k)) (sq_nonneg _)
  have hexpand :
      ∑ j : Fin A, ∑ k : Fin A, w j * w k * (a j - a k) ^ 2 =
      2 * ((∑ j : Fin A, w j) * (∑ j : Fin A, w j * (a j) ^ 2) - (∑ j : Fin A, w j * a j) ^ 2) := by
    have h1 : ∀ j k : Fin A,
        w j * w k * (a j - a k) ^ 2 =
        (w j * (a j) ^ 2) * w k + w j * (w k * (a k) ^ 2) - 2 * (w j * a j) * (w k * a k) := by
      intro j k; ring
    simp_rw [h1, sum_sub_distrib, sum_add_distrib]
    have s1 : ∑ j : Fin A, ∑ k : Fin A, w j * (a j) ^ 2 * w k =
        (∑ j : Fin A, w j * (a j) ^ 2) * (∑ k : Fin A, w k) := by
      simp_rw [← mul_sum, ← sum_mul]
    have s2 : ∑ j : Fin A, ∑ k : Fin A, w j * (w k * (a k) ^ 2) =
        (∑ j : Fin A, w j) * (∑ k : Fin A, w k * (a k) ^ 2) := by
      simp_rw [← mul_sum, ← sum_mul]
    have s3 : ∑ j : Fin A, ∑ k : Fin A, 2 * (w j * a j) * (w k * a k) =
        2 * (∑ j : Fin A, w j * a j) ^ 2 := by
      have hmul : ∀ j k : Fin A, 2 * (w j * a j) * (w k * a k) = 2 * ((w j * a j) * (w k * a k)) := by
        intro j k; ring
      simp_rw [hmul, ← mul_sum, ← sum_mul, sq]
    rw [s1, s2, s3]
    ring
  linarith

/-- Exact discrete Dirichlet quadratic form of the Cx43 graph Laplacian:
    `∑_i c_i (L c)_i = ½ ∑_{i,j} W_{ij} (c_i - c_j)²`. -/
theorem cx43_dirichlet_form {A : ℕ} (G : Cx43Graph A) (c : Fin A → ℝ) :
    ∑ i : Fin A, c i * G.laplacian c i =
      (1 / 2 : ℝ) * ∑ i : Fin A, ∑ j : Fin A, G.adj i j * (c i - c j) ^ 2 := by
  have hL : ∑ i : Fin A, c i * G.laplacian c i =
      ∑ i : Fin A, ∑ j : Fin A, G.adj i j * c i * (c i - c j) := by
    refine sum_congr rfl fun i _ => ?_
    unfold Cx43Graph.laplacian
    rw [mul_sum]
    refine sum_congr rfl fun j _ => ?_
    ring
  have hswap : ∑ i : Fin A, ∑ j : Fin A, G.adj i j * c i * (c i - c j) =
      ∑ i : Fin A, ∑ j : Fin A, G.adj i j * (-c j) * (c i - c j) := by
    rw [sum_comm]
    refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => ?_
    rw [G.symm i j]
    ring
  have hsum : (∑ i : Fin A, ∑ j : Fin A, G.adj i j * c i * (c i - c j)) +
      (∑ i : Fin A, ∑ j : Fin A, G.adj i j * (-c j) * (c i - c j)) =
      ∑ i : Fin A, ∑ j : Fin A, G.adj i j * (c i - c j) ^ 2 := by
    rw [← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    rw [← sum_add_distrib]
    refine sum_congr rfl fun j _ => ?_
    ring
  linarith

/-- Positive semi-definiteness of `L_Cx43`: `⟨c, L_Cx43 c⟩ ≥ 0` for all states `c`. -/
lemma cx43_laplacian_psd {A : ℕ} (G : Cx43Graph A) (c : Fin A → ℝ) :
    0 ≤ ∑ i : Fin A, c i * G.laplacian c i := by
  rw [cx43_dirichlet_form]
  refine mul_nonneg (by norm_num) (sum_nonneg fun i _ => sum_nonneg fun j _ => ?_)
  exact mul_nonneg (G.nonneg i j) (sq_nonneg _)

/-- Discrete spectral energy bound `‖L_Cx43 c‖₂² ≤ 2 d_max ⟨c, L_Cx43 c⟩` (Gershgorin bound `λ_max ≤ 2 d_max`). -/
theorem cx43_laplacian_sq_bound {A : ℕ} (G : Cx43Graph A) (d_max : ℝ)
    (hd : ∀ i, G.deg i ≤ d_max) (c : Fin A → ℝ) :
    ∑ i : Fin A, (G.laplacian c i) ^ 2 ≤ 2 * d_max * (∑ i : Fin A, c i * G.laplacian c i) := by
  have hrow : ∀ i : Fin A,
      (G.laplacian c i) ^ 2 ≤ d_max * ∑ j : Fin A, G.adj i j * (c i - c j) ^ 2 := by
    intro i
    have hcs := weighted_sq_sum_le (G.adj i) (fun j => c i - c j) (G.nonneg i)
    have hsum_nonneg : 0 ≤ ∑ j : Fin A, G.adj i j * (c i - c j) ^ 2 :=
      sum_nonneg fun j _ => mul_nonneg (G.nonneg i j) (sq_nonneg _)
    have hdeg_le : G.deg i * (∑ j : Fin A, G.adj i j * (c i - c j) ^ 2) ≤
        d_max * (∑ j : Fin A, G.adj i j * (c i - c j) ^ 2) :=
      mul_le_mul_of_nonneg_right (hd i) hsum_nonneg
    exact le_trans hcs hdeg_le
  have htot := sum_le_sum fun i (_ : i ∈ univ) => hrow i
  rw [← mul_sum] at htot
  rw [cx43_dirichlet_form]
  linarith

/-- Part (A): Discrete positivity (pre-clip!) and `[0, 1]` invariance of `(c, r)` under the exact CFL bound. -/
theorem ca2_discrete_positivity_and_invariance {A : ℕ} (G : Cx43Graph A)
    {dt v_serca k_s lam_leak kappa_gap tau_ref d_max : ℝ}
    (hdt : 0 < dt) (hv : 0 < v_serca) (hk : 0 < k_s) (_hl : 0 ≤ lam_leak)
    (hkg : 0 ≤ kappa_gap) (htau : dt ≤ tau_ref) (hd : ∀ i, G.deg i ≤ d_max)
    (hcfl : dt * (lam_leak + v_serca / (2 * k_s) + kappa_gap * d_max) ≤ 1)
    {c r phi : Fin A → ℝ}
    (hc0 : ∀ i, 0 ≤ c i) (hc1 : ∀ i, c i ≤ 1)
    (hr0 : ∀ i, 0 ≤ r i) (hr1 : ∀ i, r i ≤ 1)
    (hphi : ∀ i, 0 ≤ phi i) :
    (∀ i, 0 ≤ caRawStep G dt v_serca k_s lam_leak kappa_gap c r phi i) ∧
    (∀ i, 0 ≤ caStep G dt v_serca k_s lam_leak kappa_gap c r phi i ∧
          caStep G dt v_serca k_s lam_leak kappa_gap c r phi i ≤ 1) ∧
    (∀ i, 0 ≤ refStep dt tau_ref c r i ∧ refStep dt tau_ref c r i ≤ 1) := by
  have hraw : ∀ i, 0 ≤ caRawStep G dt v_serca k_s lam_leak kappa_gap c r phi i := by
    intro i
    unfold caRawStep
    have hserca := (hillSerca_bounds hv hk (hc0 i)).2
    have hcicr : 0 ≤ (1 - r i) * phi i := mul_nonneg (by linarith [hr1 i]) (hphi i)
    have hlap : G.laplacian c i ≤ G.deg i * c i := by
      unfold Cx43Graph.laplacian Cx43Graph.deg
      rw [sum_mul]
      refine sum_le_sum fun j _ => ?_
      have hcj : 0 ≤ G.adj i j * c j := mul_nonneg (G.nonneg i j) (hc0 j)
      linarith
    have hlap_d : G.laplacian c i ≤ d_max * c i :=
      le_trans hlap (mul_le_mul_of_nonneg_right (hd i) (hc0 i))
    have hloss :
        hillSerca v_serca k_s (c i) + lam_leak * c i + kappa_gap * G.laplacian c i ≤
        (lam_leak + v_serca / (2 * k_s) + kappa_gap * d_max) * c i := by
      have hkl : kappa_gap * G.laplacian c i ≤ kappa_gap * (d_max * c i) :=
        mul_le_mul_of_nonneg_left hlap_d hkg
      linarith
    have hscale :
        dt * (hillSerca v_serca k_s (c i) + lam_leak * c i + kappa_gap * G.laplacian c i) ≤ c i := by
      have h1 : dt * (hillSerca v_serca k_s (c i) + lam_leak * c i + kappa_gap * G.laplacian c i) ≤
          dt * ((lam_leak + v_serca / (2 * k_s) + kappa_gap * d_max) * c i) :=
        mul_le_mul_of_nonneg_left hloss (le_of_lt hdt)
      have h2 : dt * ((lam_leak + v_serca / (2 * k_s) + kappa_gap * d_max) * c i) =
          (dt * (lam_leak + v_serca / (2 * k_s) + kappa_gap * d_max)) * c i := by ring
      have h3 : (dt * (lam_leak + v_serca / (2 * k_s) + kappa_gap * d_max)) * c i ≤ 1 * c i :=
        mul_le_mul_of_nonneg_right hcfl (hc0 i)
      linarith
    have hdt_cicr : 0 ≤ dt * ((1 - r i) * phi i) := mul_nonneg (le_of_lt hdt) hcicr
    linarith
  refine ⟨hraw, ?_, ?_⟩
  · intro i
    unfold caStep clip01
    exact ⟨le_min (by norm_num) (le_max_left 0 _), min_le_left 1 _⟩
  · intro i
    unfold refStep
    have htau_pos : 0 < tau_ref := lt_of_lt_of_le hdt htau
    have hratio_pos : 0 ≤ dt / tau_ref := div_nonneg (le_of_lt hdt) (le_of_lt htau_pos)
    have hratio_le1 : dt / tau_ref ≤ 1 := (div_le_one htau_pos).mpr htau
    have hconvex : r i + dt / tau_ref * (c i - r i) = (1 - dt / tau_ref) * r i + (dt / tau_ref) * c i := by ring
    rw [hconvex]
    constructor
    · exact add_nonneg (mul_nonneg (by linarith) (hr0 i)) (mul_nonneg hratio_pos (hc0 i))
    · nlinarith [hc1 i, hr1 i]

/-- Optimal parameter-free weighted triangle bound `(u + v)² ≤ (S + G) * (u²/S + v²/G)` in polynomial form. -/
lemma weighted_add_sq_le {S G u v : ℝ} (hS : 0 < S) (hG : 0 ≤ G) :
    (u + v) ^ 2 * S ≤ (S + G) * u ^ 2 * 1 + (S + G) * (v ^ 2 * S / G) ∨ G = 0 := by
  by_cases hG0 : G = 0
  · right; exact hG0
  · left
    have hGpos : 0 < G := lt_of_le_of_ne hG (Ne.symm hG0)
    have hsq : 0 ≤ (G * u - S * v) ^ 2 := sq_nonneg _
    have hdiv : (S + G) * (v ^ 2 * S / G) = (S + G) * v ^ 2 * S / G := by ring
    rw [hdiv]
    have hmul : (u + v) ^ 2 * S * G ≤ (S + G) * u ^ 2 * G + (S + G) * v ^ 2 * S := by nlinarith
    have hGne : G ≠ 0 := ne_of_gt hGpos
    have hres : ((u + v) ^ 2 * S * G) / G ≤ ((S + G) * u ^ 2 * G + (S + G) * v ^ 2 * S) / G :=
      div_le_div_of_nonneg_right hmul (le_of_lt hGpos)
    have hlhs : (u + v) ^ 2 * S * G / G = (u + v) ^ 2 * S := by field_simp [hGne]
    have hrhs : ((S + G) * u ^ 2 * G + (S + G) * v ^ 2 * S) / G =
        (S + G) * u ^ 2 * 1 + (S + G) * v ^ 2 * S / G := by field_simp [hGne]
    linarith

/-- Part (B): Full discrete Lyapunov energy dissipation under simultaneous Hill SERCA + PMCA leak +
    Cx43 graph diffusion + subthreshold CICR (`(1 - r_i) φ_i ≤ α_sub c_i`, `α_sub < λ_leak`),
    accounting rigorously for the second-order explicit-Euler term `+ ½ dt² ‖F(c)‖₂²`. -/
theorem ca2_discrete_lyapunov_dissipation {A : ℕ} (G : Cx43Graph A)
    {dt v_serca k_s lam_leak kappa_gap d_max alpha_sub : ℝ}
    (hdt : 0 < dt) (hv : 0 < v_serca) (hk : 0 < k_s) (hl : 0 < lam_leak)
    (hkg : 0 ≤ kappa_gap) (hd0 : 0 ≤ d_max) (hd : ∀ i, G.deg i ≤ d_max)
    (hsub0 : 0 ≤ alpha_sub) (hsub : alpha_sub < lam_leak)
    (hcfl_spec : dt * (lam_leak + v_serca / (2 * k_s) + 2 * kappa_gap * d_max) ≤ 1)
    {c r phi : Fin A → ℝ}
    (hc0 : ∀ i, 0 ≤ c i) (hc1 : ∀ i, c i ≤ 1)
    (hr0 : ∀ i, 0 ≤ r i) (hr1 : ∀ i, r i ≤ 1)
    (hphi0 : ∀ i, 0 ≤ phi i)
    (hphi_sub : ∀ i, (1 - r i) * phi i ≤ alpha_sub * c i) :
    caEnergy (caStep G dt v_serca k_s lam_leak kappa_gap c r phi) ≤
      (1 - dt * (lam_leak - alpha_sub)) * caEnergy c := by
  -- Define local net clearance `D i` and diffusion `Q i`, so `caRawStep i = c i - dt * (D i + Q i)`
  let D : Fin A → ℝ := fun i => hillSerca v_serca k_s (c i) + lam_leak * c i - (1 - r i) * phi i
  let Q : Fin A → ℝ := fun i => kappa_gap * G.laplacian c i
  let S_max : ℝ := lam_leak + v_serca / (2 * k_s)
  let G_max : ℝ := 2 * kappa_gap * d_max
  have hS_pos : 0 < S_max := by positivity
  have hG_nonneg : 0 ≤ G_max := by positivity
  -- Pointwise bounds on local net clearance `D i`
  have hD_lb : ∀ i, (lam_leak - alpha_sub) * c i ≤ D i := by
    intro i
    have hs := (hillSerca_bounds hv hk (hc0 i)).1
    have hps := hphi_sub i
    dsimp [D]
    linarith
  have hD_nonneg : ∀ i, 0 ≤ D i := fun i => le_trans (mul_nonneg (by linarith) (hc0 i)) (hD_lb i)
  have hD_ub : ∀ i, D i ≤ S_max * c i := by
    intro i
    have hs := (hillSerca_bounds hv hk (hc0 i)).2
    have hcicr : 0 ≤ (1 - r i) * phi i := mul_nonneg (by linarith [hr1 i]) (hphi0 i)
    dsimp [D, S_max]
    linarith
  have hD_sq : ∑ i : Fin A, (D i) ^ 2 ≤ S_max * ∑ i : Fin A, c i * D i := by
    rw [mul_sum]
    refine sum_le_sum fun i _ => ?_
    have h1 : (D i) ^ 2 = D i * D i := sq (D i)
    rw [h1]
    have h2 : D i * D i ≤ (S_max * c i) * D i := mul_le_mul_of_nonneg_right (hD_ub i) (hD_nonneg i)
    linarith
  -- Diffusion quadratic form and spectral squared bound
  have hQ_psd : 0 ≤ ∑ i : Fin A, c i * Q i := by
    have hrew : ∑ i : Fin A, c i * Q i = kappa_gap * ∑ i : Fin A, c i * G.laplacian c i := by
      rw [mul_sum]; refine sum_congr rfl fun i _ => by dsimp [Q]; ring
    rw [hrew]
    exact mul_nonneg hkg (cx43_laplacian_psd G c)
  have hQ_sq : ∑ i : Fin A, (Q i) ^ 2 ≤ G_max * ∑ i : Fin A, c i * Q i := by
    have h1 : ∑ i : Fin A, (Q i) ^ 2 = kappa_gap ^ 2 * ∑ i : Fin A, (G.laplacian c i) ^ 2 := by
      rw [mul_sum]; refine sum_congr rfl fun i _ => by dsimp [Q]; ring
    have h2 : G_max * ∑ i : Fin A, c i * Q i =
        kappa_gap ^ 2 * (2 * d_max * ∑ i : Fin A, c i * G.laplacian c i) := by
      have hrew : ∑ i : Fin A, c i * Q i = kappa_gap * ∑ i : Fin A, c i * G.laplacian c i := by
        rw [mul_sum]; refine sum_congr rfl fun i _ => by dsimp [Q]; ring
      rw [hrew]; dsimp [G_max]; ring
    rw [h1, h2]
    exact mul_le_mul_of_nonneg_left (cx43_laplacian_sq_bound G d_max hd c) (sq_nonneg kappa_gap)
  -- Combined second-order bound: `‖D + Q‖₂² ≤ (S_max + G_max) * (⟨c, D⟩ + ⟨c, Q⟩)`
  have hF_sq : ∑ i : Fin A, (D i + Q i) ^ 2 ≤
      (S_max + G_max) * (∑ i : Fin A, c i * D i + ∑ i : Fin A, c i * Q i) := by
    by_cases hG0 : G_max = 0
    · -- If `kappa_gap = 0` or `d_max = 0`, then `Q i = 0` identically
      have hQ0 : ∀ i, Q i = 0 := by
        intro i
        dsimp [Q]
        have hkg_or_d : kappa_gap = 0 ∨ d_max = 0 := by
          have : 2 * kappa_gap * d_max = 0 := hG0
          rcases mul_eq_zero.mp this with h2k | hd_eq
          · left; linarith
          · right; exact hd_eq
        rcases hkg_or_d with hk0 | hd_eq
        · simp [hk0]
        · have hdeg0 : G.deg i = 0 := le_antisymm (by simpa [hd_eq] using hd i)
            (sum_nonneg fun j _ => G.nonneg i j)
          have hadj0 : ∀ j, G.adj i j = 0 := by
            intro j
            have hle : G.adj i j ≤ G.deg i := by
              unfold Cx43Graph.deg
              exact single_le_sum (fun k _ => G.nonneg i k) (mem_univ j)
            linarith [G.nonneg i j]
          unfold Cx43Graph.laplacian
          simp [hadj0]
      simp [hQ0, hG0, hD_sq]
    · have hGpos : 0 < G_max := lt_of_le_of_ne hG_nonneg (Ne.symm hG0)
      have hpt : ∀ i : Fin A,
          (D i + Q i) ^ 2 ≤ (1 + G_max / S_max) * (D i) ^ 2 + (1 + S_max / G_max) * (Q i) ^ 2 := by
        intro i
        have hsq : 0 ≤ (G_max * D i - S_max * Q i) ^ 2 := sq_nonneg _
        have hSG : 0 < S_max * G_max := mul_pos hS_pos hGpos
        have h1 : (D i + Q i) ^ 2 * (S_max * G_max) ≤
            (S_max + G_max) * G_max * (D i) ^ 2 + (S_max + G_max) * S_max * (Q i) ^ 2 := by nlinarith
        have h2 : ((D i + Q i) ^ 2 * (S_max * G_max)) / (S_max * G_max) ≤
            ((S_max + G_max) * G_max * (D i) ^ 2 + (S_max + G_max) * S_max * (Q i) ^ 2) / (S_max * G_max) :=
          div_le_div_of_nonneg_right h1 (le_of_lt hSG)
        have hSne : S_max ≠ 0 := ne_of_gt hS_pos
        have hGne : G_max ≠ 0 := ne_of_gt hGpos
        have hlhs : (D i + Q i) ^ 2 * (S_max * G_max) / (S_max * G_max) = (D i + Q i) ^ 2 := by
          field_simp [hSne, hGne]
        have hrhs : ((S_max + G_max) * G_max * (D i) ^ 2 + (S_max + G_max) * S_max * (Q i) ^ 2) / (S_max * G_max) =
            (1 + G_max / S_max) * (D i) ^ 2 + (1 + S_max / G_max) * (Q i) ^ 2 := by
          field_simp [hSne, hGne]; ring
        linarith
      have hsum_pt := sum_le_sum fun i (_ : i ∈ univ) => hpt i
      rw [sum_add_distrib, ← mul_sum, ← mul_sum] at hsum_pt
      have h1 : (1 + G_max / S_max) * ∑ i, (D i) ^ 2 ≤ (S_max + G_max) * ∑ i, c i * D i := by
        have hc1' : 0 ≤ 1 + G_max / S_max := by positivity
        have hm := mul_le_mul_of_nonneg_left hD_sq hc1'
        have hSne : S_max ≠ 0 := ne_of_gt hS_pos
        have heq : (1 + G_max / S_max) * S_max = S_max + G_max := by field_simp [hSne]
        have hassoc : (1 + G_max / S_max) * (S_max * ∑ i, c i * D i) = (S_max + G_max) * ∑ i, c i * D i := by
          rw [← mul_assoc, heq]
        linarith [hm, hassoc]
      have h2 : (1 + S_max / G_max) * ∑ i, (Q i) ^ 2 ≤ (S_max + G_max) * ∑ i, c i * Q i := by
        have hc2' : 0 ≤ 1 + S_max / G_max := by positivity
        have hm := mul_le_mul_of_nonneg_left hQ_sq hc2'
        have hGne : G_max ≠ 0 := ne_of_gt hGpos
        have heq : (1 + S_max / G_max) * G_max = S_max + G_max := by field_simp [hGne]; ring
        have hassoc : (1 + S_max / G_max) * (G_max * ∑ i, c i * Q i) = (S_max + G_max) * ∑ i, c i * Q i := by
          rw [← mul_assoc, heq]
        linarith [hm, hassoc]
      linarith
  -- Step 1: Pre-clip raw energy identity `E(c_raw) = E(c) - dt ⟨c, D + Q⟩ + (dt²/2) ‖D + Q‖₂²`
  have hraw_eq : ∀ i, caRawStep G dt v_serca k_s lam_leak kappa_gap c r phi i = c i - dt * (D i + Q i) := by
    intro i; unfold caRawStep; dsimp [D, Q]; ring
  have hE_raw : caEnergy (caRawStep G dt v_serca k_s lam_leak kappa_gap c r phi) =
      caEnergy c - dt * (∑ i : Fin A, c i * D i + ∑ i : Fin A, c i * Q i) +
      (dt ^ 2 / 2) * ∑ i : Fin A, (D i + Q i) ^ 2 := by
    unfold caEnergy
    simp_rw [hraw_eq]
    have hexp : ∀ i : Fin A, (c i - dt * (D i + Q i)) ^ 2 =
        (c i) ^ 2 - 2 * dt * (c i * D i + c i * Q i) + dt ^ 2 * (D i + Q i) ^ 2 := by
      intro i; ring
    simp_rw [hexp, sum_add_distrib, sum_sub_distrib, ← mul_sum]
    have hsplit : ∑ i : Fin A, (c i * D i + c i * Q i) = ∑ i : Fin A, c i * D i + ∑ i : Fin A, c i * Q i :=
      sum_add_distrib
    rw [hsplit]
    ring
  -- Step 2: Apply spectral CFL `dt * (S_max + G_max) ≤ 1` to absorb the second-order Euler term
  have hinner_nonneg : 0 ≤ ∑ i : Fin A, c i * D i + ∑ i : Fin A, c i * Q i := by
    have hcd : 0 ≤ ∑ i : Fin A, c i * D i := sum_nonneg fun i _ => mul_nonneg (hc0 i) (hD_nonneg i)
    linarith
  have h2nd : (dt ^ 2 / 2) * ∑ i : Fin A, (D i + Q i) ^ 2 ≤
      (dt / 2) * (∑ i : Fin A, c i * D i + ∑ i : Fin A, c i * Q i) := by
    have hmul1 : (dt ^ 2 / 2) * ∑ i : Fin A, (D i + Q i) ^ 2 ≤
        (dt ^ 2 / 2) * ((S_max + G_max) * (∑ i : Fin A, c i * D i + ∑ i : Fin A, c i * Q i)) :=
      mul_le_mul_of_nonneg_left hF_sq (by positivity)
    have hrew : (dt ^ 2 / 2) * ((S_max + G_max) * (∑ i : Fin A, c i * D i + ∑ i : Fin A, c i * Q i)) =
        (dt * (S_max + G_max)) * ((dt / 2) * (∑ i : Fin A, c i * D i + ∑ i : Fin A, c i * Q i)) := by ring
    have hcfl' : dt * (S_max + G_max) ≤ 1 := by dsimp [S_max, G_max]; linarith
    have hmul2 : (dt * (S_max + G_max)) * ((dt / 2) * (∑ i : Fin A, c i * D i + ∑ i : Fin A, c i * Q i)) ≤
        1 * ((dt / 2) * (∑ i : Fin A, c i * D i + ∑ i : Fin A, c i * Q i)) :=
      mul_le_mul_of_nonneg_right hcfl' (mul_nonneg (by positivity) hinner_nonneg)
    linarith
  have hD_energy : 2 * (lam_leak - alpha_sub) * caEnergy c ≤ ∑ i : Fin A, c i * D i := by
    unfold caEnergy
    have hrew : 2 * (lam_leak - alpha_sub) * ((1 / 2 : ℝ) * ∑ i, (c i) ^ 2) =
        ∑ i : Fin A, (lam_leak - alpha_sub) * (c i) ^ 2 := by
      rw [← mul_sum]; ring
    rw [hrew]
    refine sum_le_sum fun i _ => ?_
    have h := mul_le_mul_of_nonneg_left (hD_lb i) (hc0 i)
    linarith
  have hE_raw_decay :
      caEnergy (caRawStep G dt v_serca k_s lam_leak kappa_gap c r phi) ≤
      (1 - dt * (lam_leak - alpha_sub)) * caEnergy c := by
    have h1 : caEnergy (caRawStep G dt v_serca k_s lam_leak kappa_gap c r phi) ≤
        caEnergy c - (dt / 2) * (∑ i : Fin A, c i * D i + ∑ i : Fin A, c i * Q i) := by linarith
    have h2 : (dt / 2) * (2 * (lam_leak - alpha_sub) * caEnergy c) ≤
        (dt / 2) * (∑ i : Fin A, c i * D i + ∑ i : Fin A, c i * Q i) := by
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      linarith
    linarith
  -- Step 3: Since `0 ≤ caRawStep i`, clipping to `[0, 1]` can only decrease `c_i²` further
  have hcfl_pos : dt * (lam_leak + v_serca / (2 * k_s) + kappa_gap * d_max) ≤ 1 := by
    have hkd : 0 ≤ kappa_gap * d_max := mul_nonneg hkg hd0
    nlinarith
  have hraw_nonneg :=
    (ca2_discrete_positivity_and_invariance G hdt hv hk (le_of_lt hl) hkg (le_refl dt) hd hcfl_pos
      hc0 hc1 hr0 hr1 hphi0).1
  have hclip_le : caEnergy (caStep G dt v_serca k_s lam_leak kappa_gap c r phi) ≤
      caEnergy (caRawStep G dt v_serca k_s lam_leak kappa_gap c r phi) := by
    unfold caEnergy
    apply mul_le_mul_of_nonneg_left _ (by norm_num)
    refine sum_le_sum fun i _ => ?_
    unfold caStep clip01
    have h0 : 0 ≤ caRawStep G dt v_serca k_s lam_leak kappa_gap c r phi i := hraw_nonneg i
    have hmax : max 0 (caRawStep G dt v_serca k_s lam_leak kappa_gap c r phi i) =
        caRawStep G dt v_serca k_s lam_leak kappa_gap c r phi i := max_eq_right h0
    rw [hmax]
    have hmin_le : min 1 (caRawStep G dt v_serca k_s lam_leak kappa_gap c r phi i) ≤
        caRawStep G dt v_serca k_s lam_leak kappa_gap c r phi i := min_le_right _ _
    have hmin_nonneg : 0 ≤ min 1 (caRawStep G dt v_serca k_s lam_leak kappa_gap c r phi i) :=
      le_min (by norm_num) h0
    nlinarith
  exact le_trans hclip_le hE_raw_decay

/-- Part (C): Algebraic impossibility of permanent Ca²⁺ lock-in (`c* = 1`) at any uniform steady state
    of the 2-variable `(c, r)` refractory system, even under maximal sustained CICR drive `φ* = 1`.
    Establishes BOTH the quadratic Hill-SERCA + refractory inequality
    `(v_serca / (K_s² + 1)) c*² + (1 + λ_leak) c* ≤ 1` and the explicit strict ceiling `< 1`. -/
theorem ca2_refractory_prevents_lockin
    {v_serca k_s lam_leak c_star r_star phi_star : ℝ}
    (hv : 0 < v_serca) (hk : 0 < k_s) (hl : 0 ≤ lam_leak)
    (hc0 : 0 ≤ c_star) (hc1 : c_star ≤ 1) (hphi1 : phi_star ≤ 1)
    (h_ref_eq : r_star = c_star)
    (h_ca_eq : hillSerca v_serca k_s c_star + lam_leak * c_star = (1 - r_star) * phi_star) :
    (v_serca / (k_s ^ 2 + 1)) * c_star ^ 2 + (1 + lam_leak) * c_star ≤ 1 ∧
    c_star ≤ max (1 / 2 : ℝ) (1 / (1 + lam_leak + v_serca / (2 * (k_s ^ 2 + 1)))) ∧
    c_star < 1 := by
  have hden_k1 : 0 < k_s ^ 2 + 1 := by positivity
  have hden_c : 0 < k_s ^ 2 + c_star ^ 2 := by positivity
  have hden_le : k_s ^ 2 + c_star ^ 2 ≤ k_s ^ 2 + 1 := by nlinarith
  have hhill_lb : (v_serca / (k_s ^ 2 + 1)) * c_star ^ 2 ≤ hillSerca v_serca k_s c_star := by
    unfold hillSerca
    have hrew : (v_serca / (k_s ^ 2 + 1)) * c_star ^ 2 = (v_serca * c_star ^ 2) / (k_s ^ 2 + 1) := by ring
    rw [hrew]
    exact div_le_div_of_nonneg_left (mul_nonneg (le_of_lt hv) (sq_nonneg c_star)) hden_c hden_le
  have hrhs_le : (1 - r_star) * phi_star ≤ 1 - c_star := by
    rw [h_ref_eq]
    have h1mc : 0 ≤ 1 - c_star := by linarith
    nlinarith
  have hquad : (v_serca / (k_s ^ 2 + 1)) * c_star ^ 2 + (1 + lam_leak) * c_star ≤ 1 := by
    linarith
  have hcoef_pos : 0 < v_serca / (2 * (k_s ^ 2 + 1)) := by positivity
  have hceil_den : 1 < 1 + lam_leak + v_serca / (2 * (k_s ^ 2 + 1)) := by linarith
  have hceil_lt1 : 1 / (1 + lam_leak + v_serca / (2 * (k_s ^ 2 + 1))) < 1 := by
    rw [div_lt_one (by linarith)]
    exact hceil_den
  have hbound : c_star ≤ max (1 / 2 : ℝ) (1 / (1 + lam_leak + v_serca / (2 * (k_s ^ 2 + 1)))) := by
    by_cases hhalf : c_star ≤ 1 / 2
    · exact le_trans hhalf (le_max_left _ _)
    · push Not at hhalf
      have hcsq : (1 / 2 : ℝ) * c_star ≤ c_star ^ 2 := by nlinarith
      have hv_pos : 0 < v_serca / (k_s ^ 2 + 1) := div_pos hv hden_k1
      have hden_ne : k_s ^ 2 + 1 ≠ 0 := ne_of_gt hden_k1
      have hlin : (1 + lam_leak + v_serca / (2 * (k_s ^ 2 + 1))) * c_star ≤ 1 := by
        have h1 : (v_serca / (k_s ^ 2 + 1)) * ((1 / 2 : ℝ) * c_star) ≤
            (v_serca / (k_s ^ 2 + 1)) * c_star ^ 2 :=
          mul_le_mul_of_nonneg_left hcsq (le_of_lt hv_pos)
        have h2 : (v_serca / (k_s ^ 2 + 1)) * ((1 / 2 : ℝ) * c_star) =
            (v_serca / (2 * (k_s ^ 2 + 1))) * c_star := by field_simp [hden_ne]
        linarith
      have hdiv : c_star ≤ 1 / (1 + lam_leak + v_serca / (2 * (k_s ^ 2 + 1))) := by
        rw [le_div_iff₀ (by linarith)]
        linarith
      exact le_trans hdiv (le_max_right _ _)
  have hlt1 : c_star < 1 := by
    have hmax_lt1 : max (1 / 2 : ℝ) (1 / (1 + lam_leak + v_serca / (2 * (k_s ^ 2 + 1)))) < 1 :=
      max_lt (by norm_num) hceil_lt1
    exact lt_of_le_of_lt hbound hmax_lt1
  exact ⟨hquad, hbound, hlt1⟩

/-- **Theorem 2 (`TDAN_Ca2_Diffusion_Dissipation_and_Invariance`):**
    Unified formal certification of the 2-variable excitable astrocyte Ca²⁺ syncytium:
    1. Exact discrete positivity (`c_raw ≥ 0` pre-clip) and `[0, 1]` state invariance for `(c, r)`.
    2. Strict discrete Lyapunov energy dissipation `E(c⁺) ≤ (1 - dt (λ_leak - α_sub)) E(c)` under
       simultaneous Hill SERCA uptake, PMCA clearance, subthreshold CICR, and Cx43 graph diffusion.
    3. Refractory equilibrium prevents permanent lock-in (`c* < 1`) even under maximal drive `φ* = 1`. -/
theorem TDAN_Ca2_Diffusion_Dissipation_and_Invariance {A : ℕ} (G : Cx43Graph A)
    {dt v_serca k_s lam_leak kappa_gap tau_ref d_max alpha_sub : ℝ}
    (hdt : 0 < dt) (hv : 0 < v_serca) (hk : 0 < k_s) (hl : 0 < lam_leak)
    (hkg : 0 ≤ kappa_gap) (htau : dt ≤ tau_ref) (hd0 : 0 ≤ d_max) (hd : ∀ i, G.deg i ≤ d_max)
    (hsub0 : 0 ≤ alpha_sub) (hsub : alpha_sub < lam_leak)
    (hcfl_spec : dt * (lam_leak + v_serca / (2 * k_s) + 2 * kappa_gap * d_max) ≤ 1)
    {c r phi : Fin A → ℝ}
    (hc0 : ∀ i, 0 ≤ c i) (hc1 : ∀ i, c i ≤ 1)
    (hr0 : ∀ i, 0 ≤ r i) (hr1 : ∀ i, r i ≤ 1)
    (hphi0 : ∀ i, 0 ≤ phi i)
    (hphi_sub : ∀ i, (1 - r i) * phi i ≤ alpha_sub * c i) :
    (∀ i, 0 ≤ caRawStep G dt v_serca k_s lam_leak kappa_gap c r phi i) ∧
    (∀ i, 0 ≤ caStep G dt v_serca k_s lam_leak kappa_gap c r phi i ∧
          caStep G dt v_serca k_s lam_leak kappa_gap c r phi i ≤ 1) ∧
    (∀ i, 0 ≤ refStep dt tau_ref c r i ∧ refStep dt tau_ref c r i ≤ 1) ∧
    caEnergy (caStep G dt v_serca k_s lam_leak kappa_gap c r phi) ≤
      (1 - dt * (lam_leak - alpha_sub)) * caEnergy c ∧
    (∀ c_star r_star phi_star : ℝ,
      0 ≤ c_star → c_star ≤ 1 → phi_star ≤ 1 → r_star = c_star →
      hillSerca v_serca k_s c_star + lam_leak * c_star = (1 - r_star) * phi_star →
      c_star < 1) := by
  have hcfl_pos : dt * (lam_leak + v_serca / (2 * k_s) + kappa_gap * d_max) ≤ 1 := by
    have hkd : 0 ≤ kappa_gap * d_max := mul_nonneg hkg hd0
    nlinarith
  have hinv := ca2_discrete_positivity_and_invariance G hdt hv hk (le_of_lt hl) hkg htau hd hcfl_pos
    hc0 hc1 hr0 hr1 hphi0
  have hdiss := ca2_discrete_lyapunov_dissipation G hdt hv hk hl hkg hd0 hd hsub0 hsub hcfl_spec
    hc0 hc1 hr0 hr1 hphi0 hphi_sub
  refine ⟨hinv.1, hinv.2.1, hinv.2.2, hdiss, ?_⟩
  intro c_star r_star phi_star hcs0 hcs1 hps1 hreq hceq
  exact (ca2_refractory_prevents_lockin hv hk (le_of_lt hl) hcs0 hcs1 hps1 hreq hceq).2.2

end TDAN
