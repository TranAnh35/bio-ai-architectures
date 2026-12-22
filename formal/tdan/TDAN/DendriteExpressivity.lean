import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

/-!
# TDAN Pillar 1 & Pillar 1×2 Formalization: Dendritic dCaAP/NMDA Expressivity Separation

Exact formal counterpart of `src/tdan/dendrite.py` (`DendriticLayer`, `docs/tdan_master_spec.md` §1.2):
  `dCaAP(a, θ, α) = (a / θ) * exp((1 - (a / θ)^4) / 4) + α * tanh(a / θ)`

We prove (with `0 sorry`, `0 admit`, `0 custom axiom`):
1. `monotone_point_neuron_cannot_solve_xor`: No monotone OR antitone point neuron
   `f(w₁ x₁ + w₂ x₂ + b)` can strictly separate Boolean XOR on `{0, 1}²` in either orientation.
2. `single_dcaap_branch_solves_xor_dale`: A single 3-parameter Dale-compliant (`w₁ > 0, w₂ > 0`)
   dCaAP dendritic branch (`θ = 1, α = 0.05, τ = 0.45`) strictly separates XOR with wide margin.
3. `TDAN_Expressivity_Separation`: Unified separation theorem combining (1) and (2).
4. `TDAN_DSerine_Context_Reversal_Switch`: Shifting ONLY the astrocyte D-serine resonance
   threshold `θ_eff = θ_d * (1 + β_θ * ψ)` from `1` to `2` switches the SAME frozen 3-parameter
   branch from `XOR` to `OR` in one step during `eval()`.
-/

namespace TDAN

/-- Exact non-monotonic dendritic dCaAP/NMDA transfer function implemented in `src/tdan/dendrite.py`. -/
noncomputable def dCaAP (a θ α : ℝ) : ℝ :=
  (a / θ) * Real.exp ((1 - (a / θ) ^ 4) / 4) + α * Real.tanh (a / θ)

/-- Effective D-serine modulated dCaAP resonance threshold `θ_eff = θ_d * (1 + β_θ * ψ)`. -/
def dSerineThreshold (θ_d β_θ ψ : ℝ) : ℝ :=
  θ_d * (1 + β_θ * ψ)

/-- Strict separation of Boolean XOR (`(0,0), (1,1)` on one side of `τ`; `(1,0), (0,1)` on the other). -/
def SeparatesXOR (g : ℝ → ℝ → ℝ) (τ : ℝ) : Prop :=
  (g 0 0 < τ ∧ g 1 1 < τ ∧ τ < g 1 0 ∧ τ < g 0 1) ∨
  (τ < g 0 0 ∧ τ < g 1 1 ∧ g 1 0 < τ ∧ g 0 1 < τ)

/-- Strict separation of Boolean OR (`(0,0) < τ`, while `(1,0), (0,1), (1,1) > τ`). -/
def SeparatesOR (g : ℝ → ℝ → ℝ) (τ : ℝ) : Prop :=
  g 0 0 < τ ∧ τ < g 1 0 ∧ τ < g 0 1 ∧ τ < g 1 1

/-- Strict inequality for `Real.tanh` on positive reals: `0 < tanh x < 1` for `0 < x`. -/
lemma tanh_bounds_pos {x : ℝ} (hx : 0 < x) : 0 < Real.tanh x ∧ Real.tanh x < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hpos_e : 0 < Real.exp x := Real.exp_pos x
  have hpos_ne : 0 < Real.exp (-x) := Real.exp_pos (-x)
  have hlt : Real.exp (-x) < Real.exp x := Real.exp_lt_exp.mpr (by linarith)
  have hden : 0 < (Real.exp x + Real.exp (-x)) / 2 := by linarith
  constructor
  · apply div_pos
    · linarith
    · exact hden
  · rw [div_lt_one hden]
    linarith

/-- Analytic upper bound `Real.exp (-15 / 4) < 64 / 529` derived purely from `1 + t < exp t`. -/
lemma exp_neg_fifteen_fourths_lt : Real.exp (-(15 / 4 : ℝ)) < 64 / 529 := by
  have hstep : (23 / 8 : ℝ) < Real.exp (15 / 8 : ℝ) := by
    have h1 := Real.add_one_lt_exp (by norm_num : (15 / 8 : ℝ) ≠ 0)
    linarith
  have hsq : (529 / 64 : ℝ) < Real.exp (15 / 4 : ℝ) := by
    have hmul : (23 / 8 : ℝ) * (23 / 8 : ℝ) < Real.exp (15 / 8 : ℝ) * Real.exp (15 / 8 : ℝ) :=
      mul_lt_mul hstep (le_of_lt hstep) (by norm_num) (le_of_lt (Real.exp_pos _))
    have hexp : Real.exp (15 / 8 : ℝ) * Real.exp (15 / 8 : ℝ) = Real.exp (15 / 4 : ℝ) := by
      rw [← Real.exp_add]
      norm_num
    rw [hexp] at hmul
    linarith
  rw [Real.exp_neg]
  have hpos : (0 : ℝ) < Real.exp (15 / 4 : ℝ) := Real.exp_pos _
  rw [inv_eq_one_div, div_lt_div_iff₀ hpos (by norm_num : (0 : ℝ) < 529)]
  linarith

/-- Any monotone function mapping `u` strictly below `v` enforces strict input order `u < v`. -/
lemma lt_of_monotone_lt {f : ℝ → ℝ} (hf : Monotone f) {u v : ℝ} (h : f u < f v) : u < v := by
  by_contra hle
  push Not at hle
  have hfv : f v ≤ f u := hf hle
  linarith

/-- Any antitone function mapping `u` strictly below `v` enforces reverse strict input order `v < u`. -/
lemma lt_of_antitone_lt {f : ℝ → ℝ} (hf : Antitone f) {u v : ℝ} (h : f u < f v) : v < u := by
  by_contra hle
  push Not at hle
  have hfu : f v ≤ f u := hf hle
  linarith

/-- Impossibility theorem: NO monotone or antitone point neuron `f(w₁ x₁ + w₂ x₂ + b)` can solve XOR. -/
theorem monotone_point_neuron_cannot_solve_xor
    (f : ℝ → ℝ) (hf : Monotone f ∨ Antitone f) (w₁ w₂ b τ : ℝ) :
    ¬ SeparatesXOR (fun x₁ x₂ => f (w₁ * x₁ + w₂ * x₂ + b)) τ := by
  intro hsep
  rcases hf with hmono | hanti
  · rcases hsep with ⟨h00, h11, h10, h01⟩ | ⟨h00, h11, h10, h01⟩
    · have h1 : w₁ * 0 + w₂ * 0 + b < w₁ * 1 + w₂ * 0 + b :=
        lt_of_monotone_lt hmono (lt_trans h00 h10)
      have h2 : w₁ * 1 + w₂ * 1 + b < w₁ * 0 + w₂ * 1 + b :=
        lt_of_monotone_lt hmono (lt_trans h11 h01)
      linarith
    · have h1 : w₁ * 1 + w₂ * 0 + b < w₁ * 0 + w₂ * 0 + b :=
        lt_of_monotone_lt hmono (lt_trans h10 h00)
      have h2 : w₁ * 0 + w₂ * 1 + b < w₁ * 1 + w₂ * 1 + b :=
        lt_of_monotone_lt hmono (lt_trans h01 h11)
      linarith
  · rcases hsep with ⟨h00, h11, h10, h01⟩ | ⟨h00, h11, h10, h01⟩
    · have h1 : w₁ * 1 + w₂ * 0 + b < w₁ * 0 + w₂ * 0 + b :=
        lt_of_antitone_lt hanti (lt_trans h00 h10)
      have h2 : w₁ * 0 + w₂ * 1 + b < w₁ * 1 + w₂ * 1 + b :=
        lt_of_antitone_lt hanti (lt_trans h11 h01)
      linarith
    · have h1 : w₁ * 0 + w₂ * 0 + b < w₁ * 1 + w₂ * 0 + b :=
        lt_of_antitone_lt hanti (lt_trans h10 h00)
      have h2 : w₁ * 1 + w₂ * 1 + b < w₁ * 0 + w₂ * 1 + b :=
        lt_of_antitone_lt hanti (lt_trans h01 h11)
      linarith

/-- Constructive proof that a SINGLE Dale-compliant (`w₁ = 1 > 0, w₂ = 1 > 0, b = 0`) dCaAP branch
    solves XOR with `θ = 1, α = 0.05` and readout threshold `τ = 0.45`. -/
theorem single_dcaap_branch_solves_xor_dale :
    SeparatesXOR (fun x₁ x₂ => dCaAP (1 * x₁ + 1 * x₂ + 0) 1 (1 / 20)) (9 / 20) := by
  left
  have ht1 := tanh_bounds_pos (by norm_num : (0 : ℝ) < 1)
  have ht2 := tanh_bounds_pos (by norm_num : (0 : ℝ) < 2)
  have hexp2 := exp_neg_fifteen_fourths_lt
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- (0, 0): dCaAP(0) = 0 < 9/20
    unfold dCaAP
    dsimp only
    norm_num [Real.tanh_zero]
  · -- (1, 1): dCaAP(2) = 2 * exp(-15/4) + (1/20) * tanh(2) < 2*(64/529) + 1/20 < 9/20
    unfold dCaAP
    dsimp only
    have harg : (1 * (1 : ℝ) + 1 * 1 + 0) / 1 = 2 := by norm_num
    rw [harg]
    have hpow : (1 - (2 : ℝ) ^ 4) / 4 = -(15 / 4 : ℝ) := by norm_num
    rw [hpow]
    linarith [ht2.2, hexp2]
  · -- (1, 0): dCaAP(1) = 1 + (1/20) * tanh(1) > 1 > 9/20
    unfold dCaAP
    dsimp only
    have harg : (1 * (1 : ℝ) + 1 * 0 + 0) / 1 = 1 := by norm_num
    rw [harg]
    have hpow : (1 - (1 : ℝ) ^ 4) / 4 = 0 := by norm_num
    rw [hpow, Real.exp_zero]
    linarith [ht1.1]
  · -- (0, 1): dCaAP(1) = 1 + (1/20) * tanh(1) > 1 > 9/20
    unfold dCaAP
    dsimp only
    have harg : (1 * (0 : ℝ) + 1 * 1 + 0) / 1 = 1 := by norm_num
    rw [harg]
    have hpow : (1 - (1 : ℝ) ^ 4) / 4 = 0 := by norm_num
    rw [hpow, Real.exp_zero]
    linarith [ht1.1]

/-- **Theorem 1 (`TDAN_Expressivity_Separation`):**
    Strict architectural expressivity separation between a single 3-parameter Dale-compliant
    dCaAP dendritic branch and the entire class of monotone/antitone point neurons (ReLU, sigmoid,
    tanh, linear, etc.). -/
theorem TDAN_Expressivity_Separation :
    (∃ w₁ w₂ b τ : ℝ, 0 < w₁ ∧ 0 < w₂ ∧
        SeparatesXOR (fun x₁ x₂ => dCaAP (w₁ * x₁ + w₂ * x₂ + b) 1 (1 / 20)) τ) ∧
    (∀ (f : ℝ → ℝ), (Monotone f ∨ Antitone f) → ∀ w₁ w₂ b τ : ℝ,
        ¬ SeparatesXOR (fun x₁ x₂ => f (w₁ * x₁ + w₂ * x₂ + b)) τ) := by
  constructor
  · exact ⟨1, 1, 0, 9 / 20, by norm_num, by norm_num, single_dcaap_branch_solves_xor_dale⟩
  · intro f hf w₁ w₂ b τ
    exact monotone_point_neuron_cannot_solve_xor f hf w₁ w₂ b τ

/-- **Pillar 1 × Pillar 2 Synergy (`TDAN_DSerine_Context_Reversal_Switch`):**
    With the EXACT SAME frozen 3-parameter Dale-compliant structural weights `(w₁ = 1, w₂ = 1, b = 0)`
    and readout threshold `τ = 0.45`, astrocyte D-serine modulation `θ_eff = θ_d (1 + β_θ ψ)`
    (`θ_d = 1, β_θ = 1`) computes `XOR` at rest (`ψ = 0`) and switches in one step to `OR` during
    an active Ca²⁺ wave (`ψ = 1`), proving online context switching during `eval()`. -/
theorem TDAN_DSerine_Context_Reversal_Switch :
    SeparatesXOR (fun x₁ x₂ => dCaAP (1 * x₁ + 1 * x₂ + 0) (dSerineThreshold 1 1 0) (1 / 20)) (9 / 20) ∧
    SeparatesOR  (fun x₁ x₂ => dCaAP (1 * x₁ + 1 * x₂ + 0) (dSerineThreshold 1 1 1) (1 / 20)) (9 / 20) := by
  constructor
  · have hth0 : dSerineThreshold 1 1 0 = 1 := by unfold dSerineThreshold; norm_num
    simpa [hth0] using single_dcaap_branch_solves_xor_dale
  · have hth1 : dSerineThreshold 1 1 1 = 2 := by unfold dSerineThreshold; norm_num
    rw [hth1]
    unfold SeparatesOR
    have ht_half := tanh_bounds_pos (by norm_num : (0 : ℝ) < 1 / 2)
    have ht1 := tanh_bounds_pos (by norm_num : (0 : ℝ) < 1)
    have hexp_pos : (1 : ℝ) < Real.exp (15 / 64 : ℝ) := by
      have h := Real.add_one_lt_exp (by norm_num : (15 / 64 : ℝ) ≠ 0)
      linarith
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- (0, 0): 0 < 9/20
      unfold dCaAP
      dsimp only
      norm_num [Real.tanh_zero]
    · -- (1, 0): (1/2) * exp(15/64) + (1/20) * tanh(1/2) > 1/2 > 9/20
      unfold dCaAP
      dsimp only
      have harg : (1 * (1 : ℝ) + 1 * 0 + 0) / 2 = 1 / 2 := by norm_num
      rw [harg]
      have hpow : (1 - (1 / 2 : ℝ) ^ 4) / 4 = 15 / 64 := by norm_num
      rw [hpow]
      linarith [ht_half.1, hexp_pos]
    · -- (0, 1): (1/2) * exp(15/64) + (1/20) * tanh(1/2) > 1/2 > 9/20
      unfold dCaAP
      dsimp only
      have harg : (1 * (0 : ℝ) + 1 * 1 + 0) / 2 = 1 / 2 := by norm_num
      rw [harg]
      have hpow : (1 - (1 / 2 : ℝ) ^ 4) / 4 = 15 / 64 := by norm_num
      rw [hpow]
      linarith [ht_half.1, hexp_pos]
    · -- (1, 1): dCaAP(2; θ=2) = 1 * exp(0) + (1/20) * tanh(1) > 1 > 9/20
      unfold dCaAP
      dsimp only
      have harg : (1 * (1 : ℝ) + 1 * 1 + 0) / 2 = 1 := by norm_num
      rw [harg]
      have hpow : (1 - (1 : ℝ) ^ 4) / 4 = 0 := by norm_num
      rw [hpow, Real.exp_zero]
      linarith [ht1.1]

end TDAN
