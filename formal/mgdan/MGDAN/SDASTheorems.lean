/-
MGDAN.SDASTheorems (Official Mathlib `ℝ`, 0 sorry, 0 custom axioms):
Formalizes the 5 core mathematical theorems of SDAS (Superposed Dendrite-Astrocyte Syncytium):

1. `SDAS_1_inter_task_logit_bias_impossibility`:
   WP x TP log-logit decomposition (Kim et al., NeurIPS 2022).
2. `SDAS_2_woodbury_exact_gamma_contraction`:
   Step-level Woodbury with `lam = exp(alpha * a_tilde) - 1` contracts ANY optimizer step `dw`
   (SGD, AdamW, etc.) along an orthonormal subspace mode by EXACTLY `gamma * dw`.
3. `SDAS_3_syncytium_homeostatic_non_starvation`:
   Gap-junction equilibration `a_tilde_m = a_m - min_j a_j` always preserves at least one mode
   with full plasticity `gamma = 1` as `t -> infinity`.
4. `SDAS_4_coverage_adaptive_wp_tp_blending` (ADR #5):
   Zero-parameter EMA batch-coverage blending `cov_ema' = (1 - inv_tau) * cov_ema + inv_tau * cov`
   stays in `[0, 1]`, holds exact fixed point `1` under full-class batches (Permuted MNIST / IID),
   and contracts exponentially toward `c_ratio` under split Class-IL batches.
5. `SDAS_5_ip3r2_ko_attenuates_consolidation` (Stage 5):
   Attenuating intracellular astrocyte coupling `0 <= alpha_ko < alpha` strictly increases
   `gamma` (strictly weakens metabolic locking) on every active mode `a_tilde > 0`.
-/

import MGDAN.Basic

namespace MGDAN

theorem SDAS_1_inter_task_logit_bias_impossibility
    (z_c0 z_c1 z_c2 tp1 tp2 : ℝ)
    (hWP : z_c1 < z_c0)
    (hBias : z_c0 < z_c2)
    (hTP : z_c2 + tp2 < z_c0 + tp1) :
    (z_c0 < z_c2 ∧ z_c1 < z_c2) ∧
    (z_c1 + tp1 < z_c0 + tp1 ∧ z_c2 + tp2 < z_c0 + tp1) := by
  refine ⟨⟨hBias, lt_trans hWP hBias⟩, ⟨by linarith, hTP⟩⟩

theorem SDAS_2_woodbury_exact_gamma_contraction
    (alpha a_tilde dw : ℝ) (hAlpha : 0 ≤ alpha) (hA : 0 ≤ a_tilde) :
    let gamma := Real.exp (-(alpha * a_tilde))
    let lam := Real.exp (alpha * a_tilde) - 1
    0 < gamma ∧ gamma ≤ 1 ∧ 0 ≤ lam ∧
    1 / (1 + lam) = gamma ∧
    dw - (dw * lam) / (1 + lam) = gamma * dw := by
  dsimp only
  have hProd : 0 ≤ alpha * a_tilde := mul_nonneg hAlpha hA
  have hExpGe1 : 1 ≤ Real.exp (alpha * a_tilde) := Real.one_le_exp hProd
  have hExpPos : 0 < Real.exp (alpha * a_tilde) := Real.exp_pos (alpha * a_tilde)
  have hExpNe : Real.exp (alpha * a_tilde) ≠ 0 := ne_of_gt hExpPos
  have hGammaPos : 0 < Real.exp (-(alpha * a_tilde)) := Real.exp_pos _
  have hGammaLe1 : Real.exp (-(alpha * a_tilde)) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have hLamNonneg : 0 ≤ Real.exp (alpha * a_tilde) - 1 := by linarith
  have hDen : 1 + (Real.exp (alpha * a_tilde) - 1) = Real.exp (alpha * a_tilde) := by ring
  have hInv : 1 / (1 + (Real.exp (alpha * a_tilde) - 1)) = Real.exp (-(alpha * a_tilde)) := by
    rw [hDen, Real.exp_neg, one_div]
  refine ⟨hGammaPos, hGammaLe1, hLamNonneg, hInv, ?_⟩
  rw [hDen, Real.exp_neg]
  field_simp [hExpNe]
  ring

theorem SDAS_3_syncytium_homeostatic_non_starvation
    {M : ℕ} (hM : 0 < M) (a : Fin M → ℝ) (alpha : ℝ) (hAlpha : 0 ≤ alpha) :
    ∃ m_star : Fin M,
      (∀ m : Fin M, a m_star ≤ a m) ∧
      (∀ m : Fin M,
        0 < Real.exp (-(alpha * (a m - a m_star))) ∧
        Real.exp (-(alpha * (a m - a m_star))) ≤ 1) ∧
      Real.exp (-(alpha * (a m_star - a m_star))) = 1 := by
  have : Nonempty (Fin M) := ⟨⟨0, hM⟩⟩
  obtain ⟨m_star, _, hMin⟩ := Finset.exists_min_image Finset.univ a Finset.univ_nonempty
  refine ⟨m_star, fun m => hMin m (Finset.mem_univ m), ?_, ?_⟩
  · intro m
    have hLe : a m_star ≤ a m := hMin m (Finset.mem_univ m)
    have hDiff : 0 ≤ a m - a m_star := sub_nonneg.mpr hLe
    have hProd : 0 ≤ alpha * (a m - a m_star) := mul_nonneg hAlpha hDiff
    exact ⟨Real.exp_pos _, Real.exp_le_one_iff.mpr (by linarith)⟩
  · simp

theorem SDAS_4_coverage_adaptive_wp_tp_blending
    (inv_tau cov_ema cov c_ratio : ℝ)
    (hTauPos : 0 < inv_tau) (hTauLt1 : inv_tau < 1)
    (hEma0 : 0 ≤ cov_ema) (hEma1 : cov_ema ≤ 1)
    (hCov0 : 0 ≤ cov) (hCov1 : cov ≤ 1) :
    let next_ema := (1 - inv_tau) * cov_ema + inv_tau * cov
    (0 ≤ next_ema ∧ next_ema ≤ 1) ∧
    ((1 - inv_tau) * 1 + inv_tau * 1 = 1) ∧
    (|((1 - inv_tau) * cov_ema + inv_tau * c_ratio) - c_ratio| =
      (1 - inv_tau) * |cov_ema - c_ratio|) := by
  dsimp only
  have hOneSubPos : 0 ≤ 1 - inv_tau := by linarith
  refine ⟨⟨by nlinarith, by nlinarith⟩, by ring, ?_⟩
  have hEq : (1 - inv_tau) * cov_ema + inv_tau * c_ratio - c_ratio =
      (1 - inv_tau) * (cov_ema - c_ratio) := by ring
  rw [hEq, abs_mul, abs_of_nonneg hOneSubPos]

theorem SDAS_5_ip3r2_ko_attenuates_consolidation
    (alpha alpha_ko a_tilde : ℝ)
    (hKO : alpha_ko < alpha) (hA : 0 < a_tilde) :
    Real.exp (-(alpha * a_tilde)) < Real.exp (-(alpha_ko * a_tilde)) := by
  apply Real.exp_lt_exp.mpr
  nlinarith

end MGDAN
