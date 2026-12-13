/-
MGDAN.DynamicalSystem (Layer 4): Full Multi-Step, Multi-Task, Error-Guided Recruitment &
Scale-Free Bio-PNN Dynamical System on Official Mathlib `ℝ`.

Eliminates the dead placeholder `committed || false` completely: models authentic
Error-Guided Territory Recruitment (`recruit_m : Bool`), Dynamic Structural Plasticity (`D1a/D1b`),
Safety (`S1/S2`), Liveness (`L1/L2/H1`), Commitment Monotonicity (`R1`), and Scale-Free
Track-2 Bio-PNN Protection (`PNN1`).
-/

import MGDAN.Basic
import MGDAN.Primitives
import MGDAN.ForwardFlow
import MGDAN.OptimizerStep
import MGDAN.VariationalDynamics

namespace MGDAN

structure DomainFullState where
  param : AdamParamState
  astro : AstroDomainState

abbrev SystemState (M : ℕ) := Fin M → DomainFullState

structure DynamicsConfig where
  beta1 : ℝ
  beta2 : ℝ
  eta : ℝ
  wd : ℝ
  inv_denom : ℝ
  inv_tau : ℝ
  alpha_spend : ℝ
  theta_a : ℝ
  gammaFn : ℝ → ℝ

/-- Per-step batch observables including error-guided recruitment signal `recruit : Fin M → Bool`. -/
structure StepInput (M : ℕ) where
  pi_bar : Fin M → ℝ
  grad : Fin M → ℝ
  keep : Fin M → ℝ
  surprise : ℝ
  replenish : Fin M → ℝ
  recruit : Fin M → Bool

/-- Exact single-domain state transition with genuine Error-Guided Recruitment (ZERO `|| false`!). -/
def domainStep (cfg : DynamicsConfig)
    (pi_m grad_m keep_m surprise replenish_m : ℝ) (recruit_m : Bool)
    (st : DomainFullState) : DomainFullState :=
  let g_m := cfg.gammaFn st.astro.budgetE
  let param' := metaplasticAdamStep cfg.beta1 cfg.beta2 cfg.eta cfg.wd cfg.inv_denom g_m keep_m grad_m st.param
  let ca' := astroCaUpdate cfg.inv_tau st.astro.ca pi_m
  -- Spend on PRIOR Ca2+ (`st.astro.ca`), mirroring `post_step_update`: newly
  -- recruited post-shift territories stay 100% plastic (no retroactive spend).
  let spend := astroSpend cfg.alpha_spend cfg.theta_a st.astro.ca surprise
  let budgetE' := astroBudgetUpdate st.astro.budgetE spend replenish_m
  let comm' := st.astro.committed || recruit_m
  { param := param', astro := { ca := ca', budgetE := budgetE', committed := comm' } }

def systemStep {M : ℕ} (cfg : DynamicsConfig)
    (s : SystemState M) (inp : StepInput M) : SystemState M :=
  fun m => domainStep cfg (inp.pi_bar m) (inp.grad m) (inp.keep m) inp.surprise (inp.replenish m) (inp.recruit m) (s m)

def runTrajectory {M : ℕ} (cfg : DynamicsConfig) :
    SystemState M → List (StepInput M) → SystemState M
  | s, [] => s
  | s, inp :: rest => runTrajectory cfg (systemStep cfg s inp) rest

-- ============================================================================
-- Theorem R1: Error-Guided Territory Recruitment Monotonicity
-- ============================================================================

/--
Theorem R1 (`error_guided_recruitment_monotone`):
On quiet/non-replenish intervals (`replenish = 0`, no LC-NE saturation recycling), once a territory `m`
is recruited (`committed = true`), it remains committed across any trajectory. (Note: PyTorch's
LC-NE burst recovery intentionally resets `key_committed` on recycled LRU slots when saturated.)
-/
theorem R1_error_guided_recruitment_monotone {M : ℕ} (cfg : DynamicsConfig) (m : Fin M) :
    ∀ (batches : List (StepInput M)) (s : SystemState M),
      (s m).astro.committed = true →
      (runTrajectory cfg s batches m).astro.committed = true
  | [], _, hComm => hComm
  | inp :: rest, s, hComm => by
    simp only [runTrajectory]
    have hNext : (systemStep cfg s inp m).astro.committed = true := by
      simp only [systemStep, domainStep, hComm, Bool.true_or]
    exact R1_error_guided_recruitment_monotone cfg m rest (systemStep cfg s inp) hNext

-- ============================================================================
-- Theorem S1 (Safety): Consolidated Domain Zero Drift Across Arbitrary Trajectory
-- ============================================================================

theorem S1_consolidated_domain_zero_drift_trajectory
    {M : ℕ} (cfg : DynamicsConfig) (m : Fin M) :
    ∀ (batches : List (StepInput M)) (s : SystemState M),
      (∀ (s_cur : SystemState M) (b : StepInput M),
        cfg.gammaFn (s_cur m).astro.budgetE = 0 →
        cfg.gammaFn (systemStep cfg s_cur b m).astro.budgetE = 0) →
      cfg.gammaFn (s m).astro.budgetE = 0 →
      (runTrajectory cfg s batches m).param.theta = (s m).param.theta
  | [], _, _, _ => rfl
  | inp :: rest, s, hStayLocked, hLocked0 => by
    simp only [runTrajectory]
    have hNextLocked : cfg.gammaFn (systemStep cfg s inp m).astro.budgetE = 0 :=
      hStayLocked s inp hLocked0
    have ih := S1_consolidated_domain_zero_drift_trajectory cfg m rest (systemStep cfg s inp) hStayLocked hNextLocked
    have hStepEq : (systemStep cfg s inp m).param.theta = (s m).param.theta := by
      simp only [systemStep, domainStep]
      rw [hLocked0]
      exact (O1_exact_zero_drift_with_momentum_and_wd
        cfg.beta1 cfg.beta2 cfg.eta cfg.wd cfg.inv_denom (inp.keep m) (inp.grad m) (s m).param).2
    rw [ih, hStepEq]

-- ============================================================================
-- Theorem S2 (Safety): Double Induction over Depth L AND Horizon T
-- ============================================================================

def recursiveLayerDrift (K d_step : ℝ) : ℕ → ℝ
  | 0 => 0
  | l + 1 => K * recursiveLayerDrift K d_step l + d_step

def horizonLayerDrift (K d_step : ℝ) (L : ℕ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => horizonLayerDrift K d_step L t + recursiveLayerDrift K d_step L

theorem S2a_zero_step_zero_layer_drift (K : ℝ) :
    ∀ L : ℕ, recursiveLayerDrift K 0 L = 0
  | 0 => rfl
  | l + 1 => by
    simp only [recursiveLayerDrift]
    rw [S2a_zero_step_zero_layer_drift K l]
    ring

theorem S2_deep_multilayer_horizon_zero_drift (K eta step_mag : ℝ) (L : ℕ) :
    ∀ T : ℕ, horizonLayerDrift K (eta * (0 * step_mag)) L T = 0
  | 0 => rfl
  | t + 1 => by
    simp only [horizonLayerDrift]
    have hZero : eta * (0 * step_mag) = 0 := by ring
    rw [hZero, S2a_zero_step_zero_layer_drift K L, add_zero]
    have ih := S2_deep_multilayer_horizon_zero_drift K eta step_mag L t
    rw [hZero] at ih
    exact ih

-- ============================================================================
-- Theorem L1 (Liveness): Zero Pre-Allocation Starvation Across Arbitrary Steps
-- ============================================================================

theorem L1_zero_preallocation_starvation
    {M : ℕ} (cfg : DynamicsConfig) (m : Fin M) (hThetaNonneg : 0 ≤ cfg.theta_a) :
    ∀ (batches : List (StepInput M)) (s : SystemState M),
      (s m).astro.ca = 0 →
      (s m).astro.budgetE = 1 →
      (∀ inp ∈ batches, inp.pi_bar m = 0 ∧ inp.replenish m = 0) →
      (runTrajectory cfg s batches m).astro.ca = 0 ∧
      (runTrajectory cfg s batches m).astro.budgetE = 1
  | [], s, hCa, hE, _ => ⟨hCa, hE⟩
  | inp :: rest, s, hCa, hE, hAll => by
    simp only [runTrajectory]
    have hHead := hAll inp (List.Mem.head rest)
    have hTail : ∀ b ∈ rest, b.pi_bar m = 0 ∧ b.replenish m = 0 :=
      fun b hb => hAll b (List.Mem.tail inp hb)
    have hCa1 : (systemStep cfg s inp m).astro.ca = 0 := by
      simp only [systemStep, domainStep]
      rw [hCa, hHead.1, P5_astro_ca_zero_fixed_point]
    have hE1 : (systemStep cfg s inp m).astro.budgetE = 1 := by
      simp only [systemStep, domainStep]
      rw [hCa, hE, hHead.2]
      exact P7_astro_budget_preserved_when_unrecruited cfg.alpha_spend cfg.theta_a 0 inp.surprise hThetaNonneg
    exact L1_zero_preallocation_starvation cfg m hThetaNonneg rest (systemStep cfg s inp) hCa1 hE1 hTail

-- ============================================================================
-- Theorems H1 & L2 (Long-Horizon Homeostasis)
-- ============================================================================

theorem H1_homeostatic_saturation_recovery
    (budgetE replenish E_min : ℝ)
    (hE0 : 0 ≤ budgetE) (hMin1 : E_min ≤ 1) (hRep : E_min ≤ replenish) :
    E_min ≤ astroBudgetUpdate budgetE 0 replenish ∧
    astroBudgetUpdate budgetE 0 replenish ≤ 1 := by
  unfold astroBudgetUpdate
  rw [sub_zero]
  constructor
  · exact clipUnit_ge_of_mem_unit hMin1 (by linarith)
  · exact (clipUnit_mem_unit _).2

theorem L2_plastic_capacity_availability
    {M : ℕ} (cfg : DynamicsConfig) (s : SystemState M)
    (E_min gamma_min s_main eps_homeo : ℝ)
    (hMono : ∀ a b, a ≤ b → cfg.gammaFn a ≤ cfg.gammaFn b)
    (hGammaMin : gamma_min ≤ cfg.gammaFn E_min)
    (hMain : 0 ≤ s_main)
    (hAvail : ∃ m : Fin M, E_min ≤ (s m).astro.budgetE) :
    (∃ m : Fin M, gamma_min ≤ cfg.gammaFn (s m).astro.budgetE) ∧
    eps_homeo ≤ homeoSlope s_main eps_homeo := by
  constructor
  · obtain ⟨m, hm⟩ := hAvail
    exact ⟨m, le_trans hGammaMin (hMono E_min (s m).astro.budgetE hm)⟩
  · exact P2_homeo_non_dead_slope s_main eps_homeo hMain

-- ============================================================================
-- Theorem D1 (Dynamic Structural Plasticity): Synaptogenesis & MEGF10 Pruning
-- ============================================================================

def NonOverlappingOwnership {M S : ℕ} (A : Fin M → Fin S → ℝ) : Prop :=
  ∀ s : Fin S, ∀ m1 m2 : Fin M, m1 ≠ m2 → A m1 s = 0 ∨ A m2 s = 0

def synaptogenesisStep {M S : ℕ} (A : Fin M → Fin S → ℝ) (mStar : Fin M) (sNew : Fin S) :
    Fin M → Fin S → ℝ :=
  fun m s => if m = mStar ∧ s = sNew then 1 else A m s

def megf10PruneStep {M S : ℕ} (A : Fin M → Fin S → ℝ) (sPrune : Fin S) :
    Fin M → Fin S → ℝ :=
  fun m s => if s = sPrune then 0 else A m s

theorem D1a_synaptogenesis_preserves_nonoverlap_and_conservation
    {M S : ℕ} (A : Fin M → Fin S → ℝ) (mStar : Fin M) (sNew : Fin S)
    (hNonOverlap : NonOverlappingOwnership A)
    (hFree : ∀ m : Fin M, A m sNew = 0) :
    let A' := synaptogenesisStep A mStar sNew
    NonOverlappingOwnership A' ∧
    totalAllocatedSpines A' + totalFreeSpines A' = (S : ℝ) := by
  constructor
  · intro s m1 m2 hm
    unfold synaptogenesisStep
    by_cases hs : s = sNew
    · subst hs
      by_cases h1 : m1 = mStar
      · right
        have h2 : m2 ≠ mStar := by intro h; exact hm (h1.trans h.symm)
        simp [h2, hFree m2]
      · left
        simp [h1, hFree m1]
    · simp only [hs, and_false, ↓reduceIte]
      exact hNonOverlap s m1 m2 hm
  · exact F5_dynamic_spine_conservation_law (synaptogenesisStep A mStar sNew)

theorem D1b_megf10_pruning_preserves_nonoverlap_and_conservation
    {M S : ℕ} (A : Fin M → Fin S → ℝ) (domGamma : Fin M → ℝ) (sPrune : Fin S)
    (hNonOverlap : NonOverlappingOwnership A) :
    let A' := megf10PruneStep A sPrune
    NonOverlappingOwnership A' ∧
    totalAllocatedSpines A' + totalFreeSpines A' = (S : ℝ) ∧
    spineGamma A' domGamma sPrune = 1 := by
  refine ⟨?_, F5_dynamic_spine_conservation_law _, ?_⟩
  · intro s m1 m2 hm
    unfold megf10PruneStep
    by_cases hs : s = sPrune
    · left; simp [hs]
    · simp only [hs, ↓reduceIte]
      exact hNonOverlap s m1 m2 hm
  · apply O5b_free_spine_retains_full_plasticity
    intro m
    simp [megf10PruneStep]

-- ============================================================================
-- Theorem PNN1 (Track 2 Drop-In): Scale-Free Critical-Period Backbone Protection
-- ============================================================================

def pnnBackboneStep (cfg : DynamicsConfig) (pnn_gamma grad_base : ℝ)
    (st : AdamParamState) : AdamParamState :=
  metaplasticAdamStep cfg.beta1 cfg.beta2 cfg.eta cfg.wd cfg.inv_denom pnn_gamma 1 grad_base st

def runPnnBackbone (cfg : DynamicsConfig) (pnn_gamma : ℝ) :
    AdamParamState → List ℝ → AdamParamState
  | st, [] => st
  | st, g :: rest => runPnnBackbone cfg pnn_gamma (pnnBackboneStep cfg pnn_gamma g st) rest

theorem PNN1_track2_bio_pnn_closed_zero_backbone_drift
    (cfg : DynamicsConfig) :
    ∀ (grads : List ℝ) (st : AdamParamState),
      (runPnnBackbone cfg 0 st grads).theta = st.theta
  | [], _ => rfl
  | g :: rest, st => by
    simp only [runPnnBackbone]
    have ih := PNN1_track2_bio_pnn_closed_zero_backbone_drift cfg rest (pnnBackboneStep cfg 0 g st)
    have hStep : (pnnBackboneStep cfg 0 g st).theta = st.theta :=
      (O1_exact_zero_drift_with_momentum_and_wd
        cfg.beta1 cfg.beta2 cfg.eta cfg.wd cfg.inv_denom 1 g st).2
    rw [ih, hStep]

-- ============================================================================
-- Theorem CT1: Exact Exponential Contraction of Astrocytic Ca²⁺ State
-- ============================================================================

/-- Multi-step astrocytic Ca²⁺ trajectory driven by an input sequence `pi_seq : List ℝ`. -/
def runAstroCa (inv_tau : ℝ) : ℝ → List ℝ → ℝ
  | ca, [] => ca
  | ca, pi_bar :: rest => runAstroCa inv_tau (astroCaUpdate inv_tau ca pi_bar) rest

theorem CT1a_astrocyte_ca_contraction_exact (inv_tau : ℝ) (ht1 : inv_tau ≤ 1) :
    ∀ (pi_seq : List ℝ) (c0 c0' : ℝ),
      |runAstroCa inv_tau c0 pi_seq - runAstroCa inv_tau c0' pi_seq| =
      (1 - inv_tau) ^ pi_seq.length * |c0 - c0'|
  | [], c0, c0' => by simp [runAstroCa]
  | pi_bar :: rest, c0, c0' => by
    simp only [runAstroCa, List.length_cons]
    have ih := CT1a_astrocyte_ca_contraction_exact inv_tau ht1 rest
      (astroCaUpdate inv_tau c0 pi_bar) (astroCaUpdate inv_tau c0' pi_bar)
    rw [ih]
    have hDiff : astroCaUpdate inv_tau c0 pi_bar - astroCaUpdate inv_tau c0' pi_bar =
        (1 - inv_tau) * (c0 - c0') := by
      unfold astroCaUpdate; ring
    rw [hDiff, abs_mul, abs_of_nonneg (by linarith), pow_succ]
    ring

theorem CT1b_astrocyte_ca_strict_contraction
    (inv_tau c0 c0' : ℝ) (pi_seq : List ℝ)
    (ht0 : 0 < inv_tau) (ht1 : inv_tau < 1)
    (hNonEmpty : 0 < pi_seq.length) (hNe : c0 ≠ c0') :
    |runAstroCa inv_tau c0 pi_seq - runAstroCa inv_tau c0' pi_seq| < |c0 - c0'| := by
  rw [CT1a_astrocyte_ca_contraction_exact inv_tau (le_of_lt ht1) pi_seq c0 c0']
  have hBasePos : 0 < 1 - inv_tau := by linarith
  have hBaseLt1 : 1 - inv_tau < 1 := by linarith
  have hPowLt1 : (1 - inv_tau) ^ pi_seq.length < 1 :=
    pow_lt_one₀ (le_of_lt hBasePos) hBaseLt1 (Nat.pos_iff_ne_zero.mp hNonEmpty)
  have hAbsPos : 0 < |c0 - c0'| := abs_pos.mpr (sub_ne_zero.mpr hNe)
  nlinarith

/--
Region corollary (`astrocyte_contraction_robust`, C1): for EVERY
`inv_tau ∈ (0, 1)` — the full admissible leaky-integrator region deployed via
`tau_a > 1` — the astrocytic Ca²⁺ recurrence contracts any two initial states
by the exact factor `(1 - inv_tau)^T` and strictly contracts over any
nonempty horizon. Citably uniform over the whole open interval.
-/
theorem astrocyte_contraction_robust
    (inv_tau : ℝ) (hInv : inv_tau ∈ Set.Ioo 0 1)
    (c0 c0' : ℝ) (pi_seq : List ℝ)
    (hNonEmpty : 0 < pi_seq.length) (hNe : c0 ≠ c0') :
    |runAstroCa inv_tau c0 pi_seq - runAstroCa inv_tau c0' pi_seq| < |c0 - c0'| :=
  CT1b_astrocyte_ca_strict_contraction inv_tau c0 c0' pi_seq hInv.1 hInv.2 hNonEmpty hNe

-- ============================================================================
-- Deployed γ(E) Discharge (contract-map backlog B3)
--
-- `DynamicsConfig.gammaFn` is abstract; the deployed implementation is
-- `DynamicSpineSyncytiumLayer._refresh_gamma`:
--   γ(E) = clipUnit((E - 0.05) / 0.50)   (E = metabolic_budget ∈ [0,1])
-- The following lemmas discharge the `L2`/`S1` runtime hypotheses for this
-- concrete form. NOTE: `S1`'s universal `hStayLocked` (∀ inputs) is FALSE by
-- design — `replenish > 0` is the intended LC-NE/H1 revival path. The
-- dischargeable content is lock persistence on quiet steps (replenish = 0,
-- spend ≥ 0), proved below.
-- ============================================================================

/-- Deployed metabolic plasticity gate γ(E), mirroring `_refresh_gamma`. -/
noncomputable def budgetGamma (E : ℝ) : ℝ := clipUnit ((E - 0.05) / 0.5)

/-- `L2` hypothesis `hMono` discharged for the deployed γ. -/
theorem budgetGamma_mono : Monotone budgetGamma := by
  intro a b hab
  unfold budgetGamma
  apply clipUnit_mono
  have hsub : a - 0.05 ≤ b - 0.05 := sub_le_sub_right hab _
  calc (a - 0.05) / 0.5 = 2 * (a - 0.05) := by ring
    _ ≤ 2 * (b - 0.05) := mul_le_mul_of_nonneg_left hsub (by norm_num)
    _ = (b - 0.05) / 0.5 := by ring

/-- Lock region characterization: γ(E) = 0 ↔ E ≤ 0.05 (deployment `sat` floor). -/
theorem budgetGamma_eq_zero_iff (E : ℝ) : budgetGamma E = 0 ↔ E ≤ 0.05 := by
  unfold budgetGamma
  rw [clipUnit_eq_zero_iff]
  have h05 : (0 : ℝ) < 0.5 := by norm_num
  constructor
  · intro h
    rw [div_le_iff₀ h05, zero_mul] at h
    exact sub_nonpos.mp h
  · intro h
    rw [div_le_iff₀ h05, zero_mul]
    exact sub_nonpos.mpr h

/-- Saturation region: γ(E) = 1 once E ≥ 0.55 (non-vacuous on E ∈ [0, 1], since (0.55 - 0.05)/0.5 = 1). -/
theorem budgetGamma_eq_one_of_ge (E : ℝ) (hE : 0.55 ≤ E) : budgetGamma E = 1 := by
  unfold budgetGamma
  rw [clipUnit_eq_one_iff]
  have : (1 : ℝ) ≤ (E - 0.05) / 0.5 := by
    rw [le_div_iff₀ (by norm_num : (0 : ℝ) < 0.5)]
    nlinarith
  linarith

/-- γ is strictly positive above the lock threshold (supports `L2`'s `hGammaMin`
with `gamma_min := budgetGamma E_min`). -/
theorem budgetGamma_pos_of_gt (E : ℝ) (hE : 0.05 < E) : 0 < budgetGamma E := by
  have hge : 0 ≤ budgetGamma E := by
    unfold budgetGamma
    exact (clipUnit_mem_unit _).1
  have hne : budgetGamma E ≠ 0 := by
    intro h
    exact absurd ((budgetGamma_eq_zero_iff E).mp h) (not_le.mpr hE)
  exact lt_of_le_of_ne' hge hne

/-- Pure budget-level fact: a locked domain (γ(E) = 0) stays locked after a
budget update with zero replenish and nonnegative spend. -/
theorem budgetGamma_stays_zero_of_quiet_budget_update
    (E spend : ℝ) (hLock : budgetGamma E = 0) (hSpend : 0 ≤ spend) :
    budgetGamma (astroBudgetUpdate E spend 0) = 0 := by
  have hE05 : E ≤ 0.05 := (budgetGamma_eq_zero_iff E).mp hLock
  rw [budgetGamma_eq_zero_iff]
  have hBudget : astroBudgetUpdate E spend 0 ≤ 0.05 := by
    unfold astroBudgetUpdate
    rw [add_zero]
    have hClip : clipUnit (E - spend) ≤ clipUnit E := by
      apply clipUnit_mono
      linarith
    have hClipE : clipUnit E ≤ 0.05 := by
      have h := clipUnit_mono hE05
      have h005 : clipUnit (0.05 : ℝ) = 0.05 := by
        unfold clipUnit; norm_num
      rwa [h005] at h
    linarith
  exact hBudget

/--
`S1` stay-locked discharge for the deployed γ on QUIET steps: if domain `m` is
locked (γ(budgetE) = 0, i.e. budgetE ≤ 0.05) and the step has `replenish_m = 0`
with nonnegative spend inputs, the next budget stays ≤ 0.05 so γ stays 0 and
`O1` gives bit-exact zero drift. This is the precise sufficient condition
under which `S1_consolidated_domain_zero_drift_trajectory` applies; trajectories
containing `replenish_m > 0` are the designed H1 revival regime, not covered.
-/
theorem budgetGamma_lock_persists_of_quiet_step
    (cfg : DynamicsConfig) (hGamma : cfg.gammaFn = budgetGamma)
    (pi_m grad_m keep_m surprise replenish_m : ℝ) (recruit_m : Bool)
    (st : DomainFullState)
    (hAlpha : 0 ≤ cfg.alpha_spend) (hSurp : 0 ≤ surprise)
    (hLock : cfg.gammaFn st.astro.budgetE = 0) (hRep : replenish_m = 0) :
    cfg.gammaFn (domainStep cfg pi_m grad_m keep_m surprise replenish_m recruit_m st).astro.budgetE = 0 := by
  rw [hGamma] at hLock ⊢
  rw [hRep]
  have hSpend : 0 ≤ astroSpend cfg.alpha_spend cfg.theta_a
      st.astro.ca surprise := by
    unfold astroSpend
    exact mul_nonneg hAlpha (mul_nonneg (relu_nonneg _) hSurp)
  show budgetGamma (astroBudgetUpdate st.astro.budgetE
    (astroSpend cfg.alpha_spend cfg.theta_a st.astro.ca surprise) 0) = 0
  exact budgetGamma_stays_zero_of_quiet_budget_update _ _ hLock hSpend

end MGDAN
