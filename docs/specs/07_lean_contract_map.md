# Spec 07 — Lean Contract Map (MGDAN)

> **Mục đích:** Registry truy vết giữa Lean spec ↔ PyTorch implementation ↔ hypothesis discharge.
> **Quy tắc:** mọi theorem mới phải thêm 1 dòng; mọi thay đổi spec phải cập nhật cột "PyTorch counterpart" và "Discharge".
> **Tags:** `[S]` structural — đúng cho định nghĩa toán tử, không phụ thuộc sinh học · `[C]` conditional — cần discharge hypothesis về thế giới/implementation · `[I]` interpretation — toán đúng nhưng cách đọc sinh học chỉ là diễn giải.

**Đã audit:** 2026-12-13 · **Lean:** `formal/mgdan/MGDAN/` (15 modules, `lake build` 6404 jobs, 0 sorry / 0 axiom)
**Machine-verified symbol registry:** `formal/mgdan/contract_map.json` (checked by `test_lean_contract_map_symbols_resolve`)
**PyTorch:** `src/candidate1_mgdan/` · **Tests:** `tests/` (82 pass)

---

## Cơ chế discharge (chú giải)

| Mã | Nghĩa |
|---|---|
| `ctor` | By-construction trong PyTorch (vd: one-hot outer product giữ A binary) — cần contract test xác nhận |
| `cfg` | Config validation runtime (`CascadeConfig.__post_init__`, reject illegal states) |
| `test` | Differential/fuzz/contract test đối chiếu spec recurrence |
| `asm` | Assumption-only — hypothesis là giả định đầu vào, không cần discharge (by design) |
| `gap` | **Chưa có cơ chế discharge — lỗ hổng cần đóng (xem docs/ROADMAP.md WS-B)** |

---

## 1. `Basic.lean` — Nền tảng `ℝ` (TAGS: all `[S]`)

| Theorem | Lean def | PyTorch counterpart | Discharge |
|---|---|---|---|
| `relu_*`, `clipUnit_*`, `convex_comb_mem_unit` | `relu`, `clipUnit` | torch `clamp`/`relu` rải rác | n/a (pure math) |
| `vecDot_*`, `vecNormSq_*`, `vecDot_sq_le_normSq` | `vecDot`, `vecNormSq` | torch dot/norm trong `syncytium.py`, `diagnostics.py` | n/a |
| `quadratic_completion`, `quadratic_unique_global_minimizer` | — | nền cho VD1a/MG3a | n/a |

## 2. `Primitives.lean` — Atomic operators `[S]`/`[I]`

| Theorem | Lean def | PyTorch counterpart | Discharge | Tag |
|---|---|---|---|---|
| P0a/b/c (PV+ lateral centering, cone decomposition) | `pvLateralCenter`, `vecMean` | `DynamicSpineSyncytiumLayer._pv_lateral_center` (syncytium.py:286) | `test` (differential) | S |
| P1/P1b/P1c (dendritic affinity, BCM radius) | `dendriticAffinity`, `bcmSlidingRadius` | `_route_with_hat`/`route` (syncytium.py:290–335) | `test` | S/I |
| P2 (homeo non-dead slope), P3a/b (bounded readout) | `homeoSlope`, `boundedEnergyReadout` | `HomeostaticBioAct` (syncytium.py:62) | `test` | S/I |
| P4–P8 (astro Ca/budget update) | `astroCaUpdate`, `astroSpend`, `astroBudgetUpdate`, `AstroDomainState` | astrocyte budget state trong `DynamicSpineSyncytiumLayer` + `TripartiteMGDANNet.get_layer_budgets` (models_native.py:264) | `test` + `ctor` | S/I |
| P9a/b, P10 (assoc memory commutativity) | `assocCapture`, `assocFold`, `AssocMemoryEntry` | `AstrocyticAssociativeReadout.online_hebbian_capture`/`consolidate_episode` (syncytium.py:686–710) | `test` | S/I |

## 3. `ForwardFlow.lean` — Forward operators `[S]`/`[C]`

| Theorem | Lean def | PyTorch counterpart | Discharge | Tag |
|---|---|---|---|---|
| F1 (train=eval identity) | `trainForward`, `evalForward` | `forward` không có targets-arg rẽ nhánh | `ctor` (type-level) | S |
| F2 (zero-init = static backbone) | `deepDynamicForward`, `staticResidualBackbone` | `DynamicSpineSyncytiumLayer.forward` (syncytium.py:386) | `test` | S |
| F3a/b (routing overlap bounds) | `vecDot` trên `pi` | `route()` output `pi_full` | `test` | S/C (`hSumA/hSumB` = softmax normalize — `ctor`) |
| F4a/b, F9 (param parity, sparse<dense, combinatorial) | — | `flops_per_sample`, `active_flops_per_sample` (syncytium.py:568) | `test` | S |
| F5 (spine conservation `∑r_m + r_free = S`) | `dynamicRank`, `totalAllocatedSpines`, `freeSpineIndicator` | `A_owner` buffer + `rank_stats` (syncytium.py:575) | `ctor` + **`gap`→B1** (colsum≤1 chưa assert) | C |
| F6 (synaptogenesis continuity w=0) | `sparseGlialCode` | grow path `post_step_update` (syncytium.py:495–508) | `test` | S |
| F7 (free-spine silence) | `spineGate` | `torch.matmul(pi_full, A_owner)` (syncytium.py:404) | `test` | S |
| F8 (disjoint territories → orthogonal codes) | `sparseGlialCode` | như trên | `ctor` (`hNonOverlap`,`hDisj` — **`gap`→B1**) | C |

## 4. `Expressivity.lean` — ZeroAct analysis `[S]`

| Theorem | Lean def | PyTorch counterpart | Discharge | Tag |
|---|---|---|---|---|
| E1a (const routing → affine) | `zeroActGatedMap` | ZeroAct head variant (models_dropin/native) | `test` | S |
| E1b (XOR impossibility) | `zeroActGatedMap` | — (kết quả âm, không cần counterpart) | n/a | S |
| E2 (2-territory solves XOR) | `xorRadialRoute`, `zeroActGatedMap` | routing radial trong `_route_with_hat` | `test` | S/I |
| E3 (split eliminates intra-variance) | — | — (định lý động lực học, scalar) | n/a | S |

## 5. `MemoryGeometry.lean` — Readout geometry `[S]`/`[C]`

| Theorem | Lean def | PyTorch counterpart | Discharge | Tag |
|---|---|---|---|---|
| MG1a/b/c (ridge drift, coupled-ridge impossibility, decoupled remedy) | `ridgeModeWeight` | `_solve_stream`/`_solve_assoc` ridge solves (syncytium.py:658–677) | `test` | S |
| MG2a (soft-overlap forgetting bound `δ + B_w·ε + B_dw·ε`) | `vecDot`, `vecNormSq` | eval path + `diagnostics` | `test` | S/C (bounds là giả định về magnitudes) |
| MG2b (cumulative soft-plasticity drift) | `softGatedTrajectory`, `cumulativeDriftBound` | `MetaplasticAdamW.step` gate trajectory | `test` | S/C |
| MG3a (associative readout = unique global min) | `ridgeSquaredLoss`, `hebbianGram`, `hebbianTrace`, `satisfiesAssociativeNormalEq` | `AstrocyticAssociativeReadout._solve_assoc` (syncytium.py:671) | `test` | S |
| MG3b (online Hebbian = batch consolidation) | `hebbianGram`, `hebbianTrace` | `online_hebbian_capture` + `consolidate_episode` | `test` | S |
| MG4 (subspace test-time zero forgetting) | `inSubspaceSpan` | anchored stream (`x_anc`) trong readout | `test` | S/C (`hOrtho` — cần anchored stream đúng thiết kế → `ctor`) |

## 6. `VariationalDynamics.lean` — Optimizer derivation `[S]`/`[I]`

| Theorem | Lean def | PyTorch counterpart | Discharge | Tag |
|---|---|---|---|---|
| VD1a (free-energy unique minimizer) | `tripartiteFreeEnergy`, `homeostaticBioStep` | `HomeostaticCascadeOptimizer.step` (syncytium.py:903) | `test` (differential cascade) | S/I |
| VD1b (convex decomposition, anchor preservation) | `inducedPlasticityGate`, `homeostaticBioStep` | như trên | `test` | S |
| VD1c (static wd forgetting impossibility) | `homeostaticBioStep` | — (kết quả âm vs AdamW wd) | n/a | S/I |
| VD1d (local clock LR, no T_max) | `localClockLR` | spine-age LR trong `MetaplasticAdamW`/`post_step_update` | `test` | S/I |

## 7. `OptimizerStep.lean` — Adam algebra `[S]`/`[C]`

| Theorem | Lean def | PyTorch counterpart | Discharge | Tag |
|---|---|---|---|---|
| O1 (zero drift khi γ=0, momentum+wd) | `metaplasticAdamStep`, `AdamParamState` | `MetaplasticAdamW.step` (syncytium.py:738) | `test` | S |
| O2 (monotone in γ) | `metaplasticAdamStep` | như trên | `test` | S |
| O3 (bounded energy margin) | — | readout margin | `test` | S |
| O4 (LC-NE reset clears curvature) | `metaplasticAdamStep` keep=0 | reset path `get_spine_reset_mask` (syncytium.py:272) | `test` | S |
| O5a/b (spine inherits owner γ / free spine γ=1) | `spineGamma`, `freeSpineIndicator` | `owned_gamma`/`owned_mask` (syncytium.py:253–255) | `ctor` + **`gap`→B1** | C |

## 8. `PlasticityStability.lean` — Anti-LoP `[S]`/`[I]`

| Theorem | Lean def | PyTorch counterpart | Discharge | Tag |
|---|---|---|---|---|
| LoP1 (rank-1 collapse blindness) | `vecDot`, `vecNormSq` | — (diagnostic claim, không có operator riêng) | n/a | S/I |
| LoP2a/b (invariant weight ball, no explosion) | `homeostaticBioStep`, `runHomeostaticBio` | `HomeostaticCascadeOptimizer` trajectory | `test` | S/C (`ω>0` phải thực sự bật — `ctor`/`cfg`) |
| LoP3 (MEGF10 reset → positive gain) | `localClockLR`, `homeostaticBioStep` | rebirth path `post_step_update` | `test` | S/I |

## 9. `MultiTimescaleCascade.lean` — 3-compartment cascade `[S]`/`[C]`

| Theorem | Lean def | PyTorch counterpart | Discharge | Tag |
|---|---|---|---|---|
| MC1/b (weighted memory conservation) | `cascadeDiffusionStep`, `cascadeWeightedMemory`, `CascadeParams` | `CascadeConfig` (syncytium.py:29) + cascade trong `HomeostaticCascadeOptimizer` | `cfg` (C≠0) + `test` (differential packed-vs-naive) | S/C |
| MC2 (Lyapunov dissipation under CFL) | `cascadeEnergy`, `cascadeDiffusionStep` | `CascadeConfig.__post_init__` reject illegal CFL + `test_cascade_config_rejects_illegal_cfl_states` | `cfg` ✅ | S/C |
| MC3 (timescale shielding `C1<C3`) | `cascadeDiffusionStep` | cascade params trong config | `cfg`/`asm` (param ranges — **C2**) | S/I |
| MC4 (consensus equilibrium = weighted centroid) | `cascadeEnergy`, `cascadeWeightedMemory` | — (equilibrium analysis) | n/a | S |

## 10. `OptimizationAndScaling.lean` — IID & targets `[S]`/`[I]`

| Theorem | Lean def | PyTorch counterpart | Discharge | Tag |
|---|---|---|---|---|
| OS1a (zero-mean simplex targets) | `zeroMeanSimplexTarget`, `oneHotTarget` | `_build_targets` (syncytium.py:678) | `test` | S/I |
| OS2a (exponential IID convergence khi ω=0) | `runQuadraticIID`, `homeostaticBioStep` | `HomeostaticCascadeOptimizer` trên IID | `test` | S/C (`ημ≤1`, `ω=0` — discharged by CL1a ở closed-loop) |
| OS2b (premature-lock bias impossibility) | `homeostaticBioStep` | — (kết quả âm) | n/a | S/I |
| OS3a/b (sample-splitting variance, routing overhead) | — | `active_flops_per_sample`, expert split | `test` | S |

## 11. `ClosedLoopControl.lean` — Controllers `[S]`/`[C]`/`[I]`

| Theorem | Lean def | PyTorch counterpart | Discharge | Tag |
|---|---|---|---|---|
| CL1a (shift-gated stationary IID → budgetE=1, ω=0, conv `(1-ημ)^T`) | `shiftGatedBudgetStep`, `budgetInducedOmega`, `runClosedLoopIID` | `set_last_loss`/`post_step_update` closed-loop (syncytium.py:428–568) | `test` ✅ naive-ref differential (B2) | S/C (`hStationary` = `asm` by design) |
| CL1b (consolidation on shift; IP3R2/KO4 necessity) | `shiftGatedBudgetStep` | như trên + knockout path `knockouts.py` | `test` ✅ naive-ref + contract (B2) | S/I — **bio prediction candidate cho Stage 5** |
| CL2a (W_up-only prune → 0 gradient trap) | `spineOutput`, `spineWupGrad` | MEGF10 prune path (syncytium.py:~510–560) | `test` ✅ contract (B2) | S/I |
| CL2b (full rebirth → continuity + positive grad) | `spineOutput`, `spineWupGrad` | rebirth path | `test` ✅ contract (B2) | S/I |
| CL3a (anchored stream kills drift term) | `MG2a` reuse | anchored sensory stream trong readout | `ctor` + `test` | S/C |
| CL3b (targeted minimal recycling preserves more) | — | `top_k` recycle selection | `test` ✅ contract (B2) | S |

## 12. `DynamicalSystem.lean` — Full lifecycle `[S]`/`[C]`/`[I]`

| Theorem | Lean def | PyTorch counterpart | Discharge | Tag |
|---|---|---|---|---|
| R1 (recruitment monotone) | `domainStep`, `systemStep`, `runTrajectory` | territory commit trong `post_step_update` | `test` | S |
| S1 (locked domain zero drift) | `domainStep`, `runTrajectory` | `gammaFn`-gated update | `ctor` ✅ `budgetGamma_lock_persists_of_quiet_step` (B3 — quiet steps only; universal `hStayLocked` false by design, LC-NE revive = H1) | C |
| S2 (deep multilayer horizon zero drift) | `recursiveLayerDrift`, `horizonLayerDrift` | — (structural recursion model) | n/a | S |
| L1 (zero pre-allocation starvation) | `runTrajectory` | fresh territory path | `test` | S/C (`hThetaNonneg` — `asm`) |
| H1 (homeostatic saturation recovery) | `astroBudgetUpdate` | budget replenish path | `test` ✅ naive-ref (B2) | S |
| L2 (plastic capacity availability) | `homeoSlope`, `cfg.gammaFn` | `_cached_gamma`/`_refresh_gamma` (syncytium.py:246) | `ctor` ✅ `budgetGamma_mono`/`pos_of_gt`/`eq_one_of_ge` (B3) | C→S |
| D1a/b (synaptogenesis/MEGF10 preserve non-overlap+conservation) | `synaptogenesisStep`, `megf10PruneStep`, `NonOverlappingOwnership` | `A_owner.add_/mul_` (syncytium.py:508–521) | `ctor` + `test` ✅ forced grow/prune cycles (B1) | C |
| PNN1 (Track-2 backbone zero drift khi pnn_gamma=0) | `pnnBackboneStep`, `runPnnBackbone` | `_BioPNNMixin._update_pnn_from_loss` (models_dropin.py:66) | `test` | S/I |
| CT1a/b (astro Ca exact contraction `|(1-inv_tau)^T·Δc0|`) | `runAstroCa`, `astroCaUpdate` | astrocyte Ca state update | `test` | S/I — **robustness region ∀ inv_tau∈(0,1) → C1** |

## 12b. `ScaleFreeControl.lean` & `DeepComposition.lean` (Phase 2 — Lean-First Derivation)

| Theorem | Lean def | PyTorch counterpart | Discharge | Tag |
|---|---|---|---|---|
| SF1 (M-invariant threshold existence `c_θ/M`) | `mInvariantTheta` | `DynamicSpineSyncytiumLayer` (`theta_a = 0.5/M`) | `ctor` + `test` (`test_sf1_sf2_m_invariant_consolidation_across_M`) | S |
| SF2 (M-normalized one-shift lock dichotomy) | `mNormalizedSpend` | `DynamicSpineSyncytiumLayer.post_step_update` (`alpha_spend = 1.5*M`) | `ctor` + `test` (`test_sf1_sf2_m_invariant_consolidation_across_M`) | S/I |
| SF3 (Scale-free loss-ratio structural trigger) | `scaleFreeLossTrigger` | `DynamicSpineSyncytiumLayer.post_step_update` (`loss_fast > 1.15 * loss_min`) | `test` (`test_sf3_scale_free_structural_trigger_invariance`) | S |
| SF4 / SF4b (Robbins–Monro & Hill-2 critical-period local clock) | `localClockLR`, `hillClockLR` | `HomeostaticCascadeOptimizer.step` (`local_clock_power`) | `test` (`test_sf4b_hill_critical_period_clock_annealing_and_rebirth`) | S/I |
| DC1a/b, DC2 (L-layer Lipschitz drift compounding — closes Gap G4) | `deepDriftBound`, `geomSum` | `TripartiteMGDANNet` L-layer composition | `test` (structural) | S |
| DC3 (Block-diagonal territory-local associative memory) | `blockDiagNormalEq`, `blockDiagLoss` | `TerritoryLocalAssociativeReadout` | `test` (`test_dc3_territory_local_associative_commutativity_streaming_and_memory`) | S/I |

## 13. `MainTheorems.lean` — Aggregations `[S]`/`[I]`

| Theorem | Compose | Tag |
|---|---|---|
| `full_lifecycle_safety_and_liveness` | S1 + L1 | C (kế thừa hypotheses) |
| `full_deep_bio_lifecycle_guarantee` | F5+F8+P9b+O5a+PNN1 | C (kế thừa `hNonOverlap`,`hOwn`,`hOther` → B1) |
| `variational_and_cascade_theory_theorem` | E2+MG3a+MG4+VD1c+MC1+MC2+LoP2b+CT1a | C (kế thừa CFL, `hNormEq`, `hOrtho`, ball bounds) |
| `closed_loop_controller_guarantee` | OS1a+CL1a+CL1b+CL2a+CL2b+CL3a | C (kế thừa `hStationary`,`hCollapse`,`hOrth`,`hProj`) |

---

## Hypothesis discharge backlog (tóm tắt gap)

| Gap | Hypothesis | Ảnh hưởng | Work item |
|---|---|---|---|
| ~~G1~~ | `NonOverlappingOwnership`, `hFree`, `hOwn/hOther` trên `A_owner` | F5/F8/O5/D1/Master2 | ✅ **B1 done**: `test_f5_a_owner_integrity_under_forced_grow_prune_cycles` |
| ~~G2~~ | `hStayLocked`, `hMono`, `hGammaMin` trên `cfg.gammaFn` | S1/L2/Master1 | ✅ **B3 done**: `budgetGamma` + 6 lemmas trong DynamicalSystem.lean; `hStayLocked` universal = false by design → quiet-step lemma |
| ~~G2b~~ | CL1–CL3 recurrences chưa chắc có naive-lean differential test | CL1a/b, CL2a/b, CL3a | ✅ **B2 done**: `test_differential_closed_loop_astrocyte_recurrence_vs_naive_lean_reference` + coverage matrix §14 |
| G3 | Step-size `ημ≤1`, CFL (đã cfg ✅), các sufficient conditions khác | OS2a, MC2, CL1a | ✅ **B4 done**: `_validate_adam_hyperparams`, layer param validation, `assert_quadratic_step_regime`, `test_sufficient_conditions_rejected_at_construction` |
| ~~G4~~ | Deep composition — L-layer Lipschitz & soft-overlap compounding | mọi bound per-layer | ✅ **D1 done (Phase 2)**: `DeepComposition.lean` (`DC1a`, `DC1b`, `DC2`) |

## 14. Differential coverage matrix (B2 — verified 2026-12)

Recurrence PyTorch → Lean primitive → test loại nào. `naive-ref` = test so với
implement lại trực tiếp công thức Lean (gold standard); `contract` = test tính
chất/invariant trên trajectory thật; `invariant` = algebraic property test.

| PyTorch recurrence | Lean primitive(s) | Test | Loại |
|---|---|---|---|
| `HomeostaticCascadeOptimizer.step` (packed `_foreach`) | VD1a + MC1/MC2 + O1/O4 + localClockLR | `test_differential_homeostatic_cascade_packed_vs_naive_lean_reference` | naive-ref ✅ |
| `DynamicSpineSyncytiumLayer.forward` spine_gate | F5/F7/F8 `spineGate`/`sparseGlialCode` | `test_differential_dynamic_spine_forward_vs_naive_lean_sum` | naive-ref ✅ |
| `set_last_loss` + `post_step_update` (ca/spend/budget/rep/gamma chain) | `astroCaUpdate`, `astroSpend`, `astroBudgetUpdate`, `budgetGamma`, LC-NE replenish | `test_differential_closed_loop_astrocyte_recurrence_vs_naive_lean_reference` | naive-ref ✅ **(B2 mới)** |
| CL1a stationary-IID no-lock + convergence | `CL1a`, `OS2a` | `test_contract_cl1_static_iid_never_prematurely_locks` | contract |
| CL1b shift consolidation + KO4/IP3R2 | `CL1b` | `test_contract_cl1_continual_shift_consolidates_and_ip3r2_is_necessary` | contract |
| CL2a/b MEGF10 trap vs rebirth | `CL2a`, `CL2b` | `test_contract_cl2_megf10_full_rebirth_escapes_rank1_collapse` | contract |
| CL3b targeted recycling ≤ top_k | `CL3b` | `test_contract_cl3_targeted_minimal_recycling_preserves_old_territories` | contract |
| CL3a anchored drop-in stream | `CL3a` | `test_contract_cl3_dropin_anchored_stream_handles_disjoint_tasks` | contract |
| `A_owner` grow/prune cycles | D1a/D1b, F5 | `test_f5_a_owner_integrity_under_forced_grow_prune_cycles` (**B1 mới**) | contract |
| `assocFold`/`online_hebbian_capture` | P9/P10, OS1, MG3 | `test_os1_mg3_*`, `test_p9_p10_*` | invariant |
| `MetaplasticAdamW.step` | O1–O5 | `test_o1_o4_o5_*` | invariant |

**Spec divergences fixed during B2:**
- `domainStep` trước đây spend trên `ca'` (Ca²⁺ mới); PyTorch spend trên `astro_ca`
  cũ (pre-integration, chủ đích: territory mới recruit không bị retroactive spend).
  → Lean đã sửa về `st.astro.ca`, rebuild pass, L1 proof cập nhật.
- Lean `domainStep` chưa mô hình `astro_ca.mul_(1-rep_mask)` (Ca²⁺ reset khi
  LC-NE replenish) — abstraction gap đã biết; CL3b cover phần đếm số lượng.

## 15. `bio_params` mapping (C2) — tham số sinh học → literature → hypothesis → Stage 5

> Mỗi tham số deployed phải trace được về (a) khoảng literature, (b) hypothesis Lean nó discharge,
> (c) dự đoán falsifiable ở Stage 5. Giá trị "deployed" là default trong `syncytium.py` / optimizers.
> **Lưu ý trung thực:** hầu hết giá trị là *tunable* trong khoảng rộng — literature range ở đây là
> order-of-magnitude sinh học, KHÔNG phải fit định lượng (fidelity grade L2/L3, xem provenance doc).

| Param (deployed) | Vai trò sinh học | Literature range (order-of-mag) | Hypothesis Lean cover | Stage 5 falsifiable link |
|---|---|---|---|---|
| `tau_a = 3.0` (bước; ×`astro_stride=8` → chu kỳ chậm ~24 step) | Hằng thời gian tích phân Ca²⁺ astrocyte — chậm hơn neuron ~10²–10³× | τ_Ca astrocyte ~ giây–phút vs spike ~ms → tỉ lệ ≥100 | `inv_tau=1/τ_a ∈ (0,1]` → CT1a/b, `astrocyte_contraction_robust` (C1), P4–P8 | Đo thời gian hội tụ khóa miền sau regime shift — phải scale với `tau_a`, không phụ thuộc số task |
| `theta_a = 0.04` | Ngưỡng Ca²⁺ kích hoạt tiêu hao metabolic budget | Ca²⁺ event detection threshold ~ vài % above baseline | `astroSpend` nonneg, CL1b spend-on-prior-Ca | Tần suất tiêu hao budget ∝ thời gian ca > θ_a dưới chuỗi task |
| `alpha_spend = 5.0` | Gain tiêu hao budget per đơn vị (ca−θ_a)·shift | Chi phí chuyển hóa mỗi sự kiện plasticity (định tính) | CL1b conservation `Σr_m + r_free = S` gián tiếp qua budget | Đường cong suy giảm budget dưới continual stream phải khớp `(1-ημ_eff)^T`-style bound |
| `metabolic_budget` γ-map: dead-zone 0.05, scale 0.50 (`budgetGamma`) | "Sức khỏe" chuyển hóa → cổng plasticity | Energy availability gating (định tính, Maya-Prana analog) | `budgetGamma_mono/eq_zero_iff/pos_of_gt`, L2, OS2, S1 | γ(E)=0 phải tương ứng zero drift bit-exact (O1) — đo drift khi budget cạn |
| `e_min_replenish = 0.85`, `sat_thresh = 0.20`, `loss_thresh = 0.85` | LC-NE/noradrenergic revival: replenish budget khi bão hòa + loss cao | NE phasic burst ~20–30% amplitude, hiếm (hàng trăm–nghìn step) | H1, CL3b (≤ top_k slots), `lock_persists_of_quiet_step` | Số lần revival / tổng step phải nhỏ; revival chỉ xảy ra sau mastered+shifted |
| `bcm_kappa = 0.85`, `bcm_d2_var` init 0.06 | BCM sliding modification threshold (Bienenstock-Cooper-Munro 1982) | κ ~ O(1); var ~ phân tán cụm | P1/P1c receptive radius, E3 error-guided tighten | Radius co lại khi loss_fast > 1.25·loss_slow — đo phân hoạch lại territory |
| `inv_two_sigma_sq = 2.5` | Độ rộng receptive field / affinity Gaussian | σ ~ bán kính dendritic integration | P0 shift-invariance, P1 affinity | Không falsifiable trực tiếp — structural |
| `route_temp = 8.0`, `top_k = 4`, `ood_batch_frac = 0.15` | Softmax routing + sparse glial code | Sparse coding ~5–10% active (Olshausen-Field) | F5/F7/F8, F4 active-FLOPs | Active fraction ~ top_k/M — đo sparsity thực tế |
| `key_lr = 0.20` | Tốc độ học dendritic keys (WTA) | Hebbian/LTP timescale nhanh | P1, `_vectorized_key_update` | Keys hội tụ về centroid cluster — đo intra-territory variance giảm |
| `omega_scale = 0.05`, `c1=1, c2=8, c3=64`, `g12=0.20, g23=0.05`, `cascade_stride=4` | Benna–Fusi 3-timescale cascade θ→θ_a→θ_p | Power-law retention ~ cascade capacity ratio (Benna & Fusi 2016) | MC1 conservation, MC2 CFL (`CascadeCFLAdmissible` C1), MC3 shielding, MC4 consensus | Retention vs horizon phải theo power-law chứ không exponential — đo trên permuted stream |
| `lr = 2e-3`, `betas=(0.9,0.999)`, `eps=1e-8`, `local_decay_k` | AdamW step + local clock `η(age)=η0/(1+k·age)` | — (optimizer hyperparams, không phải sinh học) | VD1a–d, O1, OS2a (`ημ≤1` qua `assert_quadratic_step_regime`) | Learning rate trên spine mới (age=0) phải = η0 bất kể global step — đo plasticity recovery sau MEGF10 |
| `eps_homeo = 0.1` | Độ dốc tối thiểu activation (non-dead) | — (smoothness prior) | P2 derivative ≥ eps | — |
| `alpha_res = 0.75` | Residual scale nhánh glial | — | F-series forward contract | — |
| `spine_util` decay (0.85/0.15), `spine_age > 12`, `free_frac < 0.10` | MEGF10-mediated pruning eligibility | Microglia/astrocyte pruning ~ tuổi spine + utilization | D1b, CL2a/b (W_up-only trap vs full rebirth) | Tỉ lệ prune/fire ratio dưới stream — đo turnover spines |
| `r_min`, `r_max` (dynamic rank bounds) | Số spine tối thiểu/tối đa mỗi territory | Homeostatic structural bounds | F5 conservation, D1a/b non-overlap | Rank distribution phải nằm trong [r_min, r_max] mọi step |
| `lambda_sync = 0.65` | Inter-laminar Hebbian coupling C | Gap-junction / ephaptic coupling (định tính) | F9, OS1 | Coupling matrix C học được — đo correlation giữa layer l-1/l activations |

**Quy tắc bảo trì:** thêm param mới → thêm dòng; đổi default → cập nhật "deployed" + kiểm tra literature range còn đúng; param chỉ là optimizer hyperparam (lr/betas) → ghi rõ "không phải sinh học" để tránh overclaim `[I]`.

---

## Cách dùng file này

1. **Trước khi viết theorem mới:** kiểm tra def đã có trong map; thêm dòng mới với đủ cột.
2. **Khi đổi spec/PyTorch:** cập nhật cột counterpart + discharge; nếu hypothesis mới xuất hiện → thêm vào backlog.
3. **Khi viết paper:** cột Tag quyết định claim được phép — `[I]` không được phát biểu như kết quả sinh học.
4. **Khi review định kỳ:** mọi dòng `gap` phải có work item tương ứng trong `docs/ROADMAP.md`.
