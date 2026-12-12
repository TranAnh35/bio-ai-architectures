# Spec 07 — Lean Contract Map (MGDAN)

> **Mục đích:** Registry truy vết giữa Lean spec ↔ PyTorch implementation ↔ hypothesis discharge.
> **Quy tắc:** mọi theorem mới phải thêm 1 dòng; mọi thay đổi spec phải cập nhật cột "PyTorch counterpart" và "Discharge".
> **Tags:** `[S]` structural — đúng cho định nghĩa toán tử, không phụ thuộc sinh học · `[C]` conditional — cần discharge hypothesis về thế giới/implementation · `[I]` interpretation — toán đúng nhưng cách đọc sinh học chỉ là diễn giải.

**Đã audit:** 2026-12-12 · **Lean:** `formal/mgdan/MGDAN/` (13 modules, ~2.800 dòng, `lake build` 0 sorry/0 axiom)
**PyTorch:** `src/candidate1_mgdan/` · **Tests:** `tests/` (59 pass)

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
| CL1a (shift-gated stationary IID → budgetE=1, ω=0, conv `(1-ημ)^T`) | `shiftGatedBudgetStep`, `budgetInducedOmega`, `runClosedLoopIID` | `set_last_loss`/`post_step_update` closed-loop (syncytium.py:428–568) | `test` (**B2 verify**) | S/C (`hStationary` = `asm` by design) |
| CL1b (consolidation on shift; IP3R2/KO4 necessity) | `shiftGatedBudgetStep` | như trên + knockout path `knockouts.py` | `test` | S/I — **bio prediction candidate cho Stage 5** |
| CL2a (W_up-only prune → 0 gradient trap) | `spineOutput`, `spineWupGrad` | MEGF10 prune path (syncytium.py:~510–560) | `test` (**B2**) | S/I |
| CL2b (full rebirth → continuity + positive grad) | `spineOutput`, `spineWupGrad` | rebirth path | `test` (**B2**) | S/I |
| CL3a (anchored stream kills drift term) | `MG2a` reuse | anchored sensory stream trong readout | `ctor` + `test` | S/C |
| CL3b (targeted minimal recycling preserves more) | — | `top_k` recycle selection | `test` | S |

## 12. `DynamicalSystem.lean` — Full lifecycle `[S]`/`[C]`/`[I]`

| Theorem | Lean def | PyTorch counterpart | Discharge | Tag |
|---|---|---|---|---|
| R1 (recruitment monotone) | `domainStep`, `systemStep`, `runTrajectory` | territory commit trong `post_step_update` | `test` | S |
| S1 (locked domain zero drift) | `domainStep`, `runTrajectory` | `gammaFn`-gated update | `asm` (`hStayLocked` — **B3**) | C |
| S2 (deep multilayer horizon zero drift) | `recursiveLayerDrift`, `horizonLayerDrift` | — (structural recursion model) | n/a | S |
| L1 (zero pre-allocation starvation) | `runTrajectory` | fresh territory path | `test` | S/C (`hThetaNonneg` — `asm`) |
| H1 (homeostatic saturation recovery) | `astroBudgetUpdate` | budget replenish path | `test` | S |
| L2 (plastic capacity availability) | `homeoSlope`, `cfg.gammaFn` | `_cached_gamma`/`_refresh_gamma` (syncytium.py:246) | `asm` (`hMono`,`hGammaMin` — **B3**) | C |
| D1a/b (synaptogenesis/MEGF10 preserve non-overlap+conservation) | `synaptogenesisStep`, `megf10PruneStep`, `NonOverlappingOwnership` | `A_owner.add_/mul_` (syncytium.py:508–521) | `ctor` + **`gap`→B1** | C |
| PNN1 (Track-2 backbone zero drift khi pnn_gamma=0) | `pnnBackboneStep`, `runPnnBackbone` | `_BioPNNMixin._update_pnn_from_loss` (models_dropin.py:66) | `test` | S/I |
| CT1a/b (astro Ca exact contraction `|(1-inv_tau)^T·Δc0|`) | `runAstroCa`, `astroCaUpdate` | astrocyte Ca state update | `test` | S/I — **robustness region ∀ inv_tau∈(0,1) → C1** |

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
| G1 | `NonOverlappingOwnership`, `hFree`, `hOwn/hOther` trên `A_owner` | F5/F8/O5/D1/Master2 | **B1**: contract test binary + colsum ≤ 1 |
| G2 | `hStayLocked`, `hMono`, `hGammaMin` trên `cfg.gammaFn` | S1/L2/Master1 | **B3**: prove hoặc differential test theo functional form |
| G2b | CL1–CL3 recurrences chưa chắc có naive-lean differential test | CL1a/b, CL2a/b, CL3a | **B2**: coverage matrix + bổ sung |
| G3 | Step-size `ημ≤1`, CFL (đã cfg ✅), các sufficient conditions khác | OS2a, MC2, CL1a | **B4**: mở rộng config validation |
| G4 | Deep composition — KHÔNG có theorem (không phải gap discharge) | mọi bound per-layer | **D1**: proof mới |

## Cách dùng file này

1. **Trước khi viết theorem mới:** kiểm tra def đã có trong map; thêm dòng mới với đủ cột.
2. **Khi đổi spec/PyTorch:** cập nhật cột counterpart + discharge; nếu hypothesis mới xuất hiện → thêm vào backlog.
3. **Khi viết paper:** cột Tag quyết định claim được phép — `[I]` không được phát biểu như kết quả sinh học.
4. **Khi review định kỳ:** mọi dòng `gap` phải có work item tương ứng trong `docs/ROADMAP.md`.
