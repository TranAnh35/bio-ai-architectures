# Operator Provenance & Fidelity Grade — Candidate 1 (MGDAN / Tripartite)

> Điền retroactive theo template `02_operator_spec.md` §4. Mục đích: khai báo trung thực mỗi toán tử là L1/L2/L3 so với sinh học, ML analog gần nhất, và delta có theorem chống lưng không. Nguồn theorem: `docs/specs/07_lean_contract_map.md`.
> **Cập nhật:** 2026-12-12 · **Trạng thái:** Draft audit — cần literature check bổ sung citations chính xác (WS-A3/F2).

## Bảng Provenance

| Toán tử / Khái niệm | Cảm hứng sinh học | Phần "ướt" đã cắt | Chi tiết sinh học KHÔNG mô tả | Fidelity | ML analog gần nhất | Delta (theorem?) |
|---|---|---|---|---|---|---|
| `pvLateralCenter` / P0 (DC cone removal) | PV+ interneuron lateral inhibition, center-surround coding | Mạng inhibitory động, temporal dynamics | Spatial extent, nhịp oscillation, cell-type diversity | **L2** | Mean-centering / batch-norm-lite trên feature | P0a–c: shift-invariance bit-exact + orthogonality + Pythagorean cone-energy decomposition |
| `dendriticAffinity` + `bcmSlidingRadius` / P1 | Dendritic branch selectivity, BCM sliding modification threshold | Cơ chế đo lường distance sinh học, neuromodulation | Dendrite morphology thật, active conductances | **L2/L3** | RBF/locality-sensitive gating, attention locality | P1/P1c: monotone OOD attenuation + radius dominance |
| `homeoSlope`, `boundedEnergyReadout` / P2–P3 | Homeostatic synaptic scaling (Turrigiano) | Quá trình đo lường homeostasis sinh học | Phạm vi tissue/region, glia involvement | **L2** | BatchNorm gain clamp, bounded readout | P2/P3b: non-dead slope + bounded output |
| `astroCaUpdate`, `AstroDomainState` / P4–P8, CT1 | Astrocytic Ca²⁺ slow integral signaling | Stochastic IP3R/channel dynamics, spatial Ca²⁺ waves | Diffusion không gian, saturation, multi-timescale Ca²⁺ thật | **L2** | EMA / leaky integrator | CT1a/b: contraction exact `|(1−inv_tau)^T Δc0|` ∀ inv_tau∈(0,1) — **robustness region** |
| `astroSpend`, `astroBudgetUpdate`, `clipUnit` / P6–P8 | Astrocyte metabolic energy budget gating plasticity | Metabolism sinh hóa (ATP, glycolysis) | Năng lượng thật, resource logistics | **L2/L3** | Budgeted/gated regularization | P7/P8: budget preserved below threshold + unit-box |
| `shiftGatedBudgetStep`, `budgetInducedOmega` / CL1 | Astrocyte consolidation gating qua Ca²⁺ + regime-shift (IP3R2) | Cơ chế phát hiện "shift" sinh học | Nguyên nhân sinh học của shift signal | **L2/L3** | Adaptive regularization-strength controller | CL1a/b: stationary IID never locks + KO4 necessity — **falsifiable prediction candidate** |
| `assocCapture`, `assocFold` / P9–P10, MG3b | Astrocytic tripartite associative memory | Cơ chế lưu trữ sinh học thật | Synaptic tagging, protein synthesis | **L2** | Running sufficient statistics / recursive least squares | P9b: task-order commutativity; MG3b: online=batch consolidation bit-exact |
| `spineGate`, `sparseGlialCode`, `A_owner` / F5–F8, O5, D1 | Non-overlapping dendritic spine ownership bởi astrocyte territories | Structural plasticity dynamics | Spine turnover thật, cytoskeleton | **L2/L3** | Constrained MoE / structured sparse assignment | F5 conservation, F7 silence, F8 orthogonality, D1a/b preservation — **đang gap B1 (chưa assert runtime)** |
| `dynamicSpineLayer`, `deepDynamicForward` / F1–F4 | Cortical layer với glia-gated sparse code | Cấu trúc laminar sinh học | Cell diversity, laminar computation | **L3** | Residual MLP với gated skip | F1 type-level identity, F2 zero-init equivalence, F4 param parity |
| `metaplasticAdamStep` / O1–O5 | Metaplasticity (BCM-like sliding threshold trên plasticity), LC-NE reset | Cơ chế đo lường metaplasticity | Neuromodulatory pathways | **L2** | AdamW + per-parameter gate/reset | O1/O4: zero-drift & reset semantics exact; O5a/b: spine inheritance |
| `homeostaticBioStep`, `localClockLR`, `tripartiteFreeEnergy` / VD1, LoP2–3, OS2 | Homeostatic plasticity + synaptic age (structural plasticity timeline) | Cơ chế set-point sinh học | Age measurement sinh học | **L2** | EWC/SI-style anchor consolidation, per-param LR decay | VD1a/b/c: unique minimizer + zero-drift-at-anchor + **wd-impossibility**; LoP2b: invariant ball ∀ horizon |
| `cascadeDiffusionStep`, `CascadeParams` / MC1–MC4 | Benna–Fusi multi-timescale consolidation + Ank2/PNN structural scaffold | Molecular details của consolidation | Protein synthesis, structural remodeling | **L2** | Slow-weight EMA / compartmental memory | MC1 conservation, MC2 Lyapunov under CFL, MC3 shielding, MC4 consensus |
| `zeroActGatedMap` / E1–E3 | Dendritic plateau / compartment gating không pointwise nonlinearity | Cơ chế plateau potential | Voltage-gated channel dynamics | **L3** | Mixture of linear experts | E1b XOR impossibility + E2 2-territory sufficiency — formal pair đẹp |
| `oneHotTarget`, `zeroMeanSimplexTarget` / OS1 | Efficient/population coding (zero-mean, equalized) | Neural coding theory | Noise, temporal coding | **L2/L3** | Label smoothing / equiangular targets (Hui–Belkin) | OS1a: zero-sum + margin=1 ∀ C + energy reduction |
| `spineOutput`, `spineWupGrad`, rebirth / CL2, LoP1–3 | MEGF10 astrocyte-mediated synapse pruning & structural plasticity | Phagocytosis machinery | Molecular cascade | **L2** | Structured pruning / reinitialization | CL2a/b: W_up-only trap impossibility + full-rebirth positivity — **falsifiable candidate** |
| `NonOverlappingOwnership`, `synaptogenesisStep`, `megf10PruneStep` / D1 | Structural plasticity (synaptogenesis + pruning) | Cytoskeletal dynamics | Developmental programs | **L2** | Dynamic sparse MoE grow/prune | D1a/b: non-overlap + conservation preservation |
| `pnnBackboneStep` / PNN1 | PNN (perineuronal net) critical-period closure | ECM composition | ECM biochemistry | **L3** | Frozen backbone / EWC-locked params | PNN1: zero backbone drift khi γ=0 |

## Tổng kết fidelity

- **L1: 0 components** — chưa có toán tử nào khớp định lượng với đo lường sinh học. Đây là trạng thái trung thực; L1 đòi hỏi wet-lab data hoặc paper định lượng rất mạnh.
- **L2: ~12 components** — cùng bất biến toán học (contraction, conservation, zero-drift, boundedness), khác cơ chế.
- **L3: ~5 components** — functional analogy (ZeroAct gating, deep spine layer, PNN closure, metabolic budget).

## Claim được phép theo grade

| Claim | Điều kiện |
|---|---|
| "Bio-inspired operator với structural guarantees đã chứng minh" | Luôn được — mọi grade |
| "Captures the computational principle of <bio mechanism>" | L2 trở lên + nêu rõ principle nào |
| "Biologically realistic / models <cell type>" | **Cần L1** — hiện chưa đạt |
| Nature/Science main-track bidirectional claim | Cần L1 hoặc wet-lab validation (WS-F1) |

## Delta-over-ML-analog summary (input cho WS-A3)

Delta mạnh (có theorem, ứng viên contribution): **CL1 closed-loop metabolic controller** (discharge OS2a + KO4 necessity), **CL2 full-rebirth vs W_up-trap**, **cascade MC1–4 conservation+Lyapunov**, **homeostaticBioStep variational family** (VD1 + LoP2 + OS2b impossibility cluster), **assocFold order-commutativity** (MG3b).

Delta mỏng (component, không phải contribution): `astroCaUpdate` (≈EMA), `localClockLR` (≈per-param LR decay), `pvLateralCenter` (≈mean-centering), `zeroActGatedMap` (≈mixture of linear experts), `metaplasticAdamStep` (≈gated AdamW).

→ **Kết luận định hướng:** contribution phải đặt ở **system-level closed-loop lifecycle** (CL1+CL2+MC+D1+S1/L1 composition), không phải operator đơn lẻ. Chi tiết trong `docs/specs/08_operator_novelty_audit.md` (WS-A3, chưa làm).
