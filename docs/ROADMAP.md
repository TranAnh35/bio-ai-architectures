# Research Roadmap — Bio-AI Architectures (MGDAN)

> **Tài liệu sống:** bản đồ tổng hợp mọi hướng đã triển khai / đang triển khai / sẽ triển khai.
> Cập nhật mỗi khi một workstream đổi trạng thái. Nguồn chi tiết: `docs/specs/`, `.agents/skills/bio-ai-research-pipeline/`, `research/<candidate>/`.

**Cập nhật lần cuối:** 2026-12-12 · **Nhánh:** `dev`

---

## 0. Trạng thái Pipeline tổng (Stage-Gate)

| Stage | Candidate 1 (MGDAN / dendritic-astrocyte) | Ghi chú |
|---|---|---|
| Stage 0 — Literature & Novelty Triage | ✅ Đã qua (7 gaps, 3 candidates trong HTML strategy) | Cần deep-check bổ sung system-level (WS-F2) |
| Stage 1 — Dynamical Invariant Extraction | ✅ Đã qua | Lean proofs (13 modules) + `formal/mgdan/contract_map.json` (WS-A1 xong) |
| Stage 2 — Hardware-Compatible Operator | ✅ Đã qua | CascadeConfig + CFL validation đã có |
| Stage 3 — Micro-Prototype & Anti-Metaphor | 🟡 Đang | Toy benchmarks có; ablation system-level cần nhấn (WS-E4) |
| Stage 4 — Survival Benchmarks & Pareto | 🔴 Chưa đạt chuẩn | Spec 06 draft xong; baseline SOTA còn thiếu (WS-E) |
| Stage 5 — Bio Prediction & Review | 🔴 Chưa | Phụ thuộc fidelity grading (WS-A2) + venue decision (WS-F1) |

---

## WS-A: Lớp truy vết & trung thực (docs — ưu tiên cao)

| ID | Hạng mục | Trạng thái | Deliverable |
|---|---|---|---|
| A1 | Lean Contract Map | ✅ Xong (draft) | `docs/specs/07_lean_contract_map.md` — 13 modules, ~55 theorems, hypothesis discharge backlog |
| A2 | Spec Provenance + Fidelity Grade | ✅ Xong (gộp vào Spec 08) | Template §4 + `docs/specs/08_operator_novelty_audit.md` — 0×L1, L2/L3 thống nhất 1 bảng |
| A3 | Operator Novelty Audit (nearest ML analog) | ✅ Xong (draft v1) | `docs/specs/08_operator_novelty_audit.md` — 15 operators audited; neighbors AGMP/Maya-Prana found; contribution = system-level lifecycle |
| A4 | Lean scope-limit statement | ✅ Xong | `formal/mgdan/README.md` |
| A5 | SKILL.md boundary + triage questions | ✅ Xong | Gate 1 scope sentence; Stage 1 thêm 2 câu triage |

## WS-B: Đóng khe hở enforcement (code/tests)

| ID | Hạng mục | Trạng thái | Ghi chú |
|---|---|---|---|
| B1 | `A_owner` integrity contract test | ✅ Xong | `test_f5_a_owner_integrity_under_forced_grow_prune_cycles` — [0,1], colsum≤1, conservation, [r_min,r_max] qua forced grow/prune cycles (đóng gap G1) |
| B2 | Differential coverage cho closed-loop | ✅ Xong | `test_differential_closed_loop_astrocyte_recurrence_vs_naive_lean_reference` (naive-ref cho ca/spend/budget/rep/gamma chain) + coverage matrix §14 contract map. **Bonus:** bắt được spec divergence — `domainStep` spend trên `ca'` → sửa về `st.astro.ca` (prior Ca²⁺), rebuild pass |
| B3 | `gammaFn` properties discharge | ✅ Xong | `budgetGamma` + 6 lemmas trong DynamicalSystem.lean (`mono`, `eq_zero_iff`, `eq_one_of_ge`, `pos_of_gt`, `stays_zero_of_quiet_budget_update`, `lock_persists_of_quiet_step`). `hStayLocked` universal = false by design (LC-NE revive) → quiet-step discharge |
| B4 | Config validation mở rộng | ✅ Xong | `_validate_adam_hyperparams` (lr>0, betas∈(0,1), eps>0, wd≥0) + `omega_scale≥0`/`local_decay_k≥0` (VD1a–d) + layer params (tau_a≥1→inv_tau∈(0,1], theta_a∈[0,1], eps_homeo∈[0,1), key_lr∈[0,1], e_min_replenish∈[0,1]…) + `assert_quadratic_step_regime` (ημ≤1 cho OS2a/CL1a) + `test_sufficient_conditions_rejected_at_construction` |

## WS-C: Robustness packaging (Lean)

| ID | Hạng mục | Trạng thái |
|---|---|---|
| C1 | Named region corollaries | ✅ Xong | `astrocyte_contraction_robust` (∀ inv_tau∈Ioo 0 1), `lop2_invariant_ball_region`, `CascadeCFLAdmissible` + `mc2_cfl_admissible_set` + `MC2b` trajectory + `mc1_mc2_cascade_full_guarantee_admissible` |
| C2 | Bio parameter → literature range map | ✅ Xong | §15 contract map: 16 params → literature range → hypothesis → Stage 5 falsifiable link |

## WS-D: Proof mới (khi có proof-time)

| ID | Hạng mục | Trạng thái | Phụ thuộc |
|---|---|---|---|
| D1 | L-layer soft-overlap compounding bound | ✅ Xong | `DeepComposition.lean` (`DC1a/b`, `DC2`) + `ScaleFreeControl.lean` (`SF1–SF4b`) |
| D2 | Fidelity-upgrade 1–2 components | ⬜ | Sau A3: chỉ chỗ thêm bio detail làm đổi toán (vd: Ca²⁺ saturation) |

## WS-E: Benchmark fidelity (dài hạn, độc lập — chạy song song)

| ID | Hạng mục | Trạng thái |
|---|---|---|
| E1 | Spec 06 → frozen protocol đầy đủ | ✅ Xong | §2.1 suite table (9 suites khớp runner.py, gồm track3 từ E4) + §3.1 baseline taxonomy thực tế + anti-cherry-pick rule |
| E2 | `baseline_fidelity.json` harness + reproduction check | ✅ Xong (machinery) | `scripts/baseline_fidelity.py` (registry 7 baselines, verdict thresholds, JSON writer) + 2 contract tests; reproduction runs thật chờ GPU/Colab |
| E3 | Baseline SOTA vào `baselines_cl.py` + deploy vào suites | ✅ Core xong | LwF + AGEM + DER implemented, fidelity tests pass, registry 10 entries, deployed vào `track1b_split_fmnist` + `track1b_vision_cifar100`. Còn optional: PODNet/iCaRL/DER++ (cite-paper-able) |
| E4 | System-level Anti-Metaphor ablation | ✅ Machinery xong | `track3_lifecycle_ablation` suite: 7 variants (Full, −StructuralPlasticity, −MetabolicBudget, −AssociativeReadout, −CascadeOptimizer, −AstrocyteCore, −ForwardGain) + DenseMLP floor; flags mới `use_structural_updates`/`use_structural_plasticity`/`use_cascade_optimizer`; contract test pass. Chờ GPU run |

## WS-F: Quyết định chiến lược (gate)

| ID | Hạng mục | Trạng thái |
|---|---|---|
| F1 | Venue checkpoint | ⬜ Sau A3 + E1/E3 — realistic: NMI/NC/NeurIPS+bio; Nature main cần wet-lab partner hoặc L1 fidelity |
| F2 | Stage 0 deep-check system-level novelty | ✅ Xong | `docs/specs/09_system_novelty_deepcheck.md` — 4-track survey ~51 searches: **NOVEL system-level, không killer paper**; per-stage overlap 1–3/5; weight rebirth + BF-cascade Lyapunov trong ANN CL là điểm nhấn mạnh nhất |

---

## Nguyên tắc vận hành (nhắc lại từ GEMINI.md + pipeline)

- Lean chứng minh **spec toán**, không chứng minh sinh học; bio evidence ở Gate 0, falsifiable ở Stage 5.
- Mọi theorem mới phải khai báo hypothesis tường minh + điền 1 dòng vào contract map (A1).
- Bio-inspired component phải có fidelity grade L1/L2/L3 — paper claim đúng mức.
- Gate decisions ghi tại thời điểm quyết (`docs/gate_decisions.md`), không ghi `.md` vào `research/<candidate>/` (bị CI guardrail cấm).
- Không sửa test để ép pass; đổi notebook cell count / contract phải cập nhật có chủ đích.

## Nhật ký tiến độ

- **2026-12-12:** Tạo roadmap. Đợt 1 khởi động: A5, A4, A1, A2.
- **2026-12-12:** Đợt 1 hoàn tất — A5 (SKILL.md Gate 1 boundary + Stage 1 triage), A4 (`formal/mgdan/README.md` scope limits), A1 (`docs/specs/07_lean_contract_map.md`), A2 (provenance template §4 + MGDAN provenance doc: 0 L1 / ~12 L2 / ~5 L3). Tiếp theo: Đợt 2 — A3 novelty audit, B1–B3.
- **2026-12-12:** CI fix — `operator_provenance.md` vi phạm `test_no_legacy_research_md_bloat` (research/ chỉ chứa JSON) → move sang `docs/operator_provenance_mgdan.md` (commit `c1878a9`, CI xanh).
- **2026-12-12:** Đợt 2 hoàn tất — B1 (A_owner contract test), B3 (`budgetGamma` + 6 lemmas, `lake build` 6400 jobs pass), B2 (naive-ref differential cho closed-loop recurrence + coverage matrix §14; fix spec divergence spend-trên-prior-ca), A3 (`docs/specs/08_operator_novelty_audit.md`: 15 operators, neighbors AGMP/Maya-Prana, verdict contribution = system lifecycle). Tiếp theo: Đợt 3 — C1/C2 robustness packaging, B4 config validation; song song E-track.
- **2026-12-12:** Đợt 3 hoàn tất — C1 (3 region corollaries + `MC2b` trajectory energy monotonicity + joint MC1+MC2 guarantee, `lake build` pass), C2 (§15 bio_params map trong contract map: 16 params → literature → hypothesis → Stage 5), B4 (config validation mở rộng: `_validate_adam_hyperparams`, 14 layer-param checks, `assert_quadratic_step_regime` cho ημ≤1; test mới pass). **WS-B + WS-C hoàn tất** — gap discharge backlog chỉ còn G4 (D1 deep composition, proof mới) và G2b-partial (CL1–CL3 mới ở mức contract test, chưa naive-ref). Tiếp theo: E-track (E1 spec 06 fill-in, E2 baseline_fidelity harness, E3 SOTA baselines) hoặc F2 deep-check novelty trước khi đầu tư benchmark.
- **2026-12-12:** F2 + E1 xong — F2: 4-track deep-research (~51 searches) → `docs/specs/09_system_novelty_deepcheck.md`, verdict **NOVEL system-level** (neighbors: AGMP, Maya-Prana, MPCS, STABLE, ECHO, DST/RigL/SET, UniPool — đều component-level hoặc thiếu loop khép kín; weight rebirth + cascade Lyapunov-trong-ANN-CL là delta mạnh nhất). E1: spec 06 §2.1 frozen suite table + §3.1 baseline taxonomy thực tế (EWC/SI/RanPAC/CBP đã có fidelity test; thiếu LwF/DER/AGEM/iCaRL → E3 backlog). Tiếp theo: E2 (`baseline_fidelity.json` harness) → E3.
- **2026-12-12:** E2 xong (machinery) — `scripts/baseline_fidelity.py`: registry 7 baselines (paper DOI + math-check + sanity suite), verdict thresholds ≤20/30%, `--record` ghi `research/candidate1_dendritic_astrocyte/baseline_fidelity.json` + auto `review_reason`; 2 contract tests mới (64 tests pass, ruff clean). Reproduction runs thật cần GPU — machinery sẵn sàng. Tiếp theo: E3 (LwF/DER/AGEM/iCaRL) hoặc chạy reproduction trên Colab.
- **2026-12-12:** E3 đợt 1 xong — `LwF` (Li & Hoiem TPAMI 2017: teacher deepcopy tại `on_task_end`, loss = (1-α)CE + αT²·KL(teacher‖student), teacher nhận `set_task_id`/`set_active_classes` đồng bộ) + `AGEM` (Chaudhry ICLR 2019: episodic memory quota + reservoir cap, full-flat-gradient projection `g ← g − (⟨g,g_mem⟩/‖g_mem‖²)g_mem` trong `post_backward_gate`) vào `baselines_cl.py`. Fidelity tests: `test_lwf_distillation_matches_manual_kl` (teacher = exact snapshot, KL formula khớp tay) + `test_agem_gradient_projection_exact` (adversarial grad → ~0, aligned grad → untouched, empty memory → no-op). Registry +2 entries (LwF, AGEM); spec 06 §3.1 sửa taxonomy: DER/PODNet cần buffer → rehearsal tier, iCaRL/DER++ upper bound cite-paper-able. **66 tests pass, ruff clean.** Còn lại E3: DER/PODNet/iCaRL (replay tiers) hoặc reproduction runs trên Colab.
- **2026-12-12:** E4 machinery xong — flags mới: `use_structural_updates` (DynamicSpineSyncytiumLayer, gate grow/prune/rebirth section 4 → A_owner đóng băng tại init, invariant B1 vẫn giữ) + `use_structural_plasticity`/`use_cascade_optimizer` (TripartiteMGDANNet; cascade OFF → plain AdamW qua `super().build_optimizer`). Suite mới `track3_lifecycle_ablation` (runner.py): 7 variants trên frozen FMNIST protocol — Full, −StructuralPlasticity, −MetabolicBudget (lưu ý coupling: cũng tắt assoc eval qua AND ở model level), −AssociativeReadout, −CascadeOptimizer, −AstrocyteCore, −ForwardGain + DenseMLP floor; summary JSON thêm `worst/mean_ablation_drop` + `ablation_drops_vs_full` (interaction metric cho anti-metaphor claim). Contract test mới verify flag propagation + A_owner frozen + optimizer class swap. Spec 06 §2.1 +1 row (9 suites). **12 contract tests + ruff pass.** Chờ GPU/Colab chạy suite.
- **2026-12-13 (Phase 1 Audit & Foundational Fixes):** Phân tích kết quả Colab `d4a51a3` phát hiện 4 Gate 1 FAILs + Track 3 `w/o ForwardGain (76.8%) > Full (75.8%)` + confound `use_associative_eval` + lỗi `LwF`/`Online-EWC`/`SI`/`ActiveDendrites`/`DER`/4 DOI sai/lỗi `MC1/MC2` một chiều & `budgetGamma 1.05≤E`. Đã hoàn tất toàn bộ 4 hành động Phase 1: gỡ confound Track 3 & KO4, sửa `MC1/MC2` hai chiều + `budgetGamma 0.55≤E`, sửa toàn bộ baseline + thêm `ACIL` + `eval_boundary_free_stream` (`track1b_streaming_fmnist`) + sửa 20NG PPMI-SVD, xóa Spec 01–05 chết, thống nhất tên `Tripartite-MGDAN`, tạo `formal/mgdan/contract_map.json`, và sửa notebook. Sẵn sàng chạy Colab sạch trước khi vào Phase 2 tái thiết kế lõi toán tử.
- **2026-12-13 (Phase 2 Lean-First Redesign, Speedup & Stage 5 Bio Validation):** Chứng minh mới 2 module Lean 4 (`ScaleFreeControl.lean` `SF1–SF4b` loại bỏ hằng số phụ thuộc $M$/stride/scale loss + Hill-2 critical-period local clock; `DeepComposition.lean` `DC1–DC3` đóng Gap `G4` và hình thức hóa `TerritoryLocalAssociativeReadout` giảm RAM Gram $M\times$), triển khai 1-1 vào `syncytium.py`/`models_native.py`/`models_dropin.py`, gỡ confound `w/o CascadeOptimizer` (`MetaplasticAdamW`), và hoàn thiện Stage 5 falsifiable bio validation trên 14 bản ghi 2-photon `data/rupprecht2024/*.tif` (`bio_validation.py`, `scripts/validate_rupprecht2024.py`).
