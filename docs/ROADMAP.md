# Research Roadmap — Bio-AI Architectures (MGDAN)

> **Tài liệu sống:** bản đồ tổng hợp mọi hướng đã triển khai / đang triển khai / sẽ triển khai.
> Cập nhật mỗi khi một workstream đổi trạng thái. Nguồn chi tiết: `docs/specs/`, `.agents/skills/bio-ai-research-pipeline/`, `research/<candidate>/`.

**Cập nhật lần cuối:** 2026-12-12 · **Nhánh:** `dev`

---

## 0. Trạng thái Pipeline tổng (Stage-Gate)

| Stage | Candidate 1 (MGDAN / dendritic-astrocyte) | Ghi chú |
|---|---|---|
| Stage 0 — Literature & Novelty Triage | ✅ Đã qua (7 gaps, 3 candidates trong HTML strategy) | Cần deep-check bổ sung system-level (WS-F2) |
| Stage 1 — Dynamical Invariant Extraction | ✅ Đã qua | Lean proofs tồn tại; contract map đang xây (WS-A1) |
| Stage 2 — Hardware-Compatible Operator | ✅ Đã qua | CascadeConfig + CFL validation đã có |
| Stage 3 — Micro-Prototype & Anti-Metaphor | 🟡 Đang | Toy benchmarks có; ablation system-level cần nhấn (WS-E4) |
| Stage 4 — Survival Benchmarks & Pareto | 🔴 Chưa đạt chuẩn | Spec 06 draft xong; baseline SOTA còn thiếu (WS-E) |
| Stage 5 — Bio Prediction & Review | 🔴 Chưa | Phụ thuộc fidelity grading (WS-A2) + venue decision (WS-F1) |

---

## WS-A: Lớp truy vết & trung thực (docs — ưu tiên cao)

| ID | Hạng mục | Trạng thái | Deliverable |
|---|---|---|---|
| A1 | Lean Contract Map | ✅ Xong (draft) | `docs/specs/07_lean_contract_map.md` — 13 modules, ~55 theorems, hypothesis discharge backlog |
| A2 | Spec Provenance + Fidelity Grade | ✅ Xong (draft) | Template §4 + `docs/operator_provenance_mgdan.md` — 0×L1, ~12×L2, ~5×L3 |
| A3 | Operator Novelty Audit (nearest ML analog) | ✅ Xong (draft v1) | `docs/specs/08_operator_novelty_audit.md` — 15 operators audited; neighbors AGMP/Maya-Prana found; contribution = system-level lifecycle |
| A4 | Lean scope-limit statement | ✅ Xong | `formal/mgdan/README.md` |
| A5 | SKILL.md boundary + triage questions | ✅ Xong | Gate 1 scope sentence; Stage 1 thêm 2 câu triage |

## WS-B: Đóng khe hở enforcement (code/tests)

| ID | Hạng mục | Trạng thái | Ghi chú |
|---|---|---|---|
| B1 | `A_owner` integrity contract test | ✅ Xong | `test_f5_a_owner_integrity_under_forced_grow_prune_cycles` — [0,1], colsum≤1, conservation, [r_min,r_max] qua forced grow/prune cycles (đóng gap G1) |
| B2 | Differential coverage cho closed-loop | ✅ Xong | `test_differential_closed_loop_astrocyte_recurrence_vs_naive_lean_reference` (naive-ref cho ca/spend/budget/rep/gamma chain) + coverage matrix §14 contract map. **Bonus:** bắt được spec divergence — `domainStep` spend trên `ca'` → sửa về `st.astro.ca` (prior Ca²⁺), rebuild pass |
| B3 | `gammaFn` properties discharge | ✅ Xong | `budgetGamma` + 6 lemmas trong DynamicalSystem.lean (`mono`, `eq_zero_iff`, `eq_one_of_ge`, `pos_of_gt`, `stays_zero_of_quiet_budget_update`, `lock_persists_of_quiet_step`). `hStayLocked` universal = false by design (LC-NE revive) → quiet-step discharge |
| B4 | Config validation mở rộng | ⬜ Chưa | Pattern CFL → `ημ ≤ 1` và các sufficient conditions còn lại |

## WS-C: Robustness packaging (Lean)

| ID | Hạng mục | Trạng thái |
|---|---|---|
| C1 | Named region corollaries | ⬜ `astrocyte_contraction_robust`, `lop2_invariant_ball_region`, `mc2_cfl_admissible_set` |
| C2 | Bio parameter → literature range map | ⬜ Section trong spec 07: param → range → hypothesis covered → Stage 5 link |

## WS-D: Proof mới (khi có proof-time)

| ID | Hạng mục | Trạng thái | Phụ thuộc |
|---|---|---|---|
| D1 | L-layer soft-overlap compounding bound | ⬜ | Gap khoa học duy nhất còn lại — deep composition |
| D2 | Fidelity-upgrade 1–2 components | ⬜ | Sau A3: chỉ chỗ thêm bio detail làm đổi toán (vd: Ca²⁺ saturation) |

## WS-E: Benchmark fidelity (dài hạn, độc lập — chạy song song)

| ID | Hạng mục | Trạng thái |
|---|---|---|
| E1 | Spec 06 → frozen protocol đầy đủ | 🟡 Draft xong (`docs/specs/06_benchmark_fidelity_spec.md`), cần điền bảng cụ thể |
| E2 | `baseline_fidelity.json` harness + reproduction check | ⬜ |
| E3 | Baseline SOTA replay-free (EWC/LwF/DER...) vào `baselines_cl.py` | ⬜ Implementation lớn nhất |
| E4 | System-level Anti-Metaphor ablation | ⬜ Contribution đặt ở lifecycle interaction, không phải block đơn lẻ |

## WS-F: Quyết định chiến lược (gate)

| ID | Hạng mục | Trạng thái |
|---|---|---|
| F1 | Venue checkpoint | ⬜ Sau A3 + E1/E3 — realistic: NMI/NC/NeurIPS+bio; Nature main cần wet-lab partner hoặc L1 fidelity |
| F2 | Stage 0 deep-check system-level novelty | ⬜ Closed-loop metabolic controller vs literature (deep-research) |

---

## Nguyên tắc vận hành (nhắc lại từ GEMINI.md + pipeline)

- Lean chứng minh **spec toán**, không chứng minh sinh học; bio evidence ở Gate 0, falsifiable ở Stage 5.
- Mọi theorem mới phải khai báo hypothesis tường minh + điền 1 dòng vào contract map (A1).
- Bio-inspired component phải có fidelity grade L1/L2/L3 — paper claim đúng mức.
- Gate decisions ghi tại thời điểm quyết (`research/<candidate>/gate_decisions.md`), không retrospective.
- Không sửa test để ép pass; đổi notebook cell count / contract phải cập nhật có chủ đích.

## Nhật ký tiến độ

- **2026-12-12:** Tạo roadmap. Đợt 1 khởi động: A5, A4, A1, A2.
- **2026-12-12:** Đợt 1 hoàn tất — A5 (SKILL.md Gate 1 boundary + Stage 1 triage), A4 (`formal/mgdan/README.md` scope limits), A1 (`docs/specs/07_lean_contract_map.md`), A2 (provenance template §4 + MGDAN provenance doc: 0 L1 / ~12 L2 / ~5 L3). Tiếp theo: Đợt 2 — A3 novelty audit, B1–B3.
- **2026-12-12:** CI fix — `operator_provenance.md` vi phạm `test_no_legacy_research_md_bloat` (research/ chỉ chứa JSON) → move sang `docs/operator_provenance_mgdan.md` (commit `c1878a9`, CI xanh).
- **2026-12-12:** Đợt 2 hoàn tất — B1 (A_owner contract test), B3 (`budgetGamma` + 6 lemmas, `lake build` 6400 jobs pass), B2 (naive-ref differential cho closed-loop recurrence + coverage matrix §14; fix spec divergence spend-trên-prior-ca), A3 (`docs/specs/08_operator_novelty_audit.md`: 15 operators, neighbors AGMP/Maya-Prana, verdict contribution = system lifecycle). Tiếp theo: Đợt 3 — C1/C2 robustness packaging, B4 config validation; song song E-track.
