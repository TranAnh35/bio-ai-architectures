# Spec 08 — Operator Novelty Audit (Nearest-ML-Analog)

**Trạng thái:** Draft v1 (Đợt 2 / A3) · **Ngày:** 2026-12 · **Nguồn:** contract map
`07_lean_contract_map.md`, provenance `operator_provenance_mgdan.md`, Lean `formal/mgdan/`,
PyTorch `src/candidate1_mgdan/`.

## Mục đích & phương pháp

Với mỗi toán tử: (1) chỉ ra **ML mechanism gần nhất đã biết**, (2) delta cụ thể so với
analog đó, (3) theorem nào chống lưng cho delta, (4) fidelity grade L1/L2/L3.

**Verdict:**
- `component` — delta mỏng hoặc chỉ là naming; đóng góp KHÔNG đặt ở đây.
- `delta-proven` — delta có theorem chứng minh tạo lợi thế/toán học khác biệt thật.
- `contribution-candidate` — một phần của system-level claim (xem §15).

**Nguyên tắc trung thực:** analog gần ≠ trùng. Câu hỏi đúng là *"delta có làm đổi
động lực học/toán học được chứng minh không, hay chỉ đổi tên?"*

## Phát hiện literature liên quan (Stage-0 partial — cần deep-check F2)

| Công trình | Gần với | Delta còn lại của MGDAN |
|---|---|---|
| **AGMP** — Astrocyte-Gated Multi-Timescale Plasticity (SNN, PMC12886396) | Ý tưởng astrocyte gate nhựa chậm điều chế plasticity + broadcast signal | SNN/STDP domain; KHÔNG có structural plasticity (A_owner/spines), KHÔNG có formal guarantees, eligibility-trace based |
| **Maya-Prana** — Metabolic Plasticity Budget "Prana" (SNN, Zenodo) | `metabolic_budget` như scalar resource budget điều khiển learning | SNN; budget là scalar đơn giản, không có closed-loop Ca²⁺→budget→ω(E)→anchor; không proofs; Zenodo preprint |
| **Glial metabolic transport** (PhysRevE 94:042310) | Glia phân phối resource ổn định learning dynamics | Mô hình mạng nơ-ron-glia vật lý, không phải architecture; ý tưởng feedback-control tương đồng nhưng không có operator-level mapping |
| **Homeostasis-inspired meta-model** (IEEE Access 2021) | Homeostatic control of regularization intensity | Meta-learned controller, không có provable lifecycle guarantees |
| **MoCL** (PMLR 2026) | "Metabolic gating" + Fisher-weighted updates | curvature-aware orthogonal projection — khác trục (Fisher vs state-space lifecycle) |

→ **Kết luận sơ bộ:** các *ý tưởng đơn lẻ* đã có neighbor thật (AGMP, Maya-Prana là
 gần nhất). Khoảng trống novelty còn lại chủ yếu ở: (a) **deep non-spiking**
 deployment (MLP/ResNet/Transformer), (b) **structural plasticity** gắn với
 ownership/conservation, (c) **closed-loop lifecycle có chứng minh đầy đủ**.
 Cần F2 deep literature check để xác nhận không sót.

## Bảng audit từng toán tử

| # | Toán tử (Lean → PyTorch) | ML analog gần nhất | Delta cụ thể | Theorem chống lưng | Grade | Verdict |
|---|---|---|---|---|---|---|
| 1 | `astroCaUpdate` → `astro_ca` | EMA / exponential filter; leaky Ca²⁺ integrator | Vai trò: tín hiệu chậm điều khiển budget/gamma, không phải feature filter | CT1a/b (contraction exact), P4–P8 | L2 | component |
| 2 | `astroSpend`+`astroBudgetUpdate` → spend/budget update | Adaptive regularization budget; fixed penalty strength | Spend **endogenous**: chỉ khi `ca>θ_a` ∧ `shift_gate>0`; replenish targeted top_k LRU | P6/P7/P8, CL1b, CL3b | L2 | delta-proven (với #15) |
| 3 | `budgetGamma` → `_cached_gamma` | Per-layer/per-param LR gate; gated optimizers | γ là **hàm trạng thái** của budgetE (không phải schedule/hyperparam); lock region E≤0.05 | budgetGamma_mono/eq_zero_iff/pos_of_gt/eq_one_of_ge (B3), O5a/b | L2 | delta-proven |
| 4 | `metaplasticAdamStep` → `MetaplasticAdamW` | AdamW + EWC anchor + per-param gates | Tổ hợp: momentum reset (LC-NE) + gate γ + homeostatic anchor trong 1 step | O1–O5 (zero drift, LC-NE reset, spine inheritance) | L2 | delta-proven |
| 5 | `homeostaticBioStep` → optimizer anchor pull | EWC / SI / OGD trust-region | ω(E) **endogenous** từ budget state (không phải fixed λ); anchor θ_homeo | VD1c (static wd fails, anchored works), LoP2a/b | L2 | delta-proven |
| 6 | `cascadeDiffusionStep` → `HomeostaticCascadeOptimizer` θa/θp | EMA slow weights; sleep/consolidation; Fusi cascade | 3 ngăn fast/medium/slow, coupling **bidirectional conservative**, Lyapunov structure | MC1–MC4 (conservation + dissipation dưới CFL) | L2 | delta-proven |
| 7 | `spineGate`/`sparseGlialCode` → `spine_gate`/`z_glia` | MoE gating; sparse activation; softmax routing | Ownership **non-overlapping** + conservation `Σr_m+r_free=S` + free-spine silence + disjoint→orthogonal codes | F5/F7/F8, D1a/b, O5a/b | L2 | delta-proven |
| 8 | `synaptogenesisStep`/`megf10PruneStep` → `A_owner` grow/prune | Dynamic Sparse Training (RigL/SET/Top-KAST) | Grow chỉ vào spine **free**; prune zero cả cột + **W_down rebirth orthogonal** + W_up zero-init (continuity) | D1a/b, CL2a/b, F6 | L2 | delta-proven |
| 9 | `set_last_loss` shift detection → `shift_trace` | OOD/drift detectors; surprise metrics; changepoint detection | Scale-free gate: `mastered(min/init<0.55) ∧ shifted(l>2.2min ∧ l>0.35init)` → điều khiển spend | CL1a (không false-positive trên IID), CL1b | L2/L3 | component→delta (xem #15) |
| 10 | `localClockLR` → `eta=lr/(1+decay_k·age)` | LR schedules; LARS; per-layer LR | Trigger **nội sinh** (surprise/age), không phải thời gian | — (scalar, trong cascade optimizer) | L3 | component |
| 11 | `pvLateralCenter` → `_pv_lateral_center` | Mean-centering / whitening / norm layers | Centering trước normalize — trick chuẩn | P0 (shift+perm invariance) | L3 | component |
| 12 | `zeroActGatedMap` → ZeroAct path | MoE / mixture-of-linear-experts; quadratic nets | Gate·value với ownership ràng buộc | E2 (2-territory solves XOR exact) | L3 | component |
| 13 | `assocFold`/`online_hebbian_capture` → `AstrocyticAssociativeReadout` | Modern Hopfield; ridge-regression heads; SKM | Zero-mean simplex targets; commutative fold; streaming=offline equivalence | P9a/b, P10, OS1a, MG3a/b | L2 | delta-proven |
| 14 | `zeroMeanSimplexTarget` → `_build_targets` | Label smoothing; simplex/error-correcting codes | Zero-mean target → margin chính xác, zero DC | OS1a | L3 | component |
| 15 | **System: closed lifecycle** `runTrajectory`/`domainStep` + controllers | AGMP, Maya-Prana, glial-transport models, homeostatic meta-model | Vòng đời khép kín `error→recruit→Ca²⁺→budget→ω(E)→anchor→ownership→prune/rebirth→cascade` **có chứng minh đầy đủ** trong deep non-spiking nets | Master 1–4, CL1a/b, CL2a/b, CL3a/b, S1/S2, L1/L2, H1, D1, R1, PNN1, CT1 | L2 | **contribution-candidate** |

## Đọc kết quả

1. **Không có toán tử đơn lẻ nào là contribution rõ ràng.** Tất cả đều là biến thể
   nhận diện được của cơ chế ML/sính học đã có — đúng như đánh giá trước đó.
   Đây là trạng thái trung thực, không phải khiếm khuyết che giấu được.
2. **Delta có theorem tập trung ở 6 cụm:** metabolic budget chain (#2+#3+#5),
   gated optimizer (#4), cascade memory (#6), structural ownership (#7+#8),
   associative readout (#13), và trên hết **system-level lifecycle (#15)**.
3. **Câu hỏi novelty đúng cho paper:** không phải "toán tử X có mới không" mà là
   *"closed-loop metabolic controller với các guarantee này đã tồn tại trong
   deep non-spiking continual learning chưa?"* — AGMP/Maya-Prana là neighbor
   gần nhất nhưng khác domain (SNN), thiếu structural plasticity, và không có
   formal guarantees. F2 deep-check cần xác nhận.
4. **Hàm ý venue:** với fidelity L2/L3 + benchmark thắng + falsifiable
   predictions (CL1b/KO4), ceiling thực tế ~ NMI/NC/NeurIPS+bio story.
   Nature main track cần L1 fidelity hoặc wet-lab — xem ROADMAP WS-F1.
5. **Anti-pattern cần tránh trong paper:** liệt kê từng block như "novel
   bio-inspired module" — reviewer sẽ map từng cái về EMA/EWC/MoE/DST và kết
   luận incremental. Frame đúng: *"individual operators are shadows of a
   provably-correct closed lifecycle"*.

## Việc tiếp theo

- **F2:** deep literature check chuyên sâu (subagent) về closed-loop metabolic
  controllers + AGMP/Maya-Prana comparison chi tiết trước khi claim novelty.
- **D2 (conditional):** nếu audit cho thấy component nào có delta-sinh-học đáng
  đầu tư fidelity (vd: Ca²⁺ saturation phi tuyến thay leaky integrator) →
  re-prove, tăng L2→L1 tiềm năng.
- Cập nhật file này khi: operator mới được thêm, analog mới phát hiện, hoặc
  fidelity grade thay đổi sau fidelity-upgrade.
