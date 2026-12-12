# Spec 09 — F2 System-Level Novelty Deep-Check (MGDAN)

> **Trạng thái:** Hoàn tất 2026-12-12 · 4-track parallel literature survey (~51 searches tổng).
> **Câu hỏi:** closed-loop lifecycle `error → recruit territory → Ca²⁺ accumulate → budget spend → ω(E) lock → spine grow/prune/rebirth → 3-timescale cascade` + Lean 4 invariants — đã có ai làm chưa?
> **Kết luận:** **NOVEL ở system level.** Không tìm thấy killer paper. Từng *component* đều có precedent; *sự kết hợp khép kín* thì chưa.

## 1. Verdict tổng hợp

| Track | Góc nhìn | Verdict |
|---|---|---|
| F2-a | Neuromodulatory/metabolic closed-loop controllers | NOVEL — không work nào đóng đủ vòng error→slow-state→budget→LR→structure |
| F2-b | Astrocyte/glia-inspired ML systems | NOVEL system-level — 3 cluster riêng lẻ (modulation / budget / structural), không ai gộp |
| F2-c | Homeostatic/metaplastic optimizer theory | NOVEL combination — variational anchor + BF-cascade+Lyapunov + budget gate + age-clock chưa từng đi cùng nhau |
| F2-d | Adversarial sweep (tìm killer paper) | **NOVEL with partial anticipation** — từng stage có partial overlap, không stage nào bị chiếm trọn; không killer paper |

## 2. Neighbor map đầy đủ (để cite & phân biệt trong paper)

### 2.1. Nhóm astrocyte/glia computing (component-level)

| Work | Venue | Chia sẻ | Thiếu so với MGDAN |
|---|---|---|---|
| AstroNet | CVPR 2023 | astrocyte network tối ưu connections | không budget, không structural plasticity |
| GCSNN | CAC 2023 | tripartite synapse trong SNN | không resource budget, không grow/prune |
| Spiking Neuron-Astrocyte Nets | Neural Computation 2023 | territory-based modulation + slow signal | không budget, không structural |
| AGMP | Frontiers Neuro 2025 / PMC12886396 | **gần nhất**: slow astrocyte variable gate plasticity theo shift | không metabolic budget, không structural plasticity, không proofs |
| Astrocytes as meta-plasticity | arXiv 2023 | time-scale separated modulation | component only |
| Neuron-astrocyte assoc. memory (PNAS 2025) | PNAS | astrocyte associative memory — đã là baseline trong Track 2 | không closed-loop lifecycle |

### 2.2. Nhóm structural plasticity (grow/prune)

| Work | Venue | Chia sẻ | Thiếu |
|---|---|---|---|
| SET | Nature Comms 2018 | sparse topology evolution | không slow signal, không ownership |
| RigL | ICML 2020 | magnitude prune + gradient grow | instantaneous, không gated bởi slow state |
| Dynamic Sparse Training | arXiv 2020 | train-prune-grow schedule | fixed sparsity budget, không territorial |
| Adaptive Synaptogenesis | PLOS Comp Bio 2019 | synaptogenesis+shed theo frequency | không slow signal, không weight rebirth |
| MPCS | arXiv 2605.02509 | neurogenesis + pruning/regeneration + EWC | không utilization/age gating, không budget, không Lean |
| Continual backprop / ReDo | arXiv 2023 | dormant unit recycling (LoP remedy, Dohare Nature 2024 lineage) | random/threshold reset, không closed-loop |

### 2.3. Nhóm metabolic/energy budget

| Work | Venue | Chia sẻ | Thiếu |
|---|---|---|---|
| Competitive plasticity | PLOS Comp Bio 2023 | energy-aware subset plasticity | energy là external constraint, không phải gating resource trong loop |
| Synaptic caching | eLife 2019 | labile/stable plasticity balance | efficiency mechanism, không control loop |
| Maya-Prana | (đã biết từ A3) | metabolic budget deplete/recover trong SNN | không structural plasticity, không proofs |
| Energy budgets → synaptic precision | arXiv 2602.15787 | budget điều khiển precision | không integrator→lock→revive |

### 2.4. Nhóm neuromodulation / closed-loop control

| Work | Venue | Chia sẻ | Thiếu |
|---|---|---|---|
| CFNs (Controlled Forgetting) | Frontiers Neurosci 2020 | novelty→dopamine→local plasticity | không slow integrator, không budget, không structural |
| NACA | Science Advances 2023 | expectation→neuromodulator→LTP/LTD | global modulation, không loop đầy đủ |
| NeuMoSync | arXiv 2024 | context→modulation signals | không error→budget chain |
| Dynamic gain LC-NE | Neural Networks 2026 | noradrenergic gain khi distribution shift | gain modulation, không budget-lock/revive |
| ECHO | arXiv 2024 | closed-loop entropy→gradient control | observable là entropy không phải Ca²⁺-state; không budget/structural |
| STABLE | arXiv 2024 | **drift budget + dual variable** (gần "budget" nhất) | không cascade, không Lyapunov energy, không structural |

### 2.5. Nhóm optimizer theory / guarantees

| Work | Venue | Chia sẻ | Thiếu |
|---|---|---|---|
| EWC / SI / MAS | PNAS/ICML 2017 | anchor về θ_prev | anchor là previous optimum, KHÔNG phải homeostatic setpoint; không cascade/Lyapunov |
| Benna-Fusi cascade → RL | ICML 2018 (Kaplanis) | BF cascade trong deep RL | không Lyapunov analysis, không gating |
| LyaNet | ICML 2022 | Lyapunov cho training dynamics | Neural ODEs, không CL lifecycle |
| CerCE / weight-interval CL | OpenReview 2023 / ICML 2022 | formal forgetting guarantees | constraint-based, không bio controller |
| CoVON (fast/slow VCL) | arXiv 2024 | dual timescale posterior merging | không cascade, không Lyapunov |
| Loss of Plasticity (Dohare) | Nature 2024 | LoP phenomenon + CBP remedy | heuristic reinit, không proven bound |

## 3. Per-stage overlap score (từ F2-d adversarial track)

| Lifecycle stage | Overlap | Ghi chú |
|---|---|---|
| 1. Error-driven recruit conserved spine pool → non-overlap territories | **1/5** | Resource allocation có (NORACL, UniPool) nhưng không phải cơ chế này |
| 2. Slow Ca²⁺ integrator → bounded metabolic budget spend | **2/5** | Energy budgets tồn tại nhưng không phải integrator→lock |
| 3. Budget exhaustion γ→0 + LC-NE revival tối thiểu | **2/5** | LC-NE/dynamic gain tồn tại nhưng không gắn budget-lock |
| 4. Utilization/age-gated structural plasticity + weight rebirth | **3/5** | Structural plasticity phong phú nhưng gating + **weight rebirth chưa thấy ở đâu** |
| 5. 3-timescale conservative cascade (MC1–4) | **2/5** | Multi-timescale/fast-weight programmers có; conservative cascade + Lyapunov trong ANN training chưa |
| Lean 4 machine-checked invariants | **1/5** | TorchLean tồn tại như framework, chưa ai apply cho bio-CL lifecycle |

**Điểm nhấn novelty mạnh nhất cho paper:** (a) weight rebirth sau prune — không tìm thấy precedent; (b) Lyapunov energy dissipation + exact conservation cho 3-compartment cascade *trong ngữ cảnh ANN continual optimizer* — Kaplanis 2018 port BF cascade sang RL nhưng không có stability analysis; (c) toàn bộ loop khép kín với machine-checked invariants.

## 4. Caveats & rủi ro còn lại

- Survey dựa trên web search + abstracts; **chưa đọc full-text** các paper gần nhất (AGMP, MPCS, STABLE, ECHO, UniPool). Trước khi submit paper bắt buộc đọc kỹ §2.1–2.4 để chắc không sót mechanism ẩn trong supplementary.
- Một số arXiv ID trong report có dạng 26xx (preprint rất mới) — cần verify tồn tại thật khi cite (vd: arXiv:2605.02509, 2602.15787, 2610.34182).
- F2-d là adversarial sweep nhưng vẫn có thể sót work không index tốt (thesis, workshop papers). Mitigation: trước Gate 4, chạy thêm 1 pass trên Semantic Scholar / Connected Papers từ seed {AGMP, Maya-Prana, MPCS, STABLE}.
- Novelty claim nên phát biểu chính xác: *"first closed-loop bio-controller for CL với machine-checked invariants"* — KHÔNG claim "first astrocyte-inspired ML" hay "first metabolic budget" (đã có precedent).

## 5. Quyết định mở khóa

- ✅ **F2 = PASS** → novelty claim system-level đứng vững → E-track (benchmark) được justify đầu tư.
- ✅ **F1 input**: ceiling thực tế vẫn là NeurIPS/ICLR/NMI/NC; novelty này đủ cho contribution statement mạnh nhưng venue Nature main vẫn cần empirical kết quả vượt trội +/hoặc wet-lab collaborator.
- ⏭️ E1 đã điền (§2.1 suite table + §3.1 baseline taxonomy thực tế). Tiếp: E2 (`baseline_fidelity.json` harness) → E3 (SOTA còn thiếu: LwF/DER/AGEM/iCaRL).
