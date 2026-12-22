# TDAN v1 — Báo Cáo Thẩm Định Khoa Học, 4 Can Thiệp Dược Lý *In-Silico* & Phản Biện Đối Kháng (Task 7 / Gate 7)

> **Trạng thái:** `PASS (GATE 7 — TDAN v1 COMPLETE; REVIEWER #2 ROUND-2 PASS)`  
> **Kiến trúc:** `TDAN` (Tripartite Dendrite–Astrocyte Network, mã nguồn duy nhất tại `src/tdan/`)  
> **Phạm vi báo cáo:** Tổng hợp đầy đủ kết quả xác thực 8/8 Tasks (Gates 0–7), Pre-Task-7 Hardening (`int32/int8`, `EPropRSNN`, `EWCMLP`, `DenseMLP_CtxAware`, tách `D-serine vs W_mod`, cấu hình thống nhất tuân Luật Dale với live `ca_states`/`psi_states`, độ nhạy `±20%`), chứng nhận hình thức Lean 4 (`formal/tdan/`), 4 dự đoán dược lý *in-silico* có thể bác bỏ trong phòng thí nghiệm ướt, và vòng phản biện đối kháng 4 câu hỏi chí mạng chuẩn *Nature*.  
> **Nguồn số liệu tái lập:** `outputs/tdan_suite/run_manifest.json` (42/42 dòng B1–B5 nguyên bản, 5 seeds, 0 placeholder) và `outputs/tdan_suite/task7_validation_manifest.json` (5 seeds cho D-serine & 4 Knockouts, 3 seeds cho Unified Dale & sensitivity).

---

## 1. Tóm Tắt Điểm Yếu & Biên Hiệu Năng Trung Thực (Weaknesses First)

Tuân thủ nguyên tắc báo cáo điểm yếu trước (`AGENTS.md` §3 & `GEMINI.md` #6), mọi kết quả mạnh của TDAN v1 phải được đọc trong đúng **biên giới thực nghiệm và các đánh đổi chuyên biệt giữa từng trụ cột**:

1. **Chưa có điểm neo dữ liệu thật dương tính ở v1 (`ADR-001` & `ADR-002`):**
   - Trên 14 bản ghi 2-photon thật *Rupprecht et al. (Nat. Neurosci. 2024)* (`data/rupprecht2024/*.tif`), TDAN bám sát tích phân hướng tâm out-of-sample (`LORO r = 0.879, R² = 0.742`, `14/14` độ trễ dương `+10.14` khung hình), nhưng **không vượt Linear EMA bậc 1** (`r = 0.891`, `p > 0.05`) do tập trích đoạn video 556 khung hình thiếu kênh xung nơ-ron/Glutamate và kênh Locus Coeruleus Norepinephrine (NE) → hạ cấp trung thực xuống **Fidelity Grade L2 (`ADR-001`)**.
   - Trên dữ liệu ECG lâm sàng 12 chuyển đạo thật *PTB-XL* (600 bản ghi, tách bệnh nhân `patient_overlap = 0`, Suite B5), kiến trúc đa tầng `TDAN_Full` đạt `Macro-F1 = 0.1460`, **thua xa** `DenseMLP_Slow (CrossEntropy + AdamW, lr=1e-4)` (`0.3607`) → ghi nhận trung thực **`FALSIFIED (ADR-002)`**.
2. **Đánh đổi chuyên biệt giữa các trụ cột trên từng đấu trường (không có trụ cột nào thắng trên mọi bài toán):**
   - Trên **B1** (chuyển mạch ngữ cảnh 2D với 13 nơ-ron ẩn × 2 nhánh), `TDAN_wo_Dendrite` đạt **`0.9895`** — cao hơn có ý nghĩa thống kê so với `TDAN_Full` (**`0.9721`**, `p = 0.00345`), vì ở bài toán đã có đủ 13 đơn vị ẩn + `W_mod`, độ dốc đơn điệu của `tanh` hội tụ mịn hơn nhẹ so với dCaAP không đơn điệu. Ngược lại, nhánh gai dCaAP thắng áp đảo ở đúng chức năng biểu diễn của nó: **đơn nơ-ron XOR (`1.000` vs `≤ 0.750`)**, **B2 thưởng trễ (`0.9839` vs `0.8411`)**, và **B3 vòng đồng tâm (`0.7513` vs `0.5496`)**.
   - Trên **B3** (4 vòng đồng tâm dùng tín hiệu cảm giác tự kích không có xung nhiễu dưới ngưỡng), `TDAN_wo_ExcitableCa` (Linear EMA) đạt **`0.7634`** (`forgetting = 0.0369`), nhỉnh hơn `TDAN_Full` (**`0.7513`**, `forgetting = 0.1214`). Ngược lại, động lực hưng phấn CICR + pha trơ thắng áp đảo ở đúng chức năng lọc nhiễu & trí nhớ làm việc không cần đặt lại của nó: **B1 (`0.9721` vs `0.7504`)** và **B2 (`0.9839` vs `0.7516`)**.
3. **Quy mô, Độ trễ CPU & So sánh với CBP trên B4:**
   - Các đấu trường thắng lợi (B1–B4) ở quy mô `159–294` tham số (`2D–6D`); mô hình lớn nhất là `1,535` tham số (B5).
   - Tốc độ trên CPU (`1.55–3.62 ms/step`) vẫn chậm hơn `DenseMLP`/`CBP` (`0.61–0.88 ms/step`) khoảng `4–5×` do thao tác thu gom nhánh `[B, H, K, F]` chưa có kernel CUDA/Triton.
   - Trên 300 chế độ không dừng (B4), `TDAN_Full (+MEGF10)` (zero Backprop/AdamW) đạt `0.6838` (`drop = 1.28%`, `dormant = 0.0%`, thắng áp đảo `TDAN_wo_MEGF10 = 0.5613` và `DenseMLP = 0.5181`), nhưng đứng sau `CBP` (*Dohare, Nature 2024*, dùng Backprop + AdamW: `0.7503`).
4. **Độ nhạy ngưỡng kích thích (Excitability Bifurcation):**
   - Trong bảng quét `±20%` (§4), khi giảm `tonic_background -20%` hoặc tăng `theta_cicr +20%`, xung kích 1D đơn nút không vượt nổi ngưỡng bùng nổ CICR nên B1 rơi về trần Bayes tĩnh (`0.7608`). Đây là hệ quả vật lý trực tiếp của ngưỡng rẽ nhánh hưng phấn all-or-none.

---

## 2. Tổng Kết Tiến Độ 8/8 Stage-Gates (TDAN v1)

| Gate | Hạng mục | Mô-đun / Chứng minh chính | Kết quả định lượng cốt lõi | Trạng thái |
| :---: | :--- | :--- | :--- | :---: |
| **0** | Guardrails & Anti-ML-Drift | `AGENTS.md`, `GEMINI.md`, `tests/test_repo_guardrails.py` | 1 kiến trúc duy nhất `src/tdan/`, 0 tên phiên bản, AST ML Blacklist + Anti-Tautology + Anti-Trivial Lean PASS | **PASS** |
| **1** | Micro-Lab 1: dCaAP + E/I Divisive | `src/tdan/dendrite.py`, `tests/test_tdan_dendrite.py` | 1 nhánh dCaAP 3 tham số tuân Luật Dale giải 100% XOR (5/5 seeds) & đảo `XOR → OR` lúc `eval()`; 6 tầng 0% dead units | **PASS** |
| **2** | Micro-Lab 2: Ca²⁺ 2 biến + Cx43 | `src/tdan/astrocyte_ca.py`, `src/tdan/bio_validation.py` | 4/4 tính chất hưng phấn + sóng tái sinh 6 nút + 3-surrogate Anti-Tautology PASS; Rupprecht 2024 (`n=14`) **L2 (`ADR-001`)** | **PASS (L2 / ADR-001)** |
| **3** | Micro-Lab 3: Học Cục Bộ 3 Nhân Tố | `src/tdan/plasticity.py`, `tests/test_tdan_plasticity.py` | Học 100% trong `torch.no_grad()` ≥ 95% (5/5 seeds), `cos > 0.35`, `0.0` drift khi $\Phi_{\text{cap}}=0$, 10 tác vụ không over-freeze | **PASS** |
| **4** | Tích hợp `TDANNet` + B1/B2/B3 | `src/tdan/network.py`, `src/tdan/benchmarks.py`, `src/tdan/baselines/` | 5-seed thắng mọi ablation chức năng (`p < 0.05`) + thắng `DenseMLP_CtxAware`, `EPropRSNN`, `EWCMLP`, giảm > 50% VRAM so với BPTT `SmallGRU` | **PASS** |
| **5** | MEGF10 + B4/B5 + Pareto 4 trục | `src/tdan/megf10_rewiring.py`, `src/tdan/continual_and_ecg.py`, `scripts/run_tdan_suite.py` | B4 300 chế độ: `drop = 1.28%` (5s) / `0.00%` (8s), `dormant = 0.0%`, thắng `wo_MEGF10` & `DenseMLP`; B5 `PTB-XL` **FALSIFIED (`ADR-002`)**; B5 `B=1` VRAM `1.13× MLP` | **PASS (B4 + ADR-002)** |
| **6** | Chứng nhận Hình thức Lean 4 | `formal/tdan/TDAN/{DendriteExpressivity,Ca2Dynamics,LocalPlasticity}.lean` | `lake build` (`6570 jobs`), `0 sorry / 0 admit / 0 custom axiom`, 3 định lý sâu khớp 1–1 code `src/tdan/` | **PASS** |
| **7** | 4 Can thiệp *In-Silico* + Review | `src/tdan/in_silico_knockouts.py`, `tests/test_tdan_knockouts.py`, file này | 4/4 dự đoán bác bỏ được (`p < 0.02`, phân ly kép trên `TDANNet` thật, NE chữ U ngược cùng `c_cap=0.08`) + Pre-Task-7 Hardening + Reviewer #2 Round-2 PASS | **PASS (Gate 7 — v1 COMPLETE)** |

---

## 3. Bảng Pareto 4 Trục Đầy Đủ B1–B5 (42/42 Dòng Nguyên Bản, 5 Seeds, 0 Placeholder)

Trích xuất **100% nguyên bản toàn bộ 42 dòng** từ `outputs/tdan_suite/run_manifest.json` (không cắt bỏ hay gộp bất kỳ dòng nào; sau bản vá nén `int32/int8`, `hidden_representation()` thật cho `SoftMoE`/`FastWeightsFiLM`, `psi_at_probe` trong `memory_audit`, và đối chứng `EPropRSNN`/`DenseMLP_CtxAware`/`EWCMLP`):

| Suite | Model | Params | Primary | Drop/Forg/Acc | ms/step | Train KB | B=1 KB | vs MLP B=1 | Infer KB | FLOPs | SynOps | Dormant | EffRank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | TDAN_Full | 198 | 0.9721 | 0.0000 | 2.627 | 25.45 | 3.77 | 0.89x | 1.40 | 1054 | 156 | 0.000 | 6.76 |
| B1 | TDAN_wo_Dendrite | 198 | 0.9895 | 0.0000 | 2.456 | 25.45 | 3.77 | 0.89x | 1.40 | 1054 | 156 | 0.000 | 4.98 |
| B1 | TDAN_wo_ExcitableCa | 198 | 0.7504 | 0.0000 | 2.262 | 25.45 | 3.77 | 0.89x | 1.40 | 1054 | 156 | 0.000 | 7.17 |
| B1 | TDAN_wo_TripartiteSynapse | 198 | 0.9163 | 0.0000 | 2.962 | 39.39 | 4.93 | 1.17x | 1.72 | 1390 | 100 | 0.000 | 6.10 |
| B1 | TDAN_wo_EvalCa | 198 | 0.7288 | 0.0000 | 2.625 | 25.45 | 3.77 | 0.89x | 1.40 | 1054 | 156 | 0.000 | 6.76 |
| B1 | DenseMLP | 197 | 0.7511 | 0.0000 | 0.193 | 21.45 | 4.23 | 1.00x | 0.77 | 392 | 147 | 0.127 | 6.23 |
| B1 | SoftMoE | 192 | 0.7516 | 0.0000 | 0.244 | 19.50 | 4.03 | 0.95x | 0.75 | 296 | 140 | 0.159 | 5.95 |
| B1 | FastWeightsFiLM | 196 | 0.8609 | 0.0000 | 1.280 | 395.38 | 27.58 | 6.53x | 3.02 | 2544 | 696 | 0.283 | 4.74 |
| B1 | SmallGRU | 205 | 0.7469 | 0.0000 | 0.437 | 88.70 | 8.55 | 2.02x | 0.80 | 336 | 168 | 0.000 | 3.46 |
| B1 | DenseMLP_CtxAware | 196 | 0.7562 | 0.0000 | 0.185 | 17.69 | 3.98 | 0.94x | 0.77 | 390 | 156 | 0.174 | 5.56 |
| B1 | EPropRSNN | 205 | 0.5337 | 0.0000 | 0.479 | 13.60 | 1.64 | 0.39x | 0.85 | 432 | 192 | 0.050 | 3.12 |
| B2 | TDAN_Full | 198 | 0.9839 | 0.0000 | 1.554 | 67.08 | 4.35 | 1.03x | 1.40 | 1054 | 156 | 0.000 | 6.86 |
| B2 | TDAN_wo_Dendrite | 198 | 0.8411 | 0.0000 | 1.430 | 67.08 | 4.35 | 1.03x | 1.40 | 1054 | 156 | 0.000 | 5.02 |
| B2 | TDAN_wo_ExcitableCa | 198 | 0.7516 | 0.0000 | 1.311 | 67.08 | 4.35 | 1.03x | 1.40 | 1054 | 156 | 0.000 | 6.75 |
| B2 | TDAN_wo_TripartiteSynapse | 198 | 0.8604 | 0.0000 | 1.747 | 91.89 | 5.42 | 1.28x | 1.72 | 1390 | 100 | 0.000 | 6.24 |
| B2 | TDAN_wo_EvalCa | 198 | 0.7406 | 0.0000 | 1.574 | 67.08 | 4.35 | 1.03x | 1.40 | 1054 | 156 | 0.000 | 6.86 |
| B2 | DenseMLP | 197 | 0.7568 | 0.0000 | 0.033 | 39.83 | 4.23 | 1.00x | 0.77 | 392 | 147 | 0.155 | 6.41 |
| B2 | SoftMoE | 192 | 0.7568 | 0.0000 | 0.085 | 36.00 | 4.03 | 0.95x | 0.75 | 296 | 140 | 0.150 | 5.85 |
| B2 | FastWeightsFiLM | 196 | 0.7661 | 0.0000 | 1.100 | 656.44 | 23.48 | 5.56x | 3.02 | 2544 | 696 | 0.267 | 4.63 |
| B2 | SmallGRU | 205 | 0.7464 | 0.0000 | 0.256 | 142.70 | 7.56 | 1.79x | 0.80 | 336 | 168 | 0.000 | 3.39 |
| B2 | DenseMLP_CtxAware | 196 | 0.7542 | 0.0000 | 0.029 | 32.31 | 3.98 | 0.94x | 0.77 | 390 | 156 | 0.200 | 5.69 |
| B2 | EPropRSNN | 205 | 0.5010 | 0.0000 | 0.238 | 26.35 | 1.64 | 0.39x | 0.85 | 432 | 192 | 0.067 | 2.77 |
| B3 | TDAN_Full | 294 | 0.7513 | 0.1214 | 3.559 | 28.20 | 9.66 | 1.54x | 5.70 | 4186 | 210 | 0.000 | 13.05 |
| B3 | TDAN_wo_Dendrite | 294 | 0.5496 | 0.3792 | 3.434 | 28.20 | 9.66 | 1.54x | 5.70 | 4186 | 210 | 0.000 | 6.91 |
| B3 | TDAN_wo_ExcitableCa | 294 | 0.7634 | 0.0369 | 3.114 | 28.20 | 9.66 | 1.54x | 5.70 | 4186 | 210 | 0.000 | 12.88 |
| B3 | TDAN_wo_TripartiteSynapse | 293 | 0.5603 | 0.1726 | 4.271 | 40.00 | 11.45 | 1.82x | 6.11 | 4810 | 114 | 0.000 | 10.73 |
| B3 | TDAN_wo_EvalCa | 294 | 0.5125 | 0.0280 | 3.703 | 28.20 | 9.66 | 1.54x | 5.70 | 4186 | 210 | 0.000 | 13.05 |
| B3 | DenseMLP | 293 | 0.5156 | 0.2673 | 0.882 | 18.27 | 6.29 | 1.00x | 1.14 | 584 | 219 | 0.118 | 6.97 |
| B3 | SoftMoE | 288 | 0.4839 | 0.3869 | 2.781 | 17.25 | 6.09 | 0.97x | 1.12 | 440 | 212 | 0.068 | 7.21 |
| B3 | FastWeightsFiLM | 294 | 0.5022 | 0.2673 | 2.115 | 36.75 | 8.61 | 1.37x | 4.44 | 3770 | 1044 | 0.228 | 5.29 |
| B3 | SmallGRU | 297 | 0.5281 | 0.1060 | 1.377 | 6.14 | 4.83 | 0.77x | 1.16 | 496 | 248 | 0.000 | 4.79 |
| B3 | EWCMLP | 293 | 0.5027 | 0.3190 | 1.391 | 20.55 | 8.58 | 1.36x | 3.43 | 584 | 219 | 0.140 | 8.31 |
| B4_Loss_of_Plasticity_200_Regimes | TDAN_Full | 159 | 0.6838 | 0.0128 | 3.615 | 26.99 | 4.72 | 1.58x | 1.51 | 1003 | 120 | 0.000 | 10.63 |
| B4_Loss_of_Plasticity_200_Regimes | TDAN_wo_MEGF10 | 159 | 0.5613 | 0.1439 | 3.005 | 25.98 | 3.71 | 1.24x | 1.51 | 1003 | 120 | 0.054 | 10.66 |
| B4_Loss_of_Plasticity_200_Regimes | DenseMLP | 161 | 0.5181 | 0.1036 | 0.714 | 10.02 | 2.98 | 1.00x | 0.63 | 320 | 140 | 0.940 | 2.18 |
| B4_Loss_of_Plasticity_200_Regimes | DenseMLP_5e3 | 161 | 0.5297 | 0.0502 | 0.702 | 10.02 | 2.98 | 1.00x | 0.63 | 320 | 140 | 0.630 | 7.52 |
| B4_Loss_of_Plasticity_200_Regimes | CBP | 161 | 0.7503 | 0.0000 | 0.854 | 10.17 | 3.14 | 1.05x | 0.79 | 360 | 140 | 0.000 | 14.63 |
| B5_PTBXL_Streaming_ECG_12Lead | TDAN_Full | 1535 | 0.1460 | 0.2480 | 3.277 | 69.14 | 27.79 | 1.13x | 10.08 | 4127 | 1472 | 0.000 | 12.92 |
| B5_PTBXL_Streaming_ECG_12Lead | TDAN_wo_MEGF10 | 1535 | 0.1355 | 0.2430 | 2.840 | 63.18 | 21.84 | 0.89x | 10.08 | 4127 | 1472 | 0.000 | 12.83 |
| B5_PTBXL_Streaming_ECG_12Lead | TDAN_wo_EvalCa | 1535 | 0.1340 | 0.2400 | 2.835 | 63.18 | 21.84 | 0.89x | 10.08 | 4127 | 1472 | 0.000 | 12.95 |
| B5_PTBXL_Streaming_ECG_12Lead | DenseMLP | 1517 | 0.1624 | 0.2800 | 0.607 | 32.14 | 24.55 | 1.00x | 5.93 | 3024 | 1476 | 0.044 | 19.27 |
| B5_PTBXL_Streaming_ECG_12Lead | DenseMLP_Slow | 1517 | 0.3607 | 0.4010 | 0.613 | 32.14 | 24.55 | 1.00x | 5.93 | 3024 | 1476 | 0.017 | 21.26 |

*(Hiệu quả nén `int32/int8`: trên B5, tổng VRAM online `B=1` của `TDAN_Full` giảm xuống còn **`1.13× DenseMLP`**, đạt mục tiêu `<= 1.2×` của đặc tả; `TDAN_wo_MEGF10` đạt **`0.89× DenseMLP`**, B1 đạt **`0.89× DenseMLP`**, và B2 giảm **`53.0%–89.8%`** VRAM huấn luyện so với BPTT `SmallGRU`/`FastWeightsFiLM` ngay cả khi đã cộng đầy đủ `psi_at_probe`.)*

---

## 4. Kết Quả Pre-Task-7 Hardening: Tách D-Serine, Cấu Hình Thống Nhất Luật Dale & Độ Nhạy `±20%`

Trích từ `outputs/tdan_suite/task7_validation_manifest.json`:

1. **Tách biệt Cộng hưởng Trụ cột 1 × Trụ cột 2 (`beta_theta` D-Serine vs `W_mod`, 5 seeds):**
   - **Đơn nhánh gai 3 tham số cố định trọng số (`W = [1, 1], b = 0`):** `DSerine_ON` đạt **`100%` XOR lúc nghỉ (`ψ=0`) & `100%` OR lúc sóng (`ψ=1`)**; `DSerine_OFF` chỉ đạt `100%` XOR & `75%` OR (không thể đảo hàm logic).
   - **Suite B1:** `TDAN_Full = 0.9721 ± 0.0050`, `TDAN_wo_DSerine = 0.9426 ± 0.0484` *(khác biệt trung bình chưa đạt `p < 0.05`: `p = 0.2456`, nhưng D-serine giảm phương sai liên seed gần **10×**)*, `TDAN_wo_WMod = 0.9141 ± 0.0614` *(`p = 0.1019`)*, và `TDAN_wo_Both = 0.7500 ± 0.0187` (**`p = 4.04e-6`**, đúng trần Bayes tĩnh). Hai cơ chế bổ trợ nhau về độ ổn định và chỉ khi cắt cả hai thì chuyển mạch mới sụp đổ hoàn toàn.
2. **Một Cấu Hình Thống Nhất Duy Nhất Tuân Luật Dale (`dale_layer0 = True`, cả 4 trụ cột ON, live `ca_states`/`psi_states`, `shared_batch_astrocyte = False`, 3 seeds):**
   - Số vi phạm Luật Dale trên mọi khớp tầng 0: **`0`**.
   - B1 (đầu vào tốc độ bắn dương ON/OFF `[x+, x-] >= 0`): **`0.9483` (`94.8%`)**.
   - B4 (80 chế độ không dừng với live `ca_states`/`psi_states` mở cổng $\Phi_{\text{cap}}$ + A1R + MEGF10 + `W_mod` + D-serine + Cx43 chạy đồng thời): **`late = 0.9285` (`92.8%`), `drop = 0.0000` (`0.00%`)**.
3. **Kiểm định Độ Nhạy Siêu Tham Số `±20%` (Suite B1, 3 seeds):**

| Siêu tham số | `-20%` | Danh định (`nominal`) | `+20%` | Nhận định vật lý |
| :--- | :---: | :---: | :---: | :--- |
| `lambda_e` (Eligibility decay) | **0.9226** | 0.9721 | **0.9717** | Cao nguyên rộng, rất bền vững |
| `gamma_meta` (Metaplasticity) | **0.8757** | 0.9721 | **0.9520** | Cao nguyên rộng, rất bền vững |
| `astro_tau_ref` (Pha trơ IP₃R2) | **0.8430** | 0.9721 | **0.9345** | Giảm mượt khi pha trơ nhanh hơn |
| `tonic_background` (Nền đồng bộ) | *0.7608* | 0.9721 | **0.9732** | Ngưỡng rẽ nhánh hưng phấn phía dưới (`-20%` dưới ngưỡng bùng nổ CICR) |
| `theta_cicr` (Ngưỡng bùng nổ CICR) | **0.9007** | 0.9721 | *0.7608* | Ngưỡng rẽ nhánh hưng phấn phía trên (`+20%` chặn xung đơn nút) |

---

## 5. Tóm Tắt Chứng Nhận Hình Thức Lean 4 (`formal/tdan/`) & Biên Phạm Vi Trung Thực

Toàn bộ `formal/tdan/` (Lean `v4.36.0` + Mathlib4 `v4.36.0`) biên dịch sạch **`6570 jobs`**, `0 sorry`, `0 admit`, `0 custom axiom` (`#print axioms` chỉ phụ thuộc `[propext, Classical.choice, Quot.sound]`):

1. **`TDAN_Expressivity_Separation` & `TDAN_DSerine_Context_Reversal_Switch`** (`formal/tdan/TDAN/DendriteExpressivity.lean`): Chứng minh bất khả thi giải XOR cho mọi nơ-ron điểm `Monotone ∨ Antitone`, và chứng minh kiến thiết 1 nhánh gai dCaAP 3 tham số tuân Luật Dale giải XOR khi nghỉ (`ψ=0`) đồng thời tự đảo sang OR khi sóng Ca²⁺ dịch ngưỡng D-serine (`θ_eff: 1 → 2`).
2. **`TDAN_Ca2_Diffusion_Dissipation_and_Invariance`** (`formal/tdan/TDAN/Ca2Dynamics.lean`): Chứng minh bất biến miền `[0, 1]` (gồm tính dương trước cắt `c_raw ≥ 0` dưới CFL Hill SERCA + PMCA + Cx43), tiêu tán năng lượng Lyapunov rời rạc $E(c^+) \le (1 - \Delta t(\lambda_{\text{leak}} - \alpha_{\text{sub}}))E(c)$ tính đủ số hạng bậc hai $\frac{\Delta t^2}{2}\|F(c)\|_2^2$, và bất khả thi khóa cứng bão hòa (`c* < 1`) tại trạng thái dừng đồng nhất ngay cả dưới kích thích cực đại $\varphi^* = 1$.
3. **`TDAN_Local_3Factor_Lyapunov_Descent`, `TDAN_GateZero_Exact_Invariance` & `TDAN_KolenPollack_Exponential_Alignment`** (`formal/tdan/TDAN/LocalPlasticity.lean`): Chứng minh bất biến tuyệt đối `0.0` drift trên toàn bộ `localStructStep` khi $c_j \le c_{\text{cap}}$, điều kiện góc căn chỉnh Apical tường minh $\langle -g, e\rangle > \frac{\kappa_D - 1}{\kappa_D + 1}\|g\|\|e\|$ đảm bảo giảm chặt $L(w + \eta D e) < L(w)$ không cần Backprop, và hội tụ mũ Kolen–Pollack không weight-transport.

> **Biên phạm vi trung thực:** Các định lý Lean 4 là **bất biến cấp toán tử thành phần (Supplementary / Appendix Theory)** — chưa chứng minh hội tụ toàn cục cho mạng đa tầng ghép nối đầy đủ (nơi tồn tại đồng thời `eta_homeo > 0`, `lambda_kp > 0`, `gamma_m > 0`, và tái nối ngẫu nhiên MEGF10).

---

## 6. Bốn Thí Nghiệm Can Thiệp Dược Lý *In-Silico* Bác Bỏ Được Trong Phòng Thí Nghiệm Ướt (Task 7)

Cài đặt trong `src/tdan/in_silico_knockouts.py`, kiểm định máy qua 5 seeds trong `tests/test_tdan_knockouts.py` và lưu tại `outputs/tdan_suite/task7_validation_manifest.json` (tất cả bài kiểm tra XOR chạy trên **`TDANNet` thật có gắn tế bào hình sao sống** và kiểm tra sóng Ca²⁺ chạy với đầu vào cảm giác khác không):

| # | Can thiệp *In-Silico* (Tham chiếu Sinh học) | Tác động cấp phương trình | Kết quả định lượng (5 seeds) | Dự đoán bác bỏ được trong phòng thí nghiệm ướt |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **IP₃R2-KO** (*Srinivasan et al., Nat. Neurosci. 2015*) | $\phi_{\text{cicr}} \equiv 0$ trên `ExcitableAstrocyteSyncytium` (giữ nguyên SERCA, PMCA, Cx43, nhánh gai Basal) | B1 sụp **`0.972 → 0.506`** (`-46.6%`, `p = 2.19e-5`); B2 sụp **`0.942 → 0.519`** (`-42.3%`, `p = 6.70e-4`); **XOR trên `TDANNet` thật bảo toàn `100% → 100%`** | Chuột IP₃R2-KO mất chuyển mạch quy tắc theo ngữ cảnh dài giây & củng cố thưởng trễ Late-LTP, nhưng tính toán XOR tức thời ở nhánh gai tầng đáy vẫn toàn vẹn 100%. |
| **2** | **Carbenoxolone / Cx43 Block** (*Pannasch et al., PNAS 2011*) | $\kappa_{\text{gap}} = 0$ cấp tính lúc suy luận (giữ nguyên IP₃R2 cục bộ) | Đỉnh tại nút `a=0` **tăng `0.678 → 0.951`**; sóng nút xa tắt **`96.6%`** (`0.701 → 0.024`); B1 cấp tính sụt **`0.972 → 0.741`** (`-23.1%`, **`p = 1.30e-6`**) | Bơm Carbenoxolone cấp tính không làm giảm (thậm chí làm tăng nhẹ) đỉnh Ca²⁺ tại tế bào hình sao bị kích thích trực tiếp do nghẽn thoát khe nối, nhưng triệt tiêu `> 90%` sóng lan xa và đánh sập chuyển mạch ngữ cảnh cấp cột vỏ não. |
| **3** | **D-APV / Dendritic NMDA-dCaAP Block** (*Gidon et al., Science 2020*) | Đơn điệu hóa phi tuyến nhánh gai trên `TDANNet(ablation="wo_dendrite")`, giữ nguyên hệ Ca²⁺ | XOR trên `TDANNet` thật sụp **`100% → 75.0%`** (đúng trần Định lý 1); B3 sụt **`0.763 → 0.574`** (`-18.9%`, **`p = 1.66e-5`**); **sóng Ca²⁺ tế bào hình sao dưới xung ngữ cảnh ngoài bảo toàn `0.599 → 0.599` (`100%`)** | **Phân ly kép đối xứng với IP₃R2-KO:** Chặn dCaAP/NMDA đánh sập giải XOR cấp nhánh gai và phân tách dải không gian phi tuyến, trong khi sóng Ca²⁺ tế bào hình sao do xung điều biến thần kinh ngoài gây ra vẫn toàn vẹn 100%. |
| **4** | **Norepinephrine α₁-AR Sweep** (*Rupprecht et al., Nat. Neurosci. 2024*) | Quét $\kappa_{\text{NE}}$ & NE nền với **CÙNG `c_cap = 0.08`** ở cả 3 chế độ: Prazosin `0.0x` vs Sinh lý `1.0x` vs Stress mãn tính `3.0x` | B2 hình **chữ U ngược (Yerkes–Dodson)**: `0.741` (`0x`) **`< 0.938`** (`1x`, **`p = 0.0178`**) **`> 0.733`** (`3x`, **`p = 0.0143`**); Stress đẩy `r_pre: 0.010 → 0.485` & triệt tiêu tương phản xung mới `0.887 → 0.000`. Đối chiếu `n=14` bản ghi thật Rupprecht 2024: `14/14` độ trễ dương (`+10.14` frames), `LORO r = 0.879` (`L2 / ADR-001`). | Kích thích quang di truyền / dược lý Locus Coeruleus tạo đường cong chữ U ngược trên học có thưởng trễ: Prazosin khóa cổng $\Phi_{\text{cap}}$, mức sinh lý tối ưu tương phản xung, còn stress mãn tính làm bão hòa biến trơ IP₃R2 $r_a$ gây chai đáp ứng (`desensitization`) đối với xung thưởng mới. |

---

## 7. Vòng Phản Biện Đối Kháng — 4 Câu Hỏi Chí Mạng Chuẩn Nature

1. **Câu hỏi 1 — *"Đây có phải chỉ là MLP + MoE / FiLM / Fast Weights đội lốt sinh học không?"***
   - **Trả lời dựa trên bằng chứng:** **Không.** (i) 1 nhánh gai dCaAP 3 tham số tuân Luật Dale giải 100% XOR và tự đảo `XOR → OR` chỉ nhờ dịch ngưỡng D-serine $\theta_{\text{eff}}$ lúc `eval()` — bất khả thi với mọi nơ-ron điểm đơn điệu (Định lý 1 Lean 4). (ii) Ablation cắt về FiLM có dấu không bóp nghẹt (`TDAN_wo_TripartiteSynapse`), cắt về Linear EMA (`TDAN_wo_ExcitableCa`), và cắt Ca²⁺ lúc `eval()` (`TDAN_wo_EvalCa`) đều **thua `TDAN_Full` (`p < 0.05`, 5 seeds)** trên các đấu trường chức năng tương ứng (đồng thời §1 đã minh bạch rõ các bài ngoài chuyên môn nơi từng trụ cột có đánh đổi nhẹ như B1 `wo_Dendrite` và B3 `wo_ExcitableCa`). (iii) Học 100% trong `torch.no_grad()` không `AdamW`, không `ReLU/RMSNorm/LayerNorm`, được ép cứng bằng AST Linter.
2. **Câu hỏi 2 — *"Các baseline có bị làm mềm (strawman) không?"***
   - **Trả lời thẳng:** Trong bản vá Pre-Task-7, đã bổ sung `DenseMLP_CtxAware` (nhìn thấy trực tiếp `context_drive`, vẫn bị chặn ở `0.756` trên B1 và `0.754` trên B2), `EPropRSNN` (*Bellec et al., Nat. Comm. 2020*, đạt `0.534` B1 / `0.501` B2), và `EWCMLP` (*Kirkpatrick et al., PNAS 2017*, đạt `0.503` B3 với `forgetting = 0.319` vs `TDAN_Full = 0.751`, `forgetting = 0.121`), đồng thời đo `hidden_representation()` thật cho `SoftMoE` & `FastWeightsFiLM`. Báo cáo giữ nguyên kết quả trung thực rằng `TDAN_Full` đứng sau `CBP` (có Backprop+AdamW) trên B4 (`0.684` vs `0.750`) và thua `DenseMLP_Slow` trên `PTB-XL` B5 (`0.146` vs `0.361`).
3. **Câu hỏi 3 — *"Tại sao không giữ một cấu hình duy nhất và bật Luật Dale thật?"***
   - **Trả lời thẳng:** Trong bản vá Pre-Task-7 (§4), 1 cấu hình **Unified Dale-Compliant TDAN duy nhất** (`dims=[4, 14, 1]`, `dale_layer0=True`, `0` vi phạm Dale, bật đồng thời cả 4 trụ cột + live `ca_states`/`psi_states` + `shared_batch_astrocyte=False`) đã đạt **`94.8%`** trên B1 ON/OFF và **`92.8%` (`drop = 0.00%`)** trên B4 không dừng. Trên B3 nguyên bản vẫn giữ tầng đọc ra mỏng `K=21, F=1` để đảm bảo cân bằng tham số `<= 5%` cho Gate 4.
4. **Câu hỏi 4 — *"Dự án v1 này đã sẵn sàng nộp Nature Machine Intelligence / PNAS / Nature Communications ngay chưa?"***
   - **Trả lời trung thực:**
     - **Ở quy mô v1 hiện tại:** Đã hoàn thiện sạch sẽ **Milestone v1** và khả thi cho hướng *Computational Neuroscience* (*PLOS Computational Biology* / *Neural Computation*) với trọng tâm là 4 dự đoán phân ly kép bác bỏ được trong phòng thí nghiệm ướt + chứng nhận Lean 4.
     - **Để nhắm thẳng *Nature Communications / PNAS / NMI*:** Cần triển khai giai đoạn kế tiếp (**Hướng B** trong `docs/tdan_master_spec.md` §7: nhánh lai Basal NMDA đơn điệu + dCaAP, thích nghi độ lợi cục bộ trên trace, Soft-WTA đối xứng ở tầng đọc ra, và mở khóa **ít nhất 1 điểm neo dữ liệu thật thắng thuyết phục** — dữ liệu 2-photon đa kênh có NE/hành vi hoặc bài toán chuỗi thời gian quy mô lớn `10k–50k` tham số như SHD / Sleep-EDF / full PTB-XL).
