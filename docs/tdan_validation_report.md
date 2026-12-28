# TDAN — Báo Cáo Thẩm Định Khoa Học Toàn Diện (Giai Đoạn 1, 2 & 3 — 18/18 Gates)

> **Trạng thái:** `TDAN v1.0 TAGGED (Gates 0–7 @ 1878239) — PHASE 2 TAGGED (tdan-phase2 @ 4353893, Gates 8–12) — PHASE 3 COMPLETE (feat/asymmetric-li-rinzel-kernel, Gates 13–17 PASS; LEAN 4 6 MODULES / 6630 JOBS, 0 SORRY / 0 AXIOM)`  
> **Kiến trúc:** `TDAN` (Tripartite Dendrite–Astrocyte Network, mã nguồn duy nhất tại `src/tdan/`, không tồn tại hậu tố phiên bản, tuân thủ 100% AST ML Blacklist: `0 Adam/AdamW/RMSprop/SGD`, `0 ReLU/GELU/SiLU`, `0 LayerNorm/RMSNorm/BatchNorm`, `0 softmax/cross_entropy`, `0 .backward()/.item()`)  
> **Phạm vi báo cáo:** Tổng hợp đầy đủ kết quả thẩm định cả **3 giai đoạn (18/18 Gates, 0–17)**: Giai đoạn 1 (`tdan-v1.0`, Gates 0–7), Giai đoạn 2 (`tdan-phase2`, Gates 8–12), và **Giai đoạn 3 (`feat/asymmetric-li-rinzel-kernel`, Gates 13–17: Động học Li–Rinzel bất đối xứng + quần thể dị thể, thử thách `L2 → L1` trên Duss 2026 `ADR-006`, ma trận 2×2 + Continual Spectral-Shift Drift trên Sleep-EDF-20 `ADR-007`, bộ thực thi tĩnh CUDA Graph `TDANFusedRunner` + Pareto Graph-vs-Graph / Allocated+Reserved VRAM `ADR-008`, và Định lý Lean 4 #6 `AsymmetricLiRinzel.lean`)**.  
> **Nguồn số liệu tái lập:** `outputs/tdan_suite/run_manifest.json` (B1–B5), `outputs/tdan_suite/task7_validation_manifest.json` (Hardening & 4 Knockouts), `outputs/task10_ptbxl_pareto.json` (`PTB-XL 2,675`), `outputs/task11_sleep_edf_pareto.json` (`Sleep-EDF-20` Phase 2), `outputs/task14_duss2026_l1.json` (`Duss 2026` 9 mô hình), `outputs/task15_sleep_edf_pareto.json` (`Sleep-EDF-20` 2×2 & Continual 4 khối), và `outputs/task16_fused_pareto.json` (Graph-vs-Graph 5 seeds RTX 3050).

---

## 1. Tóm Tắt Điểm Yếu, Kết Quả Bác Bỏ & Các Trục Pareto Bất Lợi (Weaknesses First)

Tuân thủ nguyên tắc báo cáo điểm yếu và các kết quả âm tính trước (`AGENTS.md` §3 & `GEMINI.md` #6), toàn bộ đóng góp của TDAN phải được đọc trong đúng **biên giới cơ chế đã được kiểm chứng và bác bỏ trung thực qua 8 bản ghi `ADR-001`–`ADR-008`**:

1. **Bác bỏ trung thực động lực CICR + Li–Rinzel bất đối xứng trước `Linear EMA` trên phương sai sóng quần thể & luồng ngủ dài giờ (`ADR-001`, `ADR-003`, `ADR-005`, `ADR-006`, `ADR-007`):**
   - **2-photon Rupprecht 2024 (`n = 14`, `ADR-001`) & Duss et al. 2026 (`16/16` phiên `A+B`, `4` chuột độc lập, `ADR-003` & `ADR-006`):** Ngay cả khi nâng cấp lên Li–Rinzel bất đối xứng dị thể (Task 14, readout khóa cứng trung bình không trọng số + 2-DOF OLS, ngang lưới 12 cấu hình cho cả 9 mô hình), trên `ALL A+B opto_only`, `tdan_asymmetric_hetero` (`R² = +0.1742, r = 0.7745, RMSE = 32.17`) vẫn đứng sau `linear_ema` (`R² = +0.3220, p_R2_g = 0.4454`) và `multi_ema_bank` (`R² = +0.3008, p_R2_g = 0.5185`) do chênh lệch hệ số khuếch đại GCaMP chéo chuột (`Mouse_4413_B1`), và **thua có ý nghĩa (`0/4` chuột)** trong chế độ kết hợp `combined` (`R² = +0.0625` vs `0.2836, p_R2_g = 0.0283`; `DesMAE = 0.9371` xếp 8/9) → **chính thức giữ trung thực Fidelity Grade L2 (`l1_upgraded = False`)**.
   - **Whole-Night `Sleep-EDF-20` 2×2 Factorial & 4-Block Continual Spectral-Shift Drift (`ADR-005` & `ADR-007`):** Trên Phần A (`SC414..SC419`, 5 seeds RTX 3050), `TDAN_Asymmetric_Hetero` (`0.6784 ± 0.0120, N1 = 0.224 < 0.25`) **không vượt** bản Phase 2 `TDAN_Symmetric_Homo` (`0.6767, p = 0.836`), có tương tác 2×2 âm (`-0.0190`), và **thua có ý nghĩa thống kê** trước `TDAN_wo_ExcitableCa` (val 2-Scale EMA: `0.7155 ± 0.0093, W p = 0.00074`; Phase 2 ref `0.7062`), `TDAN_LinearEMA_5Scale` (`0.6955, W p = 0.0497`), và cả 6 đối thủ ML (`p < 0.05`). Trên Phần B (19 bệnh nhân 2 đêm, 4 khối dịch phổ không replay), `TDAN_Asymmetric_Hetero` (`FinalAvgF1 = 0.6012 ± 0.0089, Forg = 0.0025`) thua sâu `DenseMLP (0.6815)` & `SmallGRU_T64 (0.7228)`, thua paired `2-Scale EMA (0.6087, p = 0.0468)`, thắng `0/3` ablation trụ cột, và có hiện tượng **đảo ngược `wo_EvalCa` (`0.6092 > 0.6012` trên 4/5 seeds)** ở Khối 3–4 do `W_mod` học nhanh không có metaplasticity quá khớp vào dịch phổ mạnh.
2. **Ranh giới Tốc độ Graph-vs-Graph & VRAM Pool (`ADR-008`):**
   - Dù `TDANFusedRunner` (Task 16) xóa sổ nút cổ chai Python dispatch (`7.68×–11.30×` tự tăng tốc, khớp `F1_max_abs_diff = 0.000000`), trên `PTB-XL 2,675` (`B = 64`) tốc độ dừng ở `1.220 ms/step` wall (`C1`) / `1.129 ms/step` steady-state replay (`C10`, hụt `~0.13 ms` so với trần `<= 1.0 ms/step`), và `dRes = 48.0 MB` cao hơn `DenseMLP_Graph_C10 (22.0 MB)` và `SmallGRU_T10 (12.0 MB)`.
   - Dưới đối chiếu **Graph-vs-Graph công bằng** (dùng chung `shared_capture_stream`), `TDAN_Graph` vẫn chậm hơn **`4.3×–11.2×`** so với `EPropRSNN_Graph` (`0.263 / 0.117 ms/step`) và `DenseMLP_Graph` (`0.101 / 0.089 ms/step`) do ~70 kernel elementwise chưa hợp nhất bị giới hạn băng thông bộ nhớ RTX 3050 (chưa có `nvcc`/`triton` trên Windows). Ở chế độ Eager không bật Graph trên Sleep-EDF, `DenseMLP_Eager (0.22 MB)` và `EPropRSNN_Eager (1.81 MB)` dùng ít `dAlloc` hơn `TDAN_Graph (2.17–2.38 MB)`.
3. **Biên hiệu năng học cục bộ không Backprop vs Đỉnh Backprop + CrossEntropy + AdamW / BPTT:**
   - Trên `PTB-XL 2,675` (`ADR-004`), `TDAN_Ecosystem` (`0.5012`) hòa `EPropRSNN (0.5156, p = 0.0914)` nhưng đứng dưới `DenseMLP_Slow (0.5463, 91.7%)` và `SmallGRU_3e3 (0.5432, 92.3%)`. Trên `Sleep-EDF-20`, bản TDAN tốt nhất (`val 2-Scale EMA = 0.7155`, `ADR-007` — lưu ý có lợi thế ngân sách val `6:0` so với baseline ML cố định từ Task 11) vẫn thua `SmallGRU_T128_4e3 (0.7388, W p = 0.0135)`.
4. **Đánh đổi chuyên biệt & Độ nhạy ngưỡng hưng phấn (`±20%`):**
   - Trên B1, `TDAN_wo_Dendrite (0.9895)` nhỉnh hơn `TDAN_Full (0.9721)`; trên B4, `TDAN_Full (0.6838)` đứng sau `CBP (0.7503)` có Backprop+AdamW; giảm `tonic_background -20%` hoặc tăng `theta_cicr +20%` kéo B1 về trần Bayes tĩnh (`0.7608`).

---

## 2. Tổng Kết Tiến Độ Toàn Bộ 18/18 Stage-Gates (Giai Đoạn 1, 2 & 3)

| Gate | Giai đoạn | Hạng mục | Mô-đun / Chứng minh chính | Kết quả định lượng cốt lõi | Trạng thái |
| :---: | :---: | :--- | :--- | :--- | :---: |
| **0** | v1.0 | Guardrails & Anti-ML-Drift | `AGENTS.md`, `GEMINI.md`, `tests/test_repo_guardrails.py` | 1 kiến trúc duy nhất `src/tdan/`, 0 tên phiên bản, AST ML Blacklist + Anti-Tautology + Anti-Trivial Lean PASS | **PASS** |
| **1** | v1.0 | Micro-Lab 1: dCaAP + E/I Divisive | `src/tdan/dendrite.py`, `tests/test_tdan_dendrite.py` | 1 nhánh dCaAP 3 tham số tuân Luật Dale giải 100% XOR (5/5 seeds) & đảo `XOR → OR` lúc `eval()`; 6 tầng 0% dead units | **PASS** |
| **2** | v1.0 | Micro-Lab 2: Ca²⁺ 2 biến + Cx43 | `src/tdan/astrocyte_ca.py`, `src/tdan/bio_validation.py` | 4/4 tính chất hưng phấn + sóng tái sinh 6 nút + 3-surrogate Anti-Tautology PASS; Rupprecht 2024 (`n=14`) **L2 (`ADR-001`)** | **PASS (L2 / ADR-001)** |
| **3** | v1.0 | Micro-Lab 3: Học Cục Bộ 3 Nhân Tố | `src/tdan/plasticity.py`, `tests/test_tdan_plasticity.py` | Học 100% trong `torch.no_grad()` ≥ 95% (5/5 seeds), `cos > 0.35`, `0.0` drift khi $\Phi_{\text{cap}}=0$, 10 tác vụ không over-freeze | **PASS** |
| **4** | v1.0 | Tích hợp `TDANNet` + B1/B2/B3 | `src/tdan/network.py`, `src/tdan/benchmarks.py`, `src/tdan/baselines/` | 5-seed thắng mọi ablation chức năng (`p < 0.05`) + thắng `DenseMLP_CtxAware`, `EPropRSNN`, `EWCMLP`, giảm > 50% VRAM vs BPTT `SmallGRU` | **PASS** |
| **5** | v1.0 | MEGF10 + B4/B5 + Pareto 4 trục | `src/tdan/megf10_rewiring.py`, `src/tdan/continual_and_ecg.py` | B4 300 chế độ: `drop = 1.28%` (5s) / `0.00%` (8s), `dormant = 0.0%`, thắng `wo_MEGF10` & `DenseMLP`; B5 `PTB-XL` **FALSIFIED (`ADR-002`)** | **PASS (B4 + ADR-002)** |
| **6** | v1.0 | Chứng nhận Lean 4 (3 định lý gốc) | `formal/tdan/TDAN/{DendriteExpressivity,Ca2Dynamics,LocalPlasticity}.lean` | `lake build` (`6570 jobs`), `0 sorry / 0 admit / 0 custom axiom`, 3 định lý sâu khớp 1–1 code `src/tdan/` | **PASS** |
| **7** | v1.0 | 4 Can thiệp *In-Silico* + Review | `src/tdan/in_silico_knockouts.py`, `tests/test_tdan_knockouts.py` | 4/4 dự đoán bác bỏ được (`p < 0.02`, phân ly kép IP₃R2-KO vs D-APV, NE chữ U ngược cùng `c_cap=0.08`) + Unified Dale + `±20%` sensitivity | **PASS (`tdan-v1.0`)** |
| **8** | Phase 2 | Hệ Sinh Thái Vỏ Não + CUDA Parity | `src/tdan/dendrite.py`, `src/tdan/plasticity.py`, `tests/test_tdan_ecosystem.py` | Hybrid Basal NMDA (`β=0.50`) + `QuadraticDivisiveSoftWTA` + `BiasMeta`: `float64 atol<=1e-8`, `+18.4%` ID / `+53.3%` Severe (`p=3.3e-4`), 3/3 ablations `p<0.05`, phân ly kép XOR (`100%` vs `75%`), RTX 3050 CUDA parity | **PASS (Gate 8)** |
| **9** | Phase 2 | Mỏ Neo Thực #1: LC-NE + Ca²⁺ (Duss 2026) | `src/tdan/bio_validation.py`, `scripts/fetch_neuro_l1_data.py`, `tests/test_tdan_bio_l1.py` | `16/16` phiên `A+B`, `4` chuột độc lập, Leave-One-Mouse-Out nhân quả + 3-surrogate Anti-Tautology + Positive Control PASS; quần thể FOV giữ trung thực **L2 (`ADR-003`)**, `120` thân đơn lẻ `somata_dFF` đảo chiều vượt 3/3 chuột | **PASS (L2 / ADR-003)** |
| **10** | Phase 2 | Mỏ Neo Thực #2: `PTB-XL` Quy Mô GPU | `src/tdan/continual_and_ecg.py`, `scripts/fetch_ptbxl_scaled.py`, `scripts/run_task10_ptbxl.py` | `2,675` ca đơn nhãn (`overlap=0`, `18.2k` params): `0.5012` vượt iso-HP `ResonantMSE 0.3642` (`+0.1370`, `p=0.0451`), hòa đỉnh `EPropRSNN 0.5156` (`p=0.0914`), `91.7%` `DenseMLP_Slow`, Axis-F chứng minh `Ca²⁺` trung tính trên `10 s` (**`ADR-004`**) | **PASS (ADR-004)** |
| **11** | Phase 2 | Mỏ Neo Thực #3: Whole-Night `Sleep-EDF-20` | `src/tdan/sleep_staging.py`, `scripts/fetch_sleep_edf.py`, `scripts/run_task11_sleep_edf.py` | `39` đêm (`42,307` in-bed epochs, `overlap=0`, `10.76k` params): GPU VRAM `-90.1%/-93.4%/-97.7%` PASS; bác bỏ `ExcitableCa (0.6767)` vs `2-timescale EMA (0.7062, p=0.00404)`; chứng minh khớp trọng số `W_mod` lúc `eval()` (`+0.0505 F1 paired p=0.0485`, `+6.92% Acc p=0.00483`, `+0.2398 REM p=0.00522`) (**`ADR-005`**) | **PASS (ADR-005)** |
| **12** | Phase 2 | Mở rộng Lean 4 (5 định lý) & Báo cáo GĐ2 | `formal/tdan/TDAN/{HybridDendrite,DivisiveSoftWTA}.lean`, `docs/tdan_validation_report.md` | `lake build` (`6628 jobs`), `0 sorry / 0 admit / 0 custom axiom`, `#print axioms` sạch 100%, tổng hợp đủ Pareto 4 trục + 3 mỏ neo; tag `tdan-phase2` | **PASS (`tdan-phase2`)** |
| **13** | Phase 3 | Micro-Lab Li–Rinzel Bất đối xứng & Dị thể | `src/tdan/astrocyte_ca.py`, `tests/test_tdan_asymmetric_ca.py` | `float64 atol<=1e-8`, bất biến lồi nội tại, ổn định nghỉ từng nút, tách biệt `10s/144s` (forced + coupled ODE), crossover `1 - 1/ρ`, bảo toàn 4 knockouts (`p < 0.02`, 5 seeds) | **PASS (Gate 13)** |
| **14** | Phase 3 | Thử thách `L2 → L1` trên Duss 2026 (9 mô hình) | `src/tdan/bio_validation.py`, `scripts/run_task14_duss2026.py`, `tests/test_tdan_bio_l1.py` | Readout trung bình không trọng số + 2-DOF OLS, ngang lưới 12: cắt **`1.92×–2.11×` `opto_only DesMAE`** (`0.2412` vs `0.462–0.509`), `Awake B RMSE = 27.08` thấp nhất 9 mô hình; nhưng `R² = 0.174 < EMA 0.322` & thua `combined (0/4)` → giữ **`L2 (ADR-006)`** | **PASS (L2 / ADR-006)** |
| **15** | Phase 3 | `Sleep-EDF-20` 2×2 & Continual Spectral-Shift | `src/tdan/sleep_staging.py`, `scripts/run_task15_sleep_edf.py`, `tests/test_tdan_asymmetric_sleep.py` | `val_selection_log` `6:6:6` (0 rò rỉ test): live `W_mod` lúc `eval()` thắng khớp trọng số trên cả 3 nhân (`+0.034..+0.079, P p <= 0.033`), nhưng `Asym_Hetero (0.6784)` không vượt `Sym_Homo (0.6767)` & thua `2-Scale (0.7155)`/`5-Scale (0.6955)`; Phần B Continual thua `DenseMLP`/`SmallGRU` & đảo `wo_EvalCa` (**`ADR-007`**) | **PASS (ADR-007)** |
| **16** | Phase 3 | Static-Buffer CUDA Graph (`TDANFusedRunner`) | `src/tdan/fused_runner.py`, `scripts/run_task16_fused_pareto.py`, `tests/test_tdan_fused_runner.py` | Parity `atol <= 1e-5` (`F1_diff = 0.000000`), 100% `.data_ptr()` bất biến; Sleep-EDF **`10.90×` wall (`1.036 ms`) / `11.30×` replay (`0.992 ms`, `EMA2 0.967 ms <= 1.0 ms`)**, **`dAlloc = 2.17–2.38 MB <= 2.5 MB`, `dRes = 2.0–4.0 MB`** (`4.71×–11.49×` `dAlloc` / `4.00×–12.00×` `dRes` nhỏ hơn Graph/TBPTT baselines); PTB-XL `7.68×–8.89×` (`1.129 ms`, `dRes = 48 MB`) & Graph-vs-Graph chậm `4.3×–11.2×` (**`ADR-008`**) | **PASS (ADR-008)** |
| **17** | Phase 3 | Lean 4 Định lý #6 & Báo cáo 18/18 Gates | `formal/tdan/TDAN/AsymmetricLiRinzel.lean`, file này | `lake build` (**`6630 jobs`**), `0 sorry / 0 admit / 0 custom axiom`, `#print axioms` sạch 100%, tổng hợp 18/18 Gates (`ADR-001`–`ADR-008`) & Reviewer #2 PASS | **PASS (Gate 17 — Phase 3 COMPLETE)** |

---

## 3. Nền Tảng Giai Đoạn 1 (`tdan-v1.0`): Pareto B1–B5, Hardening & 4 Can Thiệp *In-Silico*

### 3.1 Bảng Pareto 4 Trục Đầy Đủ B1–B5 (42/42 Dòng Nguyên Bản, 5 Seeds, 0 Placeholder)

Trích xuất **100% nguyên bản toàn bộ 42 dòng** từ `outputs/tdan_suite/run_manifest.json` (sau bản vá nén `int32/int8`, `hidden_representation()` thật cho `SoftMoE`/`FastWeightsFiLM`, `psi_at_probe` trong `memory_audit`, và đối chứng `EPropRSNN`/`DenseMLP_CtxAware`/`EWCMLP`):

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

### 3.2 Pre-Task-7 Hardening (D-Serine vs `W_mod`, Unified Dale & Độ Nhạy `±20%`)

Trích từ `outputs/tdan_suite/task7_validation_manifest.json`:
- **Tách D-Serine (`beta_theta`) vs `W_mod` (5 seeds):** Đơn nhánh 3 tham số (`W=[1,1], b=0`) đạt `100%` XOR (`ψ=0`) & `100%` OR (`ψ=1`) khi `DSerine_ON` vs chỉ `75%` OR khi `DSerine_OFF`. Trên B1: `TDAN_Full = 0.9721 ± 0.0050`, `wo_DSerine = 0.9426 ± 0.0484` (`p=0.246`, phương sai tăng gần `10×`), `wo_WMod = 0.9141 ± 0.0614` (`p=0.102`), và `wo_Both = 0.7500 ± 0.0187` (`p = 4.04e-6`).
- **Unified Dale-Compliant TDAN (`dale_layer0=True`, `0` vi phạm Dale, cả 4 trụ cột ON, live `ca_states`/`psi_states`, `shared_batch_astrocyte=False`, 3 seeds):** B1 ON/OFF đạt **`0.9483`**, B4 80 chế độ đạt **`late = 0.9285`, `drop = 0.0000`**.
- **Độ nhạy `±20%` (Suite B1, 3 seeds):** `lambda_e` (`0.9226 / 0.9721 / 0.9717`), `gamma_meta` (`0.8757 / 0.9721 / 0.9520`), `astro_tau_ref` (`0.8430 / 0.9721 / 0.9345`), `tonic_background` (*`0.7608`* / `0.9721` / `0.9732`), `theta_cicr` (`0.9007` / `0.9721` / *`0.7608`*).

### 3.3 Bốn Thí Nghiệm Can Thiệp Dược Lý *In-Silico* Bác Bỏ Được Trong Phòng Thí Nghiệm Ướt (Task 7)

| # | Can thiệp *In-Silico* (Tham chiếu Sinh học) | Tác động cấp phương trình | Kết quả định lượng (5 seeds) | Dự đoán bác bỏ được trong phòng thí nghiệm ướt |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **IP₃R2-KO** (*Srinivasan et al., Nat. Neurosci. 2015*) | $\phi_{\text{cicr}} \equiv 0$ trên `ExcitableAstrocyteSyncytium` | B1 sụp **`0.972 → 0.506`** (`-46.6%`, `p = 2.19e-5`); B2 sụp **`0.942 → 0.519`** (`-42.3%`, `p = 6.70e-4`); **XOR trên `TDANNet` thật bảo toàn `100% → 100%`** | Chuột IP₃R2-KO mất chuyển mạch ngữ cảnh dài giây & Late-LTP thưởng trễ, nhưng tính toán XOR tức thời cấp nhánh gai tầng đáy vẫn toàn vẹn 100%. |
| **2** | **Carbenoxolone / Cx43 Block** (*Pannasch et al., PNAS 2011*) | $\kappa_{\text{gap}} = 0$ cấp tính lúc suy luận | Đỉnh nút `a=0` **tăng `0.678 → 0.951`**; sóng nút xa tắt **`96.6%`** (`0.701 → 0.024`); B1 cấp tính sụt **`0.972 → 0.741`** (`-23.1%`, `p = 1.30e-6`) | Chặn khe nối Cx43 làm tăng nhẹ đỉnh Ca²⁺ tại nút kích trực tiếp do nghẽn thoát, nhưng triệt tiêu `> 90%` sóng lan xa và đánh sập chuyển mạch cấp cột. |
| **3** | **D-APV / Dendritic NMDA-dCaAP Block** (*Gidon et al., Science 2020*) | Đơn điệu hóa nhánh gai (`ablation="wo_dendrite"`), giữ nguyên hệ Ca²⁺ | XOR trên `TDANNet` thật sụp **`100% → 75.0%`**; B3 sụt **`0.763 → 0.574`** (`-18.9%`, `p = 1.66e-5`); **sóng Ca²⁺ dưới xung ngữ cảnh bảo toàn `0.599 → 0.599` (`100%`)** | **Phân ly kép đối xứng với IP₃R2-KO:** Chặn dCaAP/NMDA đánh sập XOR & phân tách không gian phi tuyến trong khi sóng Ca²⁺ điều biến thần kinh vẫn nguyên vẹn 100%. |
| **4** | **Norepinephrine α₁-AR Sweep** (*Rupprecht et al., Nat. Neurosci. 2024*) | Quét $\kappa_{\text{NE}}$ với **cùng `c_cap = 0.08`**: Prazosin `0x` vs Sinh lý `1x` vs Stress `3x` | B2 hình **chữ U ngược (Yerkes–Dodson)**: `0.741` (`0x`) **`< 0.938`** (`1x`, `p = 0.0178`) **`> 0.733`** (`3x`, `p = 0.0143`); Stress đẩy `r_pre: 0.010 → 0.485`, tương phản xung mới `0.887 → 0.000` | Kích thích LC tạo chữ U ngược trên học thưởng trễ: Prazosin khóa cổng $\Phi_{\text{cap}}$, mức sinh lý tối ưu tương phản xung, stress mãn tính làm bão hòa biến trơ $r_a$ gây chai đáp ứng. |

---

## 4. Kết Quả Giai Đoạn 2 (`feat/cortical-ecosystem`, Tasks 8–11): Hệ Sinh Thái Vỏ Não & 3 Mỏ Neo Dữ Liệu Thực

### 4.1 Task 8 — Micro-Lab Hệ Sinh Thái Vỏ Não & Khớp Số Học CUDA (`tests/test_tdan_ecosystem.py`)

Cài đặt 3 toán tử sạch không vi phạm ML Blacklist (sau khi bác bỏ *"Per-Synapse Trace-Variance Gain"* ở bản nháp vì trùng `> 85%` với `RMSProp` cục bộ):
1. **Hybrid Basal NMDA (`β_nmda = 0.50`, `K_mono = 3`) + Resonant dCaAP (`K_res = 1`)** dưới chung ngưỡng D-serine $\theta^{\text{eff}}(c_a)$.
2. **`QuadraticDivisiveSoftWTA`** thay trực tiếp `ei_norm` ở tầng đọc ra cuối $L$: $q_c = \frac{1}{2}(v_c + \sqrt{v_c^2 + \varepsilon_q}),\ p_c = \frac{q_c^2}{\sigma_{\text{wta}}^2 + \sum_k q_k^2},\ \delta_j^v = \frac{2}{\sqrt{v_j^2 + \varepsilon_q}}(y_j - p_j)$ (0 `exp`, 0 `softmax`, 0 `cross_entropy`).
3. **`Bias Metaplasticity` (`bias_metaplasticity = True`)**: $\Delta b = g\eta_w(\frac{e^b}{1+\gamma_m b^2} - \eta_{\text{homeo}} b)$ với bất biến tuyệt đối `0.0` drift tại $\Phi_{\text{cap}} = 0$.

- **Kiểm chứng định lượng (5 seeds, `<= 5%` parity, zero Backprop/AdamW/softmax/CE):**
  - Differential `float64` (`atol <= 1e-8`) khớp 100% đạo hàm `Hybrid NMDA`, `Divisive Soft-WTA` (cả miền $v_c < 0\ \forall c$ và lớp sai tự tin $p_m \to 1$), `Bias Metaplasticity`, và thẻ trễ đa đầu ra.
  - **Phân ly kép trên cùng 1 cấu hình thống nhất (`K_mono=3, K_res=1`):** Bản thuần đơn điệu ($K_{\text{res}}=0$) sụp ở XOR (`<= 75%`), bản thuần cộng hưởng `TDAN_ResonantMSE` tụt hậu ở bài 5 lớp đơn điệu ngoại suy biên độ, còn `TDAN_Ecosystem` đạt **`100%` Dale XOR**, vượt `TDAN_ResonantMSE` **`+18.4%` In-Distribution** và **`+53.3%` Severe Extrapolation (`p = 3.3e-4`)**, và cả 3 ablation tách lẻ (`wo_HybridBranch`, `wo_SoftWTA`, `wo_BiasMeta`) đều suy giảm có ý nghĩa thống kê (`p < 0.05`).
  - **RTX 3050 CUDA Parity:** Khớp `CUDA vs CPU` (`atol <= 1e-5` fp32) qua 10 bước cập nhật đồng thời `W`, `W_mod`, biases, `(c, r)`, và `MEGF10` với `0` host-sync.

---

### 4.2 Mỏ Neo Thực #1 (Task 9 / `ADR-003`): Dữ Liệu 2-Photon Đa Phương Thức LC-NE / Arousal + Astrocyte Ca²⁺ (*Duss et al. 2026*)

Cơ sở dữ liệu công khai *Duss, Rupprecht, Helmchen & Bohacek* (Zenodo `10.5281/zenodo.18672975`, trích xuất đầy đủ `22/22` phiên `astromice_sian_batch2`, loại trừ khách quan `6` phiên dược lý `P1–P3`, đánh giá **toàn bộ `16/16` phiên sinh lý** trên **`4` chuột độc lập `Mouse_4364/4381/4389/4413`** bằng Leave-One-Mouse-Out nhân quả tuyệt đối, `10 cấu hình/mô hình` chỉ chọn trên chuột train, kiểm định ý nghĩa thống kê cấp chuột độc lập `n = 4` `p_grp`, kèm 3-surrogate Anti-Tautology `<= 0.05` và In-Family Positive Control `R² > 0.90, p_grp < 0.01`):

| Chế độ dữ liệu (Leave-One-Mouse-Out, `n = 4` chuột) | `ExcitableCa (TDAN)` | `wo_Refractory (r≡0)` | `Static-LN` | `Linear 2-Pole` | `Linear EMA` | Nhận định trung thực (`ADR-003`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Anesthesia `A`** (`4` phiên, `opto_only`) | **`R²=+0.6407` (`r=0.8955`)** | `+0.6370` (`0.8961`) | `+0.5670` | `+0.5623` | `+0.5464` | Thắng trung bình 3 đối thủ tuyến tính/LN (`p_grp = 0.09–0.21`), hòa `wo_Refractory`, sai số chai `+144 s` = `0.590` |
| **Awake `B`** (`12` phiên, `opto_only`) | `+0.2123` (`r=0.6841`) | `-4.4539` (`0.6440`) | `+0.2227` | `+0.2771` | **`+0.3525` (`0.7788`)** | Cứu sụp đổ so với `r≡0`, ngang `Static-LN`, nhưng thua `Linear EMA` (`p_r_grp = 0.0162`) |
| **ALL `A+B`** (`16` phiên, `opto_only`) | `+0.1422` (`r=0.7305`) | `-5.5418` (`0.6901`) | `+0.2264` (`0.7274`) | `+0.2760` (`0.7629`) | **`+0.3220` (`0.7918`)** | Thua `Linear EMA` trên quần thể FOV (`p_r_grp = 0.0351`); giữ nguyên cấp **L2** |
| **Combined `ALL`** (`16` phiên, `opto + pupil/paw` MAD) | `-0.1427` (`r=0.1478`) | — | `+0.1362` (`0.6055`) | `+0.2136` (`0.6688`) | **`+0.2836` (`0.7377`)** | Ngưỡng đơn ngăn sắc `g_cicr=14` kích nổ giả trên nhiễu vận động/đồng tử (`p_grp <= 0.019`) |
| **Kiểm chứng chéo Đơn tế bào `somata_dFF`** (`120` ROIs, 3/3 chuột `B3`, `opto_only`) | **Pooled `r = 0.7203`** | — | `r = 0.5973` | `r = 0.6149` | `r = 0.6826` | Đảo chiều vượt cả 3 đối thủ trên **3/3 chuột** — chứng nhận cơ chế sai khác là trung bình hóa quần thể FOV + pha trơ đối xứng |

---

### 4.3 Mỏ Neo Thực #2 (Task 10 / `ADR-004`): GPU-Scaled Streaming `PTB-XL 12-Lead` (`2,675` Ca Đơn Nhãn, `~18.2k` Params)

Trích xuất nguyên bản 5 seeds RTX 3050 CUDA GPU từ `outputs/task10_ptbxl_pareto.json` (`2,075` train folds 1–8 / `2,015` bệnh nhân vs `600` test folds 9–10 / `585` bệnh nhân, **`patient_overlap = 0`**, `0/2,675` ca đa siêu lớp, cách ly `dVRAM` từng mô hình):

| Cohort / Giao thức | Model | Params | Macro-F1 ± Std | Acc | Dormant | EffRank | ms/step | GPU dVRAM (MB) | Train KB | B=1 KB | Infer KB | FLOPs | SynOps | Opt Steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Scaled `2,675` Online** | **`TDAN_Ecosystem`** | 18,185 | **0.5012 ± 0.0136** | 0.5103 | 0.00% | 41.64 | 10.50 | **5.95** | 3,217.1 | 312.7 | 116.5 | 42,424 | 17,760 | 2,640 |
| Scaled `2,675` Online | `TDAN_ResonantMSE` (iso-HP) | 18,185 | 0.3642 ± 0.1069 | 0.3960 | 0.00% | 54.69 | 9.24 | 5.76 | 3,217.1 | 312.7 | 116.5 | 42,439 | 17,760 | 2,640 |
| Scaled `2,675` Online | `EPropRSNN` (`lr=0.08`) | 18,060 | 0.5156 ± 0.0091 | 0.5210 | 0.00% | 37.20 | 1.35 | 15.23 | 4,471.5 | 141.5 | 71.0 | 36,340 | 17,940 | 2,640 |
| Scaled `2,675` Online | `DenseMLP` (`lr=1e-3`) | 18,191 | 0.5262 ± 0.0100 | 0.5280 | 0.46% | 175.16 | 1.26 | 2.40* | 933.7 | 294.4 | 71.1 | 36,372 | 17,753 | 2,640 |
| Scaled `2,675` Online | `DenseMLP_Slow` (`lr=1e-4`) | 18,191 | **0.5463 ± 0.0080** | 0.5570 | 0.00% | 150.78 | 1.16 | **0.59** | 933.7 | 294.4 | 71.1 | 36,372 | 17,753 | 2,640 |
| Scaled `2,675` Online | `SmallGRU` (`lr=1e-3`) | 17,945 | 0.5294 ± 0.0072 | 0.5380 | 0.00% | 20.90 | 0.21 | 12.79 | 1,180.4 | 294.5 | 70.1 | 35,160 | 17,580 | 264 |
| Scaled `2,675` Online | `SmallGRU_3e3` (`lr=3e-3`) | 17,945 | 0.5432 ± 0.0110 | 0.5477 | 0.00% | 27.40 | **0.20** | 12.79 | 1,180.4 | 294.5 | 70.1 | 35,160 | 17,580 | 264 |
| **Axis-F (`2,675`)** | `TDAN_Ecosystem_wo_EvalCa` | 18,185 | 0.5012 ± 0.0093 | 0.5110 | 0.00% | 43.15 | 10.39 | 5.98 | 3,217.1 | 312.7 | 116.5 | 42,424 | 17,760 | 2,640 |
| **Axis-F (`2,675`)** | `TDAN_NoTripartiteMod_18k`† | 18,181 | 0.5033 ± 0.0162 | 0.5120 | 0.00% | 64.17 | 9.83 | 11.73 | 6,096.5 | 465.3 | 159.2 | 47,356 | 17,376 | 2,640 |

*(\*`DenseMLP` seed 0 gồm chi phí khởi tạo bộ cấp phát autograd 1 lần; seeds 1–4 ổn định ở `0.59 MB`. †`TDAN_NoTripartiteMod_18k` bỏ `W_mod` nên tăng `hidden_dim: 80 → 156` để giữ ngang `18.2k` tham số, làm tăng `FLOPs` lên `47,356` và `Train KB` lên `6,096.5`.)*

**Bảng Đối Chứng Cohort `600` Ca (`~14.5k` params, 5 seeds RTX 3050 — Online Streaming & Continual 4 Khoa Không Replay):**

| Giao thức (`600` ca) | Model | Params | Macro-F1 ± Std | Acc | Dormant | EffRank | ms/step | GPU dVRAM (MB) | Opt Steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `online_streaming` | **`TDAN_Ecosystem`** | 14,553 | **0.4582 ± 0.0586** | 0.4690 | 0.00% | 34.54 | 10.27 | 2.55 | 1,040 |
| `online_streaming` | `TDAN_ResonantMSE` | 14,553 | 0.3119 ± 0.0360 | 0.3420 | 0.00% | 41.90 | 8.92 | 2.49 | 1,040 |
| `online_streaming` | `EPropRSNN` | 14,448 | 0.4940 ± 0.0117 | 0.4930 | 0.00% | 33.08 | 1.39 | 5.96 | 1,040 |
| `online_streaming` | `DenseMLP` (`1e-3`) / `DenseMLP_Slow` (`1e-4`) | 14,537 | `0.4823` / `0.4874` | `0.485` / `0.489` | `0.06%` / `0.23%` | `91.53` / `87.88` | `1.19` / `1.20` | 0.33 | 1,040 |
| `online_streaming` | `SmallGRU` (`1e-3`) / `SmallGRU_3e3` (`3e-3`) | 14,739 | `0.4608` / `0.4954` | `0.476` / `0.489` | `0.00%` | `17.59` / `20.09` | `0.21` / `0.20` | 10.25 | 104 |
| `continual_wards` (4 khoa) | **`TDAN_Ecosystem`** | 14,553 | **0.3239 ± 0.0292** | 0.3410 | 0.00% | 32.70 | 9.96 | 0.76 | 2,400 |
| `continual_wards` (4 khoa) | `TDAN_ResonantMSE` | 14,553 | 0.2872 ± 0.0233 | 0.3110 | 0.00% | 35.23 | 8.95 | 0.73 | 2,400 |
| `continual_wards` (4 khoa) | `EPropRSNN` (`1e-3`) | 14,448 | **0.3639 ± 0.0492** | 0.3930 | 0.00% | 32.23 | 1.31 | 1.79 | 2,400 |
| `continual_wards` (4 khoa) | `DenseMLP` (`1e-3`) / `DenseMLP_Slow` (`1e-4`) | 14,537 | `0.1626` / `0.1840` | `0.280` / `0.294` | `3.70%` / `0.92%` | `82.36` / `85.14` | `1.18` / `1.21` | 0.28 | 2,400 |
| `continual_wards` (4 khoa) | `SmallGRU` (`1e-3`) / `SmallGRU_3e3` (`3e-3`) | 14,739 | `0.2930` / `0.1732` | `0.364` / `0.298` | `0.00%` | `18.33` / `23.59` | `0.21` / `0.20` | 8.89 | 240 |

- **Ý nghĩa khoa học chính (`ADR-004`):** (1) Cú nhảy toán tử đồng siêu tham số từ Trụ cột 1 & 3 (`+0.1370`, `p = 0.0451`, phương sai giảm `7.9×`, `0.0%` dormant) đưa học cục bộ không Backprop/softmax/CE từ mức sụp đổ `0.146` (`ADR-002`) lên **`0.5012`** (hòa đỉnh `EPropRSNN 0.5156, p = 0.0914`, đạt `91.7%` `DenseMLP_Slow` / `92.3%` `SmallGRU_3e3`, và giảm `-53.5%` / `-60.9%` GPU `dVRAM` so với `SmallGRU` / `EPropRSNN`). (2) Axis-F (`p = 0.83–0.99`) chứng minh `Ca²⁺`/`W_mod` trung tính trên ECG tĩnh `10 s`, dẫn thẳng sang đấu trường nhiều giờ `Sleep-EDF-20`.

---

### 4.4 Mỏ Neo Thực #3 (Task 11 / `ADR-005`): Whole-Night Streaming `Sleep-EDF-20` (`39` Đêm, `42,307` Epochs)

Trích xuất nguyên bản toàn bộ **14 mô hình** (5 seeds RTX 3050, `~10.76k` params khớp `<= 1.38%`, `27` đêm train / `14` bệnh nhân `SC400..SC413` vs `12` đêm test / `6` bệnh nhân `SC414..SC419`, **`subject_overlap = 0`**, cắt chuẩn in-bed `±30 phút`, đóng băng trọng số `eval()` không truyền nhãn, `0.00 MB` rò rỉ VRAM qua seeds 1–4, `ERank`/`Dorm` và `MEGF10` đều mask khung hợp lệ) từ `outputs/task11_sleep_edf_pareto.json`:

| Model | Params | Macro-F1 ± Std | NightF1 | Acc | Dorm | ERank | ms/step | GPU dVRAM (MB) | Train KB | B=1 KB | Infer KB | FLOPs | SynOps | Opt Steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`TDAN_Ecosystem`** | 10,761 | 0.6767 ± 0.0131 | 0.6531 | 0.7981 | 0.00% | 28.7 | 11.788 | **1.69** | 902.9 | 184.8 | 68.9 | 25,232 | 10,496 | 7,638 |
| `TDAN_wo_EvalCa` | 10,761 | 0.6790 ± 0.0337 | 0.6459 | 0.7766 | 0.00% | 29.8 | 11.663 | 1.63 | 902.9 | 184.8 | 68.9 | 25,232 | 10,496 | 7,638 |
| **`TDAN_wo_ExcitableCa` (2-Scale EMA)** | 10,761 | **0.7062 ± 0.0087** | **0.6789** | **0.8032** | 0.00% | 29.5 | 11.219 | **1.64** | 903.9 | 184.9 | 68.9 | 25,232 | 10,496 | 7,638 |
| `TDAN_EMA_wo_EvalCa` *(matched-weight)* | 10,761 | 0.6558 ± 0.0466 | 0.6298 | 0.7340 | 0.00% | 30.1 | 11.219 | 1.64 | 903.9 | 184.9 | 68.9 | 25,232 | 10,496 | 7,638 |
| `TDAN_wo_HybridBranch` | 10,761 | 0.6864 ± 0.0101 | 0.6680 | 0.7989 | 0.00% | 30.8 | 10.856 | 1.63 | 902.9 | 184.8 | 68.9 | 25,232 | 10,496 | 7,638 |
| `TDAN_wo_SoftWTA` | 10,761 | 0.4998 ± 0.0697 | 0.4698 | 0.6554 | 0.00% | 30.3 | 11.674 | 1.63 | 902.9 | 184.8 | 68.9 | 25,247 | 10,496 | 7,638 |
| `TDAN_wo_MEGF10` | 10,761 | 0.6931 ± 0.0168 | 0.6671 | 0.8032 | 0.00% | 28.6 | 9.756 | 1.13 | 861.5 | 143.4 | 68.9 | 25,232 | 10,496 | 7,638 |
| `DenseMLP` (`lr=1e-3`) | 10,751 | 0.7121 ± 0.0016 | 0.6846 | 0.7898 | 0.10% | 80.1 | 1.391 | **0.22** | 293.9 | 172.6 | 42.0 | 21,492 | 10,547 | 7,638 |
| `DenseMLP_Slow` (`lr=2e-4`) | 10,751 | 0.7022 ± 0.0031 | 0.6806 | 0.7933 | 0.00% | 70.3 | 1.402 | 0.22 | 293.9 | 172.6 | 42.0 | 21,492 | 10,547 | 7,638 |
| `SmallGRU_T64` (`lr=2e-3`) | 10,613 | 0.7257 ± 0.0154 | 0.7088 | 0.8261 | 0.00% | 15.2 | 0.035 | 17.18 | 1,745.3 | 224.3 | 41.5 | 20,748 | 10,374 | 120 |
| `SmallGRU_T128` (`lr=2e-3`, starved) | 10,613 | 0.6759 ± 0.0140 | 0.6625 | 0.8160 | 0.00% | 14.2 | 0.020 | 25.56 | 3,324.8 | 282.8 | 41.5 | 20,748 | 10,374 | 60 |
| **`SmallGRU_T128_4e3`** (`lr=4e-3`) | 10,613 | **0.7388 ± 0.0130** | **0.7208** | **0.8286** | 0.00% | 15.5 | **0.018** | 25.52 | 3,324.8 | 282.8 | 41.5 | 20,748 | 10,374 | 60 |
| `EPropRSNN` (`lr=4e-2`) | 10,725 | 0.6975 ± 0.0130 | 0.6864 | 0.8132 | 0.00% | 30.8 | 1.673 | 3.13 | 1,140.3 | 84.1 | 42.2 | 21,600 | 10,640 | 7,638 |
| `FastWeightsFiLM` (`lr=2e-3`, `T=64`) | 10,800 | 0.7240 ± 0.0090 | 0.7008 | 0.8183 | 0.85% | 28.2 | 2.362 | 72.28 | 5,525.0 | 367.1 | 62.1 | 41,322 | 15,620 | 120 |

**Đường cong GPU VRAM & Kiểm toán Phân tích theo Chân trời TBPTT $T$ (`batch = 27`, RTX 3050 cách ly):**

| Chân trời $T$ | `TDAN_Ecosystem` GPU MB (Train KB) | `EPropRSNN` GPU MB (Train KB) | `SmallGRU` GPU MB (Train KB) | Tiết kiệm GPU VRAM `TDAN vs SmallGRU` |
| :---: | :---: | :---: | :---: | :---: |
| `T = 16` | `1.85 MB` (`902.9 KB`) | `3.13 MB` (`1,140.3 KB`) | `10.62 MB` (`560.7 KB`) | **`-82.6%`** |
| `T = 32` | **`1.61 MB`** (`902.9 KB`) | `3.13 MB` (`1,140.3 KB`) | `12.28 MB` (`955.6 KB`) | **`-86.9%`** |
| `T = 64` | **`1.61 MB`** (`902.9 KB`) | `3.13 MB` (`1,140.3 KB`) | `17.06 MB` (`1,745.3 KB`) | **`-90.6%`** |
| `T = 128` | **`1.61 MB`** (`902.9 KB`) | `3.13 MB` (`1,140.3 KB`) | `24.75 MB` (`3,324.8 KB`) | **`-93.5%`** |
| `T = 256` | **`1.61 MB`** (`902.9 KB`) | `3.13 MB` (`1,140.3 KB`) | `42.54 MB` (`6,483.8 KB`) | **`-96.2%`** |
| `T = 512` | **`1.61 MB`** (`902.9 KB`) | `3.13 MB` (`1,140.3 KB`) | `74.52 MB` (`12,801.8 KB`) | **`-97.8%`** |

- **Hai phát hiện cốt lõi của `ADR-005`:**
  1. **Chứng minh không nhiễu vai trò điều biến khớp ba bên `W_mod` sống lúc `eval()` đóng băng:** Trên cùng 100% bộ trọng số đã học (`TDAN_wo_ExcitableCa` vs `TDAN_EMA_wo_EvalCa`), chỉ riêng mở dòng điều biến `W_mod` lúc `eval()` tạo mức tăng **`+0.0505` Macro-F1** (dương `5/5` seeds, **`paired p = 0.0485`**, Welch `p = 0.0717`, độ lệch chuẩn giảm `5.4×`), **`+6.92%` Accuracy (`paired p = 0.00483`, Welch `p = 0.0119`)**, và **`+0.2398` REM F1 (`0.506 → 0.746`, `paired p = 0.00522`, Welch `p = 0.00794`)**. Trên bản kiểm soát độ nhạy `bandpass` (`0.6859` vs `0.6521`), hiệu ứng khớp trọng số tiếp tục dương (`+0.0338` Macro-F1 `paired p = 0.0166`, `+3.51%` Acc `paired p = 0.00356`).
  2. **Đạt `95.6%–97.5%` đỉnh TBPTT không thiếu bước với tiết kiệm `-90.1%` đến `-97.7%` GPU VRAM** (`-45.9%` vs `EPropRSNN`), đồng thời bác bỏ trung thực động lực ngưỡng CICR sắc + pha trơ đối xứng trước bộ lọc 2 thang thời gian tuyến tính trên luồng sinh lý liên tục nhiều giờ.

---

## 4.5 Kết Quả Giai Đoạn 3 (`feat/asymmetric-li-rinzel-kernel`, Tasks 13–16): Động Học Li–Rinzel Bất Đối Xứng, Thẩm Định Dữ Liệu Thực & Thực Thi CUDA Graph

1. **Task 13 — Micro-Lab Li–Rinzel Bất Đối Xứng & Quần Thể Dị Thể (`tests/test_tdan_asymmetric_ca.py`):**
   - Cài đặt động học bất hoạt theo định luật tác dụng khối lượng $r_a(t+1) = r_a(t) + \Delta t\big[k_{\text{inact},a} c_a(1-r_a) - k_{\text{rec},a} r_a\big]$ và hồ sơ dị thể giải phẫu `HeterogeneousAstrocyteProfile` (chỉ 2–3 scalar cho toàn bộ $A$ lãnh thổ), kèm kiểm tra ổn định điểm nghỉ từng nút $\max_a \gamma_a g_a \text{sig}_{0,a} < \lambda_{\text{leak}}$ và CFL bất biến lồi nội tại $\max_a \Delta t(k_{\text{inact},a}+k_{\text{rec},a}) \le 1$.
   - Chứng minh thực nghiệm tách biệt `10 s` xung / `144 s` nghỉ (cả forced lẫn hệ `(c, r)` ghép nối đầy đủ: đối xứng không thể vượt trần $\frac{R^R}{(R+1)^{R+1}} \approx 0.0247$ tại $R = 14.4$, trong khi bất đối xứng đạt đồng thời $r(10\text{s}) \ge 0.50, r(154\text{s}) \ge 0.25$), định luật giao cắt $c^* = 1 - 1/\rho$, và bảo toàn 100% 4 can thiệp *in-silico* Task 7 (`p < 0.02`, 5 seeds).
2. **Task 14 — Thử Thách Nâng `L2 → L1` Trên Duss et al. 2026 (`outputs/task14_duss2026_l1.json`, `ADR-006`):**
   - Đánh giá **9 mô hình** ngang lưới (`12` cấu hình/mô hình, readout khóa cứng trung bình không trọng số + 2-DOF positive-slope OLS, Leave-One-Mouse-Out `16/16` phiên `4` chuột, 3-surrogate Anti-Tautology `<= 0.05` & Positive Control `R² > 0.90, p_grp < 0.01`):
     - **Đột phá trong `opto_only` (`16` phiên, khoảng nghỉ thực `median = 143.1 s`):** `tdan_asymmetric_hetero` cắt giảm **`1.92×–2.11×` `DesMAE`** (`0.2412` vs `0.4623–0.5094` trên cả 8 đối thủ, `cohort_diff = 0.0542` vs `0.416–0.471`, BH-FDR `q < 0.05` trước `7/8` đối thủ, Holm–Bonferroni `0/8` tại `n=4`), đạt **`RMSE = 27.08` thấp nhất trong 9 mô hình trên `Awake B opto_only`** (`DesMAE = 0.2037`), và cứu tương quan `combined` tăng `3.76×–4.78×` so với bản đối xứng Phase 2.
     - **Bác bỏ `L1` (`ADR-006`):** Vẫn thua `linear_ema (0.3220)` & `multi_ema_bank (0.3008)` về `R²` trên `ALL opto_only` (`0.1742, 2/4` chuột, bị chi phối bởi phiên gain thấp `Mouse_4413_B1`) và thua `0/4` chuột ở `combined` (`R² = 0.0625` vs `0.2836, p_R2_g = 0.0283`; `DesMAE = 0.9371`) → giữ trung thực **L2**.
3. **Task 15 — `Sleep-EDF-20` Ma Trận 2×2 & 4-Block Continual Spectral-Shift Drift (`outputs/task15_sleep_edf_pareto.json`, `ADR-007`):**
   - **Phần A (`SC414..SC419`, 5 seeds, `val_selection_log` `6:6:6` không rò rỉ test):** `TDAN_Asymmetric_Hetero (0.6784 ± 0.0120, N1 = 0.224)` không vượt `TDAN_Symmetric_Homo (0.6767, p = 0.836)`, tương tác 2×2 âm (`-0.0190`, dưới `Asym_Homo 0.6871` & `Sym_Hetero 0.6870`), và thua `val 2-Scale EMA (0.7155 ± 0.0093, W p = 0.00074)` & `5-Scale EMA (0.6955, W p = 0.0497)`. Tuy nhiên, **khớp ba bên `W_mod` sống lúc `eval()` đóng băng thắng có ý nghĩa thống kê trước đối chứng khớp trọng số `wo_EvalCa` trên CẢ 3 nhân**: `Asym_Hetero (+0.0338, P p = 0.0327)`, `5-Scale EMA (+0.0368, P p = 0.0119)`, và `2-Scale EMA (+0.0794, P p = 0.0107)`.
   - **Phần B (19 bệnh nhân 2 đêm, 4 khối dịch phổ không replay):** `TDAN_Asymmetric_Hetero (0.6012 ± 0.0089, Forg = 0.0025)` thua `DenseMLP (0.6815)`, `SmallGRU_T64 (0.7228)`, `2-Scale EMA (0.6087, paired p = 0.0468)`, và hòa `0/3` ablations (`wo_EvalCa` đảo ngược `0.6092` ở Khối 3–4 do `W_mod` không có metaplasticity quá khớp vào dịch phổ); quên ít hơn `33.1×` so với `EPropRSNN (0.0813, p = 0.0044)` nhưng 6 mô hình khác có `Forg < 0.0025`.
4. **Task 16 — `TDANFusedRunner` & Bảng Pareto Công Bằng Graph-vs-Graph (5 Seeds RTX 3050, `outputs/task16_fused_pareto.json`, `ADR-008`):**

| Benchmark | Model (5 seeds RTX 3050, shared capture stream, 0 leak) | Params | Macro-F1 ± Std | `wall` (ms/step) | `replay` (ms/step) | `dAlloc` (MB) | `dRes` (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Sleep-EDF-20`** | `TDAN_AsymHetero_Eager` | 10,761 | `0.6814 ± 0.0094` | `11.290` | `11.212` | `2.01` | `2.00` |
| `Sleep-EDF-20` | **`TDAN_AsymHetero_Graph_C1`** | 10,761 | **`0.6814 ± 0.0094`** | **`1.036` (`10.90×`)** | `1.014` (`11.05×`) | **`2.17`** | **`2.00`** |
| `Sleep-EDF-20` | **`TDAN_AsymHetero_Graph_C32`** | 10,761 | **`0.6814 ± 0.0094`** | `1.186` (`9.52×`) | **`0.992` (`11.30×`)** | **`2.38`** | **`4.00`** |
| `Sleep-EDF-20` | **`TDAN_EMA2_Graph_C32`** | 10,761 | **`0.7155 ± 0.0093`** | `1.155` | **`0.967`** | **`2.38`** | **`4.00`** |
| `Sleep-EDF-20` | `DenseMLP_Eager` / `DenseMLP_Graph_C32` | 10,751 | `0.7121` / `0.7135` | `1.536` / `0.145` | `1.540` / `0.089` | `0.22` / `16.83` | `0.00` / `22.00` |
| `Sleep-EDF-20` | `EPropRSNN_Eager` / `EPropRSNN_Graph_C32` | 10,725 | `0.6975` / `0.6976` | `1.469` / `0.168` | `1.458` / `0.117` | `1.81` / `11.22` | `2.00` / `24.00` |
| `Sleep-EDF-20` | `SmallGRU_T64` / `SmallGRU_T128_4e3` | 10,613 | `0.7257` / `0.7388` | `0.033` / `0.019` | `0.033` / `0.019` | `17.18` / `24.89` | `16.00` / `24.00` |
| **`PTB-XL 2,675`** | `TDAN_Ecosystem_Eager` | 18,185 | `0.5012 ± 0.0136` | `10.054` | `10.037` | `7.28` | `17.20` |
| `PTB-XL 2,675` | **`TDAN_Ecosystem_Graph_C1`** / **`C10`** | 18,185 | **`0.5012 ± 0.0136`** | `1.220` / `1.309` | `1.194` / `1.129` | `7.68` / `7.86` | `24.00` / `48.00` |
| `PTB-XL 2,675` | `DenseMLP_Eager` / `DenseMLP_Graph_C10` | 18,191 | `0.5262` / `0.5269` | `1.188` / `0.139` | `1.183` / `0.101` | `2.40` / `17.19` | `0.00` / `22.00` |
| `PTB-XL 2,675` | `EPropRSNN_Eager` / `EPropRSNN_Graph_C10` | 18,060 | `0.5156` / `0.5156` | `1.361` / `0.289` | `1.356` / `0.263` | `7.76` / `20.26` | `20.00` / `62.00` |
| `PTB-XL 2,675` | `SmallGRU_T10` | 17,945 | `0.5294 ± 0.0072` | `0.206` | `0.204` | `12.79` | `12.00` |

---

## 5. Chứng Nhận Hình Thức Lean 4 (`formal/tdan/` — Tasks 6, 12 & 17) & Biên Phạm Vi Trung Thực

Toàn bộ `formal/tdan/` (Lean `v4.36.0` + Mathlib4 `v4.36.0`, **6 mô-đun**) biên dịch sạch **`6630 jobs`**, `0 sorry`, `0 admit`, `0 custom axiom` — kiểm chứng bằng `#print axioms` trên tất cả 7 định lý chính đều chỉ phụ thuộc đúng 3 tiên đề chuẩn của Lean (`[propext, Classical.choice, Quot.sound]`):

| # | Mô-đun Lean 4 | Định lý chính | Nội dung chứng minh phi tầm thường (khớp 1–1 `src/tdan/`) |
| :---: | :--- | :--- | :--- |
| **1** | `TDAN/DendriteExpressivity.lean` | `TDAN_Expressivity_Separation` & `TDAN_DSerine_Context_Reversal_Switch` | Bất khả thi giải XOR cho mọi nơ-ron điểm `Monotone ∨ Antitone`; kiến thiết 1 nhánh dCaAP 3 tham số tuân Luật Dale giải XOR khi nghỉ (`ψ=0`) và đảo sang OR trong 1 bước khi D-serine dịch `θ_eff: 1 → 2` lúc `eval()`. |
| **2** | `TDAN/Ca2Dynamics.lean` | `TDAN_Ca2_Diffusion_Dissipation_and_Invariance` | Bất biến miền `[0, 1]` và tính dương trước cắt `c_raw ≥ 0` dưới CFL Hill SERCA + PMCA + Cx43; tiêu tán năng lượng Lyapunov rời rạc tính đủ số hạng Euler bậc 2 $\frac{\Delta t^2}{2}\|F(c)\|_2^2$; bất khả thi khóa cứng bão hòa (`c* < 1`) tại trạng thái dừng đồng nhất dưới $\varphi^* = 1$. |
| **3** | `TDAN/LocalPlasticity.lean` | `TDAN_Local_3Factor_Lyapunov_Descent` | Bất biến `0.0` drift trên toàn bộ `localStructStep` khi $c_j \le c_{\text{cap}}$; điều kiện góc căn chỉnh Apical tường minh vượt qua bất đẳng hướng metaplasticity $\kappa_D$ đảm bảo giảm chặt $L(w + \eta D e) < L(w)$ không cần Backprop; hội tụ mũ Kolen–Pollack không weight-transport. |
| **4** | `TDAN/HybridDendrite.lean` *(Task 12)* | `TDAN_Hybrid_NMDA_Monotonicity_and_Cooperativity` | Với mọi $\beta \in (1/4, 1)$: chứng minh `HasDerivAt` khớp chính xác `basalNMDADeriv β u > 0` mọi $u \in \mathbb{R}$ (`StrictMono`); chứng minh siêu tuyến tính chặt dưới ngưỡng $d_{\text{mono}}(2u) > 2 d_{\text{mono}}(u)$ trên khoảng tường minh $u \in (0, \sqrt{(4\beta - 1)/9})$ qua hằng đẳng thức góc đôi $\tanh(2u)$ và $\tanh u \le u$; chứng minh tồn tại nơ-ron lai tuân Luật Dale có cả nhánh dCaAP (`w_res=(1,1)`) lẫn nhánh Basal NMDA khác không (`w_mono=(1/10, 1/10)`) giải tách biệt XOR trong khi nhánh NMDA thuần đơn điệu bất khả thi giải XOR. |
| **5** | `TDAN/DivisiveSoftWTA.lean` *(Task 12)* | `TDAN_Divisive_SoftWTA_Simplex_and_Descent` | Hội tụ trực tiếp cả 7 kết luận vào chữ ký định lý chính cho mọi $\varepsilon_q > 0, \sigma_{\text{wta}} > 0$ (0 `exp`, 0 `softmax`, 0 `cross_entropy`): (1) bất biến miền mở $\Delta_C^{\circ}$ ($0 < p_c < 1, \sum p_c < 1$); (2) tương đương đại số `wtaRateRationalized = wtaRate` khử triệt tiêu cho $v < 0$; (3) chặn dưới dương đồng đều $\frac{2}{\sqrt{M^2 + \varepsilon_q}} \le \frac{2}{\sqrt{v_j^2 + \varepsilon_q}}$ trên mọi hộp compact $[-M, M]$ triệt tiêu bẫy tắt lớp góc phần tư âm; (4) đạo hàm hướng chính xác $d/ds|_{s=0}\,\mathcal{L}_{\text{div}}(v+sh) = -\langle \delta^v, h\rangle$; (5) chặn đạo hàm cấp 2 toàn cục $d^2/ds^2\,\mathcal{L}_{\text{div}}(v+sh) \le \frac{5}{\varepsilon_q}\|h\|_2^2$ từ nguyên lý đầu tiên (không cần giả thiết `IsMSmoothAt` bên ngoài); và (6–7) giảm chặt trong không gian điện thế thân $v \mapsto v + \eta \delta^v$: $\mathcal{L}_{\text{div}}(v+\eta\delta^v) \le \mathcal{L}_{\text{div}}(v) - \eta(1 - \frac{5\eta}{2\varepsilon_q})\|\delta^v\|_2^2 < \mathcal{L}_{\text{div}}(v)$ với mọi $0 < \eta < \frac{2\varepsilon_q}{5}$ khi $\delta^v \ne 0$. |
| **6** | `TDAN/AsymmetricLiRinzel.lean` *(Task 17)* | `TDAN_Asymmetric_LiRinzel_Invariance_and_Separation` | Chứng minh đồng thời 4 kết luận sâu không tầm thường cho quần thể tế bào hình sao dị thể (`Fin A`): (1) bất biến lồi nội tại $r_a^+ \in [0, 1]$ (không cần cắt) và hội tụ hình học/đơn điệu chính xác $r_a^{(n)} - r_{\infty,a}(c^*) = (1 - \lambda_a)^n (r_a^{(0)} - r_{\infty,a}(c^*))$ dưới CFL $\Delta t(k_{\text{inact},a} + k_{\text{rec},a}) \le 1$; (2) **trần sắc toàn cục** $r_{\text{sym}}(T_p + T_g) \le \frac{R^R}{(R+1)^{R+1}}$ và trần có ràng buộc $\alpha(1-\alpha)^R$ cho mọi $\tau > 0$ và mọi $T_p, T_g > 0$; (3) **khả đạt kiến thiết tổng quát** tồn tại tường minh $(k_{\text{inact}}, k_{\text{rec}}) > 0$ cho mọi $0 < \beta < \alpha < 1$ và mọi $T_p, T_g > 0$ đạt đồng thời $r_{\text{asym}}(T_p) \ge \alpha$ & $r_{\text{asym}}(T_p + T_g) \ge \beta$; và (4) chặn dưới bão hòa $\frac{1}{1+\rho} > 0$ (vs $0$ ở đối xứng) cùng định luật giao cắt chính xác $1 - r_\infty^{\text{asym}}(c^*) > 1 - r_\infty^{\text{sym}}(c^*) \iff c^* > 1 - 1/\rho$. |

> **Biên phạm vi trung thực (`AGENTS.md` Nguyên tắc 6):** 6 định lý Lean 4 là **chứng nhận hình thức cấp toán tử thành phần (Formal Operator Invariants)** — chưa chứng minh hội tụ toàn cục cho hệ phi tuyến đa tầng ghép nối đầy đủ trong không gian trọng số khớp $W$. Cụ thể cho 3 định lý Giai đoạn 2–3: (i) `HybridDendrite.lean` hình thức hóa `basalNMDA`/`basalNMDADeriv` trên tọa độ không thứ nguyên $u = a/\theta_{\text{eff}}$ ($\theta_{\text{eff}}=1$; chia cho mọi $\theta_{\text{eff}} > 0$ bảo toàn dấu đạo hàm và đơn điệu chặt) và điện thế thân trước chuẩn hóa chia `v_basal` cho `K_res=1, K_mono=1, α_tail=1/20, b_branch=b_soma=0` (chuẩn hóa chia 1D `EIDivisiveNorm` tăng chặt nên tách biệt ngưỡng chuyển nguyên sang `r_basal`), trên miền $\beta \in (1/4, 1)$ bao chặt miền `(0.25, 0.85]` của mã Python; (ii) `DivisiveSoftWTA.lean` chứng minh độ trơn toàn cục $5/\varepsilon_q$ và giảm chặt $\mathcal{L}_{\text{div}}$ trong **không gian điện thế thân tế bào $v \mapsto v + \eta \delta^v$** (với `apical_gain` gộp vào $\eta$), chưa chứng minh giảm đơn điệu toàn cục trong không gian trọng số khớp $W \mapsto W + \eta \Delta W$ qua nhánh gai phi tuyến, vết học và metaplasticity; (iii) `AsymmetricLiRinzel.lean` chứng minh bất biến lồi rời rạc cho quần thể dị thể `Fin A` và tách biệt trần sắc/kiến thiết tổng quát trên nghiệm liên tục cưỡng bức (`c = 1` trên `[0, T_p]`, `c = 0` trên `[T_p, T_p+T_g]`; trường hợp hệ ODE `(c, r)` ghép nối đầy đủ có đuôi SERCA được kiểm chứng bằng differential `float64` số học ở Task 13). Ngoài ra, GitHub Actions CI chạy `ruff` + `pytest` (gồm bộ kiểm tra tĩnh Lean chống định lý tầm thường `test_late_stage_lean_anti_triviality_guard`), còn biên dịch Lean 4 `lake build` được kiểm máy cục bộ qua `python scripts/verify_ci_gate.py --lean`.

---

## 6. Bản Đồ Ranh Giới Cơ Chế Thống Nhất (Tổng Hợp `ADR-001` – `ADR-008`)

Kết quả của toàn bộ **18 Stage-Gates** không tạo ra một "mô hình thần thánh thắng mọi thứ", mà **vẽ ra một bản đồ ranh giới cơ chế định lượng, bác bỏ được và có giá trị khoa học cao**:

| Chế độ động lực / Bài toán | Cơ chế TDAN tối ưu | Cơ chế bị bác bỏ / trung tính | Minh chứng thực nghiệm & Lý thuyết |
| :--- | :--- | :--- | :--- |
| **Chuyển mạch ngữ cảnh sự kiện có nhiễu dưới ngưỡng & Thưởng trễ $O(1)$ VRAM** (`B1`, `B2`, `In-Silico Knockouts`) | **Excitable Ca²⁺ (CICR + Pha trơ `r` + Cx43)** + **dCaAP + D-Serine** + **3-Factor Delayed Tag** | Linear EMA (`0.750` vs `0.972` B1; `0.752` vs `0.984` B2), Neuron-FiLM, `DenseMLP_CtxAware`, `EPropRSNN` | Định lý 1 & 2 Lean 4; 4 dự đoán phân ly kép IP₃R2-KO / Carbenoxolone / D-APV / NE chữ U ngược (`p < 0.02`, 5 seeds). |
| **Theo dõi trạng thái sinh lý liên tục nhiều giờ (`eval()` đóng băng)** (`Sleep-EDF-20`, `39` đêm, `42,307` epochs) | **2-Timescale Linear Astrocyte Memory (`dual_bank`, `0.7155`)** + **Live `eval()` Tripartite `W_mod`** + **`QuadraticDivisiveSoftWTA`** + **`TDANFusedRunner`** (`0.967–0.992 ms/step`, `dAlloc 2.17–2.38 MB / dRes 2.0–4.0 MB`) | **Cả ngưỡng CICR đối xứng (`0.6767`, `ADR-005`) LẪN Li–Rinzel bất đối xứng dị thể (`0.6784`, tương tác 2×2 `-0.0190`, Phần B Continual `0.6012` & đảo `wo_EvalCa` `0.6092`, `ADR-007`)**; tốc độ Graph-vs-Graph chậm `4.3×–11.2×` (`ADR-008`) | Đối chứng khớp trọng số chứng minh riêng `W_mod` sống lúc `eval()` thắng trên cả 3 nhân (`+0.034..+0.079`, `paired p <= 0.033`), giảm `4.71×–11.49×` `dAlloc` và `4.00×–12.00×` `dRes` so với Graph/TBPTT baselines (`ADR-005`, `ADR-007`, `ADR-008`). |
| **Phân lớp hình thái lâm sàng đa lớp cửa sổ ngắn (`10 s`, zero Backprop/softmax/CE)** (`PTB-XL 2,675`, Task 8 Micro-Lab) | **Hybrid Basal NMDA + dCaAP** + **`QuadraticDivisiveSoftWTA`** + **`Bias Metaplasticity`** | **Trụ cột 2 `Ca²⁺`/`W_mod` trung tính trên `10 s` (`ADR-004` Axis-F, `p = 0.83–0.99`)**; thuần dCaAP+MSE sụp (`0.3642` / `0.146`); Graph `C10` dừng `1.129 ms/step`, `dRes = 48 MB` (`ADR-008`) | Định lý 4 & 5 Lean 4; nhảy `+0.1370` iso-HP (`p=0.0451`) lên `0.5012` (hòa `EPropRSNN 0.5156`), đạt `91.7%` `DenseMLP_Slow`, `0.0%` dormant. |
| **Học trực tuyến dài hạn 300 chế độ không dừng** (`B4`, `Control 600 Continual`) | **MEGF10 Local Rewiring** + **3-Factor Metaplasticity + A1R Stabilization** | `DenseMLP` (`94%` dead ReLU ở B4; `0.163` ở 4 khoa PTB-XL), `TDAN_wo_MEGF10` (`drop = 14.4–16.3%`) | B4 `drop = 0.00%` (8s) / `1.28%` (5s), `dormant = 0.0%`, `p = 4.9e-4` vs `wo_MEGF10`; `PTB-XL` 4 khoa thắng `DenseMLP_Slow` (`0.324` vs `0.184`, `p = 9.3e-4`). |
| **Ghi 2-photon quần thể FOV não chuột sống (`Duss 2026`, `Rupprecht 2024`)** | **Li–Rinzel bất đối xứng dị thể** giải bài toán **trí nhớ chai đáp ứng `143 s` trong `opto_only`** (`-1.92×..-2.11× DesMAE`, `Awake B RMSE = 27.08` thấp nhất 9 mô hình) | Chưa vượt `Linear EMA / Multi-EMA` về `R²` chưa hiệu chuẩn gain chéo chuột và thua `0/4` trên `combined` (`ADR-006`) | Định lý 6 Lean 4 chứng minh trần sắc $\frac{R^R}{(R+1)^{R+1}}$ vs kiến thiết tổng quát; giữ trung thực cấp **L2** (`ADR-001`, `ADR-003`, `ADR-006`). |

---

## 7. Vòng Phản Biện Đối Kháng Chuẩn *Nature* (Cập Nhật Sau Toàn Bộ 3 Giai Đoạn — 18/18 Gates)

1. **Câu hỏi 1 — *"Sau toàn bộ 3 Giai đoạn, liệu đây có phải chỉ là MLP/Fast Weights/EMA đội lốt sinh học không?"***
   - **Trả lời dựa trên bằng chứng:** **Không.** (i) **6 định lý Lean 4 kiểm máy (`6630 jobs`, `0 sorry / 0 axiom`)** khóa chặt các tính chất không tồn tại trong MLP/MoE/softmax: 1 nhánh dCaAP 3 tham số tuân Luật Dale giải XOR & tự đảo `XOR → OR` bằng D-serine lúc `eval()`; nhánh lai Basal NMDA vừa đơn điệu chặt vừa siêu tuyến tính hợp tác trên $(0, \sqrt{(4\beta-1)/9})$ mà vẫn giữ giải XOR; `QuadraticDivisiveSoftWTA` nằm chặt trong $\Delta_C^{\circ}$ với hạ bậc đạo hàm cấp 2 toàn cục $5/\varepsilon_q$ hoàn toàn không dùng `exp`/`softmax`/`cross_entropy`; và `AsymmetricLiRinzel.lean` chứng minh trần sắc $\frac{R^R}{(R+1)^{R+1}}$ của pha trơ đối xứng vs khả đạt kiến thiết tổng quát của Li–Rinzel bất đối xứng. (ii) Toàn bộ gói lõi `src/tdan/` bị khóa cứng bằng AST ML Blacklist (0 `AdamW`, 0 `ReLU`, 0 `LayerNorm`, 0 `.backward()`, 0 `softmax`). (iii) Trên dữ liệu ngủ thật `Sleep-EDF-20`, thí nghiệm khớp trọng số không nhiễu (Task 15) xác nhận chính điều biến khớp ba bên `W_mod` sống lúc `eval()` tạo bước nhảy có ý nghĩa thống kê trên **cả 3 nhân tế bào hình sao** (`+0.0338` đến `+0.0794` Macro-F1, `paired p <= 0.0327`), đồng thời báo cáo thẳng thắn ranh giới khi nào `ExcitableCa` bị `2-timescale EMA` đánh bại (`ADR-005`, `ADR-007`).
2. **Câu hỏi 2 — *"Các baseline ở cả 3 Giai đoạn có bị làm yếu (strawman) để TDAN đẹp số không?"***
   - **Trả lời thẳng:** **Tuyệt đối không — ngược lại, chính việc nâng chuẩn baseline đã dẫn tới 8 bản ghi bác bỏ trung thực (`ADR-001`–`ADR-008`).** Ở Task 9 & Task 14, đối thủ tuyến tính đa ngăn (`Multi-Timescale Linear EMA Bank`, `Heterogeneous Static-LN`, `Heterogeneous wo_Refractory`) cùng `Linear EMA` được cấp ngang ngân sách lưới (`12` cấu hình/mô hình) và `Linear EMA` vẫn dẫn `R²` trên FOV thật (`ADR-006`). Ở Task 10, `EPropRSNN` được quét tới đỉnh `lr=0.08` (`0.5156`), bổ sung `SmallGRU_3e3` (`0.5432`) và `DenseMLP_Slow` (`0.5463`). Ở Task 11 & Task 15, chúng tôi bổ sung `SmallGRU_T128_4e3 (0.7388)`, `FastWeightsFiLM (lr=2e-3 -> 0.7240)`, và `5-Scale Linear EMA (0.6955)` với ngân sách val `6:6:6` không rò rỉ test (`ADR-007`). Ở Task 16, `DenseMLP` và `EPropRSNN` được chạy **cùng CUDA Graph trên chung `shared_capture_stream`** (báo cáo công bằng Graph-vs-Graph `4.3×–11.2×` và cả `dAlloc`/`dRes`, `ADR-008`).
3. **Câu hỏi 3 — *"Tại sao cả `Symmetric` lẫn `Asymmetric Hetero ExcitableCa` vẫn thua `2-timescale Linear EMA` trên `Sleep-EDF-20`, và điều đó có đánh sập luận điểm sinh học không?"***
   - **Trả lời trung thực:** Không đánh sập luận điểm — mà **chốt ranh giới cơ chế sinh học định lượng rõ ràng sau khi đã thực sự thử nghiệm nâng cấp Li–Rinzel bất đối xứng ở Giai đoạn 3**: (a) **Động lực bất đối xứng Li–Rinzel** thực sự giải quyết dứt điểm bài toán **trí nhớ chai đáp ứng `143 s` trong chế độ xung thưa `opto_only`** trên dữ liệu 2-photon thật (*Duss 2026*, cắt **`1.92×–2.11×` `DesMAE`** trước cả 8 đối thủ, `Awake B RMSE = 27.08` thấp nhất 9 mô hình, `ADR-006`) và bảo toàn thắng lợi ở miền xung sự kiện rời rạc (`B1`, `B2`, 4 knockouts); (b) ngược lại, trên **dòng sinh lý liên tục nhiều giờ `Sleep-EDF-20` (`ADR-007`)**, chính cấu trúc **khớp ba bên `W_mod` sống lúc `eval()` + `QuadraticDivisiveSoftWTA` + học cục bộ 3 nhân tố** mới là trụ cột tạo năng lực (`+0.034..+0.079` lúc `eval()`, `dAlloc = 2.17–2.38 MB` / `dRes = 2.0–4.0 MB` tiết kiệm `4.71×–11.49×` `dAlloc` và `4.00×–12.00×` `dRes` so với Graph/TBPTT baselines), trong khi tích phân tuyến tính 2 thang (`2-Scale EMA = 0.7155`) phù hợp hơn ngưỡng CICR sắc cho các pha chuyển tiếp biên độ yếu (`N1`/`REM`).
4. **Câu hỏi 4 — *"Dự án sau toàn bộ 3 Giai đoạn (18/18 Gates, 6 Định lý Lean 4, `ADR-001`–`ADR-008`) đang đứng ở đâu về mức độ sẵn sàng nộp tạp chí?"***
   - **Đánh giá trung thực:**
     - **Điểm mạnh cốt lõi đã đạt chuẩn công bố cao:** (1) Chuỗi bằng chứng khép kín hiếm có từ **6 định lý Lean 4 (`6630 jobs`, `0 sorry / 0 axiom`)** → **AST-enforced zero-Backprop/zero-AdamW/zero-softmax PyTorch+CUDA + Static-Buffer CUDA Graph (`TDANFusedRunner`, `10.90×–11.30×` trên Sleep-EDF với `dAlloc = 2.17–2.38 MB / dRes = 2.0–4.0 MB`, `F1_diff = 0.000000`)** → **4 dự đoán phân ly kép dược lý *in-silico*** → **3 bộ dữ liệu thực độc lập (`Duss 2026`, `PTB-XL 2,675`, `Sleep-EDF-20 42,307 epochs`)** với chuẩn mực chống rò rỉ bệnh nhân, chống tautology, và minh bạch 100% kết quả bác bỏ (`ADR-001`–`ADR-008`). (2) Vẽ ra **bản đồ ranh giới cơ chế sắc nét**: (a) CICR + Li–Rinzel bất đối xứng thắng tuyệt đối ở miền xung thưa, lọc nhiễu ngưỡng và chai đáp ứng `143 s` (`B1–B2` & `Duss 2026 opto_only DesMAE` cắt `1.92×–2.11×`); (b) trên luồng lâm sàng liên tục nhiều giờ (`Sleep-EDF-20`), **chính khớp ba bên `W_mod` sống lúc `eval()` + `QuadraticDivisiveSoftWTA` + học cục bộ 3 nhân tố** là trụ cột tạo năng lực (`+0.034..+0.079` lúc `eval()`, `dAlloc = 2.17–2.38 MB` / `dRes = 2.0–4.0 MB` thấp hơn `4.71×–11.49×` `dAlloc` và `4.00×–12.00×` `dRes` so với mọi đối thủ Graph & TBPTT), còn bộ tích hợp tuyến tính đa thang `2-Scale EMA (0.7155)` thắng ngưỡng CICR sắc.
     - **Ba rào cản trung thực cần định vị rõ trong bản thảo:** (1) Chưa đạt `L1` toàn diện trên `Duss 2026` (`R²` và `combined` vẫn dưới `Linear EMA`, `ADR-006`) và `Asymmetric Hetero` không đảo ngược được `2-Scale EMA` trên `Sleep-EDF-20` (`ADR-007`); (2) Ở cấp **Graph-vs-Graph**, `TDAN_Graph` vẫn chậm hơn `4.3×–11.2×` so với `EPropRSNN_Graph`/`DenseMLP_Graph` do thiếu nhân Triton/CUDA tùy biến trên Windows (`ADR-008`); (3) Quy mô tham số dừng ở `10k–18k`.
     - **Định vị tạp chí thực tế & mạnh nhất:** Với khung lập luận **Mechanistic Boundary Mapping + Formal Lean 4 Operator Certification (6 định lý) + Zero-Backprop $O(1)$-VRAM Tripartite Clinical Streaming + Falsifiable *In-Silico* Pharmacology**, dự án đã **sẵn sàng viết bản thảo hoàn chỉnh** hướng tới ***PLOS Computational Biology*, *eLife* (Computational & Systems Biology), *Nature Communications* (framing Computational Neuroscience / Mechanistic Boundary & Formal Verification), *Nature Machine Intelligence* (Bio-Inspired / Neuromorphic track), hoặc *PNAS* (Applied Mathematics / Neuroscience)** — với yêu cầu tuyệt đối giữ trung thực `ADR-001`–`ADR-008` và không phóng đại vượt ranh giới đã kiểm chứng.
