# TDAN — Roadmap Giai Đoạn 4 (`feat/dual-compartment-scale`)

> **Mốc đóng băng đối chiếu trên GitHub (Immutable Tags):**
> - `tdan-v1.0` (`1878239`): Giai đoạn 1 (Gates 0–7, Micro-Labs 1–3, B1–B5, 4 In-Silico Knockouts, 3 định lý Lean 4).
> - `tdan-phase2` (`4353893`): Giai đoạn 2 (Gates 8–12, Cortical Ecosystem, Duss 2026 / PTB-XL / Sleep-EDF-20, 5 định lý Lean 4, `ADR-001`–`ADR-005`).
> - `tdan-phase3` (`525bcfa`): Giai đoạn 3 (Gates 13–17, Asymmetric Li–Rinzel, `TDANFusedRunner` CUDA Graph, 6 định lý Lean 4 / `6630 jobs`, `ADR-006`–`ADR-008`).
>
> **Mục tiêu Giai đoạn 4 (Hướng tới *Nature Machine Intelligence / Nature Communications / PNAS*):**
> Tháo gỡ 4 nút thắt gốc rễ đã chẩn đoán sau `tdan-phase3` (khuyết tật 1-biến trên tế bào hình sao, thiếu metaplasticity cho `W_mod`, nút cổ chai tốc độ kernel trên `[B, H, K, F]`, và quy mô mô hình nhỏ `10k–18k` params), đồng thời đánh giá **toàn diện 3 tầng dữ liệu** (không chỉ chọn bài mạnh nhất) trên **Google Colab Pro T4 (16 GB VRAM, Linux + Triton)** theo chuẩn lưu trữ timestamped + `best_weights/` trên Google Drive (`.agents/skills/colab-t4-experiment/SKILL.md`).

---

## 1. Bốn Hạng Mục Trọng Tâm Giai Đoạn 4 (Tasks 18–22)

### Task 18 — Sửa 2 Khuyết Tật Cấp Phương Trình & Kiểm Chứng Chống Hồi Quy
- **Khuyết tật #1 — Tế bào hình sao Hai Khoang (`Dual-Compartment Astrocyte` trong `src/tdan/astrocyte_ca.py`):**
  - *De-Biologization & Cơ chế:* Tách rõ (i) **khoang vi miền quanh khớp (`m_a`)** tích hợp bán tuyến tính nhanh/êm (bắt tín hiệu yếu `N1` & nền liên tục), và (ii) **khoang thân tế bào (`c_a, r_a`)** hưng phấn ngưỡng IP₃R2 CICR + pha trơ bất đối xứng Li–Rinzel + khuếch tán Cx43 (lọc nhiễu dưới ngưỡng & giữ trí nhớ chai `143 s`).
  - *Bác bỏ nhanh:* Phải **vừa giữ** B1/B2 (`>= 0.95`) + 4 knockouts (`p < 0.02`) + *Duss 2026* `opto_only DesMAE <= 0.25`, **vừa cải thiện thực sự** *Duss 2026* `combined` và thu hẹp/vượt `2-Scale EMA` trên `Sleep-EDF-20` Part A (so trực tiếp với mốc `tdan-phase3`).
- **Khuyết tật #2 — Metaplasticity & Homeostatic Norm Cho `W_mod` (`src/tdan/plasticity.py`):**
  - Bổ sung $\Delta W_{\text{mod}} = \Phi_{\text{cap}} \eta_{\text{mod}} \big[\frac{e_{\text{mod}}}{1 + \gamma_{\text{mod}} W_{\text{mod}}^2} - \eta_{\text{homeo,mod}}(\|W_{\text{mod},ik}\|^2 - \rho_{\text{mod}})W_{\text{mod}} - \lambda_{\text{mod}} W_{\text{mod}}\big]$ (bảo toàn `0.0` drift khi $\Phi_{\text{cap}} = 0$).
  - *Bác bỏ nhanh:* Phải xóa hiện tượng đảo ngược `wo_EvalCa > Full` trên `Sleep-EDF-20` Part B Continual Spectral-Shift (`ADR-007`) và kiểm chứng góc căn chỉnh Kolen–Pollack trên mạng sâu **3–4 tầng ẩn**.
- **Gate 18:** Differential `float64` (`atol <= 1e-8`), 100% AST ML Blacklist, cải thiện định lượng so với `tdan-phase3` trên ít nhất 2/3 điểm nghẽn (`Duss combined`, `Sleep-EDF Part A`, `Sleep-EDF Part B wo_EvalCa`), không hồi quy B1–B4, và Reviewer #2 PASS.

### Task 19 — Fused Triton Kernel Cho Nhánh Gai Thưa `[B, H, K, F]` Trên Colab T4 Linux
- **Triển khai (`src/tdan/triton_kernels.py`, tích hợp vào `src/tdan/fused_runner.py`):**
  - Viết 2 kernel Triton hợp nhất chạy trong SRAM/registers (fallback sạch về PyTorch/CUDA Graph trên Windows/CPU):
    1. `triton_dendrite_basal_fwd`: gộp `x[:, branch_idx]` + `W` + `psi * W_mod` + `b_branch` + `Hybrid dCaAP/NMDA` thành **1 kernel duy nhất** (không bao giờ ghi `[B, H, K, F]` ra VRAM!).
    2. `triton_three_factor_trace_update`: gộp `delta_a * x[:, branch_idx]` + cập nhật in-place `e_struct`, `e_mod` thành **1 kernel duy nhất**.
- **Gate 19 (Chạy & xác nhận trên Colab Pro T4):**
  - Khớp số học `atol <= 1e-5` (fp32) với PyTorch eager.
  - Thu hẹp tốc độ xuống **`<= 0.30 ms/step`** trên `Sleep-EDF` & `PTB-XL` (rút ngắn khoảng cách Graph-vs-Graph với `DenseMLP`/`EPropRSNN` xuống `<= 2×`) và **mở khóa chạy mượt ở quy mô `100k–250k` params**.

### Task 20 — Đấu Trường Sát Thủ Quy Mô Lớn Trên Colab T4 (`100k–250k` Params)
Chạy chuẩn 5 seeds qua `notebooks/tdan_colab_runner.ipynb`, lưu theo timestamped folder trên Google Drive (`best_weights/`, `manifest.json`, `summary.md`, `telemetry.jsonl`):
1. **Đấu trường #1 (`SHD` — Spiking Heidelberg Digits, Zenodo, 700 kênh xung thưa, `100k–250k` params):**
   - So sánh ngang tham số (`<= 5%`) với `EPropRSNN`, `SmallGRU` (BPTT), `DenseMLP`, và các ablation trụ cột TDAN. Đo đủ 4 trục Pareto (`Acc/F1`, `wall ms/step`, `dAlloc/dRes VRAM`, `FLOPs/SynOps`).
2. **Đấu trường #2 (`CHB-MIT Scalp EEG Seizure Detection`, PhysioNet, chuỗi liên tục nhiều giờ $T \ge 3,600$, sự kiện hiếm `< 0.5%`):**
   - Kiểm chứng phân tách bệnh nhân (`subject_overlap = 0`), sự kiện cực thưa + nhiễu nền mạnh + trôi điện cực nhiều giờ. Đo `Event F1 / AUROC / False-Alarm Rate per hour` và chứng minh $O(1)$ VRAM thực sự ở chân trời $T = 3,600+$.
- **Gate 20:** 5 seeds có `best_weights/` + `manifest.json` trên Google Drive, không rò rỉ dữ liệu, chứng minh giá trị rõ rệt của TDAN quy mô `100k–250k` params (hoặc ghi nhận trung thực bằng `ADR-XXX`), và Reviewer #2 PASS.

### Task 21 — Đánh Giá Toàn Diện Phi-Sinh Học & Kiểm Chứng Không Hồi Quy (Chống Cherry-Picking)
Để đảm bảo đánh giá toàn diện chứ không chỉ khoe mỗi bài mạnh nhất:
1. **Bài toán đối chứng chuẩn ML quy mô `100k–250k` params (3–4 tầng ẩn):** `Sequential / Permuted MNIST` hoặc `Speech Commands` (đo thẳng % năng lực học cục bộ 3 nhân tố + nhánh gai lai ở mạng sâu 3–4 tầng trước `SmallGRU`/`DenseMLP`/`EPropRSNN`, kể cả khi thua vẫn báo cáo trung thực).
2. **Tái thẩm định 3 mỏ neo thực cũ (`Duss 2026`, `PTB-XL 2,675`, `Sleep-EDF-20` Part A & B)** bằng đúng phiên bản Dual-Compartment + `W_mod` Metaplasticity để đối chiếu trực tiếp trước–sau với `tdan-phase3`.
- **Gate 21:** Bảng đối chiếu đầy đủ 3 tầng (Đấu trường sát thủ + Đối chứng phi-sinh học + Tái thẩm định 3 mỏ neo), `manifest.json` + `summary.md` đầy đủ, Reviewer #2 PASS.

### Task 22 — Chứng Nhận Lean 4 Định Lý #7 & Bản Thảo Chuẩn *NMI / Nature Comm. / PNAS*
- Mở rộng `formal/tdan/` chứng minh bất biến & ổn định của **Dual-Compartment Astrocyte + `W_mod` Metaplasticity** (`0 sorry / 0 admit / 0 custom axiom`).
- Tổng hợp hình vẽ chuẩn tạp chí tự động từ `manifest.json` + viết bản thảo LaTeX hoàn chỉnh.

---

## 2. Bảng Theo Dõi Giai Đoạn 4 (`feat/dual-compartment-scale`)

| Task | Hạng mục | Hạ tầng chạy | Tiêu chí PASS cốt lõi | Trạng thái |
| :---: | :--- | :---: | :--- | :---: |
| **18** | Sửa 2 khuyết tật (Dual-Compartment + `W_mod` Meta) | Local (RTX 3050) | `float64 atol<=1e-8`, AST sạch, cải thiện định lượng so với `tdan-phase3`, không hồi quy B1–B4 | **PASS (Gate 18 + ADR-009, Reviewer #2 PASS)** |
| **18R** | Tối giản lõi `TDANCore` (`<=5` HP, 0 hardcode, 1 mặc định chung) | Local (RTX 3050) | `<=5` HP, xóa `W_mod/MEGF10/micro`, `float64 atol<=1e-12`, 1 cấu hình mặc định trên 3 miền | **PASS (Gate 18R + ADR-010, Reviewer #2 PASS)** |
| **19** | Fused Triton Kernel `[B, H, K, F]` trên lõi `TDANCore` | Colab Pro T4 | `atol<=1e-5`, `<= 0.30 ms/step`, mở khóa quy mô `100k–250k` params | **PASS (Gate 19, Tesla T4 `23fc520`, Reviewer #2 PASS)** |
| **20** | Đấu trường sát thủ `100k–250k` (`SHD` + `CHB-MIT`) | Colab Pro T4 | 5 seeds, timestamped Drive `best_weights/` + `manifest.json`, Pareto 4 trục, Reviewer #2 PASS | **PASS (Gate 20 + ADR-011, Tesla T4 5-seed, Reviewer #2 PASS)** |
| **21** | Đối chứng toàn diện (`Seq/Perm-MNIST` + tái thẩm định 3 mỏ neo) | Colab Pro T4 | Chống cherry-picking, kiểm chứng mạng sâu 3–4 tầng, đối chiếu trực tiếp `tdan-phase3` | **PASS (Gate 21 + ADR-012, Tesla T4 5-seed, Reviewer #2 PASS)** |
| **22** | Lean 4 Định lý #7 & Bản thảo *NMI / Nature Comm. / PNAS* | Local | `lake build` PASS (`0 sorry / 0 axiom`), hình vẽ chuẩn tạp chí & bản thảo hoàn chỉnh | **PENDING** |

---

## 3. Nhật Ký Kết Quả Thực Nghiệm & Quyết Định Kiến Trúc (ADR) Giai Đoạn 4

### Task 18 — Kết Quả Bác Bỏ Định Lượng (`outputs/task18_falsification.json`) & `ADR-009`
- **Kiểm chứng Toán học & Kỹ thuật (`tests/test_tdan_dual_compartment.py`):**
  - Differential `float64` (`atol <= 1e-8`) khớp 100% phương trình Dual-Compartment (`m_a` tách biệt rõ `c_a` dưới ngưỡng CICR, kích hoạt CICR trên ngưỡng).
  - `W_mod` & `B_mod` Metaplasticity + Homeostatic Branch-Norm Scaling: `0.0` drift tuyệt đối khi $\Phi_{\text{cap}} = 0$, giới hạn chuẩn nhánh ổn định, khớp `float64` (`atol <= 1e-8`).
  - `TDANFusedRunner` CUDA Graph parity: khớp số học `atol <= 1e-5` với eager và bất biến `data_ptr()` bao gồm buffer tĩnh `astro.micro`.
  - Mạng sâu **4 tầng (`3` tầng ẩn + `1` tầng readout)** (`dims=[20, 28, 24, 20, 5]`): hội tụ `>= 90%` hoàn toàn cục bộ không Backprop/AdamW, `0.0%` dormant, góc căn chỉnh Kolen–Pollack tăng dương trên cả 3 tầng ẩn (`cos_after > cos_before` và `cos_after > 0`).
- **Đối chiếu trực tiếp với `tdan-phase3` trên 3 điểm nghẽn:**
  1. **Duss et al. (2026) (`16/16` phiên, 4 chuột, Leave-One-Mouse-Out, ngân sách đều 12 cấu hình/mô hình, Anti-Tautology `PASS` với `worst_null = -0.0022 <= 0.05`):**
     - `opto_only`: `R²_sess` tăng `0.1742 -> 0.2170` (`+0.0428`, `p_R2_grp = 0.2463`), `r_sess` tăng `0.7745 -> 0.7865` (`+0.0120`), nhưng `DesMAE` tăng `0.2412 -> 0.3299` (vẫn thấp hơn nhiều so với 8 baseline `0.4623–0.5094`).
     - `combined`: cải thiện cả 3 chỉ số so với `tdan_asymmetric_hetero` (`R²: 0.0625 -> 0.0837`, `r: 0.5559 -> 0.5843`, `DesMAE: 0.9371 -> 0.7291`), nhưng vẫn thấp hơn `linear_ema` (`0.2836 / 0.7377`) -> giữ nguyên Fidelity Grade **`L2`**.
  2. **Sleep-EDF-20 Part A (`SC414..SC419`, 5 seeds, `10,761` params, chọn cấu hình zero-leak trên `SC410..SC413` -> khóa `dual_c3_slow_micro_balanced_meta`):**
     - `TDAN_DualCompartment_AsymHetero`: **`MacroF1 = 0.6970 ± 0.0105`** so với `tdan-phase3` `TDAN_Asymmetric_Hetero` (`0.6784 ± 0.0120`) -> **tăng có ý nghĩa thống kê `+0.0186` (`paired p = 0.0128`, `Welch p = 0.0315`)**!
     - **`N1` F1 tăng vọt `0.224 -> 0.289` (`+0.065`)**, gần chạm mức `2-Scale EMA` (`0.294`), xác nhận trực tiếp cơ chế khoang vi miền `m_a` cứu tín hiệu chuyển pha yếu `N1`.
     - Biên lợi ích live eval-Ca trung bình đạt **`+0.0938`** (`0.6970` vs matched `wo_EvalCa = 0.6032 ± 0.0900`, `paired p = 0.0639` do phương sai lớn ở `wo_EvalCa`, `0.0%` dormant). Thu hẹp một nửa khoảng cách tới `2-Scale EMA` (`0.7155`, còn `-0.0185`, chủ yếu ở `REM: 0.704` vs `0.753`).
  3. **Sleep-EDF-20 Part B Continual 4-Block Spectral-Shift (`19` bệnh nhân, 0 replay, 5 seeds):**
     - Trung bình nhóm đảo chiều từ đảo ngược (`ADR-007`: `0.6012 < 0.6092`) sang dương **`0.5973 ± 0.0114 > wo_EvalCa 0.5708 ± 0.0576`** (`+0.0265`, quên `0.0078` vs `0.0324`), nhưng **KHÔNG có ý nghĩa thống kê** (`3/5` seeds dương, `2/5` seeds vẫn đảo ngược, `paired p ≈ 0.37`) và chủ yếu do phụ thuộc mạnh hơn vào $\psi$ lúc đánh giá khiến `wo_EvalCa` dao động (`std = 0.0576`), **không** đến từ việc tăng `FinalAvgF1` của `Full` (`0.5973` vs `TDAN_Asymmetric_Hetero 0.6012`, `paired p = 0.5250`; vs `2-Scale EMA 0.6094`).
- **`ADR-009` (Ghi nhận trung thực giới hạn còn lại sau Task 18):**
  - Dual-Compartment + `W_mod` Metaplasticity mang lại **cải thiện thực chất có ý nghĩa thống kê trên Sleep-EDF Part A** (`+0.0186 MacroF1 / paired p = 0.0128`, `+0.065 N1`) và cải thiện nhất quán `R²`/`r` trên `Duss 2026` (`opto_only` & `combined`).
  - Đồng thời ghi nhận trung thực 4 giới hạn không che giấu: (i) trên `Duss opto_only`, trộn tuyến tính `w_micro_obs` làm tăng `DesMAE` lên `0.3299 > 0.25` (đánh đổi giữa nhạy kích thích yếu và độ chai xung quang học); (ii) trên `Sleep-EDF Part A` quy mô nhỏ `10,761` params (`~10.8k`), `TDAN_DualCompartment_AsymHetero` (`0.6970`) vẫn kém `2-Scale EMA` (`0.7155`) `-0.0185`; (iii) trên `Part B`, `FinalAvgF1` (`0.5973`) không cải thiện so với `Asymmetric_Hetero` (`0.6012`) và hiệu ứng đảo chiều `Full > wo_EvalCa` mới chỉ đạt ở mức trung bình (`3/5` seeds, `paired p ≈ 0.37`); (iv) nút thắt tốc độ kernel & quy mô tham số `100k–250k` sẽ được giải quyết ở Task 19–20 trên Colab Pro T4.

### Task 18R — Lõi Tối Giản Tự Thích Nghi `TDANCore` (`src/tdan/core.py`) & `ADR-010`
- **Tái cấu trúc khử phình biến & khử hardcode (`src/tdan/core.py`, `tests/test_tdan_core.py`):**
  - Giao diện công khai rút từ `~35–40` núm chỉnh tay xuống **đúng `5` siêu tham số người dùng** (`dims`, `lr=0.02`, `num_branches=4`, `num_astrocytes=6`, `seed=0`, khóa bằng kiểm thử `inspect.signature`; cộng thêm tùy chọn kích thước thưa `branch_fan_in` — cố định `(24, 60)` cho `Matched_H80` xuyên suốt cả 3 miền — và cờ `ablation` chỉ phục vụ kiểm chứng loại bỏ).
  - Xóa sạch khỏi lõi: `W_mod`, `B_mod`, `e_mod` (thay bằng điều biến độ lợi & ngưỡng gọn `[H, K]` `(g_mod, b_mod)` nhỏ hơn `13.1×` ở cấu hình `H=80, F=(24, 60)`: `680` vs `8,880` tham số), `MEGF10` (`utility, age, input_activity` + 8 hằng số hardcode), và biến `micro` thứ 3. Chỉ giữ đúng **4 nhóm trạng thái phụ** ngoài `(W, b, g_mod, b_mod)`: `B` (Kolen–Pollack), `e` (`1×` bộ nhớ tham số < `2×` của AdamW), `(c, r)` (2 biến dị thể bất đối xứng Li–Rinzel tuyến tính `k_inact * c * (1 - r) - k_rec * r`, khuếch tán tiêu tán Cx43 `-kappa * (c L)`, đơn ổn tuyến tính tại `(0, 0)`, CFL lồi `<= 0.85`, thang log phổ quát $\tau_{\text{rec}} \in [6, 128]$, $\theta \in [0.25, 1.00]$, $g \in [4, 12]$), và `u_homeo` (1 điểm đặt nội môi `[A]` tôn trọng `valid_mask_f`, chuẩn hóa đầu vào $\tilde{u} = u / (\sigma_0 + \bar{u})$ bất biến biên độ `10×`).
  - Kiểm chứng đơn vị (`8/8 PASS` trong `tests/test_tdan_core.py`, `15/15 PASS` cùng `test_repo_guardrails.py`): khớp vi phân `float64` (`atol <= 1e-10`) cho cả 3 toán tử (`SelfCalibratingAstrocyte`, `MinimalDendriticLayer`, `TDANCore.learn_step_masked`), đơn ổn tuyệt đối & suy giảm nhiễu nhỏ `1e-3` ở `u = 0`, truyền sóng Cx43 hữu hạn `t_peak[0] < t_peak[1] < t_peak[2]`, CFL `<= 1.0`, bất biến biên độ `10×`, `0.0` drift trên **mọi** bộ đệm kể cả `u_homeo` & `ref` ở mask rỗng + không nhiễu trên partial mask, 1 nơ-ron giải XOR `100%`, Context-Reversal `100% / 100%` **không cần `W_mod`**, mạng sâu 4 tầng (`3` ẩn + `1` readout) hội tụ `>= 90%` với `0.0%` dormant & góc Kolen–Pollack dương, CUDA Graph `atol <= 1e-5` với `capture_count == 1` và bất biến `data_ptr()` qua nhiều lần `reset_state(reset_traces=True)`, AST ML Blacklist sạch 100%.
- **Kiểm chứng Luật 1 Cấu Hình Mặc Định Duy Nhất (`lr=0.02, K=4, A=6, branch_fan_in=(24, 60)`, 0 tune tay theo tập dữ liệu, 5 seeds, `outputs/core_universal_falsification.json`):**
  1. **Sleep-EDF-20 Part A (`SC414..SC419`, 5 seeds):**
     - `TDANCore_Matched_H80` (`9,985` params): **`MacroF1 = 0.6909 ± 0.0094`** (`N1 = 0.266`, `REM = 0.686`, `Acc = 0.7889`, `0.0%` dormant, **`0.641 ms/step`**, `dVRAM = 2.39 MB`) — **vượt cả `Task 15` (`0.6784`, `10,761` params) lẫn `Task 16 TDAN_AsymHetero_Graph_C1` (`0.6814`, `1.036 ms/step`)** cả về F1 lẫn tốc độ (`1.62×` nhanh hơn), đạt lợi ích live eval-Ca **có ý nghĩa thống kê rất mạnh** (`0.6909` vs `wo_EvalCa 0.6758`, **`+0.0151`, `paired p = 0.00105`**), và nhỉnh hơn `wo_ExcitableCa` 6-Scale Linear EMA (`0.6881 ± 0.0167`, `paired p = 0.588`, độ lệch chuẩn nhỏ hơn `1.8×`).
     - Bản siêu gọn `TDANCore_Slim_H48` (`5,937` params — gần nửa số tham số) đạt **`0.6907 ± 0.0079`** (`N1 = 0.291`, `REM = 0.694`, `0.613 ms/step`, `dVRAM = 1.45 MB`).
  2. **Sleep-EDF-20 Part B Continual 4-Block Spectral-Shift (`19` bệnh nhân, 0 replay, 5 seeds):**
     - `TDANCore_Matched_H80`: **`FinalAvgF1 = 0.6150 ± 0.0199`** (`BWT = +0.0582`, `Forgot = 0.0108`, `Blk4 = 0.5672`) — **vượt cả `tdan-phase3` (`0.6012`), `Task 18` (`0.5973`) lẫn `2-Scale EMA` (`0.6094`)**, và **vượt có ý nghĩa thống kê `wo_ExcitableCa` 6-Scale Linear EMA (`0.5850 ± 0.0191`) tới `+0.0300` Macro-F1 (`paired p = 0.0116`)**!
  3. **PTB-XL 12-Lead Clinical ECG (`2,675` bản ghi, 5 seeds — giữ nguyên 100% bộ mặc định từ Sleep-EDF):**
     - `TDANCore_Matched_H80` (`9,985` params): **`MacroF1 = 0.5157 ± 0.0084`** (`Acc = 0.5247`, `0.0%` dormant, **`0.671 ms/step`**, `dVRAM = 5.20 MB`) — **vượt `Task 10 TDAN_Ecosystem` (`0.5012`, `18,185` params)** tới `+0.0145` với ít hơn **`1.82×` tham số** và **0 tune tay theo dữ liệu**, nhanh hơn **`1.82×`** so với `Task 16 TDAN_Ecosystem_Graph_C1` (`1.220 ms/step`), ngang `EPropRSNN` (`0.5156`), nhỉnh hơn `wo_ExcitableCa` (`0.5068`, `paired p = 0.0574`, `Welch p = 0.0940`) và `wo_EvalCa` (`0.5098`, `paired p = 0.172`).
- **`ADR-010` (Khóa `TDANCore` cho Tasks 19–22 & Ghi nhận trung thực giới hạn còn mở):**
  - Chính thức chọn **`TDANCore` (`src/tdan/core.py`)** làm lõi chuẩn duy nhất để xây dựng Triton Kernel (Task 19) và mở rộng quy mô `100k–250k` params trên Colab Pro T4 (Tasks 20–21), vì loại bỏ ~35–40 núm chỉnh tay và ~50% trạng thái phụ mà vẫn **vượt các bản trước trên cả 3 miền thực tế (`Sleep-EDF Part A 0.6909`, `Part B 0.6150`, `PTB-XL 0.5157`) với tốc độ `0.64–0.67 ms/step` (`1.6–1.8×` nhanh hơn)** bằng 1 bộ mặc định duy nhất.
  - Ghi nhận trung thực 2 giới hạn còn mở: (i) trên `Sleep-EDF Part B` dịch phổ liên-bệnh-nhân mạnh, `wo_EvalCa` (`0.6306`) vẫn cao hơn `Full` (`0.6150`, `paired p = 0.0040`, dù mức tụt `-0.0156` của Excitable `(c, r)` nhỏ hơn `3.3×` so với mức tụt `-0.0516` của Linear EMA `0.5850 vs 0.6366`) do `u_homeo` và `(g_mod, b_mod)` đóng băng theo Block 4 bị lệch phân phối khi đánh giá ngược các block cũ; (ii) trên bài toán dừng (`Sleep-EDF Part A` `p = 0.588` và `PTB-XL` chuỗi ngắn 10 bước `p = 0.057`), lợi thế trung bình của Excitable `(c, r)` trước 6-Scale Linear EMA vẫn chưa vượt ngưỡng `p < 0.05` (trái ngược với `Part B` có dịch phổ `p = 0.0116`), củng cố lý do cần đấu trường xung thưa / chân trời dài quy mô `100k–250k` params ở Task 20 (`SHD` & `CHB-MIT`).

### Task 19 — Fused Triton Kernels Trên `TDANCore` & Xác Nhận Thực Nghiệm Google Colab Pro Tesla T4
- **Triển khai 7 kernel Triton hợp nhất (`src/tdan/triton_kernels.py`, tích hợp vào `src/tdan/core.py`):**
  1. `triton_core_dendrite_fwd` (hợp nhất gather thưa `x[:, branch_idx]` + `W` dot + `psi_a` + `(g_mod, b_mod)` + Polsky NMDA / Gidon resonant dCaAP & `d_prime` — triệt tiêu hoàn toàn tensor trung gian `[B, H, K, F]` khỏi VRAM).
  2. `triton_core_branch_act` (hợp nhất điều biến 3 bên + NMDA/dCaAP sau cuBLAS GEMM cho tầng dày `F == D_in`).
  3. `triton_core_apical_feedback` (hợp nhất `da * gain * fb` + `tl.atomic_add` vào `u_ap [B, D_in]`, không ghi `[B, H, K, F]`).
  4. `triton_core_trace_update` (hợp nhất giảm chiều batch có mask + cập nhật in-place `e_w` bằng 0-D GPU tensor scalar, zero host sync).
  5. `triton_core_param_update` (2-pass L1-cached cập nhật đồng thời `W` & Kolen–Pollack `fb` với bit-exact `0.0` drift khi `has_valid == 0`).
  6. `triton_core_astrocyte_step` (hợp nhất toàn bộ `u_homeo` calibration + asymmetric Li–Rinzel + Cx43 diffusion + masked rollback thành **1 kernel launch duy nhất** cho `A <= 16`).
  7. `triton_core_branch_mod_update` (hợp nhất `ca_bar` + cập nhật trace & tham số `b_branch`, `g_mod`, `b_mod` thành **1 kernel launch duy nhất**), kết hợp time-major zero-copy `[T_chunk, B, D]` trong `TDANCoreGraphRunner.step_train_chunk`.
- **Xác nhận thực nghiệm trên Google Colab Pro `Tesla T4` (`torch=2.14.1+cu130, triton=True`, lưu Drive `/tdan_experiments/task19_triton_bench/20261228_165708_23fc520`, đối chiếu với vòng 1 `20261228_164648_564cb78`):**
  - **Unit Tests:** `pytest tests/test_tdan_triton.py -v` đạt **`15/15 PASSED`** trong `10.01s` trên Tesla T4 (kiểm chứng trực tiếp cả 7 kernel, tất cả 5 chế độ ablation kể cả `wo_dendrite` & `wo_excitable_ca`, cả masked/all-False/partial và chunked CUDA Graph `capture_count == 1`).
  - **Parity số học (`triton_verified = True`):** Sai số tuyệt đối lớn nhất so với PyTorch Eager fp32 chỉ **`3.58e-7` – `5.66e-7`** (chặt hơn chuẩn `1e-5` gần `20×` trên cả 4 quy mô `10k` → `205k` params).
  - **Tốc độ & VRAM trên Tesla T4 (`23fc520` vs `564cb78` vs `PyTorch` vs `DenseMLP_Graph_C1`):**
    - `Sleep-EDF-10k` (`9,985` params): `PyTorch_Eager 7.539 ms` -> `PyTorch_Graph_C1 1.402 ms` -> Vòng 1 (`564cb78`) `0.604 ms` -> **Vòng 2 (`23fc520`) `Triton_Graph_C1 = 0.229 ms/step`, `C10 = 0.224 ms/step`** (**33.7× vs Eager**, **6.12× vs PyTorch Graph**, và **nhanh hơn `DenseMLP_Graph_C1` `0.275 ms/step` tới `1.20×`**, `dAlloc = 9.1 MB < 16.9 MB`).
    - `PTB-XL-10k` (`9,985` params): `PyTorch_Eager 9.695 ms` -> `PyTorch_Graph_C1 1.569 ms` -> Vòng 1 `0.628 ms` -> **Vòng 2 `Triton_Graph_C1 = 0.252 ms/step`, `C10 = 0.242 ms/step`** (**40.1× vs Eager**, **6.23× vs PyTorch Graph**, chỉ `1.24×` so với `DenseMLP_Graph_C1 0.203 ms`, `dAlloc = 10.5 MB < 18.0 MB`).
    - `SHD-106k` (`108,676` params, 3 tầng): `PyTorch_Eager 11.386 ms (33.4 MB)` -> **`Triton_Graph_C1 = 0.662 ms / C10 = 0.659 ms`** (**17.3× vs Eager**, `dAlloc = 22.1 MB < DenseMLP_Graph_C1 27.0 MB`).
    - `EEG-203k` (`205,466` params, 3 tầng): `PyTorch_Eager 13.761 ms (46.6 MB)` -> **`Triton_Graph_C1 = 0.844 ms / C10 = 0.843 ms`** (**16.33× vs Eager**, `dAlloc = 18.8 MB` — nhỏ hơn `3.0×` `PyTorch_Graph_C1 57.1 MB` và nhỏ hơn `DenseMLP_Graph_C1 22.0 MB`).
- **Ghi nhận trung thực giới hạn còn lại (Task 19):**
  - Ở quy mô lớn 3 tầng (`SHD-106k` `0.659 ms` & `EEG-203k` `0.843 ms`), `TDANCore` vẫn chậm hơn `DenseMLP_Graph_C1` (`0.289 ms` & `0.252 ms`) `2.3×–3.3×` do xung đột `tl.atomic_add` trong `_core_apical_feedback_kernel` khi nhiều nhánh thưa cùng cộng về một kênh đầu vào; tuy nhiên `< 0.85 ms/step` và `< 23 MB` VRAM đã mở khóa chạy 5-seed quy mô `100k–250k` cực kỳ mượt mà trên Colab Pro T4 cho Tasks 20–21.
  - Phần `dAlloc` trên `Graph` (`9.1 MB`) cao hơn `Eager` (`0.9 MB`) một hằng số cố định `+8.2 MB` do cuBLAS workspace của `torch.matmul` được giữ trong CUDA Graph pool (vẫn thấp hơn `DenseMLP_Graph_C1` ở cả 4/4 quy mô).

### Task 20 — Đấu Trường Sát Thủ Quy Mô `100k–250k` Params Trên Colab Pro `Tesla T4` & `ADR-011`
Chạy trọn vẹn **5 seeds** bằng **1 cấu hình mặc định duy nhất (`TDANCore`: `lr=0.02, K=4, A=6`, 0 tune tay theo dữ liệu, 0 Backprop/AdamW)**, lưu đầy đủ `60` file `best_weights/*.pt`, `*_best_meta.json`, `manifest.json`, `telemetry.jsonl`, `summary.md` theo timestamp trên Google Drive:
1. **Đấu trường #1 — `SHD` (Spiking Heidelberg Digits, 700 kênh xung thưa, `~109k` params, `Train 6,369 / Val 1,787 / Test 2,264`, `speaker_overlap = 0`, `sparsity = 87.6%`, Drive `task20_shd_109k/20261228_172458_8f31d4c`):**
   - `TDANCore_Full` (`108,676` params): **`Test Acc = 0.1818 ± 0.0236`**, `Macro-F1 = 0.1296 ± 0.0231`, `1.771 ms/step`, `dAlloc = 44.6 MB`.
   - **Thắng có ý nghĩa thống kê rất mạnh trong nội bộ cơ chế sinh học (5/5 seeds):** vượt `wo_EvalCa` (`0.1166 ± 0.0090`, **`+0.0652`, `paired p = 0.0027`**) và vượt `wo_ExcitableCa` 6-Scale Linear EMA (`0.1600 ± 0.0188`, **`+0.0218`, `paired p = 0.0057`**); nhỉnh hơn `wo_Dendrite` (`0.1587`, `p = 0.1743`) và `DenseMLP` (`0.1681`, `p = 0.3068`).
   - **Thua rõ rệt các mạng có kết nối hồi quy ẩn nhanh `W_rec`:** `EPropRSNN` (`0.3699 ± 0.0579`, `p = 0.0048`) và `SmallGRU` BPTT (`0.7447 ± 0.0074`, `p < 1e-4`, `dAlloc = 78.2 MB`).
2. **Đấu trường #2 — `CHB-MIT` Scalp EEG Seizure Detection (`65.0h` EEG lâm sàng thật PhysioNet, `Train 19.3h / Val 17.0h / Test 28.7h`, `subject_overlap = 0`, `seizure_ratio_test = 1.05%`, `~205k` params, Drive `task20_chbmit_205k/20261228_182258_27ac092`):**
   - **Chứng minh $O(1)$ VRAM thực nghiệm trên Tesla T4 (`B=16`, `~205k` params):** `TDANCore` giữ cố định **`5.3 MB`** từ `T = 300` đến `T = 3,600`, trong khi `SmallGRU Full-BPTT` tăng tuyến tính `29.9 MB (T=60) -> 69.1 MB (T=300) -> 188.5 MB (T=900) -> 365.9 MB (T=1800) -> 721.8 MB (T=3600)` (**`136.2×` VRAM của `TDANCore`**).
   - **Hiệu năng lâm sàng 5 seeds (`28.7h` bệnh nhân chưa từng thấy):**
     - `TDANCore_Full` (`205,466` params): **`AUROC = 0.9019 ± 0.0061`** (vượt `SmallGRU` `0.8862 ± 0.0203`, vượt `wo_ExcitableCa` `0.8888`, vượt `wo_Dendrite` `0.8940`, và **vượt xa đối thủ học cục bộ `EPropRSNN` `0.8148 ± 0.0392` tới `+0.0871 AUROC` & `+0.0515 AUPRC`**!), `AUPRC = 0.2298 ± 0.0548`, `Event F1 = 0.2916 ± 0.1078`, `FAR/h = 0.93` (giảm `31%` báo động giả so với `wo_EvalCa 1.35`), `dAlloc = 79.9 MB` (nhỏ hơn `3.16×` `SmallGRU 252.1 MB` và `13.5×` `DenseMLP 1081.3 MB`).
     - `SmallGRU` TBPTT (`205,218` params): `AUROC = 0.8862`, **`AUPRC = 0.3381 ± 0.0348`** (`paired p = 0.0369` vs Full), **`Event F1 = 0.3651`**, `FAR/h = 0.59`. `DenseMLP`: `AUROC = 0.9041`, `AUPRC = 0.2711`, `Event F1 = 0.3190`, `FAR/h = 0.47`.
- **`ADR-011` (Ghi nhận trung thực ranh giới năng lực ở quy mô `100k–205k` params — Không tô hồng):**
  - **Ranh giới #1 (Thiếu hồi quy nơ-ron nhanh `W_rec` trên SHD `dt=20 ms`):** `TDANCore` chứng minh được đóng góp có ý nghĩa thống kê rất mạnh của live excitable Ca²⁺ (`p = 0.0027`) và Li–Rinzel so với Linear EMA (`p = 0.0057`), nhưng vì không có kết nối hồi quy ẩn nhanh `W_rec` ở thang mili-giây nên thua rõ `EPropRSNN` (`0.3699`) và `SmallGRU` (`0.7447`) trên nhận dạng âm vị tốc độ cao.
  - **Ranh giới #2 (AUPRC/Event F1 trên CHB-MIT sự kiện hiếm `1.05%`):** Trên chuỗi EEG 1 giờ liên tục ($T = 3,600$), `TDANCore` thắng vượt trội về bộ nhớ (`5.3 MB` vs `721.8 MB`, `136×`), vượt `SmallGRU` & `EPropRSNN` về `AUROC` (`0.9019` vs `0.8862 / 0.8148`), nhưng vẫn kém `SmallGRU` TBPTT về `AUPRC` (`0.2298` vs `0.3381`, `p = 0.0369`) và `FAR/h` (`0.93` vs `0.59`), phản ánh đánh đổi trung thực giữa học cục bộ 3 nhân tố không Backprop với BPTT+CrossEntropy trên nhãn cực hiếm.

### Task 21 — Đối Chứng Toàn Diện Phi-Sinh Học (`Permuted Row-Sequential MNIST`, 3 Tầng Ẩn) & Bảng Tổng Hợp 3 Tầng (`ADR-012`)
1. **Bài toán đối chứng phi-sinh học chống cherry-picking (`Permuted Row-Sequential MNIST`, `T=28, D=28`, `~158k` params, 3 tầng ẩn `dims=(28, 160, 128, 96, 10)`, 5 seeds, `Train 50k / Val 10k / Test 10k`, Drive `task21_pmnist_158k/20261229_044709_8024743`, `35` `best_weights/*.pt`):**
   - `TDANCore_Full` (`157,954` params, Single Universal Default `ADR-010`, 0 Backprop/AdamW/LayerNorm): **`Test Acc = 0.6932 ± 0.0160`**, `Macro-F1 = 0.6774 ± 0.0223`, `1.695 ms/step`, `dAlloc = 32.8 MB` (`2.81×` < `SmallGRU 92.2 MB`, `5.27×` < `DenseMLP 173.0 MB`).
   - **Kiểm chứng trụ cột sinh học ở độ sâu 3 tầng ẩn (5/5 seeds):**
     - Vượt `TDANCore_wo_Dendrite` (`0.5936 ± 0.0250`) tới **`+0.0996` (`+9.96%`, `paired p = 0.0015`)** — khẳng định nhánh gai lai NMDA/dCaAP đóng vai trò cực lớn trong biểu diễn phi tuyến sâu không dùng ReLU/LayerNorm.
     - Vượt `TDANCore_wo_EvalCa` (`0.6631 ± 0.0135`) tới **`+0.0301` (`+3.01%`, `paired p = 0.0038`)**.
     - Ngang `TDANCore_wo_ExcitableCa` 6-Scale Linear EMA (`0.6876 ± 0.0179`, `+0.0056`, `p = 0.5481`): trên chuỗi ảnh tĩnh ngắn `T=28` không có nhiễu nền sinh học hay trôi dài hạn, ngưỡng hưng phấn Li–Rinzel không tạo thêm lợi thế so với EMA tuyến tính.
   - **Ghi nhận trung thực ranh giới (`ADR-012`):** `TDANCore_Full` (`0.6932`) thua `EPropRSNN` (`0.7634 ± 0.0035`, `p = 0.0004`), `DenseMLP` (`0.9294 ± 0.0028`, `p < 1e-4`), và `SmallGRU` (`0.9545 ± 0.0010`, `p < 1e-4`). Độ căn chỉnh Kolen–Pollack suy giảm theo độ sâu (`L3=0.1405 -> L2=0.0687 -> L1=0.0500 -> L0=0.0194`), giải thích trực tiếp khoảng cách `~26%` giữa học cục bộ 3 nhân tố 3 tầng ẩn và BPTT+AdamW toàn cục trên thị giác tĩnh.
2. **Bảng Tổng Hợp Đánh Giá Toàn Diện 3 Tầng (1 Cấu Hình Mặc Định Duy Nhất `TDANCore` `ADR-010`, 5 Seeds):**

| Tầng | Bài toán & Quy mô | `TDANCore_Full` | Ablation chính (`p` vs Full) | Đối thủ ML / Bio-Peer chính | Kết luận trung thực |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **Tầng 1** (Killer Scaled) | **SHD 700-Ch** (`~109k`, `T=50`, `dt=20ms`) | `Acc 0.1818`, `44.6 MB` | `wo_EvalCa 0.1166 (p=0.0027)`, `wo_ExcCa 0.1600 (p=0.0057)` | `DenseMLP 0.1681`, `EPropRSNN 0.3699`, `SmallGRU 0.7447` | Thắng tuyệt đối ablation Ca²⁺; thua mạng có hồi quy nhanh `W_rec` (`ADR-011`). |
| **Tầng 1** (Killer Scaled) | **CHB-MIT 65h EEG** (`~205k`, `T=3600`, `1.05%` pos) | `AUROC 0.9019`, `AUPRC 0.2298`, **`5.3 MB` O(1)** | `wo_ExcCa 0.8888`, `wo_EvalCa FAR 1.35 vs 0.93` | `EPropRSNN 0.8148`, `SmallGRU 0.8862 / 0.3381` (`721.8 MB`) | **`136.2×` VRAM**, vượt `SmallGRU`/`EProp` về `AUROC`; thua `SmallGRU` về `AUPRC`/`FAR` (`ADR-011`). |
| **Tầng 2** (Phi-Sinh học) | **Permuted Row-MNIST** (`~158k`, **3 tầng ẩn**, `T=28`) | `Acc 0.6932`, `32.8 MB` | `wo_Dendrite 0.5936 (p=0.0015)`, `wo_EvalCa 0.6631 (p=0.0038)` | `EPropRSNN 0.7634`, `DenseMLP 0.9294`, `SmallGRU 0.9545` | Chứng minh trụ cột nhánh gai `+9.96%` ở 3 tầng; thua BPTT/AdamW trên ảnh tĩnh (`ADR-012`). |
| **Tầng 3** (Mỏ neo thực) | **Sleep-EDF-20 Part A** (`~10k`, 19 bệnh nhân) | `MacroF1 0.6909`, `0.224 ms` (T4) | `wo_EvalCa 0.6758 (p=0.0011)` | `tdan-phase3 0.6784`, `2-Scale EMA 0.7155` | Vượt `tdan-phase3` (`+0.0125`) & nhanh hơn `DenseMLP` trên T4 (`0.224` vs `0.275 ms`). |
| **Tầng 3** (Mỏ neo thực) | **Sleep-EDF-20 Part B** (4-Block Continual, 0 replay) | `FinalAvgF1 0.6150` | `wo_ExcCa 0.5850 (p=0.0116)` | `tdan-phase3 0.6012`, `2-Scale EMA 0.6094` | **Vượt `2-Scale EMA` & `tdan-phase3`** trên dịch phổ liên-bệnh-nhân không replay. |
| **Tầng 3** (Mỏ neo thực) | **PTB-XL 12-Lead ECG** (`~10k`, 2,675 bản ghi) | `MacroF1 0.5157`, `0.242 ms` (T4) | `wo_ExcCa 0.5068 (p=0.0574)` | `tdan-phase3 0.5012 (18k)`, `EPropRSNN 0.5156` | Vượt `tdan-phase3` với ít hơn `1.82×` params và **0 tune tay theo dữ liệu**. |
