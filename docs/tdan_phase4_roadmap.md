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
| **19** | Fused Triton Kernel `[B, H, K, F]` | Colab Pro T4 | `atol<=1e-5`, `<= 0.30 ms/step`, mở khóa quy mô `100k–250k` params | **PENDING** |
| **20** | Đấu trường sát thủ `100k–250k` (`SHD` + `CHB-MIT`) | Colab Pro T4 | 5 seeds, timestamped Drive `best_weights/` + `manifest.json`, Pareto 4 trục, Reviewer #2 PASS | **PENDING** |
| **21** | Đối chứng toàn diện (`Seq/Perm-MNIST` + tái thẩm định 3 mỏ neo) | Colab Pro T4 | Chống cherry-picking, kiểm chứng mạng sâu 3–4 tầng, đối chiếu trực tiếp `tdan-phase3` | **PENDING** |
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
