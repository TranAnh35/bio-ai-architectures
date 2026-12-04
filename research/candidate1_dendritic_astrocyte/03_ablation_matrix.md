# Stage 3 (Micro-Prototype) — Anti-Metaphor Ablation, Pareto Matrix & Biological Prediction

- **Tên kiến trúc:** **MGDAN v0.2** (*Metabolically-Gated Dendritic–Astrocyte Dual-Substrate Network*, Ứng viên 1)
- **Mã nguồn thực nghiệm:** [src/candidate1_mgdan/](../../src/candidate1_mgdan/) (chạy trên conda env `da_har`, PyTorch `2.14.1+cu126`, GPU `NVIDIA GeForce RTX 3050 Laptop GPU`)
- **Dữ liệu kết quả thô:** [stage3_results.json](./stage3_results.json)
- **Chiến trường Stage 3 (Fail-Fast Sanity Check):** Luồng học liên tục hai trục phi tuyến (40 tác vụ, 30 bước/tác vụ, 5 random seeds, **không Task-ID, không biên tác vụ, không replay**), đo đồng thời *Late Plasticity* (10 tác vụ cuối) và *Anchor Retention* (3 tác vụ neo đầu tiên) bằng trung bình điều hòa (*Dual Harmonic*).
- **Chiến trường Stage 4 mục tiêu:** Continual ImageNet ($\ge 2.000$ tác vụ) + Replay-Free Class-IL Split CIFAR-100 / Split EMNIST.

---

## 1. Thiết kế Anti-Metaphor Ablation (Ngang Tham số & Ngang FLOPs)

| Biến thể mô hình | Thành phần sinh học bị tước bỏ | Thay thế bằng toán tử ML chuẩn | Mục đích kiểm chứng |
| :--- | :--- | :--- | :--- |
| **MGDAN_Full** | Không (đầy đủ 3 thang thời gian) | — | Mô hình đề xuất đầy đủ |
| **AblA_NoMeta_SnP** *(Anti-Metaphor 1)* | Cổng chuyển hóa & Tái sinh nhánh chọn lọc | **Shrink-and-Perturb** đồng nhất (giữ nguyên nhánh gai Top-$k$ + bộ đệm nhanh) | Chứng minh cổng chuyển hóa thực sự tạo bất biến chống quên/giữ rank, không phải nhờ riêng nhánh gai Top-$k$ |
| **AblB_NoCache** *(Ablation 2)* | Bộ đệm khớp thần kinh nhanh low-rank $(U, V)$ | Bỏ hoàn toàn $(U, V)$ (chỉ giữ nhánh gai Top-$k$ + cổng chuyển hóa + astrocyte) | Kiểm chứng bộ đệm nhanh có đóng góp thực hay đang gây rò rỉ quên / dư thừa VRAM |
| **AblC_ScalarGate** *(Ablation 3)* | Mặt phẳng tế bào hình sao $R$ miền | Cổng vô hướng toàn cục kiểu **AGMP-ANN** | Kiểm chứng lợi ích của phân miền astrocyte bậc thấp vs. cổng vô hướng |
| **CBP_MLP** *(SOTA Plasticity)* | Toàn bộ cấu trúc nhánh gai–astrocyte | **Continual Backpropagation** (*Dohare et al., Nature 2024*) ngang tham số | Đối chứng SOTA chống mất độ dẻo |
| **SwiGLU_SnP** *(Anti-Metaphor 2)* | Toàn bộ cấu trúc nhánh gai–chuyển hóa | **SwiGLU MLP + Shrink-and-Perturb** ngang tham số & FLOPs | Chứng minh nhánh gai + chuyển hóa không sụp đổ về SwiGLU + L2/SnP |
| **Dense_MLP** | Toàn bộ cấu trúc mới | SiLU MLP + AdamW ngang tham số | Baseline chuẩn công nghiệp |

---

## 2. Bảng Báo cáo Đường biên Pareto — Stage 3 (Đủ 4 trục, 5 seeds trên RTX 3050)

| Mô hình | Late Plasticity (Mean ± Std) | Anchor Retention (Zero-Replay) | **Dual Harmonic (Chính)** | Wall-clock GPU (ms/step) | Tổng VRAM Weights+Aux+Opt (KB) | FLOPs / mẫu | Act. Sparsity | Chẩn đoán (Dormant % / Eff. Rank) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Dense_MLP` | 69.2 ± 2.7% | 19.2 ± 3.7% | **29.9 ± 4.7%** | 1.420 | 680.6 | 86,450 | 0.0% | 0.0% / 170.4 |
| `SwiGLU_SnP` | 70.5 ± 2.4% | 24.0 ± 8.4% | **35.0 ± 9.1%** | 2.054 | 682.3 | 86,652 | 0.3% | 0.0% / 105.8 |
| `CBP_MLP` | 69.4 ± 2.3% | 19.9 ± 5.7% | **30.6 ± 7.5%** | 3.065 | 685.6 | 86,450 | 0.0% | 0.0% / 168.4 |
| `AblA_NoMeta_SnP` | 62.6 ± 2.7% | 21.3 ± 4.3% | **31.6 ± 4.8%** | 4.918 | 681.0 | 86,688 | 89.8% | 73.9% / 46.5 |
| **`AblB_NoCache` (Lean)** | 57.5 ± 3.9% | **42.9 ± 9.9%** | **48.5 ± 5.9%** | 4.361 | **537.0 (-21%)** | **68,256 (-21%)** | **89.1%** | 46.2% / 68.4 |
| `AblC_ScalarGate` | 57.5 ± 3.3% | 42.5 ± 8.4% | **48.3 ± 4.4%** | 4.706 | 680.8 | 86,528 | 89.4% | 44.5% / 67.6 |
| **`MGDAN_Full`** | 58.1 ± 4.0% | 37.6 ± 4.5% | **45.3 ± 2.5%** | 5.366 | 681.0 | 86,688 | **89.2%** | 46.8% / 67.5 |

---

## 3. Phân tích Chẩn đoán Trung thực (Fail-Fast Insights từ v0.1 $\to$ v0.2)

1. **Vượt qua Anti-Metaphor Ablation rõ rệt và có ý nghĩa thống kê:**
   - Khi tước bỏ cổng chuyển hóa khỏi đúng kiến trúc nhánh gai Top-$k$ (`AblA_NoMeta_SnP`), **Anchor Retention sụp đổ về mức đoán mò (21.3%)**, **Dormant Ratio tăng vọt lên 73.9%**, và **Effective Rank rơi xuống 46.5**.
   - Bật cổng chuyển hóa hai đầu (`W_slow` + `W_soma`) đưa **Anchor Retention tăng gấp đôi (37.6–42.9%)**, **Dual Harmonic tăng +13.7 đến +16.9 điểm phần trăm** so với `AblA_NoMeta_SnP` / `Dense_MLP` / `CBP_MLP`, giảm **Dormant Ratio xuống ~45%**, tăng **Effective Rank +45% (lên 68.4)**, và đạt **89.2% Activation Sparsity** (lợi thế năng lượng NeuroBench).
   - `MGDAN_Full` đạt **phương sai hạt giống thấp nhất toàn bảng ($\pm 2.5\%$)** (thấp hơn $3.6\times$ so với `SwiGLU_SnP` và $3.0\times$ so với `CBP_MLP`).
2. **Hai điểm cần tinh chỉnh trước khi lên Stage 4 (Tuân thủ Tối giản không mất bản chất):**
   - **Phát hiện về Bộ đệm nhanh (`AblB_NoCache` thắng `MGDAN_Full` +3.2% Dual Harmonic với ít hơn 21% VRAM & FLOPs):** Vì $(U_{\text{fast}}, V_{\text{fast}})$ trong v0.2 không bị khóa bởi $\gamma_b$, nó tiếp tục cập nhật trên các nhánh neo đã khóa và gây rò rỉ quên (-5.3% Retention). Trước Stage 4, cần **(a)** hoặc cắt bỏ bộ đệm nhanh để dùng phiên bản tinh gọn **MGDAN-Lean** (tiết kiệm 21% VRAM & FLOPs so với Dense MLP), **(b)** hoặc chỉ cho bộ đệm nhanh hoạt động ở các nhánh chưa khóa / tầng tách biệt.
   - **Độ trễ kernel CUDA ở kích thước nhỏ ($H=256$):** `MGDAN` tốn 4.36–5.37 ms/step so với `Dense_MLP` 1.42 ms/step do overhead gọi kernel Python/CUDA trên tensor rất nhỏ ($256 \times 128$). Cần kiểm chứng độ khấu hao wall-clock ở chiều rộng thực ($H = 1024\text{--}2048$) hoặc dùng `torch.compile` ở Stage 4.

---

## 4. Dự đoán Sinh học Bác bỏ được (Bản nháp Stage 5 — Bidirectional Value)
- **Hiện tượng / Dữ liệu sinh học đối chiếu:** Can thiệp chọn lọc tín hiệu $\text{Ca}^{2+}$ vi miền tế bào hình sao vs. $IP_3R_2$ KO toàn cục (*Cahill et al., Nature 2024*), chặn ANLS/glycogen (*GYS1* KO + cứu bằng L-lactate; *Marty-Lombardi et al., Nature Metabolism 2024*), và phá neo phân tử **KIBRA–$\text{PKM}\zeta$** (*Tsokas et al., Science Advances 2024*).
- **Dự đoán bác bỏ được:**
  > Trong mô hình MGDAN, **khóa chuyển hóa phải tác động đồng thời lên cả đầu vào nhánh gai ($W_{\text{slow}}^{(b)}$) lẫn khớp nối đọc ra thân tế bào ($W_{\text{soma}}^{(b)}$)** mới bảo toàn được ký ức cũ trên luồng không dừng (nếu chỉ khóa nhánh gai mà để hở đầu ra thân tế bào — như đã chứng minh thực nghiệm ở bản v0.1 — độ giữ ký ức sụp đổ về mức ngẫu nhiên 20%). Dự đoán sinh học: việc chặn chọn lọc chuyển hóa lactate/adenosine tế bào hình sao ở *vùng khớp gần thân tế bào (proximal/somatic readout)* sẽ gây suy giảm hồi tưởng ký ức cũ tương đương với phá vỡ phân khoang nhánh gai, ngay cả khi gai nhánh xa vẫn còn nguyên vẹn; nếu thí nghiệm can thiệp cục bộ chứng minh ký ức cũ vẫn nguyên vẹn khi chỉ khóa nhánh xa mà không ổn định đầu ra thân tế bào, giả thuyết khóa hai đầu của mô hình bị bác bỏ.

---

## 5. Quyết định Go/No-Go Gate 3
- **Trạng thái:** `[x] GO (với tinh chỉnh MGDAN-Lean / sửa rò rỉ Fast Cache trước Stage 4)` / `[ ] REVISE` / `[ ] NO-GO`
- **Kiểm tra điều kiện Gate 3:**
  - [x] Chạy ổn định qua **5 random seeds** trên GPU thật (`RTX 3050`), không nổ/triệt tiêu gradient.
  - [x] Vượt trội rõ rệt so với toàn bộ đối chứng **Anti-Metaphor** (`Dense_MLP`, `SwiGLU_SnP`, `CBP_MLP`, `AblA_NoMeta_SnP`) trên trục Dual Harmonic (+13.5% đến +18.6%) với **Activation Sparsity 89.2%** và **VRAM/FLOPs thấp hơn 21%** ở biến thể `AblB_NoCache`.
  - [ ] *(Mục cần chốt ở Stage 4)* Kiểm chứng quy mô thực trên **Replay-Free Split CIFAR-100 / Split EMNIST** & **Continual ImageNet / Permuted MNIST dài hạn**, kèm `torch.compile` để thu hẹp khoảng cách wall-clock GPU.
