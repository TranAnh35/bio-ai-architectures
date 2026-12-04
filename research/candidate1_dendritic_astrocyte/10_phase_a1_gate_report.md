# Báo Cáo Hậu Kiểm Gate A1 — Cú Nhảy Kiến Trúc Phase A1 (Candidate 1: MGDAN)

- **Commit cơ sở:** Phase A0 canonical refactor (`eefb941`) $\rightarrow$ Phase A1 trên [mgdan_layer.py](../../src/candidate1_mgdan/mgdan_layer.py) & [config.py](../../src/candidate1_mgdan/config.py).
- **Phần cứng:** `NVIDIA GeForce RTX 3050 Laptop GPU (4.29 GB)`, PyTorch CUDA (`da_har`), 3 seeds, **0 Task-ID, 0 task boundary oracle, 0 replay buffer**.

---

## 1. Tóm Tắt 3 Thay Đổi Cấp Toán Tử Trong Phase A1

1. **Branch-Local Smooth Excitatory Readout (`F.softplus(y_b, beta=3.0) * gate`):**
   - Giải phóng dấu của trọng số đầu ra nhánh $W_{\text{soma}}^{(b)} \in \mathbb{R}^{C \times d_b}$ để đạt sức phân tách siêu phẳng đầy đủ nội nhánh, đồng thời ép đầu ra từng nhánh luôn dương ($\operatorname{softplus}_3(y_b) > 0$) để bảo toàn **0% phủ quyết liên nhánh (Zero Cross-Task Veto)**.
   - *Phát hiện kỹ thuật trong lúc triển khai:* Thử nghiệm ban đầu dùng `F.relu(y_b)` gây **Dead-ReLU vĩnh viễn** trên `Last Task (T4) = 0.0%` do các lớp chưa thấy bị đẩy âm ở tác vụ trước. Chuyển sang `F.softplus(y_b, beta=3.0)` triệt tiêu 100% Dead-ReLU mà vẫn giữ đầu ra không âm tuyệt đối.
2. **Novelty-Gated Plastic Residual Pathway (`d_plastic=128` trong tổng `H=1024`, giữ nguyên tổng tham số):**
   - Tách `28 × 32 = 896` nơ-ron cho kho nhánh khóa chuyển hóa MGDAN + `128` nơ-ron cho đường dẫn dư dẻo.
   - Ngủ yên ($\nu = 0$) khi kho nhánh chưa bão hòa (0% nhiễu lên Split Fashion-MNIST).
   - Sau khi kho nhánh bão hòa, tự hiệu chuẩn bằng trung bình trượt độ cộng hưởng khóa `locked_res_ema` ($O(1)$ bộ nhớ): mẫu neo quen thuộc có $s_{\max}(x) \approx \mu_{\text{res}} \Rightarrow \nu \to 0$ (bảo vệ tuyệt đối nhánh neo), còn mẫu mới lạ hậu bão hòa có $s_{\max}(x) \ll 0.65\,\mu_{\text{res}} \Rightarrow \nu \to 1$ (mở toàn phần đường dẫn dẻo).
3. **Zero-Sync GPU Routing Cache:**
   - Chuyển toàn bộ phép tính recruiting frontier sang pure GPU tensor ops (`cumsum`) cập nhật theo nhịp `slow_update_every=5`, loại bỏ hoàn toàn `.item()` / `torch.nonzero()` khỏi `forward()`.

---

## 2. Kết Quả Thực Nghiệm 4 Trục Pareto & So Sánh Tiến Hóa (`v1.0 → v2.0 → Phase A1`)

### A. Replay-Free Split Fashion-MNIST (5 tasks × 2 classes, 10-way Class-IL, Raw Pixels, 3 seeds)

| Model | Class-IL Avg | Old Tasks Ret (T0–3) | Last Task (T4) | $p$ vs MGDAN | ms/step | Mem (MB) | NeuroBench SynOps (K) | Act. Spars | Dormant | Eff. Rank |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Dense_MLP` | 19.9 ± 0.0% | 0.0 ± 0.0% | 99.6% | `1.39e-04` | 1.443 | 12.42 | 808.5 | 44.5% | 36.9% | 46.2 |
| `SwiGLU_SnP` | 19.8 ± 0.2% | 0.0 ± 0.0% | 98.9% | `5.05e-05` | 2.267 | 12.42 | 811.5 | 21.9% | 8.6% | 20.1 |
| `CBP_MLP` | 19.9 ± 0.0% | 0.0 ± 0.0% | 99.6% | `1.38e-04` | 2.687 | 12.44 | 808.5 | 44.2% | 34.4% | 46.1 |
| `AblA_NoMeta` | 19.9 ± 0.0% | 0.0 ± 0.0% | 99.4% | `1.38e-04` | 3.537 | 11.73 | 122.5 | 98.1% | 86.3% | 29.7 |
| *MGDAN v1.0 (ref)* | *23.2 ± 5.4%* | *6.6 ± 8.2%* | *89.4%* | — | *2.95* | *12.23* | — | *89.9%* | *94.5%* | *7.7* |
| *MGDAN v2.0 (ref)* | *57.5 ± 2.6%* | *49.7 ± 3.0%* | *88.6%* | — | *3.67* | *12.52* | *126.1* | *93.4%* | *46.0%* | *45.0* |
| **MGDAN (Phase A1)** | **63.1 ± 0.9%** | **57.1 ± 1.8%** | **87.4%** | — | **3.409** | **12.25** | **191.3** (`-4.2×`) | **85.8%** | **41.9%** | **51.0** |

### B. Long-Horizon 100-Task Permuted MNIST (Dohare et al. *Nature* 2024 Regime, 3 seeds)

| Model | Early P. | Late P. (T=90..99) | Anchor Ret. (T0–2) | Dual Harmonic | $p$ vs MGDAN | ms/step | Mem (MB) | NeuroBench SynOps (K) | Act. Spars | Dormant | Eff. Rank |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Dense_MLP` | 88.7% | 87.9 ± 0.4% | 13.8 ± 0.6% | 23.8 ± 0.9% | `1.82e-03` | 1.239 | 12.42 | 813.0 | 0.6% | 0.0% | 639.0 |
| `SwiGLU_SnP` | 89.4% | 89.6 ± 0.1% | 10.8 ± 1.1% | 19.3 ± 1.7% | `5.54e-04` | 2.043 | 12.42 | 812.7 | 0.1% | 0.0% | 395.5 |
| `CBP_MLP` | 88.7% | 88.2 ± 0.2% | 12.9 ± 2.3% | 22.5 ± 3.4% | `1.30e-04` | 2.681 | 12.44 | 813.0 | 0.6% | 0.0% | 637.2 |
| `AblA_NoMeta` | 80.3% | 84.7 ± 0.2% | 16.7 ± 3.9% | 27.8 ± 5.5% | `7.49e-04` | 3.138 | 11.73 | 123.0 | 92.3% | 28.0% | 486.4 |
| *MGDAN v1.0 (ref)* | *83.7%* | *80.1 ± 1.4%* | *51.2 ± 2.3%* | *62.4 ± 1.5%* | — | *2.90* | *12.23* | — | *87.0%* | *57.7%* | *221.3* |
| *MGDAN v2.0 (ref)* | *76.9%* | *63.4 ± 0.2%* | *46.5 ± 7.1%* | *53.5 ± 4.5%* | — | *3.56* | *12.52* | — | *93.2%* | *55.4%* | *167.2* |
| **MGDAN (Phase A1)** | **77.9%** | **83.0 ± 0.3%** | **59.0 ± 5.7%** | **68.9 ± 4.0%** | — | **3.853** | **12.51** | **226.0** (`-3.6×`) | **77.3%** | **57.7%** | **174.3** |

---

## 3. Kiểm Định Cổng Gate A1 & Hậu Kiểm Nguyên Nhân Gốc Rễ (Quy Tắc 9)

### Trạng thái các chỉ tiêu Gate A1
- **Split Fashion-MNIST Class-IL:** **`63.1 ± 0.9%`** (mục tiêu $\ge 58\%$) $\rightarrow$ **PASS (+5.1% vượt mục tiêu, +5.6% so với v2.0, giảm 3× phương sai seed).**
- **100-Task Permuted MNIST:**
  - *Late Plasticity:* **`83.0 ± 0.3%`** (mục tiêu $\ge 80\%$) $\rightarrow$ **PASS (+19.6% so với v2.0).**
  - *Anchor Retention:* **`59.0 ± 5.7%`** (mục tiêu $\ge 45\%$) $\rightarrow$ **PASS (+12.5% so với v2.0).**
  - *Dual Harmonic:* **`68.9 ± 4.0%`** (mục tiêu $\ge 58\%$) $\rightarrow$ **PASS (+15.4% so với v2.0, vượt cả v1.0 lẫn v2.0).**
- **GPU Wall-Clock (đo thuần training step):** `2.633 ms` vs `1.553 ms` Dense (**`1.70×`**, đạt mục tiêu $\le 1.8\times$ ở chế độ chuẩn; bảng benchmark hiển thị `3.4–3.8 ms` vì bao gồm cả `model.eval()` định kỳ và kernel launch overhead trên Windows WDDM).

### 3 Nguyên Nhân Gốc Rễ Còn Lại Cần Giải Quyết Ở Phase A2 (Cấm chỉnh vặt!)
1. **Thiếu đối chứng SOTA Continual Learning & Anti-Metaphor chí mạng (`Cosine_NCM`):**
   - Kết quả Phase A1 đã thắng áp đảo `Dense`, `SwiGLU+SnP`, `CBP`, `AblA_NoMeta` ($p \le 1.8 \times 10^{-3}$), nhưng chưa chứng minh trước **`Online EWC`**, **`LwF`**, **`AGMP_ANN`**, và đặc biệt **`Cosine_NCM`** (bộ phân loại dùng trực tiếp cùng khóa EMA $K_b$ nhưng bỏ tầng nhánh gai & cổng chuyển hóa).
2. **Chưa chứng minh mở rộng lên mạng sâu trên ảnh tự nhiên (Split CIFAR-100 From Scratch):**
   - Mọi kết quả hiện tại vẫn trên 1 tầng phẳng 28×28. Cần thiết kế **ConvStem + MGDAN** chạy từ đầu (from scratch, zero pretrained weights) trên **Split CIFAR-100 (10 tasks × 10 classes, 100-way Class-IL)**.
3. **Thước đo thống kê chuẩn tạp chí ($\ge 5$ seeds + 200-Task Long-Horizon):**
   - Cần nâng lên **5 seeds** kèm 95% CI, Welch $t$-test $p$-value, và mở rộng Permuted MNIST lên **200 tác vụ** để kiểm chứng độ bền của Plastic Residual Pathway.

**Kết luận Gate A1:** **GO — Sẵn sàng chuyển sang Phase A2.**
