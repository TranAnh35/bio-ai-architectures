# Deep Structural Root-Cause Analysis — Candidate 1 (MGDAN v1.0)

> **Mục tiêu tài liệu:** Phân tích tận gốc cấu trúc toán học, cơ chế hoạt động thực tế và giới hạn định lượng của MGDAN v1.0 trên cả 3 thực nghiệm (Stage 3 Toy, Stage 4 Permuted MNIST 100 tác vụ, Stage 4 Split Fashion-MNIST Class-IL) — **tách bạch hoàn toàn các lỗ hổng cấu trúc cấp kiến trúc (structural bottlenecks)** khỏi các tinh chỉnh tham số lặt vặt (incremental tweaks) trước khi quyết định thiết kế v2.0.

---

## 1. Bức Tranh Toàn Cảnh: MGDAN v1.0 Thực Sự Đã Làm Được Gì và Thất Bại Ở Đâu?

| Hiện tượng quan sát | Dữ liệu thực nghiệm (Stage 3–4) | Bản chất thật sự đằng sau con số |
| :--- | :--- | :--- |
| **Thắng áp đảo trên 100-Task Permuted MNIST** | Dual Harmonic **62.4%** vs. CBP **19.5%** & `AblA_NoMeta` **23.3%**; Anchor Ret. **51.2%** sau 100 tác vụ | Khóa chuyển hóa hai đầu (`W_slow` + `W_soma`) **thực sự bảo toàn trọng số tốt**, nhưng việc phân nhánh sạch giữa các tác vụ xảy ra *một phần nhờ phép hoán vị pixel trực giao* của Permuted MNIST. |
| **Gần như sụp đổ trên Split Fashion-MNIST Class-IL** | Old Ret. **6.6–8.4%** (dù vẫn là mô hình duy nhất $> 0\%$); Dormant **94.3%**; Eff. Rank **7.7 / 1024** | Phơi bày **2 lỗi cấu trúc chí mạng**: (1) Định tuyến theo chuẩn norm gây độc quyền nhánh trên ảnh có tương quan, và (2) Đầu đọc phân biệt có bias dùng chung gây recency bias. |
| **Late Plasticity thấp hơn Dense/CBP ~8%** | `80.1%` vs. `88.1%` trên Permuted MNIST | Mỗi mẫu chỉ kích hoạt $k \cdot d_b = 128$ đơn vị (so với $1024$ của Dense MLP — dung lượng tức thời nhỏ hơn $8\times$) và 32 nhánh bị chia sẻ dưới nguyên lý Dirichlet khi $T = 100$. |
| **Bộ đệm nhanh $(U, V)$ thất bại toàn diện** | Thua `MGDAN_Lean` trên mọi trục (Accuracy, VRAM, FLOPs, Wall-clock) ở cả Stage 3 & Stage 4 | Cài đặt `W_slow + U V^T` cùng học một hàm mục tiêu phân biệt chỉ là **tái tham số hóa dư thừa**, không phải Dual-Substrate thực sự (Generative vs. Inference). |
| **Chậm hơn Dense MLP $2.56\times$** | `3.33 ms/step` vs. `1.30 ms/step` (dù cùng `1.626 MFLOPs`) | Tính dày đặc 100% nhánh rồi vứt bỏ 87.5% qua `topk`/`scatter_`, cộng thêm cấp phát tensor `repeat_interleave` mỗi bước. |

---

## 2. Năm Nguyên Nhân Gốc Rễ Cấp Kiến Trúc (Structural Root Causes)

### Nguyên nhân gốc #1: Vòng lặp Độc quyền Chuẩn Trọng số trong Định tuyến Nhánh gai (*Rich-Get-Richer Routing Collapse*)
- **Cơ chế hiện tại trong `mgdan_layer.py`:**
  $$\text{res}_b(x) = \sqrt{\frac{1}{d_b} \| W_{\text{slow}}^{(b)} x + \beta_b \|_2^2}$$
- **Chuyện gì xảy ra trên dữ liệu ảnh thực có tương quan (Split Fashion-MNIST / Split CIFAR-100)?**
  1. Ở Tác vụ 0 (`{0, 1}`), 4 nhánh ngẫu nhiên thắng và được gradient kéo chuẩn trọng số $\|W_{\text{slow}}^{(b)}\|$ tăng lên.
  2. Khi Tác vụ 1 (`{2, 3}` — cùng là ảnh quần áo căn giữa, tương quan pixel $> 70\%$) tới, vì 4 nhánh cũ có chuẩn $\|W\|$ lớn nhất, **Tác vụ 1 tiếp tục bị hút vào đúng 4 nhánh cũ đó**!
  3. Trớ trêu thay: 4 nhánh cũ vừa bị **khóa chuyển hóa ($\gamma_b \to 0$)**! Hệ quả kép: **tác vụ mới bị đâm vào nhánh khóa (khó học)** trong khi **28 nhánh trống còn lại chết đói hoàn toàn (`Dormant = 94.3%`, `Eff. Rank = 7.7`)**.
- **Vì sao chỉnh hyperparameter (`lr`, `alpha_g`, `top_k`) KHÔNG giải quyết được:** Đây là lỗi hình học của hàm định tuyến phụ thuộc độ lớn trọng số $\|W\|$. Chừng nào độ vang nhánh còn tỷ lệ với $\|W\|$, nhánh đã học sẽ luôn cướp luồng của nhánh trống trên dữ liệu tự nhiên.

---

### Nguyên nhân gốc #2: Điểm mù Phân biệt Thuần túy trên Class-IL (*Shared-Bias Recency Drift*)
- **Cơ chế hiện tại:** Đầu ra là một tầng tuyến tính phân biệt duy nhất $y = W_{\text{soma}} h + b_{\text{soma}}$ tối ưu trực tiếp BCE/CE 10 lớp.
- **Chuyện gì xảy ra ở Split Fashion-MNIST?**
  1. `soma_proj.bias` (`[10]`) dùng chung cho mọi nhánh và **không bị khóa** $\rightarrow$ ở Tác vụ 4 (`{8, 9}`), gradient đẩy `bias[0..7]` về âm sâu, đè chết logit của các lớp cũ ngay cả khi nhánh cũ vẫn kích hoạt đúng.
  2. Sâu xa hơn về mặt lý thuyết học liên tục: một đầu đọc phân biệt thuần túy $p(y \mid x)$ **không chứa thông tin về phân phối đầu vào $p(x \mid b)$**. Khi học tuần tự từng cặp lớp tách rời mà không có replay, không gian logit giữa các tác vụ không thể tự hiệu chuẩn với nhau.

---

### Nguyên nhân gốc #3: Chưa Thực Sự Hiện Thực Hóa "Đa Chất Nền" (Gap #4 — Gershman 2023 & Kozachkov 2025)
- Trong thiết kế ban đầu của Ứng viên 1, **Đa chất nền (Dual-Substrate)** mang ý nghĩa cốt lõi:
  - *Chất nền 1 (Khớp thần kinh nhanh):* Suy luận xấp xỉ / phân loại (discriminative inference).
  - *Chất nền 2 (Nội bào / Đồng bào Astrocyte-DAM):* Mô hình sinh / khóa liên kết lưu dấu vân tay phân phối dữ liệu (generative/associative keys).
- Ở v1.0, ta đã vô tình hiện thực hóa chất nền 2 bằng một ma trận cộng thêm `U_fast V_fast^T` **cùng làm phân loại**, dẫn đến dư thừa hoàn toàn và bị loại bỏ ở Stage 4.
- **Điểm đột phá hợp nhất (Unifying Insight):** Nếu thay bộ đệm `U, V` bằng **Khóa Liên Kết Sinh cấp Nhánh Gai (Branch Associative Keys $K \in \mathbb{R}^{B \times d_{\text{in}}}$ — chỉ tốn `3.1%` VRAM thay vì `13%`!)** được cập nhật không cần backprop (online prototype EMA của các mẫu đã thắng nhánh $b$):
  1. **Giải quyết Nguyên nhân #1 (Routing Collapse):** Định tuyến không còn dùng $\|W_{\text{slow}} x\|_2$ mà dùng **độ tương đồng cosine chuẩn hóa** $\cos(x, K_b)$ kết hợp **lực đẩy chuyển hóa** (nhánh đã khóa chỉ nhận mẫu thực sự khớp $K_b$ vượt ngưỡng quen thuộc; mẫu mới lạ tự động bị đẩy sang nhánh rảnh $E_b \approx 1$!).
  2. **Giải quyết Nguyên nhân #2 (Class-IL Recency Bias):** Kết hợp **không dùng shared bias** (`bias=False` ở `soma_proj`, hoặc Cosine Somatic Readout theo nhánh), khi ảnh lớp cũ quay lại ở thời điểm test, nó khớp trực tiếp khóa $K_b$ của nhánh neo đã khóa $\rightarrow$ bật đúng nhánh neo $\rightarrow$ xuất logit lớp cũ mà không bị tác vụ mới đè bias!
  3. **Giải quyết Nguyên nhân #3 (True Dual-Substrate):** Tách bạch hoàn toàn *Bộ nhớ phân phối đầu vào* ($K_b$, học cục bộ không cần backprop — đúng tinh thần Astrocyte-DAM & Gershman) khỏi *Trọng số phân loại nhánh gai* ($W_{\text{slow}}^{(b)}, W_{\text{soma}}^{(b)}$)!

---

### Nguyên nhân gốc #4: Giới hạn Dung lượng Hoạt động Tức thời & Nguyên lý Dirichlet ($B=32$ vs. $T=100$)
- Ở v1.0, $B=32, k=4, d_b=32 \Rightarrow$ mỗi mẫu chỉ dùng **128 đơn vị hoạt động** (so với 1.024 của Dense MLP), gây hụt `-8%` Late Plasticity trên Permuted MNIST (`80.1%` vs `88.1%`).
- Khi $T = 100 > B = 32$, nếu không có cơ chế giải phóng/tái sử dụng hoặc đường truyền chung (shared backbone), bắt buộc phải đánh đổi giữa giữ 100% tác vụ cũ và học sắc nét tác vụ thứ 100.
- **Hướng giải quyết cấu trúc (không phải chỉnh số nhỏ):**
  - **Cấu trúc hai nhánh cộng sinh (Shared Plastic Stem + Metabolically-Gated Dendritic Bank):** hoặc tăng độ rộng hoạt động có kiểm soát (vd: kiến trúc 2 tầng MGDAN / tăng $d_b$ trên tập nhánh thắng) để thu hẹp khoảng cách Late Plasticity về sát `87–88%` mà vẫn giữ Anchor Retention $> 50\%$.

---

### Nguyên nhân gốc #5: Lãng phí Tính toán Dày đặc & Cấp phát Bộ nhớ Thừa trên GPU (`3.33 ms` vs `1.30 ms`)
- **Điểm nghẽn 1 (Code-level):** `gamma.repeat_interleave(d_b)` cấp phát 2 tensor mới mỗi bước thay vì dùng view `W_slow.grad.view(B, d_b, d_in).mul_(gamma.view(B, 1, 1))` (0 byte cấp phát!).
- **Điểm nghẽn 2 (Architecture-level):** Hiện tại phải tính `F.linear(x, W_slow)` trên **100% nhánh** mới biết nhánh nào thắng Top-$k$, rồi vứt bỏ 87.5% kết quả!
- **Giải phóng bởi Khóa Liên Kết $K \in \mathbb{R}^{B \times d_{\text{in}}}$:** Tính $K x^\top$ chỉ tốn **3% FLOPs** (`[N, 784] @ [784, 32]`), cho phép biết **TRƯỚC** nhánh nào thắng để chỉ tính nhánh thắng (conditional block-sparse) khi mở rộng lên quy mô lớn ($B \ge 64, H \ge 2048$)!

---

## 3. Phân Loại Rõ: Nâng Cấp Cấp Kiến Trúc (Đáng Làm) vs. Tinh Chỉnh Nhỏ (Nên Tránh)

| Loại hành động | Cụ thể | Kỳ vọng tác động | Khuyến nghị |
| :--- | :--- | :--- | :-: |
| **Nâng cấp Cấu trúc #1 (Cốt lõi nhất)** | **Thay norm-routing bằng Dual-Substrate Associative Key Routing** ($K \in \mathbb{R}^{B \times d_{\text{in}}}$ chuẩn hóa cosine + đẩy mẫu lạ sang nhánh rảnh $E_b$) + **Bỏ shared `soma_proj.bias`** | Phá vỡ hoàn toàn lỗi `94% Dormant` & recency bias trên **Split Fashion-MNIST Class-IL** (kỳ vọng nhảy vọt từ `23%` lên `50–70%+` không replay, thay vì nhích vài %). | **BẮT BUỘC LÀM (MGDAN v2.0)** |
| **Nâng cấp Cấu trúc #2** | **Chuyển `post_backward_gate` sang zero-allocation view + `torch.compile`** (và giữ Global Syncytium Homeostasis $E_b - \bar{E}_{\text{global}}$) | Kéo wall-clock GPU từ `3.33 ms/step` xuống gần mức `CBP/Dense` (`~1.6–2.0 ms/step`), giữ 100% hòa vốn VRAM/FLOPs. | **LÀM CÙNG v2.0** |
| **Nâng cấp Cấu trúc #3 (Mở rộng quy mô)** | Mở rộng lên **Split CIFAR-100 (trên backbone 2 tầng hoặc Conv-Stem)** & **Continual ImageNet ($\ge 1.000\text{--}2.000$ tác vụ)** | Khẳng định giá trị chuẩn *Nature / NMI* trên ảnh tự nhiên thực tế. | **LÀM SAU KHI v2.0 THẮNG SPLIT FMNIST** |
| **Tinh chỉnh lặt vặt (TRÁNH)** | Chỉnh `alpha_g`, `tau_a`, `alpha_spend`, `lr`, hay thử lại bộ đệm `U, V` | Chỉ nhích `±1–3%` cục bộ, không giải quyết nguyên nhân gốc #1 và #2. | **LOẠI BỎ** |

---

## 4. Kết Luận & Đề Xuất Bước Tiếp Theo

MGDAN v1.0 đã chứng minh một **bất biến mạnh trên 100-Task Permuted MNIST (`62.4%` vs `19.5%` CBP)** nhưng **chưa sẵn sàng lên bài báo *Nature/NMI*** chừng nào chưa vượt qua được **Replay-Free Class-IL ảnh tự nhiên có tương quan (Split Fashion-MNIST / Split CIFAR-100)**.

Nếu nâng cấp lên **MGDAN v2.0**, chúng ta **không chỉnh tham số vặt**, mà chỉ thực hiện đúng **1 cú nhảy kiến trúc duy nhất có tính thống nhất cao**:
> **Dual-Substrate Associative-Key Dendritic Routing ($K \in \mathbb{R}^{B \times d_{\text{in}}}$, cosine + metabolic novelty diversion) + Bias-Free Dual-End Metabolic Locking + Global Astrocyte Syncytium + Zero-Allocation GPU Gate.**

Cú nhảy này giải quyết **cùng lúc 4/5 nguyên nhân gốc** (Routing Collapse, Class-IL Recency Bias, True Dual-Substrate, và Wall-clock Overhead) với chỉ **+3% VRAM**!
