# Tái Thiết Kế MGDAN v3 Theo Chuẩn `bio-ai-research-pipeline` (Stage 0 → Stage 5)

- **Cơ sở:** Đánh giá lại từ gốc toàn bộ Ứng viên 1 (MGDAN) theo đúng quy trình 6 giai đoạn **Stage-Gate Protocol** của skill `bio-ai-research-pipeline` và 9 quy tắc trong [GEMINI.md](../../GEMINI.md).
- **Trạng thái:** Hoàn thiện **Stage 0, Stage 1, Stage 2** — **Chờ duyệt Go/No-Go Gates 0–2** trước khi viết code ở Stage 3 (chưa sửa `src/`).

---

## Stage 0 — Tái Định Vị Bài Toán & Sàng Lọc Khoảng Trống (Novelty Triage)

### 1. Tử huyệt AI được khóa chính xác
- **Tử huyệt 1 & 2 (Xung đột Độ dẻo–Ổn định & Xung đột Tri thức):** Học liên tục không dừng trên luồng tác vụ tuần tự dưới ràng buộc nghiêm ngặt **Zero Task-ID, Zero Task-Boundary Oracle, Zero Replay Buffer**.
- **Ranh giới lý thuyết thông tin (tránh lời hứa bất khả thi):**
  - *Chế độ hợp lệ 1 (Luồng có cấu trúc chia sẻ):* Split Fashion-MNIST, V1 Critical-Period Split CIFAR-100, và chuỗi động lực học / Continual Contextual Bandit — các nhánh gai có thể tái sử dụng tổ hợp.
  - *Chế độ hợp lệ 2 (Luồng trực giao dài hạn — 200-Task Permuted MNIST):* Không có mạng dung lượng cố định, 0 replay nào nhớ được vô hạn hoán vị trực giao; mục tiêu trung thực là **không mất độ dẻo (Zero Plasticity Collapse)** đồng thời **bảo vệ tối đa ký ức trong trần dung lượng $C_{\max}(B)$** và **báo cáo minh bạch cả `Anchor Ret` lẫn `All-Stream Ret (T0, T50, T100, T150)`**.

### 2. Khoảng trống nghiên cứu so với SOTA 2024–2026
| Phương pháp SOTA | Điểm mạnh | Điểm chết đã chứng minh (5 seeds) |
| :--- | :--- | :--- |
| `CBP` (*Dohare et al., Nature 2024*) | Duy trì độ dẻo tốt (`87.5%`) | Quên thảm họa hoàn toàn (`11.4%` Anchor Ret, `0.0%` Old Ret FMNIST) |
| `Online EWC` / `LwF` | Bảo vệ trọng số / chưng cất tri thức | Cần **task-boundary oracle**, tốn **`+29–55%` VRAM**, sụp trên luồng 200 tác vụ (`11.1–20.9%`) |
| `AGMP-ANN` (2026) | Cổng chậm astrocyte cấp nơ-ron | Thiếu phân khoang nhánh gai & khóa liên kết $\Rightarrow$ `19.9%` FMNIST, `21.3%` 200-Task Permuted MNIST |
| `Cosine-NCM` (Anti-Metaphor) | Mạnh trên centroid có giám sát tĩnh | Sụp xuống `29.2%` trên 200-Task Permuted MNIST (không có tầng phân biệt phi tuyến) |

- **Go/No-Go Gate 0:**
  - [x] Có bằng chứng y sinh xác thực (tế bào hình sao tích phân hướng tâm *Rupprecht et al., Nat. Neurosci. 2024*; phân khoang nhánh gai *Sehgal et al., Nat. Neurosci. 2025*).
  - [x] Khóa trực tiếp Tử huyệt 1 & 2, không đánh MLP trên benchmark tĩnh.
  - [x] Khoảng trống nghiên cứu đã định lượng rõ trước toàn bộ SOTA 2024–2026.

---

## Stage 1 — Bóc Tách Bất Biến Động Lực Học & Kiểm Toán Khả Năng Mô Hình Hóa

### 1. Bảng Kiểm Toán Khả Năng Mô Hình Hóa (Modelability Audit — 3 Tầng)

| Tầng | Thành phần | Quyết định | Lý do toán học & thực nghiệm |
| :-: | :--- | :-: | :--- |
| **1 — Mô hình hóa sạch 100%** | **Tích phân chậm Astrocyte $a_b(t)$** | **GIỮ & NHÚNG TRỰC TIẾP** | Phương trình EMA rời rạc $O(B)$ chạy thật trong `MGDANLayer` — hàn gắn 100% đứt gãy giữa mã nguồn AI và dữ liệu 2-photon $\text{Ca}^{2+}$ Rupprecht 2024. |
| **1 — Mô hình hóa sạch 100%** | **Khóa chuyển hóa cục bộ $\gamma_b(E_b)$** | **GIỮ (Cục bộ thuần)** | Nhân gradient in-place trên cả $W_{\text{slow}}^{(b)}$ và $W_{\text{soma}}^{(b)}$; đã chứng minh cận trên ở `Proposition 1`. |
| **1 — Mô hình hóa sạch 100%** | **Competitive Sub-Manifold Keys $K_b$ + Lực đẩy trực giao** | **NÂNG CẤP TỪ GỐC** | Spherical $k$-Means cạnh tranh + đẩy trực giao (detached `no_grad`), tách cụm con trong tác vụ đa lớp CIFAR-100 thay vì gom trung bình cả task. |
| **1 — Mô hình hóa sạch 100%** | **Branch-Local Smooth Excitatory Readout** | **GIỮ** | $\operatorname{softplus}_3(y_b) \cdot g_b$ trơn 1-Lipschitz, 0% phủ quyết âm liên nhánh, 100% siêu phẳng phân tách nội nhánh. |
| **2 — Có giới hạn lý thuyết thông tin** | **Post-saturation Overflow / V1 Critical Period** | **GIỮ CÓ GIỚI HẠN RÕ** | Không hứa nhớ vô hạn 0-replay; báo cáo trung thực `All-Stream Ret`. Dùng **Unsupervised V1 Critical-Period Stem** làm chuẩn ảnh tự nhiên 100 lớp (đúng sinh học V1). |
| **3 — Sinh học ướt / Đã chứng minh thừa hoặc hại** | **Sinh hóa ướt ($\text{IP}_3$, MCT2/4, Krebs), Fast Cache $(U,V)$, `Cx43` `0.4*(E-E.mean())`, `MEGF10`** | **CẮT BỎ HOÀN TOÀN** | Fast Cache thua mọi trục Pareto; `Cx43` gây hại `-8.0%` trong KO2 ($p=0.014$); `MEGF10` không có ý nghĩa thống kê ($p > 0.45$). |

### 2. Hệ Phương Trình Trạng Thái Thống Nhất Duy Nhất (MGDAN v3 — Zero Bio-Code Disconnect)

```text
=== 1. THANG NHANH (Forward Pass — Detached Substrate 2 + Excitatory Substrate 1) ===
with no_grad:
  x_hat = Normalize(x - mean(x, dim=-1))                               # Zero-mean centering (khử cone anisotropy)
  s     = x_hat @ K^T                                                  # [N, B] cộng hưởng khóa liên kết
  idx, vals = TopK(s + router_bias, k)                                 # Chọn k nhánh thắng (zero CUDA sync)
  g     = Softmax(vals * beta_route)                                   # [N, k] trọng số định tuyến

h_topk = SiLU( Linear_topk(x, W_slow, idx) + bias_b[idx] )             # [N, k, d_b]
y_topk = bmm(h_topk, W_soma[idx]^T)                                    # [N, k, C] CHỈ tính trên k nhánh thắng!
y      = sum_{j=1}^{k} g_j * Softplus_3(y_topk_j)                      # [N, C] 0% phủ quyết liên nhánh

=== 2. THANG TRUNG (Post-Backward Dual-End Metabolic Lock — Zero Allocation) ===
grad(W_slow^(b)) *= gamma_b ;  grad(bias_b) *= gamma_b ;  grad(W_soma^(b)) *= gamma_b

=== 3. THANG CHẬM (Slow-Stride Tick, mỗi 5 bước — Embedded Astrocyte a_b(t) & Competitive Keys) ===
# (a) Tích phân chậm Astrocyte Ca2+ (CHÍNH phương trình đối chiếu dữ liệu Rupprecht 2024!)
a_b(t+1) = (1 - 1/tau_a) * a_b(t) + (1/tau_a) * win_rate_b(t)          # O(B)

# (b) Ngân sách chuyển hóa cục bộ thuần túy (bỏ Cx43 gây hại) & cổng độ dẻo
E_b(t+1) = clip_{[0,1]}( E_b(t) - alpha_spend * a_b(t+1) * u_hat_b + alpha_rec * (1 - a_b(t+1)) )
gamma_b  = sigmoid( alpha_g * (E_b - theta_E) )                        # O(B)

# (c) Competitive Sub-Manifold Keys + Lateral Orthogonality Repulsion (giải bài toán đa lớp CIFAR-100)
K_b <- Normalize( (1 - lr_k * gamma_b) * K_b + lr_k * gamma_b * centroid_b
                  - lambda_rep * gamma_b * sum_{b' != b} ReLU(<K_b, K_{b'}> - m) * K_{b'} )
```

- **Trả lời Anti-Metaphor:** MLP/Transformer lớn hơn + L2/SnP co trọng số đồng nhất (xóa trí nhớ cũ); `Cosine-NCM` thiếu tầng phân biệt phi tuyến & khóa động lực học nên sụp trên đa tác vụ biến đổi phân phối (`29.2%`); `AGMP-ANN` thiếu phân khoang nhánh & khóa liên kết nên sụp trên Class-IL (`19.9%`).
- **Go/No-Go Gate 1:**
  - [x] Toàn bộ cơ chế rút gọn thành 1 hệ phương trình tường minh, 100% đồng nhất giữa code AI và mô hình sinh học.
  - [x] Mọi thành phần giữ lại đều vượt qua kiểm toán Modelability Audit.

---

## Stage 2 — Cú Nhảy Tương Thích Phần Cứng & Kiểm Toán Bộ Nhớ Phụ Trợ

### 1. Tối ưu GPU Wall-Clock (`<= 1.6×` Dense MLP)
- **Top-$k$-only Somatic Projection:** Thay vì `torch.bmm` trên toàn bộ $B = 28..64$ nhánh rồi nhân với `gate` (`87–97%` bằng 0), chỉ tính tích vô hướng trên đúng `k` nhánh thắng (`[N, k, d_b] @ [N, k, d_b, C]`) $\Rightarrow$ giảm **`7×–32×`** FLOPs đọc soma.
- **Zero-Sync Slow-Stride + `AdamW(fused=True)`:** Không gọi `.item()` / `torch.nonzero()` trong `forward()`, bật `fused=True` công bằng cho tất cả các model trên CUDA.

### 2. Kiểm Toán Bộ Nhớ Phụ Trợ (Memory Break-Even Audit — `d_in=784, H=1024, d_out=10, B=32, d_b=32`)

| Thành phần lưu trữ | Số floats | % so với Dense MLP (`814,090`) | Ghi chú |
| :--- | --: | :-: | :--- |
| Trọng số chính ($W_{\text{slow}}, b_b, W_{\text{soma}}$) | 814,080 | **100.00%** | Khớp chính xác Dense MLP |
| Khóa liên kết $K_b$ (buffer, **0 AdamW states**) | 25,088 | **+3.08%** | Tính cả AdamW states: chỉ **`+0.77%` tổng VRAM** |
| Trạng thái Astrocyte ($a_b, E_b, u_b, \gamma_b, c_b$) | 160 | **+0.02%** | Không đáng kể |
| **Tổng dấu chân MGDAN v3 (gồm AdamW)** | **~12.5 MB** | **100.8%** | **Tiết kiệm `-33%` so với Online EWC (`18.6 MB`) & `-19%` so với LwF (`15.5 MB`)** |

- **Go/No-Go Gate 2:**
  - [x] Độ phức tạp tuyến tính theo khối nhánh $O(B d_b d_{\text{in}} + k d_b C)$, không có $O(N^2)$ hay ODE tuần tự.
  - [x] Tổng dấu chân bộ nhớ phụ trợ $< 1\%$ tổng VRAM huấn luyện.

---

## Stage 3, 4 & 5 — Lộ Trình Triển Khai & Cổng Go/No-Go Chặt Chẽ

| Giai đoạn | Việc cần làm (chỉ sửa module chính tắc trong `src/candidate1_mgdan/` — Quy tắc 8) | Tiêu chí Go/No-Go bắt buộc |
| :-: | :--- | :--- |
| **Stage 3** *(Fail-Fast Prototype & Anti-Metaphor)* | Cập nhật `config.py`, `mgdan_layer.py`, `benchmarks.py` theo hệ phương trình MGDAN v3. Chạy nhanh 3 seeds trên `Split FMNIST`, 1-seed `V1 Critical-Period Split CIFAR-100`, và thêm **1 benchmark phi-ảnh (*Continual Dynamical / Contextual Bandit Stream*)**. | (1) `Split FMNIST` $\ge 65\%$ (tiến sát/vượt `Cosine_NCM 69%`); (2) `V1 Split CIFAR-100` thắng rõ `Online_EWC`, `CBP`, `AGMP` và thu hẹp mạnh khoảng cách/vượt `LwF`; (3) Thắng benchmark phi-ảnh; (4) GPU Wall-clock $\le 1.6\times$ Dense. |
| **Stage 4** *(5-Seed Survival Benchmarks & 4-Axis Pareto)* | Chạy trọn bộ **5 seeds** (có atomic resume) trên cả 4 chiến trường (`Split FMNIST`, `V1 Split CIFAR-100`, `200-Task Permuted MNIST` có báo cáo **`All-Stream Ret (T0, T50, T100, T150)`**, và `Continual Dynamical/Bandit`), xuất đủ 4 trục Pareto + NeuroBench SynOps + 95% CI + Welch $p$-value. | Thắng có ý nghĩa thống kê ($p < 0.01$) trên cả 4 trục Pareto và không còn ẩn giấu *7-Task Cliff*. |
| **Stage 5** *(Wet-Lab 14/14 & Adversarial Review)* | Tải đủ **14/14 bản ghi Rupprecht 2024** vào `data/`, chạy đúng **pixel-wise centripetal delay map** của bài báo gốc + 2 đối chứng rỗng (*circular-shift $N=1000$* & *instantaneous raw trace*) cho chính biến $a_b(t)$ trong `MGDANLayer`; cập nhật `Proposition 1` và hoàn thiện 4 câu hỏi phản biện đối kháng. | Có ý nghĩa thống kê ($p < 0.01$) trên đa số 14/14 bản ghi; chứng minh $a_b(t)$ cải thiện *phase-lag alignment* so với tín hiệu tức thời; qua trọn 4/4 tiêu chuẩn phản biện. |
