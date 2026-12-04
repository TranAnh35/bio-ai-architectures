# Stage 1 & 2 — Mathematical Operator & Hardware Compatibility Spec

- **Tên toán tử / Kiến trúc:** **MGDAN** — *Metabolically-Gated Dendritic–Astrocyte Dual-Substrate Network* (Ứng viên 1)
- **Liên kết Scorecard:** [01_gap_scorecard.md](./01_gap_scorecard.md)
- **Ngày hoàn thiện:** `2026-12-04`

---

## 1. Bóc tách Bất biến Động lực học (Stage 1)

| Thành phần y sinh | Giữ hay Bỏ? | Vai trò toán học / Lý do |
| :--- | :-: | :--- |
| **Phân khoang nhánh gai chủ động (Active Dendritic Branches)** *(Sehgal et al., Nat. Neurosci. 2025)* | **Giữ** | Tạo $B$ khoang tính toán song song ($h_b$) với trường tiếp nhận cục bộ có cấu trúc $d_s \le d_{\text{in}}$, cho phép khóa/tái sinh độc lập từng nhánh mà không làm nhiễu toàn bộ thân tế bào. |
| **Hai chất nền nhanh/chậm — Synaptic Caching & Neo KIBRA–$\text{PKM}\zeta$** *(Li & van Rossum 2020/2024; Tsokas et al. 2024; Gershman 2023)* | **Giữ (dạng low-rank)** | Tách trọng số chậm đã củng cố ($W_{\text{slow}}^{(b)}$) khỏi bộ đệm khớp thần kinh nhanh bậc thấp ($U^{(b)} V^{(b)\top}, r_c \ll d_b$) để hấp thụ biến động tức thời rồi chỉ hợp nhất (consolidate) các thay đổi bền vững. |
| **Mặt phẳng tế bào hình sao bậc thấp & vi miền $\text{Ca}^{2+}$** *(Kozachkov et al. 2023/2025; Cahill et al. 2024; Dewa et al. 2025)* | **Giữ** | Tích phân năng lượng hoạt động bình phương của các nhánh qua nút cổ chai $R \ll B$ ($O(B \cdot R)$), tạo tương tác bậc bốn hiệu dụng ($T_{ijkl}$) điều biến độ lợi nhánh và điều phối cân bằng nội môi (homeostasis) theo miền. |
| **Cổng chuyển hóa & Nợ năng lượng (ANLS / Glycogen / Adenosine)** *(Marty-Lombardi et al. 2024; Dang et al. 2024)* | **Giữ** | Biến vô hướng theo nhánh $E_b(t) \in [0, 1]$ (ngân sách dẻo khả dụng; nợ chuyển hóa $D_b = 1 - E_b$) tự động khóa độ dẻo nhánh hữu ích đã bão hòa (chống quên) và kích hoạt tái sinh chọn lọc nhánh bất hoạt (chống mất độ dẻo) mà **không cần Task-ID**. |
| **Ống nano nhánh gai (DNTs)** *(Chang et al., Science 2025)* | **Bỏ (v1)** | Vai trò tính toán ở não khỏe mạnh chưa được chứng minh thực nghiệm; lược bỏ để tránh phình bề mặt định tuyến ngang và giữ lõi bất biến tối giản. |
| **Chi tiết sinh hóa ướt** *(kênh ion, bơm $\text{Na}^+/\text{K}^+$, chu trình Krebs, khuếch tán vật lý MCT2/MCT4, $\text{IP}_3$)* | **Bỏ** | Chỉ phục vụ duy trì sinh lý tế bào sống, không tạo thêm lợi thế tính toán hay bất biến động lực học trên GPU. |
| **Trạng thái phụ trợ cấp từng khớp thần kinh** *(kiểu Fisher EWC / SI $\Omega_{ij}$)* | **Bỏ (Cấm)** | Phá vỡ đường biên Pareto VRAM ($+2\text{--}3\times|\theta|$); thay hoàn toàn bằng trạng thái cấp nhánh $O(B)$ và bộ đệm bậc thấp $O(B r_c (d_b + d_s))$. |

---

### Phương trình trạng thái tối giản (3 thang thời gian, không cần Task-ID / biên tác vụ)

Xét một tầng MGDAN ánh xạ đầu vào $x \in \mathbb{R}^{d_{\text{in}}}$ sang đầu ra thân tế bào $y \in \mathbb{R}^{d_{\text{out}}}$ gồm $B$ **nhánh gai** (mỗi nhánh có chiều $d_b = H/B$, nhận lát đầu vào cấu trúc $x^{(b)} \in \mathbb{R}^{d_s}$) và $R$ **miền tế bào hình sao** ($R \ll B$, ma trận gán miền $P \in \mathbb{R}_{\ge 0}^{R \times B}, \sum_r P_{rb} = 1$).

```text
=== 1. THANG NHANH (t ~ ms | Forward Pass) ===
# Hai chất nền: Trọng số chậm W_slow^(b) [d_b x d_s] + Bộ đệm nhanh low-rank U^(b) V^(b)^T (rank r_c)
z_b(x) = W_slow^(b) x^(b) + U^(b) (V^(b)^T x^(b)) + beta_b

# Độ lợi nhánh gai điều biến bởi trạng thái tế bào hình sao a(t) in R^R (tương tác bậc 4 hiệu dụng)
g_b(a) = sigmoid( (P^T W_a a(t))_b )
h_b(x) = SiLU( z_b(x) ) * g_b(a)

# Tích hợp thân tế bào (Somatic Readout)
y = sum_{b=1}^{B} W_soma^(b) h_b(x)


=== 2. THANG TRUNG (t ~ s/min | Online Dual-Substrate Update & Synaptic Caching) ===
# (a) Bộ đệm nhanh học liên tục với độ suy giảm nhẹ (volatile labile cache)
U^(b) <- (1 - lambda_c) U^(b) - eta_fast * grad_{U^(b)} L
V^(b) <- (1 - lambda_c) V^(b) - eta_fast * grad_{V^(b)} L

# (b) Cổng độ dẻo chuyển hóa (Metabolic Plasticity Gate) dựa trên ngân sách tương đối trong miền astrocyte
#     Đảm bảo không bao giờ bị "đóng băng toàn mạng" (plasticity freeze) ngay cả sau >= 5.000 tác vụ
E_bar_b = (P^T P E(t))_b / (P^T P 1)_b                               # Ngân sách trung bình trong miền
gamma_b(t) = sigmoid( alpha_g * (E_b(t) - E_bar_b + delta_spare) )   # gamma_b -> 0 nếu nhánh nợ cao; -> 1 nếu nhánh rảnh

# (c) Cập nhật trọng số chậm có cổng chuyển hóa + Củng cố bộ đệm (Synaptic Caching Consolidation)
#     psi_b(t) in [0, 1]: cổng củng cố mở khi bộ đệm có độ bền vững p_b(t) vượt ngưỡng và nhánh còn năng lượng
W_slow^(b) <- W_slow^(b) - eta_slow * gamma_b(t) * grad_{W_slow^(b)} L + kappa_cons * psi_b(t) * (U^(b) V^(b)^T)
U^(b)      <- (1 - kappa_cons * psi_b(t)) * U^(b)                    # Xả bộ đệm sau khi đã củng cố vào W_slow


=== 3. THANG CHẬM (t ~ hours | Low-Rank Astrocyte Ca2+ Sheet & Targeted Rejuvenation) ===
# (a) Năng lượng hoạt động nhánh (bậc 2) -> Tích phân chậm vào mặt phẳng astrocyte a(t) in R^R
s_b(t)   = || h_b(x) ||_2^2 / d_b                                    # O(B)
a(t + 1) = (1 - 1/tau_a) a(t) + (1/tau_a) * tanh( P s(t) )           # O(B * R)

# (b) Theo dõi độ hữu ích & tỷ lệ hoạt động cấp nhánh (O(B), không phải O(|theta|))
u_b(t + 1)   = (1 - 1/tau_u) u_b(t)   + (1/tau_u) * ( ||h_b||_1 * ||W_soma^(b)||_F / d_b )
rho_b(t + 1) = (1 - 1/tau_u) rho_b(t) + (1/tau_u) * mean( |h_b| > eps_dormant )

# (c) Động lực học ngân sách chuyển hóa E_b(t) in [0, 1] (tiêu hao khi hữu ích & hoạt động; hồi phục khi nhàn rỗi)
E_b(t + 1) = clip_{[0, 1]}( E_b(t) - alpha_spend * rho_b * u_hat_b + alpha_rec * (1 - rho_b) * (1 - u_hat_b) )

# (d) Tái sinh Nhánh Chọn lọc (Targeted Branch Rejuvenation — Giải mâu thuẫn CBP vs. Forgetting):
#     Nếu nhánh b bất hoạt/hữu ích thấp (u_hat_b < theta_rejuv) dưới tải miền cao (a_r > theta_load):
#       - Tái khởi tạo W_slow^(b) (Kaiming), xóa sạch U^(b), V^(b) <- 0
#       - Đặt W_soma^(b) <- 0  ==> Đảm bảo ĐẦU RA TỨC THỜI TRÊN TÁC VỤ CŨ KHÔNG BỊ NHIỄU (0% perturbation)
#       - Nạp lại ngân sách E_b <- 1.0 (nhánh sẵn sàng hấp thụ tác vụ mới với gamma_b ~ 1)
```

---

### Lập luận Tính mới Cấp Toán tử (Chống tái đóng gói ẩn dụ)

- **Tại sao không thể tái tạo bằng MLP/Transformer lớn hơn + regularization (L2, Dropout, Shrink-and-Perturb) hay CBP?**
  1. **Khác biệt định tính với L2 / Shrink-and-Perturb:** L2 và Shrink-and-Perturb co trọng số *đồng nhất* trên toàn mạng, nên để duy trì độ dẻo qua hàng nghìn tác vụ chúng bắt buộc phải **xóa dần tri thức cũ**. Ngược lại, cổng chuyển hóa $\gamma_b(t)$ tạo ra **phân hóa độ dẻo phi-đồng nhất có cân bằng nội môi theo miền**: nhánh có nợ chuyển hóa cao ($E_b \to 0$) bị khóa chặt ($\gamma_b \to 0$) để giữ tri thức cũ, trong khi nhánh rảnh ($E_b \to 1$) mở dẻo tối đa ($\gamma_b \to 1$).
  2. **Khác biệt định tính với Continual Backprop (CBP):** CBP tái khởi tạo nơ-ron ít hữu ích nhưng *không có cơ chế khóa nhánh đã củng cố* và *không có bộ đệm nhanh tách biệt*, nên thất bại khi đòi hỏi đồng thời học mới dài hạn và bảo toàn tri thức cũ replay-free. MGDAN tách pha hấp thụ nhiễu/thay đổi tức thời vào bộ đệm bậc thấp $(U, V)$ rồi mới hợp nhất chọn lọc vào $W_{\text{slow}}$, và chỉ tái sinh nhánh bất hoạt với $W_{\text{soma}}^{(b)} \leftarrow 0$ (bảo toàn 100% ánh xạ cũ).
  3. **Khác biệt định tính với SwiGLU MLP / Top-$k$ MoE:** Độ lợi nhánh $g_b(a(t))$ không phụ thuộc tức thời vào chỉ mẫu hiện tại $x_t$ (như router MoE tĩnh), mà phụ thuộc vào **tích phân bậc hai thang chậm $a(t)$** của mặt phẳng astrocyte, tạo ký ức ngữ cảnh kéo dài qua nhiều bước mà không cần Task-ID.

- **Đặc tính định tính kỳ vọng (Bất biến kiểm chứng ở Stage 3–4):**
  1. **Giữ vững Effective Rank & khống chế Dormant Unit Ratio $< 5\%$** qua hàng nghìn tác vụ không dừng (tương đương hoặc tốt hơn CBP).
  2. **Giảm mạnh Quên thảm họa trên Class-IL không replay** so với CBP, Shrink-and-Perturb và Dense MLP ngang tham số (nơi các phương pháp chống mất độ dẻo thuần túy sụp đổ).
  3. **Tự cân bằng không đóng băng (Zero Plasticity Freeze):** Nhờ chuẩn hóa tương đối theo miền $E_b - \bar{E}_{\text{domain}}$, mạng duy trì tỷ lệ nhánh dự phòng ổn định ngay cả khi số tác vụ tiến ra rất lớn.

---

## 2. Cú nhảy Tương thích Phần cứng (Stage 2)

- **Nút thắt gốc đã nhận diện:**
  - `[ ] ODE tuần tự` *(đã chuyển sang cập nhật Euler rời rạc 1 bước dạng đóng cho $a(t), E_b(t)$)*
  - `[ ] Vòng lặp thư giãn` *(không dùng vòng lặp thư giãn)*
  - `[x] Attention / Tripartite O(N^2)` $\rightarrow$ **Đã khử** bằng mặt phẳng astrocyte bậc thấp $O(B \cdot R)$ với $R \ll B$.
  - `[x] Độ thưa phi cấu trúc` $\rightarrow$ **Đã khử** bằng nhánh gai gom khối chạy dense batched GEMM.

- **Phép xấp xỉ / Biến đổi phần cứng áp dụng:**
  1. **Batched Dense GEMM cho nhánh gai:** Không dùng mặt nạ nhị phân (`weight * mask`). Toàn bộ $B$ nhánh được lưu thành tensor liên tục `W_slow: [B, d_b, d_s]` và tính song song trong **1 lời gọi kernel GPU duy nhất** qua `torch.einsum("bns,bds->bnd", x_grouped, W_slow)` hoặc `torch.bmm` (tận dụng tối đa Tensor Cores).
  2. **Bộ đệm khớp thần kinh bậc thấp (Low-Rank Synaptic Cache):** Thay vì lưu ma trận bộ đệm dày đặc $\Delta W \in \mathbb{R}^{B \times d_b \times d_s}$ ($+100\%$ VRAM), biểu diễn dạng phân tích $U \in \mathbb{R}^{B \times d_b \times r_c}, V \in \mathbb{R}^{B \times d_s \times r_c}$ ($r_c \in \{4, 8\}$), chỉ tốn $\sim 10\text{--}13\%$ VRAM và tính bằng 2 phép `bmm` nhỏ.
  3. **Cập nhật Astrocyte & Cổng chuyển hóa không đồng bộ nhẹ:** Toàn bộ trạng thái thang chậm ($a, E, u, \bar{\rho}$) chỉ có kích thước $O(R + 3B)$ ($\sim 0.05\%$ VRAM), cập nhật bằng phép toán vector hóa thuần túy (không vòng lặp Python theo nhánh).

- **Độ phức tạp tính toán (mỗi mẫu, 1 tầng):**
  - **Thời gian:** $O\!\big(B d_b d_s + B r_c (d_b + d_s) + B R\big)$ — tuyến tính theo kích thước nhánh, **không có số hạng $O(N^2)$**. Với $d_s = 0.75 d_{\text{in}}, r_c = 4$, tổng FLOPs $\approx \mathbf{85.2\%}$ so với tầng dày đặc $H \times d_{\text{in}}$.
  - **Bộ nhớ trạng thái phụ trợ:** $O\!\big(B r_c (d_b + d_s) + 3B + R\big)$.

---

## 3. Kiểm toán Bộ nhớ Tham số Phụ trợ (Memory Break-Even Audit)

Xét chuẩn đối chiếu **Dense Linear Baseline** ($d_{\text{in}} = 512, H = 512$, $|\theta_{\text{dense}}| = 262{,}144$ tham số FP32) so với **MGDAN** ($B = 16$ nhánh, $d_b = 32$, $r_c = 4$, $R = 4$ miền astrocyte) ở hai chế độ:
- **Chế độ A (Dense-Input MGDAN, $d_s = 512$):** Mỗi nhánh thấy toàn bộ đầu vào.
- **Chế độ B (Structured-LRF MGDAN, $d_s = 384$, độ thưa có cấu trúc $25\%$):** Mỗi nhánh thấy một trường tiếp nhận cục bộ chồng lấn 384 chiều (khớp nguyên lý LRF của Chavlis & Poirazi 2025).

| Thành phần lưu trữ | Kích thước tensor (Chế độ B: $d_s=384$) | Số floats | % so với Dense Baseline | Ghi chú tối ưu / So sánh đối thủ |
| :--- | :--- | --: | :-: | :--- |
| Trọng số chính $W_{\text{slow}}$ | `[16, 32, 384]` | 196,608 | **75.00%** | Chạy `torch.bmm` dày đặc trên Tensor Cores |
| Bộ đệm nhanh bậc thấp $U, V$ | `[16, 32, 4]` + `[16, 384, 4]` | 26,624 | **10.16%** | Rank $r_c = 4$; dùng SGD/momentum thay AdamW để tiết kiệm thêm $2\times$ trạng thái optimizer |
| Mặt phẳng Astrocyte ($P, W_a$) & trạng thái ($a, E, u, \bar{\rho}$) | `[4, 16]` + `[4, 4]` + `4 + 3×16` | 132 | **0.05%** | Không đáng kể so với EWC ($+200\%$) & SI ($+200\text{--}300\%$) |
| **Tổng dấu chân bộ nhớ (Chế độ B)** | — | **223,364** | **85.21%** | **Đạt hòa vốn vượt chuẩn ($\le 100\%$)** cả trọng số lẫn trạng thái phụ trợ |
| *(Tham chiếu) Tổng dấu chân Chế độ A ($d_s=512$)* | `[16, 32, 512]` + cache + astro | *297,092* | *113.33%* | Dùng khi cần so sánh khớp đúng $100\%$ đầu vào toàn cục |
| *(Tham chiếu) Dense + EWC (Fisher)* | `W` + `W*` + `F` | *786,432* | *300.00%* | Bị bẫy bộ nhớ phụ trợ $O(|\theta|)$ |

> **Kết luận kiểm toán bộ nhớ:** Chỉ cần độ thưa có cấu trúc theo nhánh $\ge 15\%$ ($d_s \le 0.85 d_{\text{in}}$), MGDAN **hòa vốn hoàn toàn ($< 100\%$ tổng VRAM)** kể cả khi tính gộp bộ đệm khớp thần kinh nhanh, mặt phẳng astrocyte và biến chuyển hóa — vượt xa ngưỡng hòa vốn 43–74% của các mô hình có bảng độ trễ từng khớp.

---

## 4. Quyết định Go/No-Go Gate 1 & 2
- **Trạng thái:** `[x] GO` / `[ ] REVISE` / `[ ] NO-GO`
- **Kiểm tra đủ điều kiện Gate 1 & 2:**
  - [x] Hệ phương trình 3 thang thời gian tường minh, không phụ thuộc Task-ID hay biên tác vụ.
  - [x] Trả lời rõ tính mới cấp toán tử so với L2/Shrink-and-Perturb, CBP, SwiGLU/MoE và AGMP.
  - [x] Độ phức tạp tính toán $\le O(N \log N)$ (thực tế tuyến tính theo khối nhánh $O(B d_b d_s + B R)$) và chạy 100% batched dense GEMM trên GPU.
  - [x] Đã lượng hóa toàn bộ dấu chân bộ nhớ phụ trợ và đạt điểm hòa vốn $\le 100\%$ (85.2% ở Chế độ B).
