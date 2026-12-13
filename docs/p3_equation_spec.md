# P3 Frozen Equation Specification — Unified Superposed Dendrite–Astrocyte Syncytium

**Trạng thái:** `FROZEN — MILESTONE 1 APPROVED & IMPLEMENTED (MILESTONE 2)`  
**Code & Tests:** `src/candidate1_mgdan/p3_syncytium.py`, `tests/test_p3_syncytium.py`, `tests/test_repo_guardrails.py`  
**Tầm nhìn gốc:** Ứng viên 1 trong `b_n_chi_n_l_c_bio_ai_chu_n_nature.html` — nén gọn thành **1 hệ phương trình hợp nhất duy nhất** giữa nhánh gai dùng chung (nhanh) và mạng lưới Syncytium $M$ tế bào hình sao (chậm) xuyên tầng.

---

## 1. Nguyên lý Sinh học Cốt lõi (Candidate 1 Unified P3)

1. **Trí nhớ Chồng chập trên Không gian con (Superposed Subspace / Engram Memory — bỏ tư duy "chia ô khóa vùng"):**
   - **100% nơ-ron dùng chung** cho mọi nhiệm vụ (bảo toàn chia sẻ đặc trưng / *positive transfer* và *mixed selectivity*, thay vì chia $K$ ô cố định như PackNet/XdG/MoE).
   - Thay vì khóa từng ô nơ-ron, mạng $M$ tế bào hình sao ($M \ll d_{\text{in}}$) lưu **cơ sở không gian con bậc thấp** $U^{(l)} \in \mathbb{R}^{M \times d_{\text{in}}}$ cùng mức củng cố chuyển hóa $a^{(l)} \in \mathbb{R}_{\ge 0}^M$.
   - Ký ức được mã hóa theo **tổ hợp phân bố (combinatorial engram)** trên cả $M$ tế bào hình sao, đồng thời bảo vệ đầu ra cũ theo **hướng không gian con** (mọi phương trực giao trên chính các nơ-ron đó vẫn dẻo 100%).
2. **Mạng lưới Syncytium đa Tế bào Hình sao xuyên tầng (Cross-Layer Astrocyte Syncytium):**
   - **1 astrocyte ↔ nhiều nơ-ron** (*synaptic islands*): ma trận khớp nối $B^{(l)} \in \mathbb{R}^{d_{\text{out}} \times M}$ chiếu từ $M$ tế bào hình sao tới toàn bộ nhánh gai trong tầng.
   - **Liên thông ngang (Gap Junctions):** trực giao hóa cục bộ theo quy luật Sanger/Oja (tránh các tế bào hình sao sụp vào cùng 1 hướng) và cân bằng áp suất chuyển hóa $\tilde{a}_m = a_m - \min_j a_j$ (chống chết độ dẻo trên Permuted MNIST).
   - **Liên thông dọc xuyên tầng (Interlaminar Astrocytes):** dòng ngữ cảnh dư chuẩn hóa $q^{(l)}(x) \in \mathbb{R}^M$ chạy xuyên suốt từ tầng $1 \to L$ bất kể chiều nơ-ron giữa các tầng khác nhau.
3. **Thống nhất 100% từ tầng 1 đến tầng đầu ra cuối (`l = 1..L`):**
   - Tầng classifier cuối cùng cũng chính là 1 tầng P3 (`is_output=True`, bỏ `SiLU`), tự động được bảo vệ không gian con trước recency bias — **bỏ hoàn toàn `AstrocyticAssociativeReadout`, Ridge `G_gram`, và shortcut `x_hat`**.

---

## 2. Hệ Phương trình Hợp nhất (3 phương trình, `train == eval` bit-exact)

Xét tầng P3 thứ $l \in \{1, \dots, L\}$ ánh xạ $x^{(l)} \in \mathbb{R}^{d_{\text{in}}} \to y^{(l)} \in \mathbb{R}^{d_{\text{out}}}$ cùng mạng Syncytium gồm $M$ tế bào hình sao:

- **Tham số học được (Backprop):**
  - $W^{(l)} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$: trọng số nhánh gai cơ sở (Basal synapses).
  - $B^{(l)} \in \mathbb{R}^{d_{\text{out}} \times M}$: khớp nối nhánh gai đỉnh ↔ $M$ tế bào hình sao, **khởi tạo $= 0$** (bảo đảm tại $t = 0$: $g^{(l)}(x) \equiv 1$, đồng nhất 100% với DenseMLP).
- **Trạng thái chậm tế bào hình sao (non-backprop buffers):**
  - $U^{(l)} \in \mathbb{R}^{M \times d_{\text{in}}}$: cơ sở không gian con chuẩn hóa từng hàng ($\|u_m\|_2 = 1$), **khởi tạo trực chuẩn bằng QR** ($U U^\top = I_M$, bộ nhớ chỉ $O(M \cdot d_{\text{in}})$ — nhỏ hơn $H/M$ lần so với lưu $H \times d_{\text{in}}$).
  - $a^{(l)} \in \mathbb{R}_{\ge 0}^M$: nợ chuyển hóa tích lũy của $M$ chế độ (modes), **khởi tạo $= 0$**.

---

### (Eq. 1) Forward — Mạng Syncytium Xuyên tầng & Điều biến Bậc bốn $T_{ijkl}$

Đặt $\hat{x}^{(l)} = \text{RMSNorm}(x^{(l)}) \in \mathbb{R}^{d_{\text{in}}}$.

1. **Cảm nhận tiền khớp thần kinh & Truyền ngữ cảnh dọc xuyên tầng ($q^{(0)} = 0$):**
   $$r^{(l)}(x) = U^{(l)} \hat{x}^{(l)} \in \mathbb{R}^M, \qquad q^{(l)}(x) = \text{RMSNorm}\!\Big(r^{(l)}(x) + q^{(l-1)}(x)\Big) \in \mathbb{R}^M$$
2. **Điều biến mềm nhánh gai (Basal × Astrocyte Coincidence — không `top_k` cắt chiều):**
   $$u^{(l)}(x) = \phi\!\big(W^{(l)} \hat{x}^{(l)}\big), \qquad \phi = \begin{cases} \text{SiLU} & (\text{hidden layers}) \\ \text{Identity} & (\text{output layer, } \texttt{is\_output=True}) \end{cases}$$
   $$g^{(l)}(x) = 1 + \tanh\!\big(B^{(l)} q^{(l)}(x)\big) \in (0, 2)^{d_{\text{out}}}, \qquad y^{(l)}(x) = g^{(l)}(x) \odot u^{(l)}(x)$$

---

### (Eq. 2) Động lực học Tế bào Hình sao Chậm — Sanger/Oja Trực giao & Nợ Chuyển hóa (`training=True`)

Với batch đầu vào chuẩn hóa $\hat{X} \in \mathbb{R}^{B \times d_{\text{in}}}$ (detached), chiếu lên $M$ tế bào hình sao:

$$R = \hat{X} (U^{(l)})^\top \in \mathbb{R}^{B \times M}, \qquad e_m = \frac{1}{B} \sum_{b=1}^{B} R_{b, m}^2 \ge 0$$

1. **Cập nhật cơ sở không gian con $U^{(l)}$ (Sanger's Generalized Hebbian Rule — trực giao hóa cục bộ qua kênh khe ngang, có nhân độ dẻo $\gamma^{(l)}$ để giữ nguyên phương cũ):**
   $$\Delta U = \frac{1}{B} R^\top \hat{X} - \text{tril}\!\left(\frac{1}{B} R^\top R\right) U^{(l)}$$
   $$U^{(l)} \leftarrow \text{row-normalize}\!\left(U^{(l)} + \frac{1}{\tau}\, \text{diag}\!\big(\gamma^{(l)}\big)\, \Delta U\right)$$
2. **Cập nhật nợ chuyển hóa bất biến thang đo $a^{(l)}$:**
   $$a_m^{(l)} \leftarrow a_m^{(l)} + \frac{1}{\tau}\, \gamma_m^{(l)}\, \frac{e_m}{\sum_{j=1}^{M} e_j + \varepsilon}$$

---

### (Eq. 3) Cân bằng Nội môi Syncytium & Bảo vệ Không gian con bằng Woodbury Bậc thấp

1. **Cân bằng áp suất chuyển hóa qua kênh khe (đảm bảo luôn tồn tại ít nhất 1 mode có $\gamma_m = 1.0$, chống mất độ dẻo trên Permuted MNIST không cần ngưỡng cứng):**
   $$\tilde{a}_m^{(l)} = a_m^{(l)} - \min_{j \in \{1..M\}} a_j^{(l)} \ge 0, \qquad \gamma_m^{(l)} = \exp\!\big(-\alpha\, \tilde{a}_m^{(l)}\big) \in (0, 1]$$
2. **Trở kháng chuyển hóa dị hướng trên bước cập nhật thực tế $\Delta W^{(l)} = W_{\text{after}}^{(l)} - W_{\text{prev}}^{(l)}$ (Step-Level Woodbury — bảo toàn trực giao 100% dưới cả SGD lẫn AdamW):**
   Đặt trọng số trở kháng đồng nhất đại số $\lambda_m = \gamma_m^{-1} - 1 = \operatorname{expm1}(\min(\alpha\, \tilde{a}_m^{(l)}, 16))$ và $\tilde{U} = \text{diag}(\sqrt{\lambda})\, U^{(l)} \in \mathbb{R}^{M \times d_{\text{in}}}$. Theo đồng nhất thức Woodbury chính xác cho $(I_{d_{\text{in}}} + \tilde{U}^\top \tilde{U})^{-1}$:
   $$\Delta W^{\text{eff}} = \Delta W - \Big(\Delta W \tilde{U}^\top\Big) \big(I_M + \tilde{U}\tilde{U}^\top\big)^{-1} \tilde{U}$$
   - Khi $U$ trực chuẩn: $(I_d + \tilde{U}^\top \tilde{U})^{-1} u_m = \frac{1}{1 + \gamma_m^{-1} - 1} u_m = \gamma_m u_m$ — thống nhất chính xác cùng hệ số $\gamma_m$ trên cả $U$, $B$ và $W$.
   - Chiếu trực tiếp bước cập nhật $\Delta W$ (thay vì chỉ chiếu gradient trước AdamW) ngăn phép chia $1/\sqrt{v_{ij}}$ của AdamW phá vỡ tính trực giao, đồng nhất bit-exact với chiếu gradient dưới SGD.
   - Ma trận $S_M = I_M + \tilde{U}\tilde{U}^\top \in \mathbb{R}^{M \times M}$ luôn đối xứng xác định dương chặt ($\lambda_{\min}(S_M) \ge 1.0$), chi phí $O(M^2 d_{\text{in}} + M^3)$.
3. **Bảo vệ khớp nối astrocyte $B^{(l)}$:** cột $m$ của bước cập nhật $\Delta B^{(l)} = B_{\text{after}}^{(l)} - B_{\text{prev}}^{(l)}$ nhân trực tiếp với $\gamma_m^{(l)}$:
   $$\Delta B_{:, m}^{\text{eff}} = \gamma_m^{(l)}\, \Delta B_{:, m}$$

---

### (Eq. 4) Online Boundary-Free WP + TP Fusion & Batch-Active Local Loss (ADR #4 — 0 tham số vật lý mới)

Để giải đồng thời **WP** (Within-Task Prediction) và **TP** (Inter-Task OOD Calibration, khớp định lý Lean `P3_1_inter_task_logit_bias_impossibility`) mà **không dùng shortcut `x_hat`, không dùng replay, không cần `on_task_end`**:

1. **Trạng thái nguyên mẫu ẩn trực tuyến $\mu \in \mathbb{R}^{C \times d_{\text{model}}}$ (`+10 KB` cho 10×256, dùng chính hằng thời gian `1/tau` của P3):**
   Với các lớp $c \in S_b$ xuất hiện trong mini-batch hiện tại (lấy trực tiếp từ `targets`, không dùng `task_id`):
   $$\mu_c \leftarrow \left(1 - \frac{1}{\tau}\right)\mu_c + \frac{1}{\tau}\,\overline{\hat{h}}_c \qquad \big(\hat{h} = \text{normalize}(h),\; \text{khởi tạo trực tiếp lần đầu thấy } c\big)$$
2. **Batch-Active Local Cross-Entropy (vectorized 100%, zero `.item()` sync, không đẩy gradient âm vô căn cứ lên lớp vắng mặt):**
   $$\mathcal{L}_{\text{local}} = \text{CE}\big(\text{mask}_{S_b}(\text{logits}),\, y\big)$$
3. **Hợp nhất chuẩn hóa WP + TP lúc `eval()` (`use_tp_readout=True`):**
   $$\text{score}(x) = \tfrac{1}{2}\,\text{zscore}\big(\text{WP}(x)\big) + \tfrac{1}{2}\,\text{zscore}\big(\hat{h}(x)\hat{\mu}^\top\big)$$

---

## 3. Whitelist Tham số Đóng băng (`P3Layer.__init__`)

> **Cơ chế ép bằng máy (Milestone 2):** Unit test trong `tests/test_repo_guardrails.py` dùng `inspect.signature(P3Layer.__init__)` kiểm tra 1-1 với bảng dưới đây. Cấm thêm tham số ngoài whitelist nếu chưa có ADR phê duyệt.

| Tham số | Loại | Ý nghĩa | Miền hợp lệ |
|---|---|---|---|
| `d_in`, `d_out` | Kiến trúc | Chiều đầu vào / đầu ra | `int > 0` |
| `num_astrocytes` ($M$) | Kiến trúc | Số tế bào hình sao trong mạng Syncytium | `int >= 1` (mặc định `16`) |
| `is_output` | Kiến trúc | Tắt `SiLU` cho tầng logits cuối | `bool` (mặc định `False`) |
| `tau` ($\tau$) | **Vật lý (1/2)** | Hằng thời gian tích phân chậm của tế bào hình sao | `float > 1.0` |
| `alpha` ($\alpha$) | **Vật lý (2/2)** | Cường độ trở kháng chuyển hóa không gian con | `float >= 0.0` |
| `use_modulation` | Cờ Ablation | Bật/tắt điều biến $g^{(l)} = 1 + \tanh(B^{(l)} q^{(l)})$ | `bool` (mặc định `True`) |
| `use_interlaminar` | Cờ Ablation | Bật/tắt liên thông dọc $+ q^{(l-1)}$ | `bool` (mặc định `True`) |

**Ma trận Ablation sạch tuyệt đối (0 confound):**
- `alpha=0, use_modulation=False` $\equiv$ **DenseMLP chuẩn** (`RMSNorm → Linear → SiLU`).
- `use_modulation=False, alpha>0` $\to$ tách riêng **Woodbury Subspace Protection** (đối chứng trực tiếp kiểu OWM bậc $M$).
- `alpha=0, use_modulation=True` $\to$ tách riêng **Tương tác Astrocyte bậc bốn $T_{ijkl}$**.
- `use_interlaminar=False` $\to$ tách riêng **Liên thông dọc xuyên tầng**.

---

## 4. Danh sách Cấm & 3 Rủi ro Trung thực cần Kiểm chứng ở Mốc 3

### Danh sách Cấm
1. **Cấm nạng chống `x_hat` shortcut** (không nhánh Ridge Regression chép input thô ra đầu ra).
2. **Cấm hằng số heuristic dính thang đo dataset** (`loss_thresh`, `local_decay_k`, `inv_two_sigma_sq`, `shift_gate`...).
3. **Cấm thêm module phụ rời rạc** ngoài 3 phương trình trên.
4. **Không đặt ngưỡng đánh rớt tốc độ cứng** (`<= 2.5x`); báo cáo `speed_ratio` trong bảng Pareto 4 trục.

### 3 Rủi ro Toán–Thực nghiệm cần đo thẳng ở Mốc 3
- **Rủi ro A — Trần hạng $M$ của không gian con:** Nếu dữ liệu nhiều task vượt $M$ phương chính, Woodbury bậc $M$ chỉ bảo vệ $M$ hướng mạnh nhất → cần quét $M \in \{8, 16, 32, 64\}$ và báo cáo Pareto VRAM/Accuracy.
- **Rủi ro B — Trôi đặc trưng qua chiều sâu $L$:** Ở tầng $l \ge 2$, nếu biểu diễn từ tầng dưới $x^{(l)}(x_{\text{old}})$ lệch nhẹ, nó có thể trượt khỏi không gian con $U^{(l)}$ → cần đo drift thực tế trên mạng 2–3 tầng.
- **Rủi ro C — Chứng minh Delta so với OWM:** Bắt buộc so `P3 Full` với `P3 w/o Modulation` (`use_modulation=False`) để chứng minh tương tác bậc bốn $T_{ijkl}$ + liên thông dọc xuyên tầng thực sự tạo giá trị vượt trội so với chiếu trực giao thuần túy.

---

## 5. Decision Log (ADR)

| Ngày | Quyết định | Lý do | Trạng thái |
|---|---|---|---|
| 2026-12-13 | **ADR #1:** Chọn P3 (1 hệ phương trình hợp nhất Dendrite–Astrocyte), bỏ Lean-first rời rạc & bỏ hard speed gate | MGDAN cũ chắp vá >20 tham số heuristic, phụ thuộc shortcut `x_hat`, Lean toy không bảo đảm biểu diễn sâu | Accepted (Mốc 0) |
| 2026-12-13 | **ADR #2:** Chuyển từ "chia $K$ khoang khóa vùng" sang **Trí nhớ Chồng chập Không gian con ($U \in \mathbb{R}^{M \times d}$) + Mạng Syncytium $M$ Tế bào Hình sao xuyên tầng** | Khắc phục giới hạn tuyến tính của chia ô (PackNet/MoE), giữ 100% nơ-ron dùng chung, giảm RAM trạng thái $H/M$ lần, và thống nhất cả tầng classifier cuối bằng cùng 1 toán tử Woodbury SPD | Accepted (Mốc 1–2) |
| 2026-12-13 | **ADR #3:** Thống nhất đại số $\lambda_m = \gamma_m^{-1} - 1 = \operatorname{expm1}(\min(\alpha \tilde{a}_m, 16))$ + Step-Level Woodbury Projection $\Delta W^{\text{eff}}$ | Phát hiện từ test Tầng 3 & Tầng 5: `1/(1 + alpha*a)` giảm logarit yếu hơn $\gamma_m$, và phép chia $1/\sqrt{v_{ij}}$ của AdamW phá tính trực giao của `W.grad`; chuyển sang chiếu $\Delta W$ với $\lambda_m = \gamma_m^{-1}-1$ nâng retention 2-task shared-bg (AdamW) từ `0.0% -> 93.8%` với **0 tham số mới** | Accepted (Mốc 2) |
| 2026-12-13 | **ADR #4:** Tích hợp **Eq. 4 (Online `1/tau` WP + TP Fusion & Vectorized Batch-Active Local CE)** vào `P3Net` (`use_tp_readout=True`) | Probe C chứng minh dưới cùng cơ chế TP (+10 KB trên `h`, zero `x_hat`), `P3` đạt `68.59%` vs `DenseMLP 21.16%` (`+47.43%`), và fusion trực tuyến bằng chính `1/tau` đạt đồng thời `CIFAR-100 = 67.04%`, `Split FMNIST = 65.52%`, `Stream FMNIST = 86.04%` với **0 tham số vật lý mới** & **0 `on_task_end`** | Accepted (Mốc 4A) |
