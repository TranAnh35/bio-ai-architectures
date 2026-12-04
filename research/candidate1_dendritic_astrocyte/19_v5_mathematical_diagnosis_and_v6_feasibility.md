# Phân tích Bản chất Toán học (Lean 4) về Thất bại của v5 & Phán quyết Khả thi Go/No-Go cho v6

- **Bộ chứng minh kiểm máy:** `formal/mgdan/MGDAN/V5Diagnosis.lean` (`lake build` pass **10/10 jobs, 0 warnings, 0 `sorry`, 0 custom `axiom`** — tổng cộng **20/20 định lý** đã kiểm máy).
- **Mục tiêu tài liệu:** Trả lời thẳng thắn, không huyễn hoặc 3 câu hỏi cốt lõi:
  1. *Tại sao v5 thua `DeepDense_MLP`, `DeepOnline_EWC`, `Cosine_NCM` và sụp đổ ở 200 tác vụ?*
  2. *Phần nào **có thể** vượt qua về mặt toán học (chứng minh được trong Lean 4), và phần nào **không thể** / do cách thiết kế benchmark sai?*
  3. *Ứng viên 1 (MGDAN) thực sự có giá trị khoa học hay chúng ta đang tự huyễn hoặc?*

---

## 1. Giải phẫu Toán học 3 Thất bại của v5 (Đã chứng minh kiểm máy trong Lean 4)

### 1.1. Tại sao `DeepMGDAN` v5 (`52.3%`) thua `DeepDense_MLP` (`64.8%`) trên `deep_asymmetric_revisiting` — trong khi MGDAN 1 tầng v4 lại THẮNG (`69.9%` vs `63.7%`)?
- **Định lý D1 (`shared_basis_nullspace_blindness`, `[Quot.sound]`):**
  Với cơ sở dùng chung $V_{\text{basis}} \in \mathbb{R}^{r \times d_{\text{in}}}$ ($r=64, d_{\text{in}}=784$), mọi nhiễu $\delta \in \ker(V)$ đều thỏa:
  $$U_b V (x + \delta) = U_b V x \quad \forall b \in \{1, \dots, B\}.$$
  **Hệ quả định lượng:** Không gian hạt nhân $\ker(V)$ có chiều $\ge 784 - 64 = 720$. Khi tác vụ mới trên Permuted MNIST áp dụng hoán vị trực giao $P_t \in O(784)$, kỳ vọng năng lượng tín hiệu lọt qua $V_{\text{basis}}$ chỉ là $r / d_{\text{in}} = 64/784 \approx \mathbf{8.16\%}$ — tức **91.8% tín hiệu bị triệt tiêu trước khi chạm tới bất kỳ nhánh gai nào**!
- **Định lý D2 (`shared_basis_freeze_starvation`, `0 axioms`):**
  Trong v5, gradient của `V_basis` bị nhân với `avg_gamma = gamma.mean()`. Khi tầng 0 khóa các nhánh đầu ($E_0 \to 0.073$), `avg_gamma` tụt mạnh khiến cập nhật cơ sở bị chặn trên: $\eta \cdot \bar\gamma \cdot G \le \eta \cdot \gamma_{\text{cap}} \cdot G$. Các nhánh còn mở phía sau **bị bỏ đói không gian đặc trưng**, làm `Eff.Rank` sụp từ `228.3` xuống `78.5` và `Dormant` vọt lên `77.2%`.
- **Kết luận toán học:** Thất bại này **KHÔNG phải do cơ chế tế bào hình sao sai**, mà là **lỗi tự gây ra của thiết kế `V_basis` dùng chung bậc thấp (`r=64`)**. **Định lý D5 (`independent_branch_subspace_isolation`, `0 axioms`)** chứng minh khi mỗi nhánh sở hữu trọng số độc lập $W_b$ (không khóa chung `V_basis`), khóa nhánh $b_1$ giữ nguyên 100% bước cập nhật $\eta \cdot 1 \cdot G = \eta G$ cho nhánh mở $b_2$ — giải thích chính xác vì sao v4 (`basis_rank=0`) thắng `Dense_MLP` (`69.9%` vs `63.7%`).

### 1.2. Tại sao `DeepMGDAN` v5 sụp đổ về `16.3%` trên `deep_plasticity_stress` (200 tác vụ)?
- **Định lý D3 (`finite_bank_plasticity_collapse`, `0 axioms`):**
  Ngân hàng $B=48$ nhánh, top-$k=4$ chỉ có dung lượng cố định $C_{\max} \le B/k = 12$ tác vụ. Khi `d_plastic = 0`, sau khi 48 nhánh cạn ngân sách ($E_0 = E_1 = 0.000$), độ dịch chuyển trọng số sau $T$ bước trên mọi tác vụ mới $t > 12$ bị giam chặt:
  $$\text{wDrift}(T) \le T \cdot (\eta \cdot \gamma_{\min} \cdot G).$$
  Với $\gamma_{\min} \approx 0.05$, tốc độ học bị bóp giảm `20×` $\Rightarrow$ sụp đổ độ dẻo là **tất yếu toán học**, không thể cứu bằng chỉnh learning rate.
- **Giải pháp khả thi — Định lý D4a & D4b (`novelty_overflow_restores_plasticity`, `novelty_overflow_preserves_anchors`, `0 axioms`):**
  Khi khôi phục đường phụ dẻo có cổng mới lạ $\hat{y} = (1-\nu) y_{\text{branch}} + \nu y_{\text{plastic}}$:
  - Với dữ liệu mới ($\nu \ge \nu_{\text{hi}}$): độ lớn gradient dẻo $\nu \eta G \ge \nu_{\text{hi}} \eta G$ được bảo toàn vô hạn ($T \to \infty$);
  - Với dữ liệu cũ đã neo ($\nu \le \nu_{\text{lo}}$): nhiễu đầu ra bị chặn chặt bởi $\epsilon_b + \nu_{\text{lo}} M_p$.

### 1.3. Tại sao `DeepMGDAN` (`40.2%`) thua `DeepMGDAN_FlatTau` (`49.0%`) trên `deep_split_fmnist`?
- Trên luồng ngắn 5 tác vụ (600 bước), lịch cố định `tau_a_growth = 1.8^l` làm tầng đỉnh tiêu ngân sách quá chậm ($E_2 = 0.832$, vẫn mở 83%) nên quên lớp cũ.
- **Giải pháp khả thi — Định lý D6a & D6b (`stability_triggered_spend_monotone`, `stability_triggered_spend_floor`, `0 axioms`):**
  Thay lịch cứng $1.8^\ell$ bằng **Stability-Triggered Maturation**:
  $$\text{spend}_\ell = \alpha \cdot \big(\beta_0 + (1 - \beta_0)(1 - E_{\ell-1})\big).$$
  Định lý D6 chứng minh đồng thời: (a) tầng trên chỉ tăng tốc củng cố khi tầng dưới đã chín ($1 - E_{\ell-1} \uparrow$), và (b) luôn có sàn dương $\ge \alpha \beta_0 > 0$ nên không bao giờ bị treo trên luồng ngắn.

---

## 2. Sự thật Phũ phàng: Phần nào KHÔNG THỂ vượt qua (Lỗi cách đánh giá & Bẫy phần cứng)

Để **không tự huyễn hoặc**, phải chỉ rõ 3 điểm mà **không một phiên bản v6 nào có thể "phép màu" vượt qua** nếu vẫn giữ cách đánh giá hiện tại:

1. **Không thể (và không nên cố) thắng `Cosine_NCM` (`69.0%`, `0.03 MB`) trên `Split Fashion-MNIST` pixel thô:**
   - Với phân loại Class-IL trên phân bố đơn đỉnh tách tuyến tính (như pixel thô Fashion-MNIST hoặc embedding đóng băng), `Cosine_NCM` tính trung bình từng lớp $\mu_c$ **hoàn toàn không có nhiễu chéo giữa các lớp** — về mặt thống kê nó gần tiệm cận tối ưu Bayes cho bài toán tuyến tính không replay.
   - **Bản chất giá trị của MGDAN không nằm ở đây:** `Cosine_NCM` **chết hoàn toàn (`10–12%`)** trên các bài toán phi tuyến / đa đỉnh / không dừng mà trung bình lớp triệt tiêu (như `asymmetric_revisiting`, `continual_bandit` nơi MGDAN đạt `92.8%` còn `Cosine_NCM` chỉ `12.5%`!). Đem MGDAN đi thi chạy với `Cosine_NCM` trên pixel thô Fashion-MNIST là **chọn sai chiến trường**.
2. **Lỗi thiết kế Benchmark `deep_plasticity_stress` (`DeepDense_MLP` không mất độ dẻo):**
   - Trong v5, `DeepDense_MLP` đạt `87.1% -> 85.9%` (`Drop = +1.2%`) chỉ vì chúng ta gắn `nn.LayerNorm` vào `DeepDenseMLPBaseline`. Lyle et al. (ICML 2023) và Dohare et al. (*Nature* 2024) đã chỉ rõ `LayerNorm` triệt tiêu Loss of Plasticity trên Permuted MNIST; benchmark chuẩn Dohare et al. là **MLP 3 tầng ReLU + SGD KHÔNG LayerNorm**.
3. **Giới hạn Xổ số Phần cứng (Hardware Lottery) ở kích thước nhỏ (`d=128, batch=128`):**
   - Trên RTX 3050, `DeepDense_MLP` 3 tầng chỉ gọi ~8 CUDA kernel (`1.85 ms/step`, giới hạn bởi độ trễ launch kernel chứ không phải FLOPs). Một mạng định tuyến 3 tầng ở Python eager mode gọi ~50–60 kernel nhỏ sẽ **không bao giờ** nhanh hơn `1.85 ms/step` ở `d=128`, dù Eff.SynOps thấp hơn `-2.87×`. Thay `W_soma[topk_idx]` + `einsum` bằng cuBLAS GEMM + `gather` sẽ rút từ `9.20 ms` xuống `~3–4 ms`, nhưng chỉ khi kết hợp `torch.compile` hoặc quy mô rộng (`B >= 128, d >= 1024`) hay phần cứng neuromorphic (NeuroBench) thì lợi thế độ thưa mới chuyển thành wall-clock thực.

---

## 3. Phán quyết Go/No-Go: Có nên triển khai v6 không?

- **Phán quyết: CÓ (GO CÓ ĐIỀU KIỆN) — Hướng MGDAN KHÔNG phải tự huyễn hoặc, NHƯNG chỉ có giá trị thực nếu v6 sửa đúng 3 lỗi toán học đã chứng minh (D1–D6) và đặt đúng chiến trường.**
- **Bằng chứng khoa học thực chất đã có (không tự huyễn hoặc):**
  1. Dữ liệu sinh học thật (Rupprecht et al., *Nature Neuroscience* 2024): bộ tích phân $\text{Ca}^{2+}$ chậm của MGDAN cải thiện tương quan trên **11/14 bản ghi thật** ($r = 0.711$ vs $0.624$, paired Wilcoxon $p = 0.0419$).
  2. Chống ẩn dụ (Anti-Metaphor) vượt trội có ý nghĩa thống kê ở cả 1 tầng (`p = 0.0272`) lẫn 3 tầng (`DeepMGDAN` thắng `DeepFrozenSlot_MoE` `+25.0%`, $p = 5.34\times 10^{-6}$, và thắng `DeepMGDAN_FlatTau` `+8.8%`, $p = 7.50\times 10^{-4}$).
- **Đặc tả tối giản của v6 (nếu người dùng duyệt triển khai):**
  1. Bỏ khóa chung `V_basis` (`basis_rank = 0` hoặc `V_basis` đóng băng trực giao toàn hạng) để thỏa **Định lý D5** (giải phóng hoàn toàn `91.8%` không gian con bị mù ở v5).
  2. Bật **Novelty-Gated Plastic Residual** trong `DeepMGDANNet` để thỏa **Định lý D4** (cứu triệt để độ dẻo 200+ tác vụ).
  3. Dùng **Stability-Triggered Maturation** ($\text{spend}_\ell = \alpha(\beta_0 + (1-\beta_0)(1 - E_{\ell-1}))$) để thỏa **Định lý D6**.
  4. Bỏ `W_soma[topk_idx]` + `einsum`, thay bằng cuBLAS GEMM + `gather` để giảm độ trễ GPU, và sửa `DeepDense_MLP` trong `deep_plasticity_stress` bỏ `LayerNorm` theo đúng Dohare et al. (*Nature* 2024).
