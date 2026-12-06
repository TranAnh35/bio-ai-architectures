# Spec 01: Kiểm toán Toàn diện Kiến trúc `Tripartite-MGDAN` & Hệ thống Chứng minh Lean 4

---

## 1. Kiểm toán Trung thực Hệ thống Lean 4 Hiện có

### 1.1. Kiểm toán `formal/mgdan/MGDAN/Basic.lean`
* **Tiên đề & nền tảng đại số:** [Basic.lean](file:///E:/Project_On_Lab/Research/Biomedicine/formal/mgdan/MGDAN/Basic.lean) đóng gói `OrderedScalar R` dưới dạng **typeclass** (không khai báo `axiom` toàn cục, `0 sorry`). Toàn bộ các trường trong `OrderedScalar` (`add_comm`, `add_assoc`, `left_distrib`, `mul_le_mul_of_nonneg_left`, `sub_nonneg_of_le`, `min`/`max`) đều là tiên đề chuẩn của vành giao hoán có thứ tự (như $\mathbb{R}, \mathbb{Q}$).
* **Kết luận về `Basic.lean`:** **KHÔNG có tiên đề sai.** Có thể giữ làm nền đại số.

### 1.2. Kiểm toán `formal/mgdan/MGDAN/TripartiteSyncytium.lean` (Phơi bày đầy đủ các lỗ hổng)
Dù [TripartiteSyncytium.lean](file:///E:/Project_On_Lab/Research/Biomedicine/formal/mgdan/MGDAN/TripartiteSyncytium.lean) build xanh (`0 sorry`, `0 axiom`), kiểm toán từng định lý cho thấy **5/6 định lý hiện tại là định lý tầm thường (scalar tautologies) hoặc có giả thiết KHÔNG khớp với code PyTorch**:

| Định lý hiện tại | Dòng code | Nó thực sự chứng minh cái gì? | Lỗ hổng / Sai lệch nghiêm trọng so với PyTorch |
|---|---|---|---|
| `T1` (`tripartite_static_capacity_dominance`) | L30–L33 | `(w * (1 + α * 0)) + 0 = w` (1 dòng đại số vô hướng). | (1) Không chứng minh trên mạng đa tầng $L$ lớp có hàm phi tuyến & residual; (2) Trong [tripartite_syncytium.py#L251](file:///E:/Project_On_Lab/Research/Biomedicine/src/candidate1_mgdan/tripartite_syncytium.py#L251), `associative_readout` dùng `sigmoid(V_mem h)` nên khi `V_mem = 0` nó **cộng thêm hằng số `0.5 * readout_scale ≠ 0`**, làm sai lệch tương đương tĩnh! |
| `T2` (`cross_layer_tripartite_subspace_isolation`) | L41–L47 | `m_A = 0 ∨ m_B = 0 → m_A * m_B = 0` (2 dòng tầm thường). | **GIẢ THIẾT SAI SO VỚI PYTORCH:** Code PyTorch dùng `1 + 0.8 * tanh(g)` luôn nằm trong **`[0.2, 1.8]`** — **KHÔNG BAO GIỜ BẰNG 0!** Do đó giả thiết `m_A = 0 ∨ m_B = 0` không bao giờ xảy ra trong code thật. |
| `T3` (`tripartite_multilayer_gated_drift_bound`) | L55–L62 | `d_t ≤ b_t ∧ d_a ≤ b_a → L*d_t + d_a ≤ L*b_t + b_a`. | Không hề chứng minh bằng quy nạp theo độ sâu $L$, không chứa hằng số Lipschitz $K_l$, không nối tới cổng chuyển hóa $\gamma_m = \sigma(\alpha_g(E_m - \theta_e))$, bước học $\eta$, hay cận gradient $G$. |
| `T4` (`astrocyte_forward_ablation_margin_collapse`) | L72–L78 | `z ≥ 0 ∧ g_A ≤ g_B → z*(1+g_A) ≤ z*(1+g_B)`. | Chỉ là tính đơn điệu, **không chứng minh cận dưới độ tách biên** `z*(1+g_B) - z*(1+g_A) = z*(g_B - g_A)`. |
| `T5` (`tripartite_parameter_complexity_vs_dense_moe`) | L99–L122 | `L*d*d + M*L*d < M*L*d*d` trên `Nat` (có giá trị thật). | **Thiếu tham số thực tế:** Bỏ sót `b_shift` (`M*L*d`), `V_mem` (`M*d_out*d`), và `keys` (`M*d_in`) khỏi vế trái. |
| `T6` (`vectorized_welford_scatter_exact_equiv`) | L86–L89 | `(s + x1) + x2 = s + (x1 + x2)` (đúng 1 lệnh `OS.add_assoc`). | Chỉ chứng minh cho 2 phần tử, không phải quy nạp theo kích thước batch bất kỳ $N$ (`Fin n` / `finSum`). |

---

## 2. Đặc tả 6 Định lý Lean 4 Nâng cấp (Bắt buộc Chứng minh Trước khi Code)

Tất cả 6 định lý dưới đây phải được chứng minh trong `formal/mgdan/MGDAN/TripartiteSyncytium.lean` với **`0 sorry`, `0 custom axiom`**, khớp **1-1** với công thức PyTorch ở Mục 3:

1. **`T1_MultiLayerStaticEquivalence` (Quy nạp theo độ sâu $L \in \mathbb{N}$):**
   - Định nghĩa đệ quy hàm chuyển tiếp $L$ tầng `forwardLayers (L : Nat) (h0 : R) (trunk : Nat → R → R) (gain shift : Nat → R) : R`.
   - Chứng minh bằng quy nạp trên $L$: khi `∀ l < L, gain l = 0 ∧ shift l = 0` và `readout_astro = 0` (khớp `tanh(0) = 0`), đầu ra của mạng Tripartite $L$ tầng **bằng chính xác tuyệt đối** đầu ra của mạng tĩnh $L$ tầng `staticLayers L h0 trunk`.
2. **`T2_TripartiteSubspaceIsolation` (Hai chế độ khớp PyTorch):**
   - **(T2a — Hard Zeroable Gate):** Khi cổng nhân là $m_l = \max(0, 1 + \alpha_{\text{tri}} \tanh(g_l))$ với $\alpha_{\text{tri}} \ge 1$ (có thể đạt đúng $0$), nếu $m_A(i) = 0 \vee m_B(i) = 0$ thì tích chồng lấn $\sum_{i \in \text{Fin } d} m_A(i) m_B(i) = 0$ (chứng minh bằng quy nạp trên `finSum` chiều $d$).
   - **(T2b — Soft Top-$k$ Routing Overlap Bound):** Với 2 phân phối routing $\pi_A, \pi_B : \text{Fin } M \to R$ thỏa $\pi_A(m) \ge 0, \pi_B(m) \ge 0$, $\sum_m \pi_A(m) = 1$, và $\forall m, \pi_A(m) \le \epsilon \vee \pi_B(m) \le \epsilon$, chứng minh $\sum_{m \in \text{Fin } M} \pi_A(m) \pi_B(m) \le \epsilon \cdot (\sum_m \pi_A(m) + \sum_m \pi_B(m)) = 2\epsilon$.
3. **`T3_RecursiveDepthLipschitzDriftBound` (Quy nạp theo độ sâu $L \in \mathbb{N}$):**
   - Với độ lệch trọng số mỗi tầng bị chặn bởi cổng chuyển hóa: $\Delta_{\text{trunk}} \le \eta \cdot \gamma_{\text{trunk}} \cdot G_{\text{trunk}}$ và $\Delta_{\text{astro}} \le \eta \cdot \gamma_m \cdot G_{\text{astro}}$, cùng hằng số Lipschitz $K \ge 0$ của mỗi tầng (với `BioDivisiveNorm` ổn định chuẩn):
   - Chứng minh bằng quy nạp trên $L$ cận đệ quy `driftBound L K d_step` thỏa: nếu $\gamma_{\text{trunk}} = 0$ và $\gamma_m = 0$ thì độ trôi đầu ra tại tầng $L$ bằng đúng $0$, và với $\gamma \in [0, 1]$ độ trôi giảm đơn điệu theo $\gamma$.
4. **`T4_ForwardTripartiteSeparationLowerBound`:**
   - Chứng minh đẳng thức đại số chính xác: $z \cdot (1 + \alpha g_B) - z \cdot (1 + \alpha g_A) = (z \cdot \alpha) \cdot (g_B - g_A)$, và suy ra nếu $z \ge z_0 > 0, \alpha > 0, g_B - g_A \ge \Delta_g > 0$ thì độ tách biên đầu ra $\ge z_0 \alpha \Delta_g > 0$ (trong khi nếu bỏ cổng forward thì độ tách $= 0$).
5. **`T5_FullParameterComplexity` (Trên `Nat`, tính ĐỦ mọi tham số):**
   - So sánh tổng tham số đầy đủ của `Tripartite-MGDAN`:
     $$P_{\text{tri}} = L d^2 + 2 M L d + M d_{\text{out}} d + M d_{\text{in}}$$
     với `Fragmented Dense MoE` ($M$ chuyên gia độc lập trên $L$ tầng):
     $$P_{\text{moe}} = M L d^2$$
   - Chứng minh điều kiện đủ chính xác trên `Nat`: với $M \ge 2, L \ge 2$ và $d$ đủ lớn thỏa $2 M L + M (d_{\text{out}} + d_{\text{in}}) / \dots$, cụ thể khi $L d > 2 L + d_{\text{out}} + d_{\text{in}}$ (hoặc dạng nguyên không chia $2 M L d + M d_{\text{out}} d + M d_{\text{in}} < (M - 1) L d^2$), thì $P_{\text{tri}} < P_{\text{moe}}$.
6. **`T6_FinSumWelfordScatterEquiv` (Quy nạp theo `n : Nat`):**
   - Chứng minh bằng quy nạp trên `n : Nat` rằng `s_old + finSum (n := n) x` bằng chính xác phép cộng tuần tự từng phần tử `seqAccum s_old x` — khớp 1-1 với `index_add_` trên batch kích thước $N$ bất kỳ.

---

## 3. Đặc tả Toán học & PyTorch Chính xác cho `Tripartite-MGDAN`

### 3.1. Mô-đun Lõi Phổ quát: `TripartiteAstrocyteSyncytium`
Một mạng tế bào hình sao duy nhất phủ xuyên suốt $L$ tầng với $M$ lãnh thổ (territories):

1. **Routing không Task-ID & không nhãn lúc inference:**
   - Tâm hóa quần thể (homeostatic centering): $\tilde{x} = x - \mu_{\text{pop}}$.
   - Làm trắng ngang (PV+/SOM+ lateral whitening): $x_w = \text{norm}(\tilde{x} W_{\text{lat}})$, $k_w = \text{norm}(\bar{k}_m W_{\text{lat}})$ với $W_{\text{lat}} = (\Sigma + \lambda I)^{-1/2}$.
   - **Neuromodulatory Keys (chỉ khi `self.training == True` và có `targets`):** Cập nhật Welford vector hóa (`index_add_`, **0 `.item()` CUDA sync**) cho lãnh thổ gán với lớp $c$ khi $E_m \ge 0.20$.
   - **Inference (`self.training == False`):** Tuyệt đối **BỎ QUA / CẤM** mọi `targets` hay `task_id`. Routing hoàn toàn dựa trên độ tương đồng cosine đã làm trắng:
     $$(\pi, \mathcal{I}) = \text{TopKSoftmax}\left(\tau_{\text{route}} \cdot (\text{sim}(x_w, k_w) + b_{\text{eval}}), k\right)$$
2. **Điều biến chiều xuôi liên tầng (Forward Cross-Layer Tripartite Modulation — sửa khớp T1 & T2):**
   - Với mỗi tầng $l \in \{0, \dots, L-1\}$:
     $$g^{(l)}(x) = \sum_{m \in \mathcal{I}} \pi_m u^{(l)}_m, \qquad \delta^{(l)}(x) = \sum_{m \in \mathcal{I}} \pi_m b^{(l)}_m$$
   - Khởi tạo $u^{(l)}_m = 0, b^{(l)}_m = 0$.
   - **Phép nhân không gian con (khớp T1 & T2a):**
     $$\tilde{z}^{(l)} = z^{(l)} \odot \text{ReLU}\!\left(1 + \alpha_{\text{tri}} \tanh(g^{(l)}(x))\right) + \delta^{(l)}(x), \qquad \alpha_{\text{tri}} = 1.0$$
     - Khi $g^{(l)} = 0 \Rightarrow \text{ReLU}(1 + 0) = 1$ (khôi phục chính xác 100% mạng tĩnh — **khớp T1**).
     - Khi $g^{(l)} \to -\infty \Rightarrow 1 + \tanh(g^{(l)}) \to 0$ (có khả năng triệt tiêu hoàn toàn kênh không thuộc lãnh thổ — **khớp T2a**).
3. **Associative Engram Readout (sửa lỗi bias `sigmoid(0)=0.5` để khớp T1):**
   - Đổi từ `sigmoid` sang **`tanh`**:
     $$y_{\text{astro}}(x) = \sum_{m \in \mathcal{I}} \pi_m \cdot L_{\max} \cdot \tanh\!\left(V_m h^{(L)}\right)$$
   - Khi $V_m = 0 \Rightarrow y_{\text{astro}}(x) \equiv 0$ (không còn hằng số lệch `0.5 * L_max`, **khớp chính xác T1**).
4. **Khóa chuyển hóa đồng bộ liên tầng ($\text{IP}_3\text{R}2$ Backward Consolidation):**
   - Tích phân $\text{Ca}^{2+}$ chậm: $a_m \leftarrow (1 - \tau_a^{-1}) a_m + \tau_a^{-1} \bar{w}_m$.
   - Ngân sách chuyển hóa $E_m \in [0, 1]$: $E_m \leftarrow \text{clip}_{[0,1]}(E_m - \alpha_{\text{spend}} \min(1, 2.5 a_m) + \alpha_{\text{rec}}(1 - a_m))$.
   - Cổng gradient $\gamma_m = \sigma(\alpha_g (E_m - \theta_e))$ nhân đồng thời vào $\nabla u^{(l)}_m, \nabla b^{(l)}_m$ ở **mọi tầng $l$** và $\nabla V_m$.
   - Phanh chậm thân chung $\gamma_{\text{trunk}} = \max(\gamma_{\min}, \text{mean}_{m \in \text{comm}} E_m)$ nhân vào gradient của trunk khi `lock_trunk=True`.

### 3.2. Kiến trúc Nguyên bản (Track 1): `TripartiteMGDANNet`
* Một kiến trúc **duy nhất** cho mọi tác vụ vector/ảnh phẳng/feature (`Static IID`, `Split CIFAR-100`, `Split FMNIST`, `UCI HAR`, `Permuted MNIST`, `Asymmetric Revisiting`):
  - Thân nơ-ron đa tầng đầy đủ chiều rộng (`in_proj` + $L$ tầng `Linear` + `BioDivisiveNorm` + residual) được điều biến bởi `TripartiteAstrocyteSyncytium`.
  - **Plastic Overflow Pathway (`d_plastic > 0`, kích hoạt khi toàn bộ $M$ lãnh thổ đã bão hòa chuyển hóa):** đảm bảo giữ dẻo vô hạn trên `Permuted MNIST` 200 tasks mà **không cần gọi lại `DeepMGDANNet` cũ**.

### 3.3. Kiến trúc Tích hợp Drop-In (Track 2): Gắn `TripartiteAstrocyteSyncytium` vào Kiến trúc Cũ
Để trả lời câu hỏi *"các kiến trúc cũ khi gắn thêm phần tế bào hình sao của kiến trúc mới thì hiệu suất thay đổi thế nào?"*, định nghĩa 3 wrapper chuẩn xác:
1. **`MLPWithAstrocyte`**: Lấy nguyên `DenseMLP` chuẩn (cùng `LayerNorm`/activation) + gắn `TripartiteAstrocyteSyncytium` điều biến mọi tầng ẩn.
2. **`TransformerWithAstrocyte`**: Lấy nguyên `StandardTransformer` có **`nn.MultiheadAttention` thật ($W_Q, W_K, W_V, W_O$)** + gắn `TripartiteAstrocyteSyncytium` với 2 cấu hình kiểm chứng:
   - **Full-Block Astrocyte:** Syncytium điều biến **CẢ** đầu ra Attention (bảo vệ $W_Q, W_K, W_V, W_O$ bằng phanh syncytium) **LẪN** FFN.
   - **FFN-Only Astrocyte (Ablation):** Chỉ điều biến FFN để đo xem bảo vệ Attention có cần thiết không.
3. **`ResNet1DWithAstrocyte`**: Lấy nguyên `1D-ResNet` end-to-end + gắn `TripartiteAstrocyteSyncytium` điều biến kênh (channel-wise FiLM gain/shift) xuyên suốt các block Conv1D.

---

## 4. Tiêu chí Hoàn thành (Done Criteria — Spec 01)
1. `lake build` trong `formal/mgdan/` pass `100%` với `0 errors`, `0 warnings`, `0 sorry`, `0 custom axiom`.
2. Cả 6 định lý `T1`–`T6` đều có chữ ký quy nạp/bất đẳng thức đúng như Mục 2 (không còn định lý 1 dòng tầm thường).
3. Mọi phương thức `forward()` của `TripartiteAstrocyteSyncytium` có **0 `.item()` CUDA sync**, và ở chế độ `eval()` **tuyệt đối bất biến** kể cả khi có kẻ cố tình truyền `targets` giả vào.
4. `test_tripartite_math_invariants.py` (xem Spec 04) pass 100%.
