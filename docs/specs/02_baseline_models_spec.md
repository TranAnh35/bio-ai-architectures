# Spec 02: Đặc tả Chi tiết Các Mô hình Baseline Chuẩn Gốc (Zero Toy Substitutes)

---

## 1. Luật Xác thực Tuyệt đối (Baseline Authenticity Law)

1. **Đúng cơ chế gốc 100%:** Mọi baseline mang tên một công bố khoa học bắt buộc phải triển khai đúng phương trình toán học, kiến trúc lõi, hàm mất mát, và được cấp **100% dữ liệu huấn luyện** của từng task (cấm cắt `Xt[:512]`).
2. **Cấm đặt tên lai tự chế:** Cấm mọi kiểu đổi tên lách luật như `L2P-PromptPool (2L-TF)` hay gắn nhãn `NeuronAstrocyte (PNAS 2023)` lên một mạng MLP 2D tự viết.
3. **Đúng miền áp dụng:** Baseline nào gắn chặt với một kiến trúc/miền cụ thể trong bài báo gốc thì **CHỈ chạy ở đúng miền đó**:
   - **L2P (Wang et al., *CVPR* 2022)** → CHỈ chạy trên **Pretrained ViT-B/16 thật** ở Domain 1 (Vision).
   - **Neuron-Astrocyte Transformer (Kozachkov et al., *PNAS* 2023)** → CHỈ chạy trên **Domain 2 (Sequence/NLP)** với đúng động lực học trạng thái astrocyte tích lũy theo chuỗi.
4. **Cân bằng tài nguyên minh bạch:** Mọi baseline so sánh trực tiếp trong cùng 1 bảng phải khớp số tham số trainable trong biên độ **$\le 5\%$** (hoặc ghi rõ ngoại lệ cho các mô hình đóng băng backbone như `ViT-B/16 + L2P` và `RanPAC` analytic ridge), và cùng báo cáo `Trainable Params`, `Total Memory (KB)`, `FLOPs`, `EffSynOps`, `Wall-Clock ms/step`.

---

## 2. Đặc tả Từng Mô hình Baseline

### Nhóm A: Các Kiến trúc Tĩnh Nguyên bản (Track 1A — Universality & Parity)

| Mô hình | Kiến trúc chuẩn xác | Công thức & Yêu cầu bắt buộc |
|---|---|---|
| **`Dense MLP`** | $L$ tầng `Linear -> Norm -> Act` + residual (khớp độ sâu $L$ với `Tripartite-MGDAN`). | Khớp số tham số trainable bằng công thức bậc hai đóng `match_mlp_hidden(...)` trong biên $\le 5\%$. |
| **`Standard Transformer`** | `nn.TransformerEncoderLayer` / `nn.MultiheadAttention` chuẩn PyTorch (**có $W_Q, W_K, W_V, W_O$ trainable thật**) + FFN (`Linear -> GELU/SiLU -> Linear`) + `LayerNorm`. | Bắt buộc có gradient chảy vào `in_proj_weight` và `out_proj.weight` của attention. Khớp số tham số với `TransformerWithAstrocyte`. |
| **`1D-ResNet`** | 3-stage `Conv1d(k=5) + BatchNorm1d/GroupNorm + SiLU + Skip` + `AdaptiveAvgPool1d(1)` + `Linear` head. | Huấn luyện **end-to-end** trực tiếp từ chuỗi cảm biến `[N, 9, 128]` (không chỉ chạy MLP trên feature đóng băng). |
| **`Pretrained ViT-B/16` & `ResNet-18`** | `torchvision.models.vit_b_16(weights=DEFAULT)` và `resnet18(weights=DEFAULT)`. | Dùng làm backbone chuẩn cho Vision (CIFAR-100) để so sánh công bằng với `L2P` và `RanPAC`. |

### Nhóm B: Các Baseline Học Liên tục Chuẩn (CL Regularization, Plasticity & Analytic)

| Mô hình | Công bố gốc | Triển khai chuẩn xác bắt buộc | Lỗi cũ cần xóa bỏ |
|---|---|---|---|
| **`FineTuning`** | Lower bound | Huấn luyện tuần tự chuẩn bằng AdamW + CosineAnnealingLR, không có cơ chế chống quên. | Đã sửa lỗi `alpha_res=0` bỏ qua `fc1`. |
| **`Online-EWC`** | Schwarz et al., *ICML* 2018 | Ước lượng đường chéo Fisher $F_k = \frac{1}{|D_t|} \sum_{(x,y) \in D_t} (\nabla_{\theta_k} \ell)^2$ trên **100% tập train $D_t$** của task vừa kết thúc (duyệt theo mini-batch 128); tích lũy $F \leftarrow \gamma F + F_t$; phạt $\frac{\lambda}{2}\sum F_k (\theta_k - \theta_k^*)^2$. | **Xóa lỗi cũ:** trước đây chỉ tính Fisher trên `Xt[:512]` (10% dữ liệu CIFAR-100). |
| **`SI`** | Zenke et al., *ICML* 2017 | Tích phân đường đi $\omega_k \leftarrow \omega_k - g_k \Delta \theta_k$ sau mỗi step; cuối task $\Omega_k \leftarrow \Omega_k + \frac{\max(0, \omega_k)}{(\Delta \theta_k^{\text{task}})^2 + \xi}$; phạt $c \sum \Omega_k (\theta_k - \theta_k^*)^2$. | Kiểm chứng giữ nguyên độ chính xác công thức. |
| **`CBP`** | Dohare et al., *Nature* 2024 | Theo dõi tuổi `age`, độ hữu ích `utility` (EMA của $|h - \bar{h}| \cdot \frac{\|w_{\text{out}}\|_1}{\|w_{\text{in}}\|_1}$), thay thế đơn vị kém hữu ích nhất khi `age > maturity_threshold` theo tỷ lệ `replacement_rate` (reset trọng số vào ngẫu nhiên, trọng số ra = 0). | Đảm bảo chạy đúng trên mạng ReLU không LayerNorm trong Permuted MNIST (1 full epoch/task). |
| **`Cosine-NCM`** | Anti-Metaphor Control | Tính tâm lớp chuẩn hóa $L_2$ trên **100% tập train** của mỗi lớp; phân loại bằng cosine similarity. Không có trọng số phân biệt học được. | Đảm bảo dùng đúng 100% mẫu của từng lớp. |
| **`RanPAC`** | McDonnell et al., *NeurIPS* 2023 | Chiếu ngẫu nhiên cố định $H = \text{ReLU}(X W_{\text{rand}})$ với $W_{\text{rand}} \in \mathbb{R}^{d_{\text{in}} \times M}$ ($M = 10{,}000$ chuẩn gốc, hoặc ghi rõ nếu giới hạn VRAM), tích lũy $G \leftarrow G + H^T H$, $C \leftarrow C + H^T Y$ trên **100% tập train của mỗi task** (theo mini-batch để không tràn VRAM), giải chính xác $W_{\text{out}} = (G + \lambda I)^{-1} C$. | **Xóa lỗi cũ nghiêm trọng:** trước đây cắt `Xt[:512]` làm mất 90% dữ liệu CIFAR-100 và giảm `d_proj` xuống 2048. |

### Nhóm C: Các Baseline Bio-AI & Prompt/Gating ở Top Journal

| Mô hình | Công bố gốc | Miền áp dụng hợp lệ | Triển khai chuẩn xác bắt buộc |
|---|---|---|---|
| **`XdG + SI` (Task-ID Oracle)** | Masse, Grant & Freedman, *PNAS* 2018 | Vision, NLP, Bio-Signal, FMNIST | Mặt nạ nhị phân ngẫu nhiên cố định theo `task_id` (80% tắt, 20% mở) ở mọi tầng ẩn + SI. **Bắt buộc khớp số tham số `h_deep`** với `Tripartite-MGDAN` (sửa lỗi cũ để cố định `256`). Luôn ghi nhãn `(Oracle)` vì nhận `task_id` lúc eval. |
| **`Active Dendrites`** | Iyer et al., *Frontiers in Neurorobotics* 2022 (Numenta) | Vision, NLP, Bio-Signal, FMNIST | Tầng nơ-ron có $S$ nhánh gai ngữ cảnh (`U_dend`), điều biến nhân `z * (1 + max_s sim(ctx, u_s))`, **k-WTA** kết hợp **duty-cycle boosting** ($\text{score}_i = h_i \cdot e^{\beta (\bar{a}_{\text{target}} - \bar{a}_i)}$) để chống chết neuron. |
| **`L2P`** | Wang et al., *CVPR* 2022 | **CHỈ Vision (CIFAR-100) trên Pretrained `ViT-B/16` thật** | Backbone `vit_b_16` đóng băng; prompt pool $(K \in \mathbb{R}^{M \times D}, P \in \mathbb{R}^{M \times L_p \times D})$; truy vấn bằng `[CLS]` feature của `vit_b_16` đóng băng; chọn top-$N$ prompt chèn vào chuỗi patch token của ViT; loss = **Class-Masked Cross-Entropy** + $\lambda \sum (1 - \cos(q(x), k_{s_i}))$. |
| **`Neuron-Astrocyte Transformer`** | Kozachkov, Kastanenka & Krotov, *PNAS* 2023 | **CHỈ Sequence/NLP (20 Newsgroups)** | Cài đúng động lực học tripartite theo chuỗi token $t = 1 \dots L$: trạng thái quá trình astrocyte tích lũy $G_t = \rho G_{t-1} + \phi(k_t) v_t^T$, đầu ra nơ-ron $o_t = \frac{\phi(q_t)^T G_t}{\phi(q_t)^T z_t + \epsilon}$ (associative tripartite attention tương đương linear/Hopfield attention trong PNAS 2023), kết hợp FFN chuẩn. **Cấm** gắn tên này cho mạng MLP 2D không có chuỗi! |

---

## 3. Tiêu chí Hoàn thành (Done Criteria — Spec 02)
1. Mọi baseline trong Nhóm A, B, C đều có test xác thực toán học độc lập trong `tests/test_baselines_fidelity.py` (xem Spec 04) pass 100%.
2. `RanPAC` cho sai số tuyệt đối `< 1e-4` so với `sklearn.linear_model.Ridge` trên cùng ma trận đặc trưng ngẫu nhiên $H$ với 100% dữ liệu.
3. Không còn bất kỳ dòng code nào cắt `Xt[:512]` trong `on_task_end` cho `RanPAC` hay `Online-EWC`.
4. Không tồn tại tên lai tự chế (`L2P-PromptPool`, `NeuronAstrocyte` 2D) ở bất kỳ file nào trong `src/` hay `notebooks/`.
