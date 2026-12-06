# Spec 03: Thiết kế Benchmark 2 Nhánh (Track 1 & Track 2) và 4 Miền Bài toán Đủ Dữ liệu — Đủ Hội tụ

---

## 1. Kiến trúc Thực nghiệm 2 Nhánh (Two-Track Evaluation)

Để trả lời trung thực cả 2 câu hỏi khoa học cốt lõi của tầm nhìn dự án, toàn bộ benchmark được tách rạch ròi thành **2 Nhánh độc lập**:

### Track 1 — Native Architecture vs. Native Architecture (So sánh Kiến trúc Nguyên bản)
Đặt `Tripartite-MGDAN` nguyên bản lên bàn cân trực tiếp với các kiến trúc nguyên bản và các baseline CL/Bio chuẩn gốc:
* **Track 1A — Static IID Universality & Efficiency:**
  - Mục tiêu: Trả lời *"Tripartite-MGDAN có đủ toàn diện để sánh ngang hoặc vượt Dense MLP / Standard Transformer / 1D-ResNet trên bài toán tĩnh IID thông thường không?"*
  - So sánh trên cả 3 miền thực: Vision (CIFAR-100), NLP Sequence (20 Newsgroups), Bio-Signal (UCI HAR).
  - Đo đầy đủ 4 trục: **IID Accuracy**, **Wall-Clock (`ms/step`)**, **VRAM (`KB`)**, **Compute (`FLOPs` & `EffSynOps`)**.
* **Track 1B — Continual Learning (Nơi Mô hình Tĩnh Thất bại):**
  - Mục tiêu: Trả lời *"Tripartite-MGDAN có giải quyết được Replay-Free Class-IL, Long-Horizon Plasticity và Asymmetric Revisiting vượt trội so với mọi baseline không dùng Oracle không?"*
  - So sánh với các baseline chuẩn gốc (Spec 02): `FineTuning`, `Online-EWC`, `SI`, `CBP`, `Cosine-NCM`, `RanPAC`, `Active Dendrites`, `XdG + SI (Oracle)`, `L2P` (Vision ViT-B/16), `Neuron-Astrocyte Transformer` (NLP Sequence).
  - Kèm thí nghiệm kiểm chứng sinh học **`KO4_IP3R2` In-Silico Knockouts** chạy trực tiếp trên chính `TripartiteMGDANNet` (không dùng `MGDANLayer` cũ).

### Track 2 — Drop-In Architectural Integration (Tích hợp Astrocyte Syncytium vào Kiến trúc Cũ)
Đo **tác động nhân quả thuần túy ($\Delta$)** khi lấy một kiến trúc nền tảng chuẩn và gắn mô-đun `TripartiteAstrocyteSyncytium` vào:
1. **`Dense MLP`** vs. **`MLPWithAstrocyte`** (trên Split CIFAR-100, Split Fashion-MNIST, Permuted MNIST).
2. **`Standard Transformer (Real QKV)`** vs. **`TransformerWithAstrocyte (QKV + FFN)`** vs. **`TransformerWithAstrocyte (FFN-only Ablation)`** (trên 20 Newsgroups Sequence Class-IL & Static IID).
3. **`1D-ResNet (End-to-End)`** vs. **`ResNet1DWithAstrocyte`** (trên UCI HAR Raw Time-Series Class-IL & Static IID).

Kèm **Ma trận Ablation Nhân quả Bắt buộc** trên cả 3 miền thực:
* `Full (Tripartite Astrocyte)`
* `w/o Astrocyte (Shared Trunk Only)`
* `w/o Forward Tripartite Gain` (tắt điều biến nhân/dịch ở forward, giữ khóa backward)
* `w/o Metabolic Consolidation` (tắt khóa $\text{IP}_3\text{R}2$ ở backward, giữ điều biến forward)
* `w/o Lateral Whitening`

---

## 2. Đặc tả 4 Miền Bài toán (100% Dữ liệu — Cấm Cắt Xén)

| Miền | Tập dữ liệu | Kích thước Train / Test | Thiết lập Task | Biểu diễn Đầu vào Chuẩn xác |
|---|---|---|---|---|
| **Domain 1A: Vision (Pretrained)** | **CIFAR-100** | **50,000 / 10,000** (100%) | Static IID (100 lớp) & Split Class-IL (**10 tasks × 10 lớp**) | Hai chế độ tách bạch rõ:<br>1. **ViT-B/16 Pretrained** (cho so sánh chuẩn gốc với **L2P CVPR 2022** và **RanPAC**).<br>2. **ResNet-18 Pretrained** (512-D frozen features cho so sánh nhanh MLP/CL). |
| **Domain 1B: Vision (From-Scratch)** | **Fashion-MNIST** | **60,000 / 10,000** (100%) | Split Class-IL (**5 tasks × 2 lớp**) | Ảnh gốc phẳng `784-D`, **0 pretrained weights**, kiểm chứng học biểu diễn từ đầu. |
| **Domain 2: NLP Sequence** | **20 Newsgroups** | **11,314 / 7,532** (100%) | Static IID (20 lớp) & Split Class-IL (**5 tasks × 4 lớp**) | **Xóa bỏ `HashingVectorizer + SVD`.** Dùng chuỗi token thực (`vocab_size=20,000`, `seq_len=128`, learned/pretrained token embeddings) đưa vào **Standard Transformer có $W_Q, W_K, W_V, W_O$ thật** và **Neuron-Astrocyte Transformer (PNAS 2023)**. |
| **Domain 3: Bio-Signal Time-Series** | **UCI HAR** | **7,352 / 2,947** (100%) | Static IID (6 lớp) & Split Class-IL (**3 tasks × 2 lớp**) | Chuỗi cảm biến gốc **`[N, 9, 128]`** đưa vào **`1D-ResNet` huấn luyện end-to-end** (tách riêng với biến thể frozen feature để không gây nhầm lẫn). *(Ghi chú: do UCI HAR chỉ có 3 task, mọi kết luận tổng quát về CL phải dựa chủ yếu vào CIFAR-100 10-task, 20NG 5-task và Permuted MNIST 200-task).* |
| **Domain 4: Long-Horizon Plasticity & Revisiting** | **Permuted MNIST** | **60,000 / 10,000** (100% test!) | **200 tasks**, **1 full epoch = 60,000 mẫu/task** (đúng Dohare *Nature* 2024) + **Asymmetric Revisiting** | Ảnh phẳng `784-D` hoán vị ngẫu nhiên theo seed; **chấm điểm trên đủ 10,000 ảnh test** (xóa lỗi `X_te[:2000]`). |

---

## 3. Giao thức Huấn luyện Hội tụ Có Kiểm chứng (Anti-Shortcut Protocol)

Tuyệt đối **cấm bịa số bước / số epoch tùy tiện** cho vừa thời gian chạy. Giao thức bắt buộc:

1. **Duyệt đủ 100% Epoch (`DataLoader` / `torch.randperm`):**
   - Cấm hoàn toàn `torch.randint(0, n, (batch_size,))`. Mỗi epoch phải đi qua **100% mẫu train của task** đúng 1 lần (không bỏ sót, không lặp ngẫu nhiên).
2. **Lịch học chuẩn (`CosineAnnealingLR`) + Ghi lại Training Curve:**
   - Mọi model dùng `AdamW` + `CosineAnnealingLR` (riêng `Permuted MNIST` plasticity dùng `Adam`/`SGD` không schedule đúng giao thức Dohare *Nature* 2024).
   - Lưu lại `train_loss` và `val_acc` theo từng epoch để người dùng kiểm tra trực tiếp đường cong hội tụ.
3. **Cổng Kiểm chứng Hội tụ (Convergence Verification Gate):**
   - Trước khi chạy full multi-seed, chạy **1-seed Calibration** trên `Dense (Static)` để xác minh:
     - `train_loss` đã đi ngang ($\Delta \text{loss}_{5\text{ epochs}} < 1\%$), **VÀ**
     - `Dense (Static)` đạt đúng ngưỡng accuracy đã biết trong tài liệu (ví dụ: CIFAR-100 ResNet-18 linear/MLP probe $\ge 68\%$, ViT-B/16 $\ge 82\%$, UCI HAR 1D-ResNet $\ge 90\%$, Fashion-MNIST $\ge 88\%$).
   - Chỉ khi `Dense (Static)` đạt chuẩn hội tụ này thì số epoch mới được đóng băng cho toàn bộ các model trong suite đó. Nếu số epoch cần thiết khiến thời gian chạy Colab T4 vượt quá giới hạn phiên, **bắt buộc dừng lại báo ước lượng thời gian thực để người dùng quyết định**, tuyệt đối không tự hạ epoch.
4. **Cấm cắt dữ liệu ở `on_task_end` và `eval`:**
   - `on_task_end(Xt, yt)` nhận **100% `Xt, yt`** của task vừa học (tự chia mini-batch bên trong để tránh OOM).
   - `eval` chấm trên **100% `X_te, y_te`**.
5. **Biên bản Kiểm toán Bắt buộc (Audit Stamp):**
   - Mọi kết quả trả về và mọi dòng bảng log bắt buộc phải in rõ:
     `model_class | trainable_params | epochs_completed | train_samples_seen / N_train | test_samples_eval / N_test | final_train_loss`

---

## 4. Các Cổng Go/No-Go Định lượng (Không nhân nhượng)

* **Gate 1 (Track 1A — Static IID Parity):** `Tripartite-MGDAN` đạt $\ge \text{Dense (Static)} - 1.0\%$ trên cả 3 miền thực (Vision, NLP, Bio-Signal) VÀ tốc độ `ms/step` $\le 2.5\times$ `Dense`.
* **Gate 2 (Track 2 — Causal Astrocyte Gain):** Trên cả 3 kiến trúc cũ (`MLP`, `Standard Transformer`, `1D-ResNet`), bản gắn `TripartiteAstrocyteSyncytium` phải vượt bản gốc và vượt các bản ablation (`w/o Astrocyte`, `w/o Forward Gain`, `w/o Metabolic Lock`) có ý nghĩa thống kê ($p < 0.01$, Welch's t-test), **0/3 miền** xảy ra chuyện tắt Astrocyte lại cao điểm hơn.
* **Gate 3 (Track 1B — Top-Journal Head-to-Head):** `Tripartite-MGDAN` vượt toàn bộ các baseline không dùng Oracle (`FineTuning`, `Online-EWC`, `SI`, `CBP`, `Active Dendrites`, `Neuron-Astrocyte Transformer`, `L2P`) trên ít nhất 3/4 miền, thu hẹp khoảng cách rõ rệt với `XdG (Oracle)`, giữ `late_plasticity > 70%` trên 200-task Permuted MNIST, và thể hiện phân ly kép `KO4_IP3R2`.
* **Luật báo cáo trung thực:** Nếu bất kỳ Gate nào **FAIL**, báo cáo bắt buộc ghi **`NO-GO / FAIL`** ngay dòng đầu tiên và phân tích nguyên nhân gốc rễ (Anti-Hill-Climbing), tuyệt đối không làm đẹp số liệu.
