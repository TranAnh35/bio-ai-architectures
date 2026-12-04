# Path A Master Plan — Nâng Cấp Ứng Viên 1 (MGDAN) Lên Chuẩn *Nature Machine Intelligence / PNAS / NeurIPS*

- **Cơ sở phân tích:** [08_nature_readiness_audit.md](./08_nature_readiness_audit.md) (7 lỗ hổng chí mạng của MGDAN v2.0)
- **Nguyên tắc kỷ luật áp dụng:** Toàn bộ 9 quy tắc trong [GEMINI.md](../../GEMINI.md) — đặc biệt **Quy tắc 8** *(quản lý version bằng Git, cấm nhân bản file `_v2.py`)* và **Quy tắc 9** *(hậu kiểm gốc rễ toàn diện sau mỗi pha, cấm chỉnh vặt hyperparameter)*.
- **Giới hạn phần cứng cục bộ:** `NVIDIA GeForce RTX 3050 Laptop GPU (4.29 GB VRAM)`, conda env `da_har` (`PyTorch 2.14.1+cu126`, `torchvision 0.29.1+cu126`).

---

## 1. Mục Tiêu & Ràng Buộc (Constraints & Deliberate Omissions)

- **Mục tiêu cốt lõi:** Giải quyết dứt điểm 7 lỗ hổng đã chỉ ra ở bản v2.0 để MGDAN đạt đủ 4 cột trụ của một bài báo *NMI / PNAS / NeurIPS*:
  1. **Thắng đồng thời cả 2 trục** (*Replay-Free Class-IL ảnh thực* **VÀ** *Long-Horizon Plasticity* — không còn đánh đổi `-24.5%` Late Plasticity như v2.0).
  2. **Mở rộng lên mạng sâu đa tầng** trên **Split CIFAR-100 từ đầu (from scratch, không gian lận Pre-trained Backbone)** và luồng dài hạn ($\ge 200$ tác vụ).
  3. **Thắng có ý nghĩa thống kê ($p < 0.01$, $\ge 5$ seeds)** trước các đối chứng SOTA CL đích thực (**Online EWC, LwF, AGMP-ANN, Cosine-NCM Prototype**).
  4. **Định lý toán học + Tốc độ thực tế GPU/NeuroBench + Đối chiếu dữ liệu $\text{Ca}^{2+}$ tế bào hình sao thật** (*Rupprecht et al., Nature Neuroscience 2024*, Zenodo `14894375`).
- **Ràng buộc cấm:**
  - Cấm dùng Task-ID, biên tác vụ (task boundary oracle), hay bộ đệm lưu ảnh cũ (replay buffer) cho MGDAN.
  - Cấm tạo file trùng chức năng theo số phiên bản (`_v2.py`, `_v3.py`, ...).
  - Cấm dùng Frozen Pre-trained Backbone (ViT-ImageNet21K) làm điểm tựa chính cho bài toán Plasticity/From-Scratch Class-IL.
- **Phần chủ đích lược bỏ (Minimalism without loss):**
  - Tiếp tục loại bỏ hoàn toàn DNTs và Fast Cache `U_fast, V_fast` (đã chứng minh không cải thiện Pareto).
  - Không chạy ImageNet-1K full resolution 224×224 trên RTX 3050 4GB (vượt ngân sách VRAM/thời gian cục bộ); thay bằng **Split CIFAR-100 (32×32, from scratch)**, **Split Fashion-MNIST**, và **200-Task Permuted MNIST / Tiny-Continual Stream** (đủ năng lực thuyết phục và có thể scale lên cụm GPU sau khi Pass Gate A2).

---

## 2. Lộ Trình 5 Pha Chi Tiết (Kèm Go/No-Go Gate & Hậu Kiểm Gốc Rễ Sau Mỗi Pha)

### Phase A0 — Tái Cấu Trúc Mã Nguồn Chính Tắc (Canonical Refactor — Quy tắc 8)
- **Mục tiêu:** Loại bỏ hoàn toàn tình trạng nhân bản file theo version; thiết lập kiến trúc module duy nhất, sạch, dễ mở rộng cho cả MLP và ConvNet sâu.
- **Cấu trúc chính tắc trong `src/candidate1_mgdan/`:**
  - `config.py` — 1 dataclass `MGDANConfig` duy nhất, tối giản.
  - `mgdan_layer.py` — `MGDANLayer` chính tắc (kế thừa lõi v2.0) + `DeepMGDANNet` (hỗ trợ ghép ConvStem + 1 hoặc nhiều tầng MGDAN).
  - `baselines.py` — `DenseMLP`, `SwiGLUSnP`, `CBPMLP`, **bổ sung mới:** `OnlineEWC`, `LwF`, `AGMP_ANN`, `CosineNCM` (đều hỗ trợ cả MLP phẳng và ConvStem).
  - `diagnostics.py` — 4 trục Pareto + Dormant % + Effective Rank + **NeuroBench Effective SynOps** + **Kiểm định thống kê (Mean, Std, 95% CI, Welch $t$-test $p$-value)**.
  - `benchmarks.py` — 1 runner thống nhất hỗ trợ `--benchmark {split_fmnist, permuted_mnist, split_cifar100}`.
- **Dọn dẹp:** Xóa `mgdan_v2.py`, `benchmark_v2.py`, `benchmark_stage4.py` (lịch sử v1.0 & v2.0 đã được Git lưu an toàn ở commit `4c244d6` và `6cefd84`).
- **Gate A0:** Chạy lại nhanh kiểm chứng tái lập đúng kết quả v2.0 trên codebase mới sạch gọn, không còn file thừa.

---

### Phase A1 — Cú Nhảy Kiến Trúc Giải 3 Nút Thắt Cấu Trúc Của v2.0
Giải quyết trực tiếp 3 lỗi cấu trúc trong [08_nature_readiness_audit.md](./08_nature_readiness_audit.md) (tuyệt đối không chỉnh vặt hyperparameter):

1. **Khắc phục mất `-11.7%` sức biểu diễn của Dale's Law $\rightarrow$ *Branch-Local Cosine Somatic Readout*:**
   - *Vấn đề v2.0:* `W_soma >= 0` ngăn phủ quyết lớp cũ nhưng làm mất biên phân biệt âm giữa 2 lớp trong cùng một tác vụ (`Early P.` tụt từ `88.6%` xuống `76.9%`).
   - *Giải pháp toán tử:* Mỗi nhánh $b$ chuẩn hóa đầu ra đặc trưng $\hat{h}_b = h_b / (\|h_b\|_2 + \epsilon)$ và chỉ tính tích vô hướng có chuẩn hóa lên các lớp mà nhánh đó tích cực kích hoạt, với **cổng triệt tiêu phủ quyết lớp chưa thấy** (hoặc `ReLU(cos)` có scale học được $\tau_s$ chỉ triệt tiêu thành phần âm *liên nhánh* trong khi giữ trọn biên phân biệt nội nhánh).
   - *Kỳ vọng:* Kéo *Early Plasticity* trên Permuted MNIST từ `76.9%` về `~85–88%` mà vẫn giữ **0% phủ quyết lớp cũ** trên Split Fashion-MNIST.
2. **Phá vỡ trần dung lượng cứng $T \le B/k$ & cứu *Late Plasticity* $\rightarrow$ *Shared Plastic Stem + Compositional MGDAN Bank*:**
   - *Vấn đề v2.0:* 1 tầng phẳng với $B=32, k=4$ chỉ có 8 ngăn chứa cứng; khi $T=100$ thì đóng băng độ dẻo (`63.4%`).
   - *Giải pháp cấu trúc:*
     - Với ảnh tự nhiên (**Split CIFAR-100**): **Lightweight ConvStem** (3 block Conv+GroupNorm+SiLU, nhẹ, chạy mượt trên RTX 3050) học đặc trưng thị giác chung $\rightarrow$ chiếu vào **MGDAN Compositional Layer** ($B=32\text{--}64$ nhánh).
     - Với luồng dài hạn ($T \gg B$): Bổ sung **đường dẫn dư dẻo có kiểm soát (Plastic Residual Pathway)** với độ lợi bị kìm nhỏ trên các mẫu quen thuộc (để không phá Anchor Retention) nhưng mở rộng khi mọi nhánh khóa đều có độ tương đồng khóa $\max_b \cos(x, K_b)$ thấp (mẫu hoàn toàn mới lạ ở tác vụ thứ 90–200)!
     - *Điểm thiên tài của cơ chế này:* Không cần xóa/tái chế nhánh neo (tránh hoàn toàn thất bại của v2.1!), đồng thời đảm bảo mẫu mới ở tác vụ thứ 200 vẫn được học ở độ dẻo cao!
3. **Thu hẹp khoảng cách Wall-Clock GPU (`3.6 ms` $\to$ `<= 1.8 ms/step`):**
   - Áp dụng `torch.compile` (hoặc gom toán tử `forward` + `post_backward_gate` không cấp phát) và đo tường minh wall-clock trước/sau trên RTX 3050.

- **Gate A1 (Hậu kiểm toàn diện bắt buộc — Quy tắc 9):**
  - *Split Fashion-MNIST (10-way Class-IL):* $\ge 58\%$ Avg (không thụt lùi so với v2.0).
  - *100-Task Permuted MNIST:* *Late Plasticity* tăng từ `63.4%` lên **$\ge 80\%$**, *Anchor Retention* giữ **$\ge 45\%$**, *Dual Harmonic* vượt **$\ge 58\%$**.
  - *Wall-clock GPU:* $\le 1.8\times$ Dense MLP (giảm từ $2.8\times$).
  - Sau khi chạy, **viết báo cáo chẩn đoán gốc rễ** trước khi sang Phase A2.

---

### Phase A2 — Đối Chứng SOTA Continual Learning & Mở Rộng Split CIFAR-100 Từ Đầu (5 Seeds + Thống Kê)
- **Bộ đối chứng SOTA CL bắt buộc (ngang tổng tham số / VRAM / FLOPs):**
  1. `Dense` (Fine-tuning lower bound)
  2. `CBP` (*Dohare et al., Nature 2024* — SOTA Plasticity)
  3. `Online EWC` (Regularization CL — đo rõ tổng VRAM `+200%` để chứng minh Pareto)
  4. `LwF` (Knowledge Distillation replay-free CL)
  5. `AGMP_ANN` (Astrocyte slow-gate CL 2026)
  6. **`Cosine_NCM` (Anti-Metaphor chí mạng cho v2.0):** Bộ phân loại Nearest-Class-Mean dùng trực tiếp cùng cơ chế khóa EMA $K$ nhưng **không có tầng nhánh gai & cổng chuyển hóa** — chứng minh MGDAN vượt trội hoàn toàn nhờ cơ chế thần kinh–tế bào hình sao.
- **3 Bộ Benchmark Sống Còn (tất cả chạy $\ge 5$ random seeds + Welch $t$-test $p$-value):**
  1. **Replay-Free Split Fashion-MNIST** (5 tasks × 2 classes, 10-way Class-IL, raw pixels).
  2. **Replay-Free Split CIFAR-100 From Scratch** (10 tasks × 10 classes, 100-way Class-IL, ConvStem + MGDAN vs. ConvStem + EWC/LwF/CBP/AGMP/NCM — **không dùng pretrained weights**).
  3. **Long-Horizon 200-Task Permuted MNIST** (đo *Early P.*, *Late P.*, *Anchor Ret.*, *Dual Harmonic* qua 200 tác vụ).
- **Báo cáo đủ 4 trục Pareto + NeuroBench:** Accuracy (Mean ± 95% CI, $p$-value), GPU Wall-clock (`ms/step`), Tổng VRAM (`MB` gồm cả Fisher/Distillation/Aux), FLOPs & **NeuroBench Effective SynOps** (phản ánh trực tiếp lợi thế 90%+ Activation Sparsity).
- **Gate A2 (Hậu kiểm toàn diện):** Thắng có ý nghĩa thống kê ($p < 0.01$) trước toàn bộ SOTA CL baselines (bao gồm EWC, LwF, AGMP và Cosine-NCM) trên cả **Split Fashion-MNIST**, **200-Task Permuted MNIST**, và thể hiện ưu thế rõ ràng trên **Split CIFAR-100 From Scratch**.

---

### Phase A3 — Chứng Minh Toán Học Gọn (Theoretical Anchor cho *NMI / PNAS*)
- Viết 1 **Định lý / Mệnh đề chặt (Proposition 1 — Bounded Interference under Dual-End Metabolic Locking & Associative Routing)** trong `research/candidate1_dendritic_astrocyte/10_theoretical_proof.md`:
  - Chứng minh cận trên độ trôi logit $\|\Delta y(x_{\text{old}})\|_2$ trên một tác vụ neo sau $T$ tác vụ tiếp theo phụ thuộc tường minh vào:
    1. Độ rò cổng chuyển hóa $\gamma_{\text{lock}} = \sigma(\alpha_g (E_{\text{lock}} - \bar{E} + \delta))$,
    2. Độ tách góc giữa các khóa liên kết $\max_{t > 0} \cos(K_{b^*}, K_t)$ và nhiệt độ định tuyến $\beta_{\text{route}}$,
    3. Điều kiện không phủ quyết ($W_{\text{soma}}$ không âm / trực giao liên nhánh).
  - Kiểm chứng thực nghiệm cận lý thuyết này trên dữ liệu đo được từ Phase A2 (vẽ đường lý thuyết vs. độ trôi thực đo).

---

### Phase A4 — Đối Chiếu Định Lượng Với Dữ Liệu Sinh Học Thực (Wet-Lab Anchor cho *Nature / PNAS*)
- **Bộ dữ liệu công khai xác thực:** **Rupprecht et al. (*Nature Neuroscience* 2024)** — *Chronic two-photon calcium imaging of hippocampal astrocytes, pyramidal cells and interneurons* ([Zenodo 14894375](https://zenodo.org/records/14894375), mã phân tích [Centripetal_propagation_astrocytes](https://github.com/HelmchenLabSoftware/Centripetal_propagation_astrocytes)).
- **Thực nghiệm đối chiếu định lượng:**
  1. Tải 1 tập mẫu đại diện (nhẹ, không làm nặng repo, lưu vào `data/` đã gitignore).
  2. Cho tín hiệu hoạt động tế bào tháp thực (pyramidal firing / arousal events) làm đầu vào cho phương trình tích phân thang chậm $a(t), E_b(t)$ của MGDAN và đo hệ số tương quan ($R^2$ / Pearson $r$) với đường cong $\text{Ca}^{2+}$ tế bào hình sao thực đo bằng kính hiển vi hai photon.
  3. Chạy mô phỏng can thiệp *in silico* tạo bộ hình dự đoán chuẩn bản thảo: (a) Perisomatic Metabolic Block, (b) *Cx43/Cx30* Syncytium KO, (c) *MEGF10* Rejuvenation KO.

---

## 3. Tóm Tắt Thứ Tự Thực Thi & Điểm Dừng Kiểm Duyệt

| Pha | Trọng tâm | Thời lượng ước tính (trên RTX 3050) | Cổng kiểm duyệt |
| :-: | :--- | :-: | :--- |
| **A0** | Hợp nhất mã nguồn chính tắc (xóa file `_v2`) | ~15 phút | Gate A0 (Code sạch + khớp mốc v2.0) |
| **A1** | Cosine Branch Readout + Plastic Residual + GPU Speedup | ~45 phút | **Gate A1 (Hậu kiểm toàn diện)** |
| **A2** | SOTA CL Baselines (EWC, LwF, AGMP, NCM) + Split CIFAR-100 + 200-Task Permuted MNIST (5 seeds) | ~1–2 giờ GPU | **Gate A2 (Hậu kiểm toàn diện + $p < 0.01$)** |
| **A3** | Định lý toán học cận chống nhiễu + kiểm chứng cận | ~30 phút | Gate A3 (Độ chặt toán học) |
| **A4** | Đối chiếu dữ liệu $\text{Ca}^{2+}$ Rupprecht 2024 (Zenodo) | ~1 giờ | Gate A4 (Hoàn thiện hồ sơ *NMI/PNAS*) |
