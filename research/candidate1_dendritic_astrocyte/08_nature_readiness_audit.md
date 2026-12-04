# Critical Readiness Audit: Đánh Giá Toàn Diện Ứng Viên 1 (MGDAN) Theo Chuẩn *Nature / Nature Machine Intelligence*

> **Kết luận thẳng thắn (Executive Verdict):** MGDAN v2.0 đã vượt qua mức "ý tưởng ẩn dụ" và chứng minh được **một tín hiệu cơ chế có thật** (nhảy từ `19.9%` lên `57.5%` Replay-Free Split Fashion-MNIST Class-IL với `+0.8%` VRAM). Tuy nhiên, **ở trạng thái hiện tại, Ứng viên 1 CHƯA ĐỦ chuẩn để nộp *Nature / Science / PNAS / NMI*** — nếu nộp ngay sẽ có nguy cơ rất cao bị **Desk-Reject hoặc Major Rejection** vì **7 lỗ hổng cấu trúc và thực nghiệm cốt lõi** được mổ xẻ chi tiết dưới đây.

---

## 1. Bức Tranh Đầy Đủ Các Kết Quả Đã Đạt Được (Stage 3 $\to$ v2.1)

### 1.1 Tổng hợp số liệu thực nghiệm (GPU `RTX 3050`, $H=1024$, 3 seeds, không Task-ID, không Replay)

| Mô hình | **Split FMNIST Class-IL Avg** | **Split FMNIST Old Ret (T0–3)** | **100-Task Permuted MNIST Late Plast.** | **100-Task Permuted MNIST Anchor Ret.** | **100-Task Dual Harmonic** | VRAM (MB) | Wall-clock (ms/step) | Act. Sparsity |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Dense_MLP` | 19.9 ± 0.0% | 0.0 ± 0.0% | **87.9 ± 0.1%** | 12.6 ± 0.4% | 22.1 ± 0.6% | 12.42 | **1.26–1.37** | 0.6–44% |
| `SwiGLU_SnP` | 19.9 ± 0.0% | 0.0 ± 0.0% | **89.8 ± 0.3%** | 10.2 ± 3.5% | 18.2 ± 5.6% | 12.42 | 2.02–2.05 | 0.1–22% |
| `CBP_MLP` *(Nature 2024)* | 19.9 ± 0.0% | 0.0 ± 0.0% | **87.9 ± 0.3%** | 11.8 ± 1.8% | 20.8 ± 2.7% | 12.44 | 2.35–2.55 | 0.6–45% |
| `AblA_v2_NoMeta` *(Anti-Metaphor)* | 19.9 ± 0.0% | 0.0 ± 0.0% | 84.5 ± 0.2% | 16.5 ± 2.8% | 27.6 ± 3.9% | 12.52 | 3.09–3.13 | 93–98% |
| `MGDAN v1.0` *(Global)* | 23.2 ± 5.4% | 6.6 ± 8.2% | 80.1 ± 0.3% | **51.2 ± 2.0%** | **62.4 ± 1.5%** | 12.42 | 3.32–3.33 | 92–98% |
| **`MGDAN v2.0` (Chốt hiện tại)** | **57.5 ± 2.6%** | **49.7 ± 3.0%** | **63.4 ± 0.2%** *(Tụt!)* | **46.5 ± 7.1%** | **53.5 ± 4.5%** | **12.52** | 3.56–3.67 | **90–93%** |
| `MGDAN v2.1` *(Bác bỏ)* | — | — | 65.5 ± 2.4% | 24.7 ± 7.2% *(Tụt!)* | 35.3 ± 7.2% | 12.52 | 3.65 | 92.4% |

---

## 2. Phân Tích Rõ Ưu Điểm Thực Sự vs. Nhược Điểm Cốt Lõi Của Kiến Trúc MGDAN v2.0

### 2.1 Những gì thực sự có giá trị (Ưu điểm đã được chứng minh)
1. **Không phải "ẩn dụ rỗng" (Pass Anti-Metaphor ở quy mô nhỏ):** `AblA_v2_NoMeta` dùng đúng khóa liên kết $K$, đúng Dale's Law $W_{\text{soma}} \ge 0$, đúng nhánh gai Top-$k$, cùng VRAM/FLOPs — chỉ bỏ cổng chuyển hóa & recruiting frontier — nhưng rơi xuống **0.0% Old Retention** (so với **49.7%** của `MGDAN v2.0`). Đây là bằng chứng sạch rằng cơ chế đóng mở dẻo theo ngân sách chuyển hóa là nhân tố tạo ra hiệu ứng chống quên.
2. **Tránh được bẫy bộ nhớ phụ trợ $O(|\theta|)$:** Toàn bộ trạng thái astrocyte + khóa liên kết $K \in \mathbb{R}^{B \times d_{\text{in}}}$ không cần trạng thái optimizer AdamW, chỉ tăng **+0.8% tổng VRAM** (`12.52 MB` vs `12.42 MB` Dense), hoàn toàn vượt trội so với EWC (`+200%`) hay SI (`+200–300%`).
3. **Độ thưa hoạt động cực cao (90–93%):** Mở ra tiềm năng thực sự cho bài toán năng lượng/neuromorphic (trục NeuroBench).
4. **Ba phát hiện cơ học sắc nét từ thực nghiệm:**
   - Khóa chuyển hóa **bắt buộc phải tác động hai đầu** (`W_slow` + `W_soma`), chỉ khóa nhánh gai là vô nghĩa.
   - **Dale's Law ($W_{\text{soma}} \ge 0$)** triệt tiêu hiện tượng trọng số ức chế âm (`-10`) của tác vụ mới đè chết lớp cũ trên Class-IL không replay.
   - **Recruiting Frontier tuần tự** ngăn tác vụ đầu chiếm cạn toàn bộ nhánh trống.

### 2.2 Nhược điểm cốt lõi của cơ chế hiện tại
1. **Đánh đổi trực tiếp giữa Stability và Plasticity (chưa giải được cả hai cùng lúc!):**
   - `MGDAN v2.0` tăng mạnh Retention trên Split Fashion-MNIST (`0%` $\to$ `49.7%`), **nhưng lại gây Mất độ dẻo nặng trên 100-Task Permuted MNIST**: *Late Plasticity* tụt từ `76.9%` xuống `63.4%` (`-13.5%`), thua `Dense_MLP` và `CBP_MLP` (`87.9%`) tới **-24.5 điểm phần trăm**!
   - Khi cố mở lại độ dẻo bằng tái chế nhánh (`v2.1`), *Anchor Retention* lập tức sụp đổ từ `46.5%` xuống `24.7%`.
2. **Bản chất giới hạn dung lượng cứng theo số nhánh ($T \le B / k$):**
   - Với $B = 32, k = 4$, mạng thực chất chỉ có **$32 / 4 = 8$ "ô chứa" độc lập**. Split Fashion-MNIST có 5 tác vụ ($5 < 8$) nên chạy cực đẹp; nhưng Permuted MNIST có 100 tác vụ ($100 \gg 8$) nên sau tác vụ thứ 8 toàn bộ cơ chế mở rộng sập hoàn toàn.
3. **Hạn chế của Dale's Law ($W_{\text{soma}} \ge 0$) trong tầng đọc ra:**
   - Bắt buộc `W_soma >= 0` giúp chống phủ quyết lớp cũ trên Class-IL, nhưng lại **làm giảm sức biểu diễn phân biệt nội tác vụ** (Early Plasticity trên Permuted MNIST tụt từ `88.6%` của Dense xuống `76.9%` — mất ngay `-11.7%` ngay từ 5 tác vụ đầu tiên!).
4. **Tốc độ GPU thực tế chậm hơn Dense MLP $2.7\text{--}2.9\times$:**
   - Dù kích hoạt thưa 93%, hiện tại vẫn tính `F.linear` dày đặc trên 100% nhánh rồi mới nhân `gate` vứt bỏ 87.5%.

---

## 3. Bảy Lỗ Hổng Chí Mạng Khiến MGDAN v2.0 CHƯA ĐỦ Chuẩn *Nature / NMI / PNAS*

Nếu đóng vai một **Senior Reviewer của *Nature* hoặc *Nature Machine Intelligence***, bài báo dựa trên kết quả hiện tại sẽ bị từ chối bởi **7 điểm chết** sau:

### Lỗ hổng 1 — Quy mô Đồ Chơi (Toy Scale: 1-Layer MLP trên MNIST / Fashion-MNIST)
- **Thực trạng:** Toàn bộ thực nghiệm mới dừng ở **mạng 1 tầng ẩn (`784 -> 1024 -> 10`) trên ảnh trắng đen 28×28**.
- **Phản biện chắc chắn của Reviewer:** *"Các phương pháp phân vùng mô-đun / prototype trên 1 tầng phẳng luôn dễ chạy trên MNIST/Fashion-MNIST. Khi xếp chồng thành mạng sâu (ResNet-18, ConvNeXt, ViT) trên ảnh tự nhiên có màu và biến thiên phức tạp (**Split CIFAR-100**, **Continual ImageNet $\ge 2.000$ tác vụ**), hiện tượng dịch chuyển biểu diễn liên tầng (cross-layer representation drift) sẽ phá vỡ hoàn toàn khóa liên kết $K$ ở các tầng sâu."*
- **Mức độ nghiêm trọng:** **Chí mạng (Desk-reject ở *Nature/NMI*).**

### Lỗ hổng 2 — Chưa Giải Được Tử Huyệt "Mất Độ Dẻo" (Trái Với Tuyên Bố Gốc)
- **Thực trạng:** Ở Stage 0 ta định vị Ứng viên 1 giải **đồng thời** *Mất độ dẻo* và *Quên thảm họa*. Thực tế số liệu v2.0 cho thấy *Late Plasticity* trên 100-Task Permuted MNIST chỉ đạt **63.4%** (thua `Dense_MLP` `87.9%` tới `-24.5%` và thậm chí tự tụt `-13.5%` so với `Early P. 76.9%`).
- **Phản biện chắc chắn của Reviewer:** *"Mô hình của bạn không hề giải quyết Loss of Plasticity — nó thực chất đang tự đóng băng sớm (premature plasticity freeze) để giữ điểm Retention!"*
- **Mức độ nghiêm trọng:** **Chí mạng.**

### Lỗ hổng 3 — Nghi Vấn "Ngân Hàng Mô-Đun Đóng Hộp" (Modular Capacity Ceiling $T \le B/k$)
- **Thực trạng:** Recruiting Frontier hoạt động như một bộ cấp phát tuần tự 4 nhánh/tác vụ. Khi $T \le B/k$ (5 tác vụ FMNIST) thì rất tốt, khi $T \gg B/k$ (100 tác vụ Permuted MNIST) thì vỡ trận.
- **Phản biện chắc chắn của Reviewer:** *"Nếu cần $k$ nhánh riêng cho mỗi tác vụ thì bộ nhớ phải tăng tuyến tính $O(T)$ theo số tác vụ — vậy khác gì Progressive Neural Networks hay ngân hàng chuyên gia (Adapter Bank)? Làm thế nào các nhánh chia sẻ tri thức tái sử dụng (compositional transfer) giữa các tác vụ thay vì mỗi tác vụ chiếm 1 ngăn riêng?"*
- **Mức độ nghiêm trọng:** **Rất cao.**

### Lỗ hổng 4 — Thiếu Đối Chứng Với SOTA Continual Learning Đích Thực
- **Thực trạng:** Mới so sánh với `Dense_MLP`, `SwiGLU_SnP`, `CBP_MLP` (các baseline **không hề có cơ chế chống quên Class-IL!** — hiển nhiên đạt `0.0%` trên Split FMNIST!).
- **Phản biện chắc chắn của Reviewer:** *"Thắng `0.0%` của Dense MLP và CBP trên Split Fashion-MNIST không chứng minh được SOTA! Phải đối chứng ngang VRAM/FLOPs với:"*
  1. **Regularization CL:** EWC, SI, MAS, LwF.
  2. **Bio-Astrocyte CL đối thủ trực tiếp:** AGMP (*Dong & He, Front. Neurosci. 2026*).
  3. **Prototype / Nearest-Class-Mean (NCM) & Key-Based Replay-Free Class-IL:** (vd: RanPAC, L2P/DualPrompt hoặc đơn giản là bộ phân loại Cosine-Prototype trực tiếp trên cùng không gian khóa $K$!). Nếu một bộ NCM đơn giản trên khóa $K$ cũng đạt `55–60%` trên Split FMNIST, toàn bộ tầng nhánh gai + astrocyte sẽ bị coi là dư thừa!
- **Mức độ nghiêm trọng:** **Chí mạng.**

### Lỗ hổng 5 — Thiếu Nền Tảng Lý Thuyết Toán Học & Nghiêm Ngặt Thống Kê
- **Thực trạng:** Chưa có định lý toán học nào (không có cận dung lượng nhớ, không có chứng minh tính ổn định Lyapunov hay cận sai số như CfC *NMI 2022* hay Astrocyte-DAM *PNAS 2025*). Thực nghiệm mới chạy **3 seeds**, chưa có kiểm định thống kê ($p$-value, Mann-Whitney/Welch $t$-test) hay phân tích độ nhạy hyperparameter.
- **Mức độ nghiêm trọng:** **Cao (bắt buộc cho *PNAS / NMI / Nature*).**

### Lỗ hổng 6 — Khoảng Cách Wall-Clock GPU Chưa Đạt Lời Hứa "Hardware-Compatible"
- **Thực trạng:** MGDAN v2.0 chậm hơn `Dense_MLP` **$2.7\text{--}2.9\times$** (`3.56–3.67 ms` vs `1.26–1.37 ms`) vì tính 100% nhánh rồi vứt bỏ 87.5%.
- **Phản biện chắc chắn của Reviewer:** *"Bạn khoe 93% activation sparsity và 100% GPU-compatible, nhưng thực tế chạy chậm gần gấp 3 lần MLP dày đặc và chưa đo năng lượng thực (NeuroBench SynOps / Joules)."*
- **Mức độ nghiêm trọng:** **Trung bình – Cao (bắt buộc cho *NMI*).**

### Lỗ hổng 7 — Chưa Đối Chiếu Định Lượng Với Dữ Liệu Sinh Học Thực (Real Wet-Lab Data)
- **Thực trạng:** 3 dự đoán sinh học ở Stage 5 (Dual-End Lock, *Cx43/Cx30* cKO, *MEGF10/MERTK* KO) hiện mới là **lập luận bằng chữ trên giấy**.
- **Phản biện chắc chắn của Reviewer *Nature / PNAS*:** *"Các bài Bio-AI đăng *Nature* (như Song et al. 2024, Chavlis & Poirazi 2025) không chỉ đưa dự đoán bằng lời, mà phải chạy mô phỏng định lượng khớp đường cong dữ liệu hành vi / sinh lý thực (vd: dữ liệu $\text{Ca}^{2+}$ astrocyte công khai của Cahill 2024 / Rupprecht 2024 hoặc dữ liệu hành vi học–quên của chuột đột biến)."*
- **Mức độ nghiêm trọng:** **Chí mạng nếu nhắm *Nature / Science / PNAS*** (ít khắt khe hơn nếu nhắm *NeurIPS / ICML / ICLR*).

---

## 4. Lộ Trình Rõ Ràng: Muốn Nâng Ứng Viên 1 Lên Chuẩn Top Journal Cần Làm Đúng Những Gì?

Để không sa vào việc chỉnh sửa nhỏ lẻ vô ích, chỉ có **2 con đường chiến lược dứt khoát**:

### Con đường A — Tiếp tục đầu tư đẩy Ứng viên 1 thành bài *Nature Machine Intelligence / NeurIPS / PNAS* (4 cột trụ bắt buộc, không được thiếu cái nào):
1. **Giải quyết triệt để mâu thuẫn Plasticity–Capacity (Kiến trúc 2 tầng sâu + Chia sẻ đặc trưng):**
   - Tách **Conv/Feature Stem dùng chung** (học biểu diễn phổ quát, chống mất độ dẻo bằng tái sinh nhẹ) + **MGDAN Multi-Layer Bank có thể tái tổ hợp (Compositional Top-$k$)** để không còn bị giới hạn $T \le B/k$ và mở rộng được lên **Split CIFAR-100 (10/20 tác vụ)** & **Continual ImageNet ($\ge 1.000\text{--}2.000$ tác vụ)**.
   - Khắc phục giới hạn biểu diễn `-11.7%` của Dale's Law bằng **chuẩn hóa Cosine Somatic Readout theo nhánh** (giữ tính không phủ quyết lớp cũ mà không làm yếu biên phân loại nội tác vụ).
2. **Bổ sung đầy đủ Đối chứng SOTA CL (bắt buộc):** Thêm **EWC, SI, LwF, AGMP-ANN, và Cosine-Prototype NCM** (cùng VRAM/FLOPs) chạy trên $\ge 5$ seeds kèm kiểm định thống kê.
3. **Đóng gói tốc độ thực & lý thuyết:** Dùng `torch.compile` hoặc block-sparse Triton kernel cho các nhánh thắng Top-$k$ (kéo wall-clock về $\le 1.5\times$ Dense MLP) + đo **NeuroBench** + chứng minh **1 định lý toán học gọn** về cận chống nhiễu của khóa chuyển hóa hai đầu.
4. **Neo dữ liệu sinh học thực (cho *Nature/PNAS*):** Tải 1 bộ dữ liệu công khai (vd: dữ liệu $\text{Ca}^{2+}$ astrocyte của Rupprecht/Cahill 2024 hoặc dữ liệu hành vi học liên tục) để đối chiếu định lượng động lực học trạng thái ẩn $E_b(t)$ / $a(t)$ của mô hình.

### Con đường B — Giữ Ứng viên 1 làm mốc đối chiếu hoàn chỉnh (v2.0 trên `dev`) và khảo sát nhanh Ứng viên 2 & Ứng viên 3 trước khi chọn 1 ứng viên mạnh nhất để dồn lực viết bài *Nature/NMI*
- **Lợi ích:** Hiện tại ta mới đánh giá thực nghiệm 1/3 ứng viên. Trước khi đổ 4–6 tuần công sức chạy Continual ImageNet, viết Triton kernel và đối chiếu dữ liệu wet-lab cho Ứng viên 1, hoàn toàn hợp lý nếu kiểm chứng nhanh Stage 0–3 của **Ứng viên 2** (Ephaptic FFT + GPCR — độ mới 9.4) hoặc **Ứng viên 3** (Closed-Form Predictive Coding + Immune Germinal Center — độ mới 9.5) để chọn đúng "con át chủ bài" có trần tạp chí cao nhất.
