# Stage 5 — Bidirectional Biological Predictions & Adversarial Review (Candidate 1: MGDAN)

- **Kiến trúc chốt sau Stage 0–4:** **MGDAN-Syncytial** (*Metabolically-Gated Active Dendrites + Global Astrocyte Syncytium Homeostasis + Dual-End Locking + Targeted Branch Rejuvenation*; đã cắt bỏ bộ đệm nhanh dư thừa dựa trên bằng chứng Pareto ở Stage 3 & Stage 4).
- **Chuỗi hồ sơ đầy đủ:**
  - Stage 0: [00_literature_synthesis.md](./00_literature_synthesis.md) | [01_gap_scorecard.md](./01_gap_scorecard.md)
  - Stage 1–2: [02_operator_spec.md](./02_operator_spec.md)
  - Stage 3: [03_ablation_matrix.md](./03_ablation_matrix.md) | [stage3_results.json](./stage3_results.json)
  - Stage 4: [04_stage4_pareto_report.md](./04_stage4_pareto_report.md) | [stage4_permuted_mnist.json](./stage4_permuted_mnist.json) | [stage4_split_fmnist.json](./stage4_split_fmnist.json)

---

## 1. Ba Dự Đoán Sinh Học Bác Bỏ Được (Falsifiable Biological Predictions)

Mỗi dự đoán dưới đây không phải suy đoán hậu nghiệm mà được rút trực tiếp từ **chênh lệch định lượng nảy sinh trong các phép thử cắt bỏ (Stage 3–4)** của mô hình:

### Dự đoán 1 — Khóa Chuyển Hóa Hai Đầu (Distal Dendrite + Perisomatic Readout Coupling)
- **Tín hiệu thực nghiệm từ mô hình (Stage 3 v0.1 $\to$ v0.2):** Khi chỉ khóa chuyển hóa trọng số nhánh gai đầu vào ($W_{\text{slow}}^{(b)}$) mà để hở đầu đọc thân tế bào ($W_{\text{soma}}^{(b)}$), khả năng giữ ký ức neo sụp đổ hoàn toàn về mức ngẫu nhiên (**20.2%**). Khi khóa đồng thời cả hai đầu ($W_{\text{slow}}^{(b)}$ và $W_{\text{soma}}^{(b)}$), độ giữ ký ức tăng vọt lên **42.9–51.2%**.
- **Hiện tượng / Can thiệp y sinh đối chiếu:** Chặn chọn lọc khớp nối chuyển hóa ANLS/lactate (MCT2/MCT4) hoặc tín hiệu adenosine ($A_1$R) của tế bào hình sao (*Marty-Lombardi et al., Nature Metabolism 2024*; *Dang et al., Nature Communications 2024*).
- **Dự đoán kiểm chứng được:** Nếu can thiệp dược lý/hóa di truyền chặn chọn lọc điều biến chuyển hóa hoặc adenosine tế bào hình sao tại **vùng tiếp giáp gần thân tế bào (perisomatic/proximal readout)** (trong khi bảo toàn hoàn toàn các gai nhánh xa) trong quá trình học chuỗi tác vụ gây nhiễu dày đặc, khả năng hồi tưởng ký ức cũ sẽ **suy giảm nghiêm trọng tương đương phá vỡ nhánh gai xa**, ngay cả khi cấu trúc gai nhánh xa vẫn nguyên vẹn dưới kính hiển vi hai photon.
- **Tiêu chí bác bỏ (Falsification):** Nếu thí nghiệm cho thấy ký ức cũ vẫn được hồi tưởng nguyên vẹn dưới nhiễu cao khi chỉ ổn định nhánh xa mà mất ổn định chuyển hóa vùng gần thân tế bào, giả thuyết khóa hai đầu của MGDAN bị bác bỏ.

### Dự đoán 2 — Cân Bằng Nội Môi Đồng Bào Toàn Cục (Cx43/Cx30 Syncytium) vs. Vi Miền Cô Lập
- **Tín hiệu thực nghiệm từ mô hình (Stage 4 Permuted MNIST, 100 tác vụ):** Chuẩn hóa ngân sách chuyển hóa theo **đồng bào toàn cục** ($E_b - \bar{E}_{\text{global}}$, `AblC_ScalarGate`) giữ được **51.2 ± 2.0%** tác vụ neo, vượt **+9.8 điểm phần trăm** so với chuẩn hóa theo **vi miền cô lập** ($E_b - \bar{E}_{\text{domain}}$, `MGDAN_Lean`: **41.4 ± 1.2%**), trong khi độ dẻo tác vụ mới gần như giữ nguyên (**80.1%** vs **81.5%**).
- **Hiện tượng / Can thiệp y sinh đối chiếu:** Chuột đột biến xóa có điều kiện kênh liên kết khe **Connexin-43 / Connexin-30 (*Cx43/Cx30* cKO)** — cắt đứt mạng đồng bào tế bào hình sao (astroglial syncytium) thành các tế bào hình sao cô lập cục bộ nhưng vẫn giữ nguyên chuyển hóa nội bào của từng tế bào hình sao.
- **Dự đoán kiểm chứng được:** Trong giao thức học tuần tự nhiều tác vụ gây nhiễu cao (high-interference sequential learning), chuột *Cx43/Cx30* cKO sẽ biểu hiện **suy giảm chọn lọc khả năng bảo toàn ký ức xa (remote retention)** do hiệu ứng "tự bão hòa vi miền" làm lỏng khóa bảo vệ, trong khi **tốc độ học tác vụ mới đơn lẻ (late acquisition/plasticity) ít bị ảnh hưởng hơn nhiều**.
- **Tiêu chí bác bỏ (Falsification):** Nếu chuột *Cx43/Cx30* cKO duy trì hoặc cải thiện độ bền ký ức xa dưới nhiễu chuỗi tác vụ cao ngang bằng chuột đối chứng (wild-type), giả thuyết lợi thế chuẩn hóa cân bằng nội môi đồng bào toàn cục bị bác bỏ.

### Dự đoán 3 — Tái Sinh Nhánh Chọn Lọc & Thực Bào Khớp Thần Kinh Qua MEGF10/MERTK
- **Tín hiệu thực nghiệm từ mô hình (Stage 4 Permuted MNIST):** Tái sinh nhánh chọn lọc dưới tải astrocyte giúp giảm tỷ lệ bất hoạt nhánh gai từ **86.7%** (`AblA_NoMeta_SnP`) xuống **44.1%** (`MGDAN-Global`) mà không làm nhiễu ký ức cũ nhờ đưa độ lợi đầu ra về 0 trước khi tái khởi tạo.
- **Hiện tượng / Can thiệp y sinh đối chiếu:** Cơ chế thực bào khớp thần kinh phụ thuộc tế bào hình sao ở não trưởng thành qua thụ thể **MEGF10 / MERTK** (*Chung, Barres et al., Nature 2013*; *Lee, Chung et al., Nature 2021*).
- **Dự đoán kiểm chứng được:** Trong học liên tục dài hạn ở vùng CA1 hồi hải mã, quá trình thực bào qua MEGF10/MERTK sẽ **ưu tiên loại bỏ các nhánh/cụm khớp thần kinh có hoạt động thấp và chưa cạn ngân sách chuyển hóa** (nhánh bất hoạt) thay vì các cụm đã hoạt động cường độ cao và tích lũy dấu vết củng cố; chặn chọn lọc *Megf10* ở chuột trưởng thành sẽ làm **tăng nhanh hiện tượng mất độ dẻo trên các tác vụ mới về sau** (tích tụ khớp bất hoạt) mà **không cải thiện** độ bền ký ức cũ.
- **Tiêu chí bác bỏ (Falsification):** Nếu chặn MEGF10/MERTK giúp tăng đáng kể khả năng giữ ký ức cũ mà không làm chậm tốc độ học tác vụ mới dài hạn, giả thuyết phân tách giữa *củng cố chuyển hóa* và *tái sinh nhánh bất hoạt* bị bác bỏ.

---

## 2. Phản Biện Đối Kháng (Adversarial Review — 4 Câu Hỏi Chí Mạng Reviewer *Nature / NMI*)

### Câu 1: *"Đây có phải chỉ là tái đóng gói ẩn dụ của Top-$k$ MoE + Weight Locking (kiểu EWC/PackNet) không?"*
- **Trả lời dựa trên bằng chứng thực nghiệm:** **Không.**
  1. So với **Top-$k$ MoE + Shrink-and-Perturb (`AblA_NoMeta_SnP`)** có **cùng kiến trúc nhánh gai Top-$k$, cùng số tham số (12.42 MB), cùng FLOPs (1.627 MFLOPs)**: khi tước bỏ cổng chuyển hóa, Anchor Retention rơi từ **51.2% xuống 13.6%** (mức ngẫu nhiên) và Dormant Ratio tăng vọt từ **44.1% lên 86.7%**.
  2. So với **EWC / SI**: EWC/SI yêu cầu trạng thái phụ trợ cấp từng khớp thần kinh ($+200\text{--}300\%$ VRAM) và cần **biên tác vụ (task boundary oracle)** để tính ma trận Fisher; MGDAN vận hành **100% liên tục không biên tác vụ, không Task-ID**, và tổng VRAM trạng thái phụ trợ chỉ $< 0.05\%$ (hòa vốn **100.0% VRAM** so với Dense MLP).
  3. So với **PackNet / Active Dendrites (Iyer 2022)**: không cần mặt nạ nhị phân từng tác vụ hay vector Task-ID lúc suy luận.

### Câu 2: *"Nếu cho MLP/CBP/SwiGLU thêm cùng lượng VRAM phụ trợ và thời gian chạy, khoảng cách có biến mất không?"*
- **Trả lời trung thực (kèm giới hạn cần xử lý cho bản thảo cuối):**
  - Về **VRAM & FLOPs:** Không hề có chênh lệch để bù — `MGDAN-Global` và `MGDAN-Lean` dùng **chính xác 12.42 MB VRAM và 1.626 MFLOPs**, bằng đúng `Dense_MLP` và `CBP_MLP` (`12.44 MB`), đồng thời đạt **92.4% Activation Sparsity**.
  - Về **Wall-clock GPU (điểm yếu thực tế cần ghi nhận rõ):** `MGDAN-Global` chạy **3.33 ms/step** trên RTX 3050, chậm hơn `Dense_MLP` (`1.30 ms/step`, $2.56\times$) và chậm hơn nhẹ `CBP_MLP` (`2.56 ms/step`, $1.30\times$) do các thao tác `topk`, `scatter_` và `post_backward_gate` trên Python/PyTorch chưa được gom kernel (fused). Tuy nhiên, ngay cả khi cho `Dense_MLP` hay `CBP_MLP` chạy gấp $3\times$ số bước, nguyên nhân quên của chúng là **ghi đè gradient toàn cục không chọn lọc**, nên tăng thời gian huấn luyện chỉ làm **Anchor Retention giảm sâu hơn về 10%**, không thể thu hẹp khoảng cách **+42.1% Dual Harmonic**. Dù vậy, trước khi nộp bài *Nature/NMI*, cần viết **fused Triton kernel** hoặc dùng `torch.compile` cho `MGDANLayer` để kéo wall-clock xuống $< 1.5\times$ Dense MLP.

### Câu 3: *"Cơ chế có giữ được lợi thế khi đổi phân phối dữ liệu sang ảnh tự nhiên chồng lấn mạnh (Split Fashion-MNIST Class-IL / Continual ImageNet) không?"*
- **Trả lời trung thực (phơi bày rõ giới hạn hiện tại):**
  - Trên **100-Task Permuted MNIST** (phân phối dịch chuyển rõ giữa các tác vụ), lợi thế cực lớn (**62.4% vs 19.5–23.3%**).
  - Trên **Strict Replay-Free Split Fashion-MNIST (10-way Class-IL)**, `MGDAN_Lean` (`8.4%` Old Ret / `23.0%` Avg) và `MGDAN-Global` (`6.6%` Old Ret / `23.2%` Avg) vẫn là **hai mô hình duy nhất vượt mốc 0.0% của Dense/CBP/SwiGLU**, nhưng mức giữ **8.4% vẫn còn thấp** để tuyên bố giải quyết triệt để Class-IL ảnh chồng lấn.
  - **Nguyên nhân gốc đã xác định rõ:** (1) `soma_proj.bias` dùng chung không bị khóa tạo recency bias trên 10 lớp, và (2) định tuyến Top-$k$ thiếu cân bằng tải (load-balancing) khiến 94% đơn vị rơi vào bất hoạt khi các lớp quần áo có nền/khung hình gần giống nhau. Đây là **hướng nâng cấp v1.1 bắt buộc** (bỏ shared output bias hoặc dùng cosine readout + auxiliary load-balancing trên router nhánh gai) trước khi chạy **Continual ImageNet ($\ge 2.000$ tác vụ) & Split CIFAR-100** quy mô đầy đủ cho bản thảo.

### Câu 4: *"Nhà thần kinh học thực nghiệm học được gì mới từ mô hình này?"*
- **Trả lời:** Ba thông điệp cơ học định lượng mới có thể kiểm nghiệm trực tiếp trong phòng thí nghiệm:
  1. **Tính bắt buộc của khóa chuyển hóa hai đầu** (nhánh gai xa + đầu đọc gần thân tế bào): bảo vệ đơn phương nhánh gai xa là không đủ dưới nhiễu học liên tục.
  2. **Vai trò tính toán của đồng bào liên kết khe Cx43/Cx30:** liên kết khe tế bào hình sao không chỉ để đệm ion $K^+$ mà còn đóng vai trò **bộ chuẩn hóa cân bằng nội môi toàn cục** giúp ngăn hiệu ứng "tự bão hòa vi miền" làm mất khóa bảo vệ ký ức xa.
  3. **Sự phân công giữa chuyển hóa (ANLS/adenosine) và thực bào (MEGF10/MERTK):** hai cơ chế glia tưởng chừng độc lập này giải quyết trực tiếp hai mặt đối lập của nghịch lý *Ổn định–Độ dẻo* (khóa cụm nợ cao + tái sinh cụm bất hoạt).

---

## 3. Checklist Phản Biện & Quyết Định Go/No-Go Gate 5

- [x] **Chiến trường hợp lệ:** Neo vào *Mất độ dẻo* & *Quên thảm họa không replay / không Task-ID*, không đánh benchmark tĩnh bão hòa.
- [x] **Vượt qua Anti-Metaphor Ablation ngang tham số & FLOPs:** Thắng rõ rệt `Dense_MLP`, `SwiGLU_SnP`, `CBP_MLP` và `AblA_NoMeta_SnP` ở cả Stage 3 và Stage 4.
- [x] **Đường biên Pareto 4 trục trung thực:** Báo cáo đủ Accuracy/Dual Harmonic, Wall-clock GPU (`ms/step`), Tổng VRAM (`12.42 MB` = hòa vốn 100%), MFLOPs (`1.626`), Activation Sparsity (`92.4–98.4%`), Dormant %, Eff. Rank và phương sai nhiều seeds.
- [x] **Tối giản không mất bản chất:** Đã cắt bỏ cả DNTs (Stage 0) lẫn Fast Cache `U_fast, V_fast` (Stage 4) khi bằng chứng thực nghiệm chứng minh chúng không cải thiện Pareto.
- [x] **Đóng góp hai chiều:** Đã xây dựng 3 dự đoán sinh học bác bỏ được gắn chặt với can thiệp thực (*perisomatic ANLS/adenosine block*, *Cx43/Cx30 cKO*, *MEGF10/MERTK KO*).

- **Trạng thái Gate 5:** `[x] PASS — Đạt chuẩn hoàn chỉnh vòng nghiên cứu Prototype (Stage 0 → Stage 5) cho Ứng viên 1 trên nhánh dev.`
- **Lộ trình v1.1 (nếu nâng lên bản thảo full-scale):** (1) Khắc phục recency bias trên Class-IL bằng Cosine Readout + Load-Balanced Top-$k$ Routing; (2) Fused Triton/`torch.compile` kernel kéo wall-clock về $< 1.5\times$ Dense MLP; (3) Chạy Continual ImageNet ($\ge 2.000$ tác vụ) và Split CIFAR-100 trên cụm GPU lớn hơn.
