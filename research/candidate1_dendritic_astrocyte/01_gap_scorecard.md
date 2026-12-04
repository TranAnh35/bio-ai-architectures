# Stage 0 — Bio-AI Research Gap Scorecard

- **Tên ý tưởng / Hướng nghiên cứu:** Ứng viên 1 — Mạng Đa Chất Nền Nhánh Gai – Tế Bào Hình Sao có Cổng Chuyển Hóa (*Metabolically-Gated Dendritic–Astrocyte Dual-Substrate Network*)
- **Ngày đánh giá:** `2026-12-04`
- **Tạp chí mục tiêu:** `Nature / Nature Machine Intelligence (NMI)`
- **Báo cáo tổng hợp nguồn sơ cấp:** [00_literature_synthesis.md](./00_literature_synthesis.md)

## 1. Định vị Tử huyệt AI (Chọn ít nhất 1)
- [x] **Mất độ dẻo (Loss of Plasticity)** — suy giảm khả năng học dữ liệu mới, tăng tỷ lệ nơ-ron bất hoạt (dormant units) và sụp đổ effective rank trên luồng không dừng dài hạn.
- [x] **Quên thảm họa & Xung đột Tri thức (Catastrophic Forgetting / Generative vs. Inference)** — xung đột trực tiếp giữa việc tái khởi tạo/co trọng số để giữ độ dẻo (CBP, Shrink-and-Perturb) và việc bảo toàn tri thức cũ không dùng replay (Class-IL).
- [ ] Định tuyến $O(N^2)$ & Thiếu hiện thân (Embodied Turing Test) *(phụ trợ: tránh $O(N^2)$ bằng khớp nối astrocyte bậc thấp $O(N \cdot R)$)*
- [ ] Khóa cập nhật tuần tự & Nút thắt năng lượng (Beyond Backprop)

## 2. Cơ chế Y sinh & Hiện trạng AI
- **Cơ chế y sinh gốc (kèm DOI / Citation 2023–2026):**
  > 1. **Cổng chuyển hóa & đồng bào tế bào hình sao (Gap #1):** Khớp nối chuyển hóa glycogen/lactate (ANLS) thúc đẩy tính dẻo (*Marty-Lombardi et al., Nature Metabolism 2024*, `10.1038/s42255-024-01001-2`); vi miền $\text{Ca}^{2+}$ mã hóa hoạt động cục bộ (*Cahill et al., Nature 2024*, `10.1038/s41586-024-07311-5`); cụm tế bào hình sao duy trì dấu vết trí nhớ đa ngày (*Dewa et al., Nature 2025*, `10.1038/s41586-025-09619-2`); tín hiệu adenosine đóng mở LTP/LTD (*Dang et al., Nature Communications 2024*, `10.1038/s41467-024-52974-3`); mô hình lý thuyết bộ đệm khớp thần kinh tiết kiệm năng lượng (*Li & van Rossum, eLife 2020*, `10.7554/eLife.50804`; *van Rossum & Pache, PLOS Comput. Biol. 2024*, `10.1371/journal.pcbi.1012553`).
  > 2. **Nhánh gai chủ động phân khoang (Gap #3):** Tính dẻo phân khoang theo nhánh gai liên kết/tách biệt ký ức ngữ cảnh (*Sehgal, Poirazi, Silva et al., Nature Neuroscience 2025*, `10.1038/s41593-025-01876-8`). *(Ghi chú lược bỏ chủ đích: Ống nano nhánh gai DNTs — Chang et al., Science 2025, `10.1126/science.adr7403` — được lược bỏ khỏi v1 vì vai trò tính toán ở não khỏe mạnh chưa được chứng minh thực nghiệm.)*
  > 3. **Đa chất nền / Neo phân tử bền vững (Gap #4):** Khung lý thuyết tách bộ nhớ nội bào (mô hình sinh) khỏi trọng số khớp thần kinh (suy luận nhanh) (*Gershman, BioSystems 2023*, `10.1016/j.biosystems.2022.104825`), được củng cố bởi bằng chứng thực nghiệm phức hợp neo phân tử **KIBRA–$\text{PKM}\zeta$** (*Tsokas, Sacktor et al., Science Advances 2024*, `10.1126/sciadv.adl0030` — phá hủy phức hợp này xóa chọn lọc trí nhớ dài hạn mà không ảnh hưởng dẫn truyền cơ bản hay học tác vụ mới).

- **Hiện trạng mô hình hóa trong AI (các công trình gần nhất):**
  > Thị trường nghiên cứu 2023–2026 bị phân mảnh thành **3 ốc đảo tách rời**:
  > - *Ốc đảo chỉ chống mất độ dẻo:* **Continual Backprop (CBP)**, ReDo, Shrink-and-Perturb (*Dohare, Sutton et al., Nature 2024*, `10.1038/s41586-024-07711-7`) giữ độ dẻo qua $\ge 2.000$ tác vụ bằng cách tái khởi tạo/co trọng số, nhưng làm trầm trọng thêm **quên thảm họa**.
  > - *Ốc đảo nhánh gai tĩnh hoặc cần Oracle Task-ID:* **dANN** (*Chavlis & Poirazi, Nat. Comm. 2025*, `10.1038/s41467-025-56297-9`) chỉ kiểm chứng trên bài toán tĩnh; **Active Dendrites** (*Iyer et al., 2022*, `arXiv:2201.00042`) phụ thuộc vector ngữ cảnh/Task-ID bên ngoài và bão hòa dung lượng trên luồng dài.
  > - *Ốc đảo tế bào hình sao:* **Astrocyte-DAM** (*Kozachkov et al., PNAS 2023 & May 2025*, `10.1073/pnas.2417788122`) tập trung vào sức chứa bộ nhớ liên kết tĩnh; **AGMP** (*Dong & He, Front. Neurosci. 2026*, `10.3389/fnins.2025.1768235`) là đối thủ gần nhất cho học liên tục replay-free nhưng bị giới hạn ở **SNN nơ-ron điểm** (không có nhánh gai, không có bộ đệm đa chất nền, không đánh giá mất độ dẻo dài hạn).

- **Khoảng trống nghiên cứu thực sự (Research Gap):**
  > Chưa có kiến trúc học sâu tương thích GPU nào hợp nhất **(1) các nhánh gai phân khoang chạy GEMM theo khối**, **(2) bộ đệm khớp thần kinh hai chất nền (nhanh/dễ thay đổi tách khỏi chậm/củng cố)**, và **(3) mặt phẳng tế bào hình sao bậc thấp có biến nợ chuyển hóa** để **tự động (không cần Task-ID hay biên tác vụ)** giải quyết đồng thời cả *Mất độ dẻo dài hạn* (tái sinh cục bộ nhánh đói năng lượng/bất hoạt) lẫn *Quên thảm họa replay-free* (khóa dẻo nhánh đã tích lũy nợ chuyển hóa / đã củng cố).

## 3. Ma trận Chấm điểm Khả thi (Thang 1–10)
| Trục đánh giá | Điểm (1–10) | Lý do / Bằng chứng |
| :--- | :-: | :--- |
| Mức tương thích Tensor / GPU | **8.5** | Chạy hoàn toàn bằng batched dense GEMM (`torch.bmm` / grouped `Conv1d`) và phép chiếu bậc thấp $O(N \cdot R)$ — né hoàn toàn bẫy mặt nạ thưa phi cấu trúc và tensor bậc bốn tường minh $O(N^2)$. |
| Tính mới cấp Toán tử (Operator Novelty) | **8.8** | Không trùng lặp với CBP, dANN, Astrocyte-DAM hay AGMP; giải trực tiếp mâu thuẫn cấu trúc giữa *tái khởi tạo chống mất độ dẻo* và *khóa trọng số chống quên* mà không cần Task-ID. |
| Độ chín bằng chứng y sinh | **8.5** | 6/6 trụ cột chính có bài báo sơ cấp 2024–2025 trên *Nature*, *Nature Metabolism*, *Nature Neuroscience*, *Nature Communications*, *Science Advances* (đã chủ đích loại bỏ DNTs do bằng chứng chức năng tính toán chưa chín). |
| Khả năng tạo dự đoán sinh học bác bỏ được | **9.0** | Đối chiếu trực tiếp với 3 thí nghiệm can thiệp thực: (1) knockout vi miền $\text{Ca}^{2+}$ vs. toàn cục $IP_3R_2$, (2) chặn ANLS/glycogen (*GYS1* KO) + cứu bằng L-lactate, (3) phá neo KIBRA–$\text{PKM}\zeta$ xóa trí nhớ dài hạn mà không hỏng học mới. |

## 4. Quyết định Go/No-Go Gate 0
- **Trạng thái:** `[x] GO` / `[ ] REVISE` / `[ ] NO-GO`
- **Rủi ro lớn nhất cần xử lý ở Stage 1–2:**
  1. **Bẫy bộ nhớ phụ trợ ($O(|\theta|)$):** Tuyệt đối cấm lưu biến chuyển hóa hay bộ đệm dày đặc theo từng khớp thần kinh ($+2\text{--}3\times|\theta|$ như EWC/SI). Phải thiết kế trạng thái chuyển hóa/astrocyte ở cấp **nhánh/miền bậc thấp** ($O(B)$ hoặc $O(R)$) và bộ đệm khớp thần kinh bậc thấp (low-rank / branch-level) để hòa vốn VRAM.
  2. **Nguy cơ sụp đổ Anti-Metaphor:** Nếu cổng chuyển hóa chỉ là suy giảm trọng số đều + nhiễu, nó sẽ sụp đổ về L2 / Shrink-and-Perturb; nếu nhánh gai tĩnh không gắn với cơ chế tái sinh/khóa theo miền, nó sẽ sụp đổ về SwiGLU MLP / MoE.
  3. **Điểm mù Benchmark:** Continual ImageNet chỉ đo *độ dẻo thuần túy* (reset toàn bộ mạng vẫn điểm cao), còn Task-IL Split CIFAR-100 gian lận bằng Task-ID. Phải kiểm chứng đồng thời trên **cả trục độ dẻo dài hạn lẫn trục bảo toàn tri thức Class-IL không replay (boundary-free)**.
