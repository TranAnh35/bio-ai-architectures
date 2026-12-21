# Agent Collaboration, Repo Hygiene & Anti-ML-Drift Protocol (`AGENTS.md`)

> **Mục đích:** Khóa chặt cách làm việc giữa Nhà nghiên cứu và AI Agent cho kiến trúc **TDAN (`src/tdan/`)**, đồng thời triệt tiêu 2 căn bệnh đã gặp: (1) **"Hố đen Lực hút ML"** (kéo thiết kế Bio quay về `MLP + MoE/Hopfield + EMA + AdamW`), và (2) **Rác quản lý repo** (giữ thư mục kiến trúc cũ đóng băng thay vì dùng Git, gắn hậu tố `_v2`/`v2` vào tên file/folder/class).

---

## 1. Luật Quản Lý Repo & Git-First Hygiene (Ép bằng máy 100%)

1. **Một Kiến trúc Hoạt động Duy nhất trong `src/` (Single Active Architecture):**
   - Mọi lịch sử kiến trúc cũ (`MGDAN`, `SDAS`...) đã nằm trên Git/GitHub. Khi chuyển sang kiến trúc mới có bản chất khác biệt, **xóa sạch thư mục code/test/spec cũ khỏi working tree** — tuyệt đối không giữ folder "đóng băng" hay "legacy archive" trong `src/` hay `formal/`.
2. **Đặt Tên Riêng Theo Kiến Trúc — Cấm Tuyệt Đối Hậu Tố Phiên Bản:**
   - Mỗi hướng kiến trúc có một tên định danh sạch duy nhất (hiện tại: **`TDAN`** → `src/tdan/`, `docs/tdan_master_spec.md`, `tests/test_tdan_*.py`, và ở Task 6 là `formal/tdan/`).
   - **CẤM** mọi hậu tố/tiền tố phiên bản (`_v2`, `v2`, `V2`, `_new`, `_old`, `_legacy`, `_backup`, `_tmp`, `_copy`) trên **tên thư mục, tên file, tên class và tên hàm** (ép bằng máy trong `tests/test_repo_guardrails.py`). Mọi nâng cấp cùng một kiến trúc được theo dõi bằng **Git commit history**, không bằng đổi tên file.

---

## 2. Phân tầng thực thi 6 Nguyên tắc Làm việc với Agent

Mọi nguyên tắc được chia rõ 2 lớp: **(A) Ép bằng máy (Lint / AST / Pytest)** trong `tests/test_repo_guardrails.py`, và **(B) Luật hành vi bắt buộc của Agent** trong file này & `GEMINI.md`.

| # | Nguyên tắc | Lớp (A) Ép bằng máy (`tests/test_repo_guardrails.py`) | Lớp (B) Luật hành vi bắt buộc của Agent |
|---|---|---|---|
| **1** | **Bài kiểm tra Xóa tên Sinh học (De-Biologization First)** | Kiểm tra `docs/tdan_master_spec.md` có đầy đủ bảng `De-Biologization Matrix` (không ô trống, không `TODO/TBD`). | **TRƯỚC khi tạo/sửa bất kỳ toán tử `.py` nào**, Agent phải viết rõ phương trình sau khi xóa sạch tên sinh học và chỉ ra ML analog gần nhất (1980–2026). Nếu trùng >70% mà không có delta cấp toán tử → **dừng và bác bỏ ngay ở bản nháp**. |
| **2** | **Tách vai Thiết kế ≠ Phản biện Thù địch & Chống Tautology** | Mọi module bio-validation (`src/tdan/bio_validation.py`) bị ép qua kiểm thử **Anti-Tautology**: **KHÔNG được báo lợi thế trên white noise và phase-shuffled surrogate**. | Tuyệt đối không để cùng một luồng suy nghĩ vừa thiết kế vừa tự phê duyệt. Trước mọi **Go/No-Go Gate**, bắt buộc gọi một lượt phản biện độc lập (hoặc subagent `research` đóng vai *Reviewer #2 Nature Neuroscience*) chỉ chuyên tìm tautology, metaphor, và đề xuất 1 thí nghiệm có thể đánh sập giả thuyết. |
| **3** | **Hiện tượng Sinh học Định tính trước (Micro-Lab First)** | Cổng kiểm thử Task 1–3 (`tests/test_tdan_*.py`) xác nhận 3 hiện tượng định tính trước khi mở khóa benchmark lớn. | **Cấm chạy benchmark quy mô lớn (CIFAR-100 / Split FMNIST)** khi chưa pass đủ 3 cổng Micro-Lab quy mô 2–20 nơ-ron: (i) 1 nơ-ron nhánh gai NMDA giải XOR, (ii) Ca²⁺ 2 biến có ngưỡng CICR + pha trơ + chạy thật khi `eval()`, (iii) Học cục bộ 3 nhân tố hội tụ không gọi `loss.backward()` hay `AdamW`. |
| **4** | **ML Blacklist (Cấm "vá chéo" bằng lớp ML trong core TDAN)** | **AST Static Linter** quét toàn bộ `src/tdan/` (ngoại trừ thư mục đối chứng `src/tdan/baselines/`): cấm tuyệt đối `Adam`, `AdamW`, `RMSprop`, `CosineAnnealingLR`, `RMSNorm`, `LayerNorm`, `BatchNorm*`, `MultiheadAttention`, `ReLU`/`relu`, `cross_entropy`, `.backward()`, `.item()`, `.tolist()`, `.cpu()`, `.numpy()`, `.data`. | Khi hệ động lực bị bùng nổ, triệt tiêu, hoặc đóng băng (over-freeze), Agent **BỊ CẤM** thêm `RMSNorm`, `LayerNorm`, `ReLU` vá chéo hay `AdamW`. Phải giải quyết bằng chính cơ chế sinh học: **E/I Divisive Normalization**, **pha trơ IP₃R2**, hoặc **Homeostatic Synaptic Scaling**. |
| **5** | **Đúng vị trí của Lean 4 (Late-Stage Certification Only)** | Không ép tồn tại `formal/tdan/` ở Task 0–5. Khi `formal/tdan/` được tạo ở Task 6: kiểm máy `0 sorry`, `0 admit`, `0 custom axiom` và chặn định lý tầm thường (`≤ 2` dòng chỉ gọi `ring`/`linarith`). | **Không viết Lean 4 ở giai đoạn khám phá (Task 0–5).** Dùng toán giải tích trên giấy + phân tích hệ động lực (phase portrait, Jacobian, eigenvalues, Lyapunov số học) + differential `float64` test để đánh giá xem thêm 1 thành phần mới có đáng hay không. Chỉ kích hoạt Lean 4 ở Task 6 cho 2–3 định lý sâu không tầm thường. |
| **6** | **Đối chiếu Sinh học đến cấp Phương trình (Equation Provenance)** | Kiểm tra `docs/tdan_master_spec.md` có bảng `Biological Provenance & Reduction Table` với đủ cột DOI gốc, phương trình gốc, biến đã lược bỏ, chứng minh không mất tính chất lõi, và Fidelity Grade (`L1/L2/L3`). | Cấm trích dẫn paper sinh học chỉ để đặt tên biến. Mọi phép giản lược từ mô hình điện sinh lý chuẩn (Li–Rinzel 1994, Larkum 2013, Benna–Fusi 2016, Rupprecht 2024...) phải khai báo trung thực đã cắt bỏ biến nào và chỉ được claim đúng cấp Fidelity (`L1/L2/L3`). |

---

## 3. Quy trình Bắt buộc cho Mỗi Phiên Triển khai (Session Checklist)

1. **Mở phiên:** Đọc `docs/tdan_master_spec.md` để xác định chính xác đang ở **Task nào** và **Gate trước đó đã PASS chưa**. Không nhảy cóc sang Task sau nếu Gate hiện tại chưa đạt.
2. **Trước khi code:** Trình bày ngắn gọn (5–10 dòng):
   - *De-Biologization check:* Toán tử sắp viết là gì nếu xóa tên Bio?
   - *Dynamical prediction:* Khi chạy Micro-Lab, trạng thái bên trong (điện thế nhánh gai, sóng Ca²⁺, eligibility trace, độ lớn trọng số) phải biến thiên như thế nào?
3. **Trong khi code:**
   - Mọi module lõi đặt trong `src/tdan/`; các đối thủ ML so sánh đặt riêng trong `src/tdan/baselines/`.
   - Mọi hàm lõi có kiểm thử vi phân `float64` kiểm khớp phương trình từng bước (`atol <= 1e-8`).
   - Không tạo file/folder mang hậu tố phiên bản (`_v2`, `_new`, `_old`).
4. **Khi gặp thất bại / số xấu (Anti-Hill-Climbing & No-Silent-Gate-Weakening):**
   - Báo cáo điểm yếu và quỹ đạo trạng thái hỏng (bùng nổ, bão hòa, mất hạng, dead units) **trước tiên**.
   - **Cấm** chỉnh vặt hyperparameter, sửa ngầm tiêu chí Go/No-Go, hay nới lỏng assertion trong test để ép pass.
   - Mọi tu chính cổng Go/No-Go do giới hạn dữ liệu hoặc kết quả bác bỏ thực nghiệm **bắt buộc** phải giữ nguyên tiêu chí gốc và ghi thành bản ghi `ADR-XXX` được đánh số rõ ràng trong `docs/tdan_master_spec.md` kèm xác nhận của Reviewer #2 và Nhà nghiên cứu.
   - Chẩn đoán ở cấp phương trình động lực học (xem biến nào bị mất cân bằng).
5. **Chốt Gate:**
   - Gọi 1 lượt phản biện thù địch (Reviewer #2) kiểm tra toàn bộ code + kết quả của Task hiện tại.
   - Chạy `python scripts/verify_ci_gate.py` đảm bảo `ruff` + `pytest` xanh 100% trước khi commit/push và chuyển Task.

---

## 4. Vai trò Thực tế của Lean 4 vs. Phân tích Hệ Động Lực

| Câu hỏi cần trả lời | Công cụ ĐÚNG | Lý do không dùng Lean 4 ở bước này |
|---|---|---|
| Thêm pha trơ `r` vào Ca²⁺ có giúp tránh over-freeze và tăng độ chính xác Context-Reversal không? | **Phân tích hệ động lực (phase plane, Jacobian) + Micro-Lab ablation** | Lean không biết phân phối dữ liệu hay biên độ nhiễu thực; ép dùng Lean sẽ đẩy thiết kế về EMA tuyến tính tầm thường. |
| Quy tắc học 3 nhân tố có hội tụ nhanh và ổn định hơn không? | **Thí nghiệm vi mô + theo dõi cosine alignment với gradient thực + Lyapunov số học** | Hệ phi tuyến nhiều biến phụ thuộc quỹ đạo học thực tế; mô phỏng số học phát hiện lỗi nhanh gấp 100×. |
| Lập trình PyTorch có khớp chính xác 100% với phương trình toán không? | **Differential Reference Test (`float64`, `atol=1e-9`)** | Lean không đọc trực tiếp code PyTorch; test vi phân mới khóa chặt Toán ↔ Code. |
| **Định lý sâu cho bài báo (Task 6):** Tính tách biệt biểu diễn (NMDA vs điểm), tiêu tán năng lượng Cx43 Laplacian, điều kiện đủ hội tụ cục bộ | **Lean 4 + Mathlib (`formal/tdan/`, 0 sorry, 0 axiom)** | Đây là nơi Lean 4 phát huy giá trị cao nhất: chứng nhận tuyệt đối không sót giả thiết cho 2–3 định lý cốt lõi sau khi hệ đã được chứng minh sống trên thực nghiệm. |
