# Agent Collaboration, Repo Hygiene & Anti-ML-Drift Protocol (`AGENTS.md`)

> **Mục đích:** Khóa chặt cách làm việc giữa Nhà nghiên cứu và AI Agent cho kiến trúc **TDAN (`src/tdan/`)**, đồng thời triệt tiêu 3 căn bệnh nghiên cứu Bio-AI: (1) **"Hố đen Lực hút ML"** (kéo thiết kế Bio quay về `MLP + MoE/Hopfield + EMA + AdamW`), (2) **"Bẫy Hardcode & Lệch Mục Tiêu"** (chèn hằng số kinh nghiệm/clamp tay hoặc đi tối ưu vào benchmark tĩnh), và (3) **Rác quản lý repo** (giữ thư mục/file/định lý của kiến trúc cũ thay vì dùng Git, hoặc gắn hậu tố `_v2`/`v2`).

---

## 1. Luật Quản Lý Repo & Git-First Hygiene (Ép bằng máy 100%)

1. **Một Kiến trúc Hoạt động Duy nhất trong `src/` (Single Active Architecture):**
   - Mọi lịch sử kiến trúc cũ (`MGDAN`, `SDAS`, `TDANNet` v1–v3...) đã nằm trên Git/GitHub. Khi thay đổi hoặc chuyển sang lõi toán học mới, **xóa sạch thư mục/file code cũ khỏi working tree** — tuyệt đối không giữ folder "đóng băng" hay "legacy archive".
2. **Đồng Bộ 1–1 Code ↔ Test ↔ Docs ↔ Lean 4 (Anti-Stale-Spec/Theorem):**
   - Khi một phương trình hay mô-đun bị loại khỏi `src/tdan/`, phải **xóa hoặc cập nhật đồng bộ** test lỗi thời, báo cáo validation trong `docs/`, và module Lean 4 trong `formal/tdan/` chứng minh cho phương trình cũ. Không để tồn tại định lý hay báo cáo "mồ côi" mô tả toán tử không còn trong mã nguồn.
3. **Đặt Tên Riêng Theo Kiến Trúc — Cấm Tuyệt Đối Hậu Tố Phiên Bản:**
   - Định danh sạch duy nhất: **`TDAN`** → `src/tdan/`, `docs/tdan_master_spec.md`, `tests/test_tdan_*.py`, `formal/tdan/`.
   - **CẤM** mọi hậu tố/tiền tố phiên bản (`_v2`, `v2`, `V2`, `_new`, `_old`, `_legacy`, `_backup`, `_tmp`, `_copy`) trên **tên thư mục, tên file, tên class và tên hàm** (ép bằng máy trong `tests/test_repo_guardrails.py`). Mọi nâng cấp được theo dõi bằng **Git commit history**.

---

## 2. Phân tầng thực thi 7 Nguyên tắc Làm việc với Agent

Mọi nguyên tắc được chia rõ 2 lớp: **(A) Ép bằng máy (Lint / AST / Pytest)** trong `tests/test_repo_guardrails.py`, và **(B) Luật hành vi bắt buộc của Agent** trong file này & `GEMINI.md`.

| # | Nguyên tắc | Lớp (A) Ép bằng máy (`tests/test_repo_guardrails.py`) | Lớp (B) Luật hành vi bắt buộc của Agent |
|---|---|---|---|
| **1** | **Bài kiểm tra Xóa tên Sinh học (De-Biologization First)** | Kiểm tra `docs/tdan_master_spec.md` có đầy đủ bảng `De-Biologization Matrix` (không ô trống, không `TODO/TBD`). | **TRƯỚC khi tạo/sửa bất kỳ toán tử `.py` nào**, Agent phải viết rõ phương trình sau khi xóa sạch tên sinh học và chỉ ra ML analog gần nhất (1980–2026). Nếu trùng >70% mà không có delta cấp toán tử → **dừng và bác bỏ ngay ở bản nháp**. |
| **2** | **Tách vai Thiết kế ≠ Phản biện Thù địch & Chống Tautology** | Mọi module bio-validation (`src/tdan/bio_validation.py`) bị ép qua kiểm thử **Anti-Tautology** trên 3 họ giả (white noise, independent & joint phase-shuffled surrogate, `WorstNull <= 0.05`). | Tuyệt đối không để cùng một luồng suy nghĩ vừa thiết kế vừa tự phê duyệt. Trước mọi **Go/No-Go Gate** hoặc commit lớn, bắt buộc gọi một lượt phản biện độc lập (subagent `research` đóng vai *Reviewer #2 Nature Neuroscience*) chuyên tìm tautology, metaphor, rò rỉ kỹ thuật, và đề xuất thí nghiệm đánh sập giả thuyết. |
| **3** | **Hiện tượng Sinh học Định tính trước (Micro-Lab First)** | Cổng kiểm thử Micro-Lab (`tests/test_tdan_*.py`) xác nhận hiện tượng định tính + differential `float64` (`atol <= 1e-8`) trước khi mở khóa benchmark lớn. | **Cấm chạy benchmark quy mô lớn** khi chưa pass cổng Micro-Lab: (i) 1 nhánh gai cộng hưởng giải XOR, (ii) Ca²⁺ 2 biến có ngưỡng Hill/CICR + pha trơ + chạy thật lúc `eval()`, (iii) Học cục bộ 3 nhân tố hội tụ không gọi `loss.backward()` hay `AdamW`. |
| **4** | **ML Blacklist & Zero-Magic-Number Core (`ADR-009`)** | **AST ML Blacklist** trên `src/tdan/` (trừ `baselines/`): cấm `Adam`, `AdamW`, `RMSprop`, `CosineAnnealingLR`, `RMSNorm`, `LayerNorm`, `BatchNorm*`, `MultiheadAttention`, `ReLU`/`relu`, `cross_entropy`, `.backward()`, `.item()`, `.tolist()`, `.cpu()`, `.numpy()`, `.data`. **AST Zero-Magic-Number Guardrail** trên `src/tdan/core.py` & `triton_kernels.py`: cấm hằng số float ma thuật ngoài `{0, 0.5, 1, 2, 3, 4}` & `eps <= 1e-6`, cấm module-level float knob, cấm `float("...")`/tỷ số nguyên ma thuật, cấm `.clamp()` có cận trên hoặc cận dưới âm (chỉ miễn trừ `lr`, `wd` mặc định ở `__init__`). | Khi hệ động lực bùng nổ, bão hòa hay mất ổn định theo chiều rộng, Agent **BỊ CẤM** vá bằng `RMSNorm`/`LayerNorm`/`ReLU`/`AdamW`, **BỊ CẤM** chèn hằng số kinh nghiệm, khoảng `.clamp()` tay hay rẽ nhánh theo dataset. Phải giải quyết bằng nguyên lý toán–sinh học chính tắc: **Tọa độ đồng nhất `[W\|b]/sqrt(d+1)`**, **Shunting mượt**, **bất biến lồi + Exp-Euler**, hoặc **tham số vật lý học cục bộ**. |
| **5** | **Đúng vị trí của Lean 4 (Late-Stage Certification Only)** | Khi `formal/tdan/` tồn tại: kiểm máy `0 sorry`, `0 admit`, `0 custom axiom`, chặn định lý tầm thường (`≤ 2` dòng `ring`/`linarith`), và chỉ giữ module khớp mã nguồn đang hoạt động. | **Không viết Lean 4 ở giai đoạn khám phá.** Dùng giải tích, Jacobian/eigenvalues và differential `float64` trước. Chỉ kích hoạt Lean 4 sau khi lõi đã ổn định thực nghiệm để chứng nhận định lý sâu khớp 1–1 với code hiện hành. |
| **6** | **Đối chiếu Sinh học đến cấp Phương trình (Equation Provenance)** | Kiểm tra `docs/tdan_master_spec.md` có bảng `Biological Provenance & Reduction Table` với đủ DOI gốc, phương trình gốc, biến lược bỏ, chứng minh không mất tính chất lõi, và Fidelity Grade (`L1/L2/L3`). | Cấm trích dẫn paper sinh học chỉ để đặt tên biến. Mọi phép giản lược từ mô hình điện sinh lý chuẩn (Li–Rinzel 1994, Larkum 2013, Benna–Fusi 2016, Rupprecht 2024...) phải khai báo trung thực đã cắt bỏ gì và chỉ claim đúng cấp Fidelity (`L1/L2/L3`, gồm cả khai báo trung thực `L3` cho readout). |
| **7** | **Đánh Giá 2 Tầng, Ngang Tham Số & Chống Lệch Mục Tiêu (Anti-Mission-Drift)** | Kiểm tra chênh lệch số tham số đối thủ ML `<= 5%` và 5 biến thể ablation ngang tham số trên cùng runner có checkpoint/resume. | Tách cứng **Tier-1 (Bio-Native Core)** và **Tier-2 (Frozen Honest Boundary — CẤM tinh chỉnh kiến trúc/hyperparameter theo Tier-2)**. Cấm bài test "bù nhìn" trói tay đối thủ (như ép `tau_m <= 4.0`). Báo cáo điểm yếu và biên giới thất bại **trước** điểm mạnh; tối thiểu `>= 5 seeds` cho số liệu xuất bản. |

---

## 3. Quy trình Bắt buộc cho Mỗi Phiên Triển khai (Session Checklist)

1. **Mở phiên:** Đọc `docs/tdan_master_spec.md` để xác định trạng thái mới nhất, các `ADR` đã chốt và Gate hiện hành.
2. **Trước khi code:** Trình bày ngắn gọn (5–10 dòng):
   - *De-Biologization & Zero-Magic check:* Toán tử sắp viết là gì nếu xóa tên Bio? Có chứa bất kỳ hằng số kinh nghiệm hay clamp tay nào không?
   - *Dynamical prediction:* Trạng thái bên trong (điện thế nhánh gai, sóng Ca²⁺, pha trơ `r`, độ lớn trọng số) phải biến thiên như thế nào?
3. **Trong khi code & Tối ưu GPU (FP32 / Triton / CUDA Graph Contract):**
   - Mọi module lõi đặt trong `src/tdan/`; các đối thủ ML đặt riêng trong `src/tdan/baselines/`.
   - Mọi hàm lõi có kiểm thử vi phân `float64` (`atol <= 1e-8`).
   - **An toàn số học FP32:** Mọi biểu thức có kỳ dị khả khử dạng `(1 - exp(-s)) / s` hoặc `(1 - exp(-s) - s*exp(-s)) / s^2` trong PyTorch/Triton bắt buộc dùng chuỗi Maclaurin trên miền nhỏ (`s^3 <= 1e-6`) + `-expm1(-s)` để tránh triệt tiêu fp32.
   - **Static-Buffer CUDA Graph:** Mọi runner CUDA Graph phải kiểm tra con trỏ `.data_ptr()` của **toàn bộ** state buffers + tham số đọc ra, xả cache ngay khi lệch, không làm bẩn trạng thái trong warm-up/capture, và có bài test parity xen kẽ đa batch-size (`atol <= 1e-5`).
4. **Thực nghiệm GPU từ xa (Colab T4 & Resumable Runs):**
   - Đọc `colab-t4-experiment` / `colab-operator` skill trước khi dùng `colab` CLI.
   - Mọi benchmark dài bắt buộc hỗ trợ **checkpoint/resume**, truyền `--timeout 0`, lưu artifact + `manifest.json` gắn commit SHA vào `outputs/`, và **dừng VM ngay sau khi tải xong** để tránh đốt compute units.
5. **Khi gặp thất bại / số xấu (Anti-Hill-Climbing & No-Silent-Gate-Weakening):**
   - Báo cáo điểm yếu và quỹ đạo hỏng (bùng nổ, bão hòa, mất hạng, dead units) **trước tiên**.
   - **Cấm** chỉnh vặt hyperparameter, sửa ngầm tiêu chí Go/No-Go, hay nới lỏng assertion để ép pass.
   - Mọi tu chính cổng Go/No-Go do giới hạn dữ liệu hoặc kết quả bác bỏ thực nghiệm **bắt buộc** giữ nguyên tiêu chí gốc và ghi thành bản ghi `ADR-XXX` đánh số rõ trong `docs/tdan_master_spec.md` kèm xác nhận của Reviewer #2 và Nhà nghiên cứu.
6. **Chốt Gate:**
   - Gọi 1 lượt phản biện thù địch (Reviewer #2) kiểm tra toàn bộ code + kết quả.
   - Chạy `python scripts/verify_ci_gate.py --lean` (trước push) và `--watch-ci` (sau push) đảm bảo `lake build` + `ruff` + `pytest` + GitHub Actions xanh 100%.

---

## 4. Vai trò Thực tế của Lean 4 vs. Phân tích Hệ Động Lực

| Câu hỏi cần trả lời | Công cụ ĐÚNG | Lý do không dùng Lean 4 ở bước này |
|---|---|---|
| Thêm/bỏ một cơ chế có tạo tương tác siêu cộng hay chống quên trên dữ liệu thật không? | **Phân tích hệ động lực (phase plane, Jacobian) + Micro-Lab & 2-Tier ablations** | Lean không biết phân phối dữ liệu hay nhiễu thực; dùng sớm sẽ đẩy thiết kế về EMA tuyến tính tầm thường. |
| Quy tắc học cục bộ có hội tụ ổn định ở quy mô lớn (`H=384–512`) không? | **Kiểm chứng bất biến chiều rộng + theo dõi quỹ đạo $(c, r)$ & cosine alignment** | Hệ phi tuyến nhiều biến phụ thuộc quỹ đạo học thực tế; mô phỏng số học phát hiện lỗi nhanh gấp 100×. |
| Code PyTorch / Triton / CUDA Graph có khớp chính xác 100% với phương trình toán không? | **Differential Reference Test (`float64`, `atol <= 1e-8`) & GPU parity (`atol <= 1e-5`)** | Lean không thực thi kernel GPU; test vi phân và parity mới khóa chặt Toán ↔ Code ↔ Triton. |
| **Định lý sâu cho bài báo:** Bất biến lồi `[0,1]^2` không clamp, tiêu tán Cx43, co phổ shunting, tách biệt XOR nhánh gai, trần sắc pha trơ đối xứng vs bất đối xứng | **Lean 4 + Mathlib (`formal/tdan/`, `0 sorry`, `0 axiom`, khớp 1–1 code hiện hành)** | Chứng nhận tuyệt đối không sót giả thiết cho các định lý lõi sau khi kiến trúc đã được chứng minh sống trên thực nghiệm. |
