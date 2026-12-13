# P3 Frozen Equation Specification — Unified Dendrite–Astrocyte Operator

**Trạng thái:** `MILESTONE 1 PENDING` (Chưa đóng băng phương trình; chưa viết code PyTorch cho P3)  
**Tầm nhìn gốc:** Ứng viên 1 trong `b_n_chi_n_l_c_bio_ai_chu_n_nature.html` — nén gọn thành **1 hệ phương trình hợp nhất duy nhất** giữa khoang nhánh gai (nhanh) và trạng thái tế bào hình sao (chậm).

---

## 1. Nguyên lý Sinh học Cốt lõi (Candidate 1 Unified P3)

- **Thang nhanh (Nhánh gai — Dendritic Compartments):** Tính đặc trưng cục bộ theo khoang với điều biến mềm (không cắt cứng 75% chiều như `top_k` hard-routing cũ).
- **Thang chậm (Tế bào hình sao — Astrocyte State):** Duy nhất **1 biến trạng thái liên tục** $a(t)$ vừa làm tín hiệu ngữ cảnh điều biến forward (sinh tương tác bậc cao tự nhiên), vừa làm trở kháng/điều tiết tính dẻo trong bước học (trơn, không `if loss > const`, không `shift_gate`).

---

## 2. Hệ Phương trình Hợp nhất (Forward / Slow State / Plasticity)

> **Pending Milestone 1:** Phiên tiếp theo sẽ dẫn xuất, phản biện và chốt đúng 1 hệ phương trình đóng tại đây trước khi viết bất kỳ dòng PyTorch nào.

- **Forward:** *(TBD — Milestone 1)*
- **Slow Astrocyte State $a(t)$:** *(TBD — Milestone 1)*
- **Plasticity / Update Rule:** *(TBD — Milestone 1)*

---

## 3. Whitelist Tham số Đóng băng (Parameter Budget)

> **Cơ chế ép bằng máy (Milestone 2):** Một unit test trong `tests/test_repo_guardrails.py` sẽ dùng `inspect.signature(P3Layer.__init__)` kiểm tra 1-1 với bảng này. Cấm thêm tham số ngoài whitelist nếu chưa có ADR phê duyệt.

| Tham số | Ý nghĩa vật lý / toán học | Kiểu / Miền | Trạng thái |
|---|---|---|---|
| `d_in`, `d_out` | Chiều đầu vào / đầu ra | `int > 0` | Structural |
| *(Các tham số lõi P3 — tối đa 2–4 tham số)* | *(TBD — Milestone 1)* | *(TBD)* | Pending |

---

## 4. Danh sách Cấm Tường minh (Explicit Prohibitions)

1. **Cấm nạng chống `x_hat` shortcut** (như nhánh Ridge Regression chép thẳng input thô ra đầu ra che lấp lỗi biểu diễn).
2. **Cấm hằng số heuristic dính thang đo dataset** (như `loss_thresh=0.85`, `local_decay_k=7e-4`, `loss_fast > 0.35`, `inv_two_sigma_sq=2.5`).
3. **Cấm thêm module phụ rời rạc** (không chắp vá `shift_gate`, `MEGF10`, `LC-NE`, `Benna-Fusi Cascade` rời ngoài hệ phương trình lõi).
4. **Không đặt ngưỡng đánh rớt tốc độ cứng** (`<= 2.5x`): chỉ báo cáo `speed_ratio` trong bảng Pareto 4 trục.

---

## 5. Decision Log (ADR)

| Ngày | Quyết định | Lý do | Trạng thái |
|---|---|---|---|
| 2026-12-13 | Chọn **P3** (hợp nhất Dendrite–Astrocyte thành 1 hệ phương trình tối giản), bỏ Lean-first rời rạc & bỏ hard speed gate | MGDAN cũ chắp vá >20 tham số heuristic, phụ thuộc shortcut `x_hat`, Lean toy không bảo đảm biểu diễn sâu | Accepted (Mốc 0) |
