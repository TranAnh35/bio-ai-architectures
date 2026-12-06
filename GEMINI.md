# Workspace Research Craft (`GEMINI.md`)

Luật cơ học (cấm `*_v2.py`, Lean 4 `0 sorry`/`0 axiom`, bộ nhớ phụ trợ, 4 trục Pareto, zero `.item()` sync, zero label leakage lúc `eval()`) được ép bằng máy trong `tests/test_repo_guardrails.py`. File này chỉ giữ các nguyên tắc phán đoán không thể ép bằng máy:

1. **Tối giản không mất bản chất:** Giữ lõi toán tử tối giản; cắt bỏ chi tiết sinh hóa không tạo lợi thế tính toán, tầng trừu tượng trùng lặp và baseline tự chế.
2. **Kiểm chứng dữ liệu & hội tụ gốc:** Không cắt xén dữ liệu train/test hay bịa số epoch; xác minh hội tụ thực tế trên baseline tĩnh trước khi so sánh.
3. **Hậu kiểm gốc rễ (Anti-Hill-Climbing):** Báo cáo điểm yếu, chỗ thua và lỗi cấu trúc trước; chỉ sửa ở cấp kiến trúc/toán tử, tuyệt đối không chỉnh vặt hyperparameter để nhích số.
4. **Cổng kiểm duyệt:** Dừng chờ xác nhận tại các Go/No-Go Gates; không sửa test để ép pass.
