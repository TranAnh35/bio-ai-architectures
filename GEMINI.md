# Workspace Research Craft (`GEMINI.md`)

Luật cơ học (cấm `*_v2.py`, Lean 4 + Mathlib `0 sorry`/`0 axiom`/cấm placeholder chết & tautology, bộ nhớ phụ trợ, 4 trục Pareto, zero `.item()` trên toàn hot-path, zero label leakage lúc `eval()`) được ép bằng máy trong `tests/test_repo_guardrails.py`. File này chỉ giữ nguyên tắc không ép được bằng máy:

1. **Toán học & Sinh học dẫn đường (Lean-First Derivation):** Không dùng Lean 4 để hợp thức hóa code đã viết, và không bọc mảnh ghép ML tĩnh (lịch `T_max`, optimizer đồng hồ toàn cục, loss lệch hình học eval) quanh lõi sinh học. Mọi thay đổi kiến trúc, activation hay optimizer phải xuất phát từ định lý biến phân / bất khả thi / cận nhiễu động định lượng (trên Mathlib `ℝ`) trước khi viết PyTorch.
2. **Tối giản có ngưỡng cắt tỉa:** Giữ lõi toán tử tối giản; đặt trước prune rule và loại bỏ ngay chi tiết sinh hóa, tài liệu thừa hay baseline tự chế không tạo lợi thế thực đo.
3. **Kiểm chứng dữ liệu & hội tụ gốc:** Không cắt xén dữ liệu train/test hay bịa số epoch; xác minh hội tụ thực tế trên baseline tĩnh trước khi so sánh.
4. **Hậu kiểm gốc rễ (Anti-Hill-Climbing):** Báo cáo điểm yếu, chỗ thua và lỗi cấu trúc trước; chỉ sửa ở cấp kiến trúc/toán tử, tuyệt đối không chỉnh vặt hyperparameter để nhích số.
5. **Cổng kiểm duyệt:** Dừng chờ xác nhận tại các Go/No-Go Gates; không sửa test để ép pass.
6. **CI khép kín (`gh`):** Trước khi push chạy `scripts/verify_ci_gate.py`; ngay sau khi push chạy `--watch-ci` để tự bắt & sửa lỗi GitHub Actions cho tới khi xanh.
7. **HW & báo cáo:** closed-form/FFT/block-sparse; break-even mem; ≥3 seeds, dormant/effective rank; ablation ngang params+FLOPs.
