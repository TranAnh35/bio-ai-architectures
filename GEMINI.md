# Workspace Research Craft (`GEMINI.md`)

Luật cơ học (cấm `*_v2.py`, bộ nhớ phụ trợ, 4 trục Pareto, zero `.item()` trên hot-path, zero label leakage lúc `eval()`, whitelist tham số `SyncytiumLayer`) được ép bằng máy trong `tests/test_repo_guardrails.py`. File này giữ 7 nguyên tắc cốt lõi:

1. **1 hệ phương trình Bio–Toán thống nhất (SDAS):** Không chắp vá nhiều cơ chế rời rạc hay gắn mác Bio lên ML cũ; mọi hành vi phải nảy sinh từ 1 nguyên lý duy nhất với whitelist tham số tối giản bị khóa bằng máy.
2. **Đúng vai trò Toán, Test & Lean:** Dùng toán giải tích + Differential Reference Test (`float64`) + `gradcheck` khóa chặt Toán↔Code; chỉ dùng Lean 4 cho các định lý cốt lõi không tầm thường (`SDASTheorems.lean`, 0 `sorry`).
3. **Không nạng chống & kiểm chứng gốc:** Cấm shortcut `x_hat` che lỗi biểu diễn; không cắt xén dữ liệu train/test hay bịa số epoch.
4. **Không ép ngưỡng tốc độ cứng:** Báo cáo trung thực 4 trục Pareto (Accuracy, Wall-clock, Total VRAM gồm aux buffers, FLOPs/Sparsity), ≥3 seeds, dormant/effective rank, ablation ngang params+FLOPs.
5. **Hậu kiểm gốc rễ (Anti-Hill-Climbing):** Báo cáo điểm yếu, chỗ thua và lỗi cấu trúc trước; chỉ sửa ở cấp phương trình lõi, tuyệt đối không chỉnh vặt hyperparameter để nhích số.
6. **Chống trôi đa phiên & Cổng kiểm duyệt:** Mọi phiên cập nhật `docs/sdas_equation_spec.md` & `docs/sdas_session_ledger.md`; dừng tại Go/No-Go Gates; không sửa test để ép pass.
7. **CI khép kín (`gh`):** Trước khi push chạy `scripts/verify_ci_gate.py`; ngay sau khi push chạy `--watch-ci` để tự bắt & sửa lỗi GitHub Actions cho tới khi xanh.
