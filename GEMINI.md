# Workspace Research Craft (`GEMINI.md`)

Luật cơ học ép bằng máy trong `tests/test_repo_guardrails.py` (Git-first 1 kiến trúc duy nhất, cấm hậu tố phiên bản `_v2/_old/_new` trên cả thư mục/file/class, ML Blacklist AST, Provenance, Anti-Tautology). Chi tiết ở `AGENTS.md`. 7 nguyên tắc:

1. **Git-First & Tên riêng Sạch:** `src/` chỉ giữ **1 kiến trúc hoạt động duy nhất (`tdan`)**; kiến trúc cũ đã lưu trên Git/GitHub → xóa khỏi working tree. Cấm tuyệt đối hậu tố `v2/v3/_new/_old/_legacy` trên thư mục, file, class, hàm.
2. **Chống trôi ML (De-Biologization First):** Trước khi code, xóa tên Bio & chỉ ML analog gần nhất; trùng >70% với MLP/MoE/FiLM/EMA → hủy ngay. Cấm `AdamW/RMSNorm/LayerNorm/ReLU/.backward()` trong `src/tdan/`.
3. **Đúng vai trò Toán, Động lực & Lean 4:** Task 0–5 dùng toán giải tích, phase-portrait/Jacobian và test vi phân `float64`. Chỉ dùng Lean 4 ở Task 6 cho 2–3 định lý sâu (cấm định lý 1–2 dòng tầm thường).
4. **Micro-Lab trước Benchmark lớn:** Chứng minh 3 hiện tượng trên 2–20 nơ-ron (XOR nhánh gai, pha trơ Ca²⁺ chạy lúc `eval()`, học 3 nhân tố không Backprop) trước khi chạy benchmark lớn.
5. **Đối chiếu Bio cấp Phương trình & Chống Tautology:** Ghi rõ phần cắt bỏ & Fidelity Grade (L1/L2/L3). Mọi bio-validation phải FAIL trên white noise & phase-shuffled surrogate.
6. **Phản biện Đối kháng & Pareto 4 trục:** Chạy phản biện thù địch (Reviewer #2) trước mỗi Gate; báo cáo điểm yếu trước, đủ 4 trục Pareto, ≥5 seeds, ablation ngang params+FLOPs; cấm sửa test ép pass.
7. **CI khép kín:** Chạy `scripts/verify_ci_gate.py` trước push và `--watch-ci` sau push.
