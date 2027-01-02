# Workspace Research Craft (`GEMINI.md`)

Luật máy trong `tests/test_repo_guardrails.py` (1 kiến trúc duy nhất, cấm `_v2/_old/_new`, AST ML Blacklist & Zero-Magic-Number, Provenance, Anti-Tautology). Chi tiết: `AGENTS.md`. 8 nguyên tắc:

1. **Git-First & Đồng bộ 1–1:** `src/` chỉ giữ `tdan`. Bỏ toán tử cũ phải xóa đồng bộ test, `docs/` và Lean 4 mồ côi (lịch sử ở Git). Cấm hậu tố `v2/_new/_old/_legacy`.
2. **Chống trôi ML & 0-Số-Ma-Thuật:** Xóa tên Bio & chỉ ML analog trước khi code; trùng >70% MLP/MoE/EMA → hủy. Cấm `AdamW/RMSNorm/LayerNorm/ReLU/.backward()` trong `src/tdan/`; cấm float ma thuật & `.clamp()` tay trong `core.py`/`triton_kernels.py`.
3. **Toán, Động lực & Lean 4:** Khám phá bằng giải tích, Jacobian & differential `float64`. Chỉ dùng Lean 4 cho định lý sâu khớp 1–1 code hiện hành (`0 sorry/axiom`, không tầm thường).
4. **Micro-Lab & An toàn GPU:** Chứng minh định tính trước benchmark lớn. Khử kỳ dị fp32 bằng Taylor + `-expm1`; CUDA Graph guard đủ pointer state & parity đa-batch (`atol<=1e-5`).
5. **Provenance & Anti-Tautology:** Khai báo phần cắt bỏ & Fidelity (`L1/L2/L3`, gồm readout `L3`). Bio-validation phải FAIL trên 3 họ null (`WorstNull<=0.05`).
6. **2-Tier & Chống Lệch Mục Tiêu:** Tách Tier-1 (Bio-Native) và Tier-2 (Frozen Boundary — 0 tinh chỉnh). Cấm strawman; baseline ML ngang params (`<=5%`); `>=5 seeds` cho paper.
7. **Phản biện Đối kháng:** Gọi Reviewer #2 trước mỗi Gate/commit lớn; báo điểm yếu trước; cấm nới Gate âm thầm (mọi tu chính ghi `ADR-XXX`).
8. **CI & Colab T4:** Run dài có resume + `--timeout 0`, manifest gắn SHA, dừng VM ngay sau tải. Chạy `verify_ci_gate.py --lean` trước push và `--watch-ci` sau push.
