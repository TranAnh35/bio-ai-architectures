# Bio-AI Architectures Research — Unified P3 (Dendrite–Astrocyte)

Nghiên cứu và thiết kế kiến trúc AI thế hệ mới lấy cảm hứng từ nguyên lý y sinh phi-khớp thần kinh và đa thang thời gian — hiện tập trung vào **hướng P3 (Ứng viên 1 nén gọn thành 1 hệ phương trình hợp nhất Dendrite–Astrocyte tối giản tham số)**.

## Cấu trúc Workspace

```text
.
├── GEMINI.md                                      # 7 nguyên tắc nghiên cứu cốt lõi (<= 2000 bytes)
├── b_n_chi_n_l_c_bio_ai_chu_n_nature.html         # Tài liệu chiến lược Bio-AI gốc (7 khoảng trống & 3 ứng viên)
├── pyproject.toml                                 # Dependencies + ruff/pytest config
├── docs/
│   ├── p3_equation_spec.md                        # Hợp đồng phương trình đóng băng & whitelist tham số P3
│   ├── p3_session_ledger.md                       # Sổ tay trạng thái đa phiên, lịch sử thí nghiệm & bài học thất bại
│   └── specs/06_benchmark_fidelity_spec.md        # Giao thức benchmark đóng băng & 3 tầng baseline SOTA
├── src/candidate1_mgdan/                          # Hạ tầng baselines SOTA, datasets, protocols, bio_validation & lõi cũ
├── tests/                                         # Guardrails, baseline fidelity, protocol contracts, differential tests
├── results/colab_reports/                         # Báo cáo kiểm toán Colab T4 lịch sử (đối chiếu)
├── scripts/                                       # verify_ci_gate.py, baseline_fidelity.py, validate_rupprecht2024.py
└── .agents/skills/bio-ai-research-pipeline/       # Quy trình nghiên cứu Stage-Gate (Stage 0 → 5)
```

*(Tài liệu MGDAN v1/v2 cũ đã được lược bỏ tại Mốc 0 và lưu trọn vẹn trong lịch sử Git tại commit checkpoint `1890e18`.)*

## Quy ước Nhánh & Kiểm chứng CI

- **`main`**: Nhánh ổn định chứa các mốc đã qua kiểm duyệt.
- **`dev`**: Nhánh phát triển chính cho P3.
- Trước khi push chạy `python scripts/verify_ci_gate.py`; ngay sau khi push chạy `python scripts/verify_ci_gate.py --watch-ci`.

## Chuẩn Kiểm chứng Cốt lõi

1. **Khóa Toán ↔ Code & Trần tham số:** Differential Reference Test (`float64`), `gradcheck`, và Parameter Budget Guardrail.
2. **Không nạng chống:** Đánh giá trực diện biểu diễn Dendrite–Astrocyte, không dùng shortcut `x_hat` che lỗi biểu diễn.
3. **Báo cáo trung thực 4 trục Pareto:** Accuracy, Wall-clock GPU (`speed_ratio`, không đặt ngưỡng đánh rớt tốc độ cứng), Tổng VRAM (gồm auxiliary buffers), FLOPs/Sparsity, kèm dormant ratio & effective rank.
4. **Dự đoán sinh học bác bỏ được:** Đối chiếu trạng thái chậm với dữ liệu 2-photon astrocyte thật (`rupprecht2024`).
