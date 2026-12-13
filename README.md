# Bio-AI Architectures Research — SDAS (Superposed Dendrite–Astrocyte Syncytium)

Nghiên cứu và thiết kế kiến trúc AI sinh học thế hệ mới **SDAS (Superposed Dendrite–Astrocyte Syncytium)** — hợp nhất nhánh gai dùng chung và mạng lưới $M$ tế bào hình sao chồng chập không gian con xuyên tầng trong **1 hệ phương trình duy nhất với đúng 2 tham số vật lý (`tau`, `alpha`)**.

## Cấu trúc Workspace

```text
.
├── GEMINI.md                                      # 7 nguyên tắc nghiên cứu cốt lõi (<= 2000 bytes)
├── b_n_chi_n_l_c_bio_ai_chu_n_nature.html         # Tài liệu chiến lược Bio-AI gốc (Ứng viên 1)
├── pyproject.toml                                 # Dependencies + ruff/pytest config
├── src/sdas/                                      # SyncytiumLayer, SDASNet, baselines SOTA, datasets, protocols, runner, bio_validation
├── formal/mgdan/MGDAN/SDASTheorems.lean           # 5 định lý Lean 4 cốt lõi của SDAS (Mathlib ℝ, 0 sorry, 0 axiom)
├── tests/                                         # Guardrails (whitelist, zero-sync, zero-shortcut), 5-layer SDAS suite, baseline fidelity
├── notebooks/sdas_colab_benchmarks.ipynb          # Bộ benchmark 7 suites trên Colab T4
├── docs/
│   ├── sdas_equation_spec.md                      # Hợp đồng phương trình đóng băng & ADR #1–#5
│   ├── sdas_session_ledger.md                     # Sổ tay đa phiên & kết quả thực nghiệm trung thực
│   └── specs/06_benchmark_fidelity_spec.md        # Giao thức benchmark đóng băng & 3 tầng baseline SOTA
└── scripts/                                       # verify_ci_gate.py, baseline_fidelity.py, validate_rupprecht2024.py
```

## Chạy nhanh & Kiểm chứng CI

```bash
python scripts/verify_ci_gate.py                   # ruff check src/sdas tests scripts + pytest tests/ -v
python scripts/verify_ci_gate.py --lean            # kèm Lean 4 lake build (SDASTheorems.lean)
python -m src.sdas.runner --mode smoke             # smoke test toàn bộ 7 suites
```
