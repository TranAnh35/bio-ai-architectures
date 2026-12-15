# Bio-AI Architectures Research — TDAN (Tripartite Dendrite–Astrocyte Network)

Nghiên cứu và thiết kế kiến trúc AI sinh học nguyên bản **TDAN (Tripartite Dendrite–Astrocyte Network)** — kết hợp:
1. **Nhánh gai NMDA đa tiểu đơn vị + Cân bằng E/I Divisive Normalization** (zero `ReLU`/`RMSNorm`, 1 nơ-ron giải XOR),
2. **Hệ động lực Ca²⁺ 2 biến hưng phấn (CICR + pha trơ IP₃R2 + khuếch tán Connexin-43)** điều biến cấp khớp ba thành phần và chạy liên tục ngay cả khi suy luận (`eval()`),
3. **Quy tắc học cục bộ 3 nhân tố** (Apical Local Error × Synaptic Eligibility Trace × Ca²⁺ Capture — zero `AdamW`, zero Backprop toàn cục).

*(Mọi kiến trúc lịch sử trước đó như MGDAN và SDAS được lưu trữ sạch trong lịch sử Git/GitHub.)*

## Cấu trúc Workspace

```text
.
├── GEMINI.md                                      # 7 nguyên tắc nghiên cứu & quản lý repo (<= 2000 bytes)
├── AGENTS.md                                      # Giao thức chống trôi ML & Git-first hygiene cho Agent
├── pyproject.toml                                 # Dependencies + ruff/pytest config
├── src/tdan/                                      # Kiến trúc hoạt động duy nhất: TDAN
├── tests/                                         # Guardrails (Git-first, ML Blacklist AST, Anti-Tautology) & Micro-Lab suites
├── docs/
│   ├── tdan_master_spec.md                        # Đặc tả hệ phương trình đóng, Provenance & 8 Task Gates
│   ├── sdas_deep_bio_audit.html                   # Báo cáo kiểm toán gốc rễ dẫn tới tái thiết kế TDAN
│   ├── b_n_chi_n_l_c_bio_ai_chu_n_nature.html     # Tài liệu chiến lược Bio-AI chuẩn Nature
│   └── specs/06_benchmark_fidelity_spec.md        # Giao thức Benchmark Fidelity
├── data/rupprecht2024/                            # Dữ liệu chụp 2-photon Ca²⁺ tế bào hình sao thật
└── scripts/verify_ci_gate.py                      # CI khép kín (ruff + pytest + optional late-stage Lean 4)
```

## Chạy nhanh & Kiểm chứng CI

```bash
python scripts/verify_ci_gate.py                   # ruff check src/tdan tests scripts + pytest tests/ -v
```
