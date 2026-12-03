# Bio-AI Architectures Research

Nghiên cứu và thiết kế các kiến trúc AI thế hệ mới lấy cảm hứng từ nguyên lý y sinh phi-khớp thần kinh, đa thang thời gian và phi-nơ-ron — tập trung giải quyết 4 tử huyệt cấu trúc của học sâu đương đại (*mất độ dẻo, quên thảm họa, định tuyến $O(N^2)$, và nút thắt năng lượng/Backpropagation*).

## Cấu trúc Workspace

```text
.
├── GEMINI.md                                      # Nguyên tắc thực thi & kỹ nghệ nghiên cứu (Meta-craft)
├── b_n_chi_n_l_c_bio_ai_chu_n_nature.html         # Tổng hợp chiến lược Bio-AI (7 khoảng trống & 3 kiến trúc ứng viên)
└── .agents/
    ├── rules/
    │   └── bio-ai-research-standards.md           # Kỷ luật nghiên cứu (Anti-Metaphor, Pareto 4 trục, Benchmark sống còn)
    └── skills/
        └── bio-ai-research-pipeline/              # Quy trình nghiên cứu 6 giai đoạn (Stage 0 → Stage 5) kèm Go/No-Go Gates
            ├── SKILL.md
            ├── references/bio_gaps_and_precedents.md
            └── resources/                         # 3 mẫu phiếu: Scorecard, Operator Spec, Ablation & Pareto Matrix
```

## Quy ước Nhánh (Branching Workflow)

- **`main`**: Nhánh ổn định chứa khung phương pháp luận, chuẩn kỷ luật nghiên cứu, tài liệu chiến lược và các phiên bản thực nghiệm đã qua kiểm duyệt (Pass Gates).
- **`dev`**: Nhánh phát triển chính để thử nghiệm ý tưởng mới, chạy Stage 0–4 (khảo sát, thiết kế toán tử PyTorch/JAX, Micro-Prototype, Anti-Metaphor Ablation và benchmark).

```bash
# Tạo và chuyển sang nhánh dev để bắt đầu triển khai ý tưởng
git checkout -b dev
```

## Chuẩn Kiểm chứng Cốt lõi

Mọi kiến trúc đề xuất trong repo này đều phải vượt qua 4 tiêu chuẩn:
1. **Thước đo sống còn** (*Continual ImageNet*, *Split CIFAR-100/EMNIST replay-free*, *psMNIST/nsCIFAR-10*, *Super-dimensional ICL*, *ARC-AGI*, *NeuroBench*).
2. **Anti-Metaphor Ablation** ngang số tham số & FLOPs.
3. **Đường biên Pareto 4 trục** (Hiệu năng, Wall-clock GPU, Tổng VRAM gồm trạng thái phụ trợ, FLOPs/Sparsity/Năng lượng).
4. **Dự đoán sinh học bác bỏ được** (Falsifiable biological prediction).
