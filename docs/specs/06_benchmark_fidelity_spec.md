# Spec 06 — Benchmark Fidelity Protocol

> **Trạng thái:** Draft (khung chốt — phát triển đầy đủ trước Gate 4 đầu tiên).
> **Mục đích:** Đóng băng protocol thực nghiệm *trước khi chạy* để mọi so sánh giữa candidate và baseline là apples-to-apples, và mọi baseline tái lập đều có reproduction check đối chiếu paper gốc.

## 1. Nguyên tắc

- **Frozen protocol:** mọi chi tiết dataset/split/eval/budget được commit trong file này (hoặc file config con) *trước* run benchmark chính thức. Đổi protocol = bump version spec, không sửa ngược.
- **Phân tầng baseline bắt buộc:** mọi bảng kết quả có đủ 3 tầng — lower bound (fine-tune naive), SOTA replay-free (đối thủ thật), replay-based upper bound (tham chiếu trần).
- **Provenance bắt buộc:** mỗi baseline tái lập phải khai báo paper DOI + vị trí hyperparameter + mọi deviation so với paper.
- **Reproduction check trước khi tin:** baseline chỉ được đưa vào bảng kết quả sau khi `baseline_fidelity.json` ghi `verdict: PASS`.

## 2. Dataset & Split Contract

Với mỗi benchmark, khóa cứng trong bảng:

| Trường | Quy ước |
|---|---|
| Dataset | Tên chính xác + version + nguồn tải |
| Split | Cách chia task/class, task order cố định (seed riêng cho class order trong class-IL) |
| Preprocessing | Normalize/resize/augmentation policy — giống nhau cho mọi model |
| Eval cadence | Eval-after-every-task hay chỉ cuối; metric chính (vd: class-il avg, AIA) |
| Seed policy | ≥3 seeds (mục tiêu 5); seed list cố định, ghi vào manifest |

## 3. Baseline Taxonomy

### 3.1 Tầng bắt buộc cho class-incremental learning (Split CIFAR-100 / FMNIST / EMNIST)

| Tầng | Baseline | Nguồn tham chiếu (điền khi chốt) |
|---|---|---|
| Lower bound | Fine-tune naive (không CL mechanism) | chuẩn, không cần paper |
| SOTA replay-free | EWC / SI / LwF / AGEM / DER / PODNet (chọn ⊆ theo kiến trúc) | `<paper DOI + bảng HP>` |
| Upper bound | iCaRL / DER++ / replay buffer | `<paper DOI>` |

### 3.2 Cho các benchmark khác (điền theo từng chiến trường)

- **Permuted/rotated MNIST:** cùng suite CL rút gọn.
- **Continual ImageNet:** prompt-based (L2P, DualPrompt, CODA-Prompt) hoặc DER-family tùy backbone.
- **psMNIST / nsCIFAR-10 / Super-dim ICL / ARC-AGI / NeuroBench:** đối thủ = SOTA gần nhất của từng benchmark, tra cứu ở Stage 0.

## 4. Fidelity Verification (Reproduction Check)

Trước khi một baseline tái lập được dùng trong bảng so sánh:

1. Chạy **sanity config** (dataset nhỏ hơn hoặc ít epoch) đã định nghĩa.
2. Đối chiếu metric forgetting/accuracy với con số paper báo cáo trên cùng protocol (hoặc protocol gần nhất có thể).
3. Ghi vào `research/<candidate>/baseline_fidelity.json`:

```json
{
  "baseline": "<tên>",
  "paper": {"doi": "...", "table": "...", "reported_value": 0.0},
  "reproduced": {"config": "...", "value": 0.0, "seeds": [0, 1, 2]},
  "deviation_pct": 0.0,
  "verdict": "PASS | FAIL | REVIEW",
  "notes": "..."
}
```

Ngưỡng gợi ý: `|deviation| ≤ 20%` → PASS; 20–30% → REVIEW (phải giải thích); >30% → FAIL (bug hoặc protocol lệch — điều tra trước khi tiếp tục).

## 5. Anti-Deviation Rules

- Mọi hyperparameter của baseline phải trace được về paper hoặc ghi rõ "tuned by us" — cấm lẫn lộn.
- Cấm tune lr riêng cho candidate trong khi baseline dùng lr mặc định paper: hoặc fix theo paper cho tất cả, hoặc tune công bằng và khai báo.
- Ràng buộc phần cứng (Colab T4, batch size, buffer size) phải ghi vào `run_manifest.json`; method phụ thuộc batch/buffer size (vd: AGEM, DER++) phải kiểm tra sensitivity trước khi kết luận.
- `tests/test_benchmark_protocol_contracts.py` là contract test: eval không label leakage, task order cố định, mọi model đi qua cùng entrypoint eval.

## 6. Run Manifest (Provenance mỗi lần chạy)

Mỗi run benchmark phải sinh `run_manifest_<run_id>.json` (cell cuối notebook đã implement) chứa: git branch/SHA/dirty, python + package versions, CUDA/GPU, timestamp. Lưu cùng kết quả trong `research/<candidate>/<stage>_<benchmark>/` để tái lập.

## 7. Checklist trước Gate 4

- [ ] Spec này đã commit trước run benchmark chính thức.
- [ ] Mọi baseline trong bảng có `verdict: PASS` trong `baseline_fidelity.json`.
- [ ] Đủ 3 tầng baseline (lower / SOTA replay-free / replay upper).
- [ ] ≥3 seeds, mean ± std hoặc CI95 cho mọi metric.
- [ ] Pareto đủ 4 trục + dormant ratio + effective rank.
- [ ] Mọi deviation so với paper được khai báo tường minh.
