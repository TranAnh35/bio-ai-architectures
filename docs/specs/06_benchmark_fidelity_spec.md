# Spec 06 — Benchmark Fidelity Protocol

> **Trạng thái:** Frozen cho các suite đã liệt kê ở §2.1 (điền 2026-12-12, khớp `runner.py`/`protocols.py` hiện tại — mọi thay đổi = bump version).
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

### 2.1 Các suite đã chốt (khớp implementation hiện tại)

| Suite | Dataset | Split / task order | Preprocessing | Epochs/task | Batch | LR | Seeds | Eval cadence | Metric chính |
|---|---|---|---|---|---|---|---|---|---|
| Track 1A Static IID | Vision_CIFAR100 (+ domain khác) | full train/test torchvision | `load_cifar100_features` (frozen ResNet-18 features 512-d, cached) | 25 | 128 | 2e-3 | 3 (mục tiêu 5) | cuối run | final acc |
| Track 1B Vision Split CIFAR-100 | CIFAR-100 features (50k/10k) | 10 tasks × 10 classes; contiguous class ranges `t*cpt:(t+1)*cpt` — task order cố định, KHÔNG shuffle | 100% data, full epochs, `eval_split_class_il` | 15 | 128 | 2e-3 | 3 | after every task | class-il avg acc + old_tasks_ret + last_task_acc |
| Track 1B Split Fashion-MNIST | Fashion-MNIST (60k/10k) | 5 tasks × 2 classes, contiguous | `load_flat_dataset` [N,784] | 15 | 128 | 2e-3 | 3 | after every task | class-il avg acc |
| Track 1B Split 20NG | 20 Newsgroups | 5 tasks × 4 classes, contiguous | `load_20newsgroups_sequences` | 15 | 128 | 2e-3 | 3 | after every task | class-il avg acc |
| Track 1B Split UCI HAR | UCI HAR | 3 tasks × 2 classes, contiguous | `load_uci_har_raw` | 15 | 128 | 2e-3 | 3 | after every task | class-il avg acc |
| Track 1B Permuted MNIST | MNIST (60k/10k) | **200 tasks × 1 epoch** (Dohare Nature 2024 protocol); permutation `torch.randperm(784, generator=seed+9000)` cố định per seed | `load_flat_dataset` | 1 | 128 | **1e-2** | 3 | after every task | early_plasticity / late_plasticity / anchor_retention |
| Track 2 Drop-In | FMNIST / 20NG / UCI HAR | giống Track 1B tương ứng | giống Track 1B | 15 | 128 | 2e-3 | 3 | after every task | class-il avg acc (A/B: w/o forward-gain, w/o metabolic-lock, full) |
| Track 3 Lifecycle Ablation (E4) | Fashion-MNIST | giống `track1b_split_fmnist`: 5 tasks × 2 classes, contiguous | `load_flat_dataset` | 15 | 128 | 2e-3 | 3 | after every task | class-il avg acc + `worst/mean_ablation_drop` (interaction metric) |
| Plasticity stress | MNIST | curriculum stress | `load_flat_dataset` | theo `eval_plasticity_stress` | — | — | 3 | theo protocol | loss-of-plasticity metrics |

**Quy ước chung (áp cho mọi suite):** `mode="smoke"` chỉ dùng cho debug (1 seed, 2 task, 2 epoch) — KHÔNG tính vào kết quả báo cáo. Eval dùng 100% test split, không subsample. Task order cố định theo seed (`seed_all`), cấm `randint`/hardcoded slice (contract test `test_no_randint_or_hardcoded_slices_in_protocols`).

## 3. Baseline Taxonomy

### 3.1 Tầng bắt buộc cho class-incremental learning (Split CIFAR-100 / FMNIST / 20NG / UCI HAR)

Baseline hiện có trong `baselines_cl.py` / `models_native.py` / `models_dropin.py` (cột "Trạng thái" = fidelity-test coverage):

| Tầng | Baseline | Paper / nguồn | Trạng thái |
|---|---|---|---|
| Lower bound | FineTuning (DenseMLP, no CL mechanism) | chuẩn | ✅ deployed mọi suite |
| Regularization replay-free | Online-EWC (`ewc_lambda=250`) | Kirkpatrick PNAS 2017 | ✅ unit fidelity test (`test_online_ewc_full_data_fisher_exact`) |
| | Synaptic Intelligence (`si_c=1.0`) | Zenke PNAS 2017 | ✅ unit fidelity test (`test_si_path_integral_exact`) |
| | XdG+SI (Oracle — upper bound of expansion methods) | Veniat NeurIPS-W 2021 | ✅ deployed CIFAR-100 |
| | LwF (`temperature=2.0, alpha=1.0`) | Li & Hoiem TPAMI 2017 | ✅ unit fidelity test (`test_lwf_distillation_matches_manual_kl`); E3 đợt 1 |
| | AGEM (`memory_size=1000`) | Chaudhry ICLR 2019 | ✅ unit fidelity test (`test_agem_gradient_projection_exact`); E3 đợt 1 — tiny-buffer rehearsal, xếp tầng replay nhỏ |
| | DER (`memory_size=1000/2000`) | Buzzega NeurIPS 2020 | ✅ unit fidelity test (`test_der_dark_knowledge_distillation_exact`); E3 đợt 2 — rehearsal tier, deployed FMNIST + CIFAR-100 |
| | PODNet | Douillard ECCV 2020 | ❌ **chưa implement — cite số paper được** (feature-packing rehearsal, phức tạp) |
| Parameter-isolation / prompt | CosineNCM | — (NCM classifier) | ✅ deployed |
| | RanPAC (`d_proj=4096, ridge_lambda=100`) | RanPAC NeurIPS 2023 | ✅ unit fidelity test |
| | L2P / DualPrompt / CODA-Prompt | — | ❌ chỉ khi benchmark ViT prompt-based |
| Neurogenesis/pruning | CBP (`replacement_rate=5e-3, maturity=50`) | Dohate-style CBP (Dohare Nature 2024 lineage) | ✅ unit fidelity test; deployed Permuted MNIST |
| | ActiveDendrites (kWTA segments) | Iyer 2024 lineage | ✅ deployed CIFAR-100 |
| Bio-neighbor | NeuronAstrocyte (PNAS 2023) | PNAS 2025 astrocyte assoc. memory | ✅ deployed 20NG/Track2 — **đối thủ bio gần nhất, PHẢI có trong bảng** |
| Upper bound (replay) | iCaRL / DER++ / replay buffer | — | ❌ **chưa implement — E3 backlog** (tham chiếu trần; AGEM đã cover chế độ tiny-buffer, iCaRL/DER++ để sau hoặc cite số paper) |

**Quy tắc cho bảng kết quả:** mỗi suite phải có ≥1 baseline mỗi tầng. Suite nào thiếu tầng nào → ghi `N/A (chưa implement, tracked E3)` thay vì bỏ trống — cấm cherry-pick.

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

**Harness (E2, đã implement):** `scripts/baseline_fidelity.py`
- `--list`: registry baseline → paper DOI/venue → math-check test → sanity suite.
- `--math-check <name>`: chạy lại math-fidelity test (`tests/test_baselines_fidelity.py`).
- `--record entry.json`: validate schema, tính lại `verdict` từ `deviation_pct`, append vào `research/candidate1_dendritic_astrocyte/baseline_fidelity.json` (tự thêm `review_reason` khi verdict ≠ PASS).
- Contract test: `test_baseline_fidelity_verdict_thresholds_and_record` + `test_baseline_fidelity_registry_covers_deployed_baselines`.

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
