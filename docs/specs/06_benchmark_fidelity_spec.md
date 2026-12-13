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

### 2.1 Các suite đã chốt (khớp 11 suites trong `runner.ALL_SUITES`)

| Suite | Dataset | Split / task order | Preprocessing | Epochs/task | Batch | LR | Seeds | Eval cadence | Metric chính |
|---|---|---|---|---|---|---|---|---|---|
| `track1a_static_iid` | CIFAR-100 / 20NG / UCI HAR | full train/test | `load_cifar100_features`, `load_20newsgroups_sequences` (PPMI-SVD+PE), `load_uci_har_raw` | 25 | 128 | 2e-3 | 3 (mục tiêu 5) | cuối run | final IID acc |
| `track1b_vision_cifar100` | CIFAR-100 features (50k/10k) | 10 tasks × 10 classes (optional `class_order`) | 100% data, `eval_split_class_il` (`allow_task_id_eval=False`, True chỉ cho Oracle) | 15 | 128 | 2e-3 | 3 | after every task (AIA) + final | class-il avg, AIA, old_ret, last_acc |
| `track1b_split_fmnist` | Fashion-MNIST (60k/10k) | 5 tasks × 2 classes | `load_flat_dataset` [N,784], param-matched ≤5% | 15 | 128 | 2e-3 | 3 | after every task (AIA) + final | class-il avg, AIA |
| `track1b_streaming_fmnist` | Fashion-MNIST (60k/10k) | 5 overlapping blurry segments (25% blur), **ZERO `on_task_end` / `set_task_id`** | `eval_boundary_free_stream` + `online_capture_step` | 5 | 128 | 2e-3 | 3 | per segment + final | class-il avg, old_ret |
| `track1b_nlp_20ng` | 20 Newsgroups | 5 tasks × 4 classes | `load_20newsgroups_sequences` (training-fit PPMI-SVD + sinusoidal PE) | 15 | 128 | 2e-3 | 3 | after every task (AIA) + final | class-il avg, AIA |
| `track1b_biosignal_har` | UCI HAR | 3 tasks × 2 classes | `load_uci_har_raw` [N,9,128] | 15 | 128 | 2e-3 | 3 | after every task (AIA) + final | class-il avg, AIA |
| `track1b_permuted_mnist` | MNIST (60k/10k) | **200 tasks × 1 epoch** (Dohare Nature 2024); `randperm(784, seed+9000)` | `load_flat_dataset`, `FineTuning` with LN, 2-layer `CBP` param-matched ≤5% | 1 | 128 | **3e-3** | 3 | after every task | early_plasticity / late_plasticity / anchor_retention |
| `track2_mlp_dropin` | Fashion-MNIST | 5 tasks × 2 classes | `eval_split_class_il` (decoupled `use_associative_eval`) | 15 | 128 | 2e-3 | 3 | after every task (AIA) + final | class-il avg |
| `track2_transformer_dropin` | 20 Newsgroups | 5 tasks × 4 classes | `eval_split_class_il` (decoupled `use_associative_eval`) | 15 | 128 | 2e-3 | 3 | after every task (AIA) + final | class-il avg |
| `track2_resnet1d_dropin` | UCI HAR | 3 tasks × 2 classes | `eval_split_class_il` (decoupled `use_associative_eval`) | 15 | 128 | 2e-3 | 3 | after every task (AIA) + final | class-il avg |
| `track3_lifecycle_ablation` | Fashion-MNIST | 5 tasks × 2 classes | Unconfounded single-block removal + 1-Layer depth ablation + param-matched Floor | 15 | 128 | 2e-3 | 3 | after every task (AIA) + final | class-il avg + `worst/mean_ablation_drop` (wired to Gate 2) |

**Quy ước chung (áp cho mọi suite):** `mode="smoke"` chỉ dùng cho debug (1 seed, 2 task, 2 epoch) — KHÔNG tính vào kết quả báo cáo. Eval dùng 100% test split, không subsample. Task order cố định theo seed (`seed_all`), cấm `randint`/hardcoded slice (contract test `test_no_randint_or_hardcoded_slices_in_protocols`).

## 3. Baseline Taxonomy

### 3.1 Tầng bắt buộc cho class-incremental learning (Split CIFAR-100 / FMNIST / 20NG / UCI HAR)

Baseline hiện có trong `baselines_cl.py` / `models_native.py` / `models_dropin.py` (cột "Trạng thái" = fidelity-test coverage):

| Tầng | Baseline | Paper / nguồn (DOI verified) | Trạng thái |
|---|---|---|---|
| Lower bound | FineTuning (DenseMLP, no CL mechanism) | chuẩn | ✅ deployed mọi suite (param-matched ≤5%) |
| Regularization replay-free | Online-EWC (`ewc_lambda=250`, exact per-sample Fisher) | Kirkpatrick PNAS 2017 (`10.1073/pnas.1611835114`) / Schwarz ICML 2018 | ✅ exact per-sample Fisher fidelity test |
| | Synaptic Intelligence (`si_c=1.0`, pure task grad) | Zenke et al., ICML 2017 (`10.48550/arXiv.1703.04200`) | ✅ uncontaminated path-integral fidelity test; deployed CIFAR-100 + FMNIST |
| | LwF (`temperature=2.0, alpha=1.0`, full new CE + old-class KL) | Li & Hoiem, TPAMI 2017 (`10.1109/TPAMI.2017.2773081`) | ✅ deployed CIFAR-100 + FMNIST |
| Analytic / prompt replay-free | CosineNCM | — (NCM prototype control) | ✅ deployed CIFAR-100 + FMNIST + Streaming |
| | RanPAC (`d_proj=4096/2048, ridge_lambda=100`) | McDonnell et al., NeurIPS 2023 (`10.48550/arXiv.2307.02251`) | ✅ sklearn Ridge fidelity test; deployed CIFAR-100 + FMNIST |
| | ACIL (`d_proj=4096/2048, gamma=100`) | Zhuang et al., NeurIPS 2022 (`10.48550/arXiv.2205.14922`) | ✅ direct math neighbor of `AstrocyticAssociativeReadout`; deployed CIFAR-100 + FMNIST + Streaming |
| | L2P / DualPrompt / CODA-Prompt | Wang et al., CVPR 2022 | 🟡 `L2P` implemented for ViT-B/16 (Phase 2) |
| Task-IL Oracle | XdG+SI (Oracle — `allow_task_id_eval=True`) | Masse et al., PNAS 2018 (`10.1073/pnas.1803839115`) | ✅ deployed CIFAR-100 (explicit Oracle) |
| Neurogenesis / pruning | CBP (`num_layers=2`, bias-corrected) | Dohare et al., Nature 2024 (`10.1038/s41586-024-07711-7`) | ✅ param-matched ≤5%; deployed Permuted MNIST |
| | ActiveDendrites (kWTA + non-neg boosting) | Iyer et al., Frontiers in Neurorobotics 2022 (`10.48550/arXiv.2201.00042`) | ✅ param-matched ≤5%; deployed CIFAR-100 |
| Bio-neighbor | NeuronAstrocyte (PNAS 2023) | Kozachkov et al., PNAS 2023 (`10.1073/pnas.2219150120`) | ✅ deployed 20NG / Track 2 |
| Rehearsal (tiny-buffer replay) | AGEM (`memory_size=1000/2000`, Vitter reservoir, `register_buffer`) | Chaudhry et al., ICLR 2019 (`10.48550/arXiv.1812.00420`) | ✅ deployed CIFAR-100 + FMNIST (buffer memory 100% counted) |
| | DER / DER++ (`alpha=0.5, beta=0.5`, MSE + CE, Vitter reservoir, `register_buffer`) | Buzzega et al., NeurIPS 2020 (`10.48550/arXiv.2004.07211`) | ✅ deployed CIFAR-100 + FMNIST + Streaming (buffer memory 100% counted) |

**Quy tắc cho bảng kết quả:** mỗi suite phải có ≥1 baseline mỗi tầng. Suite nào thiếu tầng nào → ghi `N/A (chưa implement, tracked E3)` thay vì bỏ trống — cấm cherry-pick.

### 3.2 Chiến trường Phase 2 (đã loại bỏ `psMNIST` & `ARC-AGI` không phù hợp)

- **Continual ImageNet (Dohare Nature 2024) & ImageNet-R (ViT-B/16):** LoP ảnh thật & pretrained Class-IL (đối chiếu L2P, DualPrompt, CODA-Prompt, RanPAC, ACIL).
- **End-to-End Pixel Split CIFAR-100 (ResNet-18 từ đầu, 5 seeds) & nsCIFAR-10:** Loại bỏ ảo giác feature đông cứng, kiểm chứng phát hiện dịch chuyển nội sinh.
- **Boundary-Free Streaming CL (`CORe50-NC/NI`, `CLEAR-10/100`, `Si-Blurry CIFAR-100`):** Kiểm chứng thực chiến chế độ không `on_task_end`.
- **Bio-Signal thay thế UCI HAR 3-task:** `PAMAP2` (6 tasks) hoặc `WISDM` (9 tasks) + nối dữ liệu 2-photon `data/rupprecht2024/` cho Stage 5.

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

Mỗi run benchmark phải sinh `run_manifest_<run_id>.json` (Cell 13 notebook) chứa: git branch/SHA/dirty, python + package versions, CUDA/GPU, timestamp. Lưu cùng báo cáo tóm tắt trong `results/colab_reports/`.

## 7. Checklist trước Gate 4

- [ ] Spec này đã commit trước run benchmark chính thức.
- [ ] Mọi baseline trong bảng có `verdict: PASS` trong `baseline_fidelity.json`.
- [ ] Đủ 3 tầng baseline (lower / SOTA replay-free / replay upper).
- [ ] ≥3 seeds, mean ± std hoặc CI95 cho mọi metric.
- [ ] Pareto đủ 4 trục + dormant ratio + effective rank.
- [ ] Mọi deviation so với paper được khai báo tường minh.
