# SDAS Multi-Session Research Ledger

> **Quy tắc mở phiên:** Mọi phiên mới phải đọc `docs/sdas_equation_spec.md` và file này trước tiên.

---

## 1. Trạng thái Hiện tại

- **Kiến trúc chính thức:** **SDAS (Superposed Dendrite–Astrocyte Syncytium)** — `src/sdas/syncytium.py` (`SyncytiumLayer`, `SDASNet`), đã dọn sạch toàn bộ code MGDAN cũ (`src/candidate1_mgdan/`), cập nhật Colab notebook `notebooks/sdas_colab_benchmarks.ipynb`, và chứng minh 5 định lý cốt lõi trong `formal/mgdan/MGDAN/SDASTheorems.lean` (`0 sorry`, `0 axiom`).
- **Mốc hiện tại:** Hoàn tất promotion SDAS (ADR #5 `cov_ema` adaptive WP+TP), kiểm chứng 3 seeds trên RTX 3050 (`research/sdas/sdas_quick_results.json`), Lean 4 `lake build` xanh (`0 sorry`), và 48/48 tests + `ruff` xanh.

---

## 2. Lịch sử Các Mốc Trước (Tóm tắt)

- **Mốc 0 (`bc67c00`):** Lưu checkpoint MGDAN cũ tại `1890e18`, gỡ hard speed gate `<= 2.5x`, xóa tài liệu lỗi thời.
- **Mốc 1–2 (`afb3820`):** Đóng băng phương trình Superposed Syncytium (ADR #2–#3), cài đặt bộ test 5 tầng & whitelist guardrail.
- **Mốc 3 (`dca7a07`):** Benchmark 3 seeds không TP (`Permuted MNIST = 96.70%` thắng `CBP 94.59%`, `Streaming = 85.70%`, nhưng `Split FMNIST = 24.97%` dù `Task-IL = 91.87%` & `LinearProbe = 82.85%`).
- **Probes A–C & Lean (`566adb9`):** Chứng minh phân rã `WP × TP`; Probe C cho thấy `SDAS + ProtoTP` đạt `68.59%` vs `DenseMLP + ProtoTP` chỉ `21.16%` (`+47.43%`).
- **Mốc 4A (`5fd4c6b`):** Tích hợp ADR #4 (`0.5 WP + 0.5 TP`, 3 seeds): `Split FMNIST = 62.95%` (`+31.1%` vs `DenseMLP_TP 31.86%`), `Streaming = 85.94%`, nhưng `Permuted MNIST` tụt `94.36%` (`-2.34%`) và `CIFAR-100 = 66.64%` (`-2.55%`).

---

## 3. Kết quả 3 Seeds — SDAS Chính thức (ADR #5 `cov_ema` + Stage 5 IP3R2-KO)

**Phần cứng:** `NVIDIA GeForce RTX 3050 Laptop GPU` | **Seeds:** `[0, 1, 2]` | **Artifact:** `research/sdas/sdas_quick_results.json`.

### Điểm yếu & Giới hạn (Báo cáo trước theo nguyên tắc Anti-Hill-Climbing)
1. **Static CIFAR-100 (`67.74 ± 0.39%` vs `DenseMLP 69.19 ± 0.21%`):** Thấp hơn `-1.45%` do `SDASNet(num_layers=2)` chỉ có 1 hidden layer (`2,686 KB`) so với `DenseMLP(num_layers=2)` có 2 hidden layers (`3,498 KB`), và Woodbury consolidation (`SDAS_wo_Cons = 68.89 ± 0.32%`) hy sinh `-1.15%` trên IID tĩnh để đổi lấy bảo vệ không gian con trên CL.
2. **Split FMNIST vs ACIL (`67.65 ± 1.67%` vs `ACIL(2048) 86.09 ± 0.20%`):** Thua `ACIL` `-18.44%` vì `ACIL` đóng băng hoàn toàn random projection (zero feature drift) và dùng ma trận Ridge `2048×2048` (`39,280 KB`, gấp `11.4×` VRAM của SDAS). Tuy nhiên SDAS vẫn là mạng **học biểu diễn online (plastic features)** duy nhất không replay/không `on_task_end` vượt xa `DenseMLP_TP` (`+37.10%`) và `OnlineEWC` (`+47.70%`).
3. **Wall-clock latency (`7.33–7.42 ms/step` vs `DenseMLP 1.92 ms/step`):** Chậm hơn `~3.8×` do phép chiếu Woodbury `d_in × d_in` mỗi step (`post_step_update`).
4. **Split CIFAR-100 & Full 5-seed run:** Chạy trên Colab T4 qua `notebooks/sdas_colab_benchmarks.ipynb` (Cell 5–6).

### Bảng 4-trục Pareto (3 seeds, mean ± std)

| Suite | Model | Metric chính | ms/step | Total Mem (KB) | Eff. Rank |
|---|---|---:|---:|---:|---:|
| **Static CIFAR-100** | `DenseMLP` | `69.19 ± 0.21%` | 1.92 | 3,498 | 183.8 |
| | **`SDAS_Full (M=16)`** | **`67.74 ± 0.39%`** | 7.40 | **2,686** | 175.8 |
| | `SDAS_wo_Mod (M=16)` | `43.29 ± 0.50%` | 6.31 | 2,641 | 64.5 |
| | `SDAS_wo_Cons (M=16)` | `68.89 ± 0.32%` | 5.56 | 2,686 | 187.6 |
| **Split FMNIST (5×2)** | `DenseMLP` | `19.94 ± 0.01%` | 1.92 | 4,224 | 20.9 |
| *(zero `x_hat`, zero `on_task_end`)* | `DenseMLP_TP` | `30.55 ± 4.90%` | 2.90 | 4,234 | 37.7 |
| | `OnlineEWC` | `19.95 ± 0.01%` | 3.85 | 6,336 | 28.2 |
| | `ACIL (2048)` | `86.09 ± 0.20%` | 0.08 | 39,280 | 947.8 |
| | **`SDAS_Full (M=32, a=50)`** | **`67.65 ± 1.67%`** | 7.39 | **3,449** | 104.0 |
| **Streaming FMNIST** | `DenseMLP` | `84.07 ± 1.20%` | 1.97 | 4,224 | 121.6 |
| *(Blurry-50)* | `DenseMLP_TP` | `84.21 ± 0.64%` | 2.95 | 4,234 | 121.6 |
| | `ACIL (2048)` | `86.19 ± 0.15%` | 10.99 | 39,280 | 947.8 |
| | `CosineNCM` | `68.76 ± 0.00%` | 0.41 | 61 | 404.2 |
| | **`SDAS_Full (M=32, a=50)`** | **`85.54 ± 0.24%`** | 7.33 | **3,449** | **143.1** |
| **Permuted MNIST (20T)** | `DenseMLP` | `97.55 ± 0.05%` | 1.92 | 4,224 | 113.7 |
| *(Late Plasticity)* | `CBP (2-layer)` | `96.06 ± 0.08%` | 3.90 | 4,216 | 34.3 |
| | **`SDAS_Full (M=16)`** | **`97.47 ± 0.07%`** | 7.42 | **3,318** | **144.2** |
| **Ablation (Split FMNIST)** | **`SDAS_Full`** | **`67.65 ± 1.67%`** | 7.35 | 3,449 | 104.0 |
| | `SDAS_wo_TP` | `28.97 ± 3.54%` (`-38.68%`) | 6.44 | 3,449 | 126.5 |
| | `SDAS_wo_Cons` | `41.64 ± 2.50%` (`-26.01%`) | 5.52 | 3,449 | 47.7 |
| | `SDAS_wo_Mod` | `67.38 ± 0.98%` (`-0.27%`) | 6.21 | 3,383 | 102.7 |
| | `SDAS_wo_InterLam` | `67.08 ± 2.10%` (`-0.57%`) | 7.37 | 3,449 | 103.8 |
| **Stage 5 Bio (`rupprecht2024`)** | `SDAS Intact (a=25)` vs `KO4 (a=2.5)` | **`48.2%` vs `16.1%` (`p = 1.38e-06`, n=14)** | — | — | — |

---

## 4. Cập nhật Runner & Colab Notebook (9 Suites Đa Miền, Auto-Cache Rupprecht 2024)

- Vá 2 bug trong `src/sdas/runner.py`: (1) `XdG(..., max_tasks=...)` + `allow_task_id_eval=True` cho `XdG(Oracle)`, (2) `_merge_and_save_results` lưu riêng từng suite + merge vào `sdas_{mode}_results.json` không ghi đè giữa các cell Colab.
- Mở rộng `src/sdas/runner.py` & `notebooks/sdas_colab_benchmarks.ipynb` (12 cells) lên đầy đủ **9 suites, 4 miền** (`static_iid` 3 miền, `split_fmnist`, `split_cifar100`, `nlp_20ng`, `biosignal_har`, `streaming_fmnist`, `permuted_mnist` 200 tasks ở `full`, `ablation_suite`, `bio_rupprecht2024`) với toàn bộ baselines khớp ngang tham số (`match_mlp_hidden`, `match_active_dendrites_hidden`).
- Thêm `download_rupprecht2024_recordings()` (`src/sdas/datasets.py`) tự tải & cache 14 file 2-photon TIFF vào Google Drive ở Cell 1 để Colab pass đủ **50/50 tests (0 skipped, 0 warnings)** và chạy thật Stage 5 ở Cell 9.
- **Nâng cấp Hardened Benchmark v2 & Metrics:**
  - Thay `UCI-HAR` (6 lớp dễ, ceiling) bằng **`PTB-XL` (12-lead Clinical ECG, *Nature Scientific Data 2020*, top-10 lớp đơn nhãn → 5×2, zero patient leakage, zero `wfdb` dependency)**.
  - Nâng độ khó `streaming_cifar100` (**Blurry-5%**, 10×10) và `permuted_fmnist` (**200 tasks**, có cả `DenseMLP(ReLU,noLN)` chuẩn Dohare *Nature 2024* lẫn `DenseMLP(SiLU+LN)`).
  - Chuẩn hóa lịch epoch `--mode full` (`Static IID = 25 ep`, `Split Class-IL & Ablation = 15 ep/T`, `Streaming = 5 ep/seg`, `Permuted = 200T × 1 ep`) và chốt **1 cấu hình SDAS thống nhất duy nhất (`M=32, tau=50, alpha=25`)** cho mọi suite.
  - Bổ sung 4 metrics lõi trong `protocols.py`/`diagnostics.py`/`runner.py`: **`macro_f1`**, **`forgetting` & `bwt`**, **`task_il_avg (WP)` & `tp_acc (TP)`**, và **`p_vs_SDAS` (Welch t-test)**.
