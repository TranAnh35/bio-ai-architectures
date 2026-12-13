# P3 Multi-Session Research Ledger

> **Quy tắc mở phiên:** Mọi phiên làm việc mới phải đọc `docs/p3_equation_spec.md` và file này trước tiên để tránh trôi ngữ cảnh và không lặp lại các hướng đã thất bại.

---

## 1. Trạng thái Hiện tại

- **Mốc hiện tại:** Hoàn tất **Mốc 4A (ADR #4 — Online `1/tau` WP+TP Fusion & Vectorized Batch-Active CE, 3 seeds trên RTX 3050 + Stage 5 `rupprecht2024`)**.
- **Kết quả thô JSON:** `research/candidate1_dendritic_astrocyte/p3_milestone4_results.json` (100% `coverage_ok` & `finite_ok`, 0 `x_hat` shortcut, 0 `on_task_end`).

---

## 2. Mốc Lịch sử & Hạ tầng Tái sử dụng

- **Checkpoint lịch sử MGDAN cũ:** commit `1890e18` trên nhánh `dev` (82/82 tests pass, ruff sạch).
- **Tài sản sạch giữ lại cho P3:**
  - Bộ baselines SOTA đã sửa sạch bug: `src/candidate1_mgdan/baselines_cl.py` (`OnlineEWC`, `SI`, `LwF`, `AGEM`, `DER`, `RanPAC`, `ACIL`, `CBP`, `DenseMLP`) và `baselines_bio.py` (`ActiveDendrites`, `XdG`, `NeuronAstrocyte`).
  - Bộ datasets & protocols đã sửa lỗi (không leakage, có streaming không boundary): `src/candidate1_mgdan/datasets.py`, `protocols.py`, `diagnostics.py`, `docs/specs/06_benchmark_fidelity_spec.md`.
  - Hạ tầng kiểm chứng sinh học Stage 5 trên 14 phim 2-photon thật: `src/candidate1_mgdan/bio_validation.py`, `scripts/validate_rupprecht2024.py`, `data/rupprecht2024/*.tif`.

---

## 3. Các Bài học Thất bại của MGDAN Cũ (Cấm lặp lại)

| Lỗi gốc rễ đã đo trên RTX 3050 | Bằng chứng thực nghiệm (commit `1890e18`) | Bài học bắt buộc cho P3 |
|---|---|---|
| **Shortcut `x_hat` che lỗi biểu diễn** | Split FMNIST `dual`: `sens=80.2%` nhưng `glia=55.6%`, kéo tổng xuống `77.4%` | Cấm hoàn toàn nhánh tắt `x_hat` trong đánh giá lõi P3 |
| **`top_k` hard-routing vứt 75% chiều** | Trên `DC3_local` (không `x_hat`), tắt `ForwardGain` tăng acc `67.7% → 72.9% (+5.2%)` | Dùng điều biến mềm thay vì cắt cứng `top_k` |
| **Xẹp hạng `W_down` dưới CE 2-lớp tuần tự** | Feature tĩnh `DC3` đạt `78.4%`, nhưng học liên tiếp tụt xuống `67.7%` | Phương trình P3 phải chống rank collapse ở cấp biểu diễn/cập nhật |
| **>20 tham số heuristic nhạy thang đo** | `local_decay_k=7e-4` chỉ khớp ~4.000 step CIFAR-100; `loss_thresh=0.85` vô nghĩa với MSE | Khóa whitelist tối đa ~2–4 tham số vật lý bằng unit test |
| **Lean toy không bảo đảm accuracy sâu** | 15 module Lean `0 sorry` nhưng vẫn thua `DenseMLP` (-5% IID), `ACIL` (-10%), `CBP` (-5.2%) | Dùng Differential Reference Test (`float64`) + `gradcheck` + thực nghiệm sạch làm thước đo chính |

---

## 4. Nhật ký Thí nghiệm P3

### Mốc 3 — Zero-Shortcut Survival Benchmarks (commit `afb3820`, RTX 3050 Laptop GPU, 3 seeds `[0, 1, 2]`)

#### A. Điểm yếu & Thất bại (Báo cáo trước)
1. **Strict Replay-Free Split FMNIST (5 tasks × 2 classes, không `x_hat`, không replay):** `P3_Full(M=32)` chỉ đạt **`24.97±1.46%`** (hơn `DenseMLP 19.94%` và `OnlineEWC 19.95%` `+5.0%`, giữ `effective_rank = 82.4` vs `20.9`, nhưng thua rất xa `ACIL(2048) = 86.09%` vì quên nặng trên 5-task Class-IL thuần).
   - **Rủi ro A (`M`):** `M=16 (23.71%) → M=32 (24.97%) → M=64 (21.38%)` — tăng `M=64` làm loãng `e_norm = e / sum(e)` khiến củng cố chậm lại.
   - **Rủi ro B (Chiều sâu `L=3`):** `P3_Full_L3(M=32) = 22.77±2.08%` (`-2.20%` so với `L=2`).
   - **Rủi ro C (Ablation):** `P3_wo_InterLam = 25.78±0.37%` nhỉnh hơn `P3_Full = 24.97%` trên Split FMNIST; trên Streaming FMNIST `P3_wo_Mod = 86.04%` nhỉnh hơn `P3_Full = 85.70%` (`-0.34%`).
2. **Static IID CIFAR-100 (10 ep):** `P3_Full(M=16) = 67.50±0.33%` còn thua `DenseMLP = 69.19±0.21%` **`-1.69%`** (dù thu hẹp mạnh so với `-5.0%` của MGDAN cũ và ít VRAM hơn `-26%`).

#### B. Tín hiệu Sống & Điểm thắng Rõ ràng (0 `x_hat` shortcut, 2 tham số `tau, alpha`, VRAM thấp hơn DenseMLP)
1. **Permuted MNIST (20 tasks × 1 ep):** **`P3_Full(M=16) = 96.70±0.05%`** (`3,308 KB`, `EffRank = 196.7`) — **thắng cả `DenseMLP (95.82%, rank=107.6)` lẫn `CBP 2-layer (94.59%, rank=61.7)` (`+2.11%`) với ít hơn 22% VRAM!**
2. **Boundary-Free Streaming FMNIST (5 segs × 3 ep):** **`P3_Full(M=32) = 85.70±0.28%`** (`3,439 KB`, `6.34 ms`) — thắng `DenseMLP (84.07±1.20%)` **`+1.63%`** (giảm phương sai 4×), tiệm cận `ACIL(2048) (86.19%)` trong khi **ít hơn 11.4× VRAM** (`3,439 KB` vs `39,280 KB`) và nhanh hơn `1.7×`.
3. **Bằng chứng nhân quả cực mạnh của điều biến bậc bốn $T_{ijkl}$ trên Static IID:** Tắt điều biến (`P3_wo_Mod`) làm CIFAR-100 sụp từ **`67.50%` xuống `47.07%` (`-20.43%`, `EffRank 173.3 → 71.3`)** — chứng minh `g(x) = 1 + tanh(B q(x))` đóng vai trò sống còn giải cứu khả năng biểu diễn khi `W` bị củng cố không gian con.

#### C. Bảng Pareto 4 trục đầy đủ (3 seeds `mean ± std`)

**1. Static IID CIFAR-100 (50k/10k, 10 ep):**

| Model | IID Acc (%) | ms/step | Total Mem (KB) | EffRank |
|---|---:|---:|---:|---:|
| DenseMLP | 69.19 ± 0.21 | 1.90 | 3,498 | 183.8 |
| P3_Full (M=16) | 67.50 ± 0.33 | 6.10 | 2,585 | 173.3 |
| P3_wo_Mod (M=16) | 47.07 ± 0.47 | 4.96 | 2,541 | 71.3 |
| P3_wo_Cons (M=16) | 68.77 ± 0.48 | 4.50 | 2,585 | 184.8 |
| P3_wo_InterLam (M=16) | 67.43 ± 0.15 | 6.08 | 2,585 | 172.7 |

**2. Split Fashion-MNIST (5 tasks × 2 classes, 4 ep/task, zero `x_hat`):**

| Model | Class-IL Avg (%) | ms/step | Total Mem (KB) | EffRank |
|---|---:|---:|---:|---:|
| DenseMLP | 19.94 ± 0.01 | 1.95 | 4,224 | 20.9 |
| OnlineEWC | 19.95 ± 0.01 | 4.72 | 6,336 | 28.2 |
| ACIL (2048) | 86.09 ± 0.20 | 0.08 | 39,280 | 947.8 |
| P3_Full (M=16) | 23.71 ± 1.16 | 6.83 | 3,308 | 96.2 |
| P3_Full (M=32) | 24.97 ± 1.46 | 6.80 | 3,439 | 82.4 |
| P3_Full (M=64) | 21.38 ± 0.79 | 6.70 | 3,703 | 68.0 |
| P3_Full_L3 (M=32) | 22.77 ± 2.08 | 9.44 | 4,623 | 64.6 |
| P3_wo_Mod (M=32) | 23.06 ± 1.38 | 5.26 | 3,373 | 81.6 |
| P3_wo_Cons (M=32) | 19.92 ± 0.01 | 4.72 | 3,439 | 29.4 |
| P3_wo_InterLam (M=32) | 25.78 ± 0.37 | 6.36 | 3,439 | 82.2 |

**3. Boundary-Free Streaming FMNIST (5 segs × 3 ep, `blurry=0.25`):**

| Model | Stream Avg (%) | ms/step | Total Mem (KB) | EffRank |
|---|---:|---:|---:|---:|
| DenseMLP | 84.07 ± 1.20 | 2.13 | 4,224 | 121.6 |
| ACIL (2048) | 86.19 ± 0.15 | 10.99 | 39,280 | 947.8 |
| P3_Full (M=32) | 85.70 ± 0.28 | 6.34 | 3,439 | 143.7 |
| P3_wo_Mod (M=32) | 86.04 ± 0.38 | 5.19 | 3,373 | 147.0 |
| P3_wo_Cons (M=32) | 83.75 ± 0.26 | 4.64 | 3,439 | 111.2 |

**4. Permuted MNIST Loss of Plasticity (20 tasks × 1 ep):**

| Model | Late Plasticity (%) | ms/step | Total Mem (KB) | EffRank |
|---|---:|---:|---:|---:|
| DenseMLP | 95.82 ± 0.02 | 2.03 | 4,224 | 107.6 |
| CBP (2-layer) | 94.59 ± 0.05 | 4.07 | 4,216 | 61.7 |
| P3_Full (M=16) | **96.70 ± 0.05** | 6.30 | 3,308 | 196.7 |
| P3_Full (M=32) | 96.40 ± 0.03 | 6.22 | 3,439 | 197.9 |

#### D. Chẩn đoán Gốc rễ Mốc 3 (Micro-Probes trên Split FMNIST, 1 seed, RTX 3050)

- **Probe 1 (Global Softmax CE — Class-IL vs Task-IL vs Frozen-h 10-class LinearProbe):**
  - `DenseMLP`: Class-IL `19.94%`, Task-IL `51.39%`, Frozen-h LinearProbe `72.62%`, Mean logits `[+0.26, +3.32, -8.72, -15.28, +20.83]`.
  - `P3_Full (M=32, alpha=10)`: Class-IL `24.50%`, Task-IL **`82.68%`** (`+31.3%`), Frozen-h LinearProbe **`80.28%`** (`+7.7%`), Mean logits `[-0.83, -4.20, -4.54, -1.54, +3.56]`, `(gamma < 0.1) = 4/32` modes.
  - `P3_Full (M=32, alpha=50)`: Class-IL `28.66%`, Task-IL **`91.87%`** (`[94.8, 92.1, 85.1, 87.9, 99.5]`, **`+40.5%`** vs DenseMLP), Frozen-h LinearProbe **`82.85%`** (`+10.2%` vs DenseMLP), Mean logits `[+1.23, -0.94, +0.30, +0.23, +5.61]`, `(gamma < 0.1) = 6-7/32` modes.
- **Probe 2 (Local 10-way MSE `-1/+1`):**
  - `Dense(MSE)`: Class-IL `19.95%`, Task-IL `89.37%`, logits `[-1.00, -1.01, -1.01, -1.00, -0.02]`.
  - `P3_a50(MSE)`: Class-IL `23.85%`, Task-IL `69.39%`, logits `[-0.97, -0.94, -0.86, -0.74, -0.14]`.
- **Tổng hợp gốc rễ:**
  1. **Ý tưởng Bio (P3) ĐÚNG:** P3 bảo toàn tri thức trong từng task (`91.87%` Task-IL) và biểu diễn tầng ẩn (`82.85%` 10-class linear probe) mà không cần `x_hat` hay replay.
  2. **Nguyên nhân #1 (Strict Class-IL Loss/Readout — phân rã WP × TP, Kim et al. NeurIPS 2022):** P3 đã giải tốt WP (`91.87%`), nhưng huấn luyện discriminative 2 lớp/task không có năng lượng OOD/Task-ID (TP) khiến logit Task 4 vọt lên `+5.61` đè lên Task 0..3 (`-0.94..+1.23`).
  3. **Nguyên nhân #2 (Eq. 2 Sanger `e_norm` dồn vào 4–7/32 mode):** Gây khóa sớm trên Static CIFAR-100 (`-1.69%`) và loãng nợ khi `M=64`.

### Kiểm chứng Gốc rễ bằng Lean 4 & Probes A, B, C (commit `dca7a07`, RTX 3050, `seed=0`)

- **Lean 4 (`formal/mgdan/MGDAN/P3SuperposedSyncytium.lean`, `lake build` 6406 jobs, 0 lỗi, 0 `sorry`):**
  1. `P3_1_inter_task_logit_bias_impossibility`: chứng minh phân rã WP × TP trong không gian log-logit (Class-IL fail 100% dưới bias dù WP đúng 100%, và khôi phục chính xác khi có TP calibration).
  2. `P3_2_woodbury_exact_gamma_contraction`: chứng minh Step-Level Woodbury với $\lambda_m = \gamma_m^{-1} - 1$ co chính xác $\gamma_m \Delta w$ dưới mọi optimizer.
  3. `P3_3_syncytium_homeostatic_non_starvation`: chứng minh $\tilde{a}_m = a_m - \min_j a_j$ luôn giữ ít nhất 1 mode có $\gamma_{m^*} = 1$ khi $t \to \infty$.
- **Probe A — Permuted MNIST 100 Tasks (điểm yếu trung thực):**
  - `DenseMLP`: `early 95.83% → late 95.29%` (`drop +0.54%`, `rank 113.8`, `4,224 KB`).
  - `CBP(2-layer)`: `early 94.55% → late 94.49%` (`drop +0.06%`, `rank 81.1`, `4,216 KB`).
  - `P3_Full(M=16)`: `early 96.87% → late 95.26%` (`drop +1.61%`, `rank 212.0`, `3,308 KB`).
  - `P3_Full(M=32)`: `early 96.69% → late 94.25%` (`drop +2.44%`, `rank 214.6`, `3,439 KB`).
  - *Kết luận:* P3 giữ rank gấp ~2× và khởi đầu cao nhất, nhưng ở 100 tasks có `drop +1.61%` (lớn hơn CBP `+0.06%`), ngang `DenseMLP` ở late plasticity.
- **Probe B — Eq. 2 Debt Variants:** `log(1+e)` và `sqrt(e)` không cải thiện CIFAR-100 (`67.80%`, `67.57%`) và làm giảm Split FMNIST Task-IL (`81.3% → 70.0%`). Tăng `tau=200` nâng Split FMNIST `M=64` Task-IL lên **`90.91%`** (`CIFAR-100 = 67.92%`).
- **Probe C — Giải TP (OOD Calibration) trên Split FMNIST (ZERO `x_hat`, ZERO replay, ZERO `task_id` lúc eval):**
  - `C0_Dense_CE` vs `C0_P3_CE`: CIL `19.94%` vs `25.60%` | TIL `65.06%` vs `83.70%`.
  - `C1_Dense_CosHead` vs `C1_P3_CosHead`: CIL `19.94%` vs `20.82%` | TIL `68.02%` vs **`98.39%`**.
  - `C2_Dense_ProtoTP` vs `C2_P3_ProtoTP` (`+10 KB` EMA prototype trên ẩn `h`): CIL **`19.95%` vs `63.91%` (`+43.96%`)** | TIL `69.99%` vs `96.24%`.
  - `C3_Dense_BatchCE+Proto` vs `C3_P3_BatchCE+Proto`: CIL **`21.16%` vs `68.59%` (`+47.43%`)** | TIL `95.19%` vs **`97.28%`** | VRAM **`3,449 KB`** (nhỏ hơn `DenseMLP 4,234 KB` và nhỏ hơn `11.4×` so với `ACIL 39,280 KB`).

### Mốc 4A — ADR #4 Online WP+TP Fusion (3 seeds `[0, 1, 2]`, RTX 3050, ZERO `x_hat`, ZERO `on_task_end`)

#### A. Điểm yếu & Thất bại (Báo cáo trước)
1. **Permuted MNIST (20 tasks × 1 ep):** `P3_Full(M=16)` tụt `-2.34%` so với Mốc 3 (`96.70% → 94.36 ± 0.19%`) do `proto` mang dư âm hoán vị cũ trên cùng 10 nhãn `0..9`.
2. **Static CIFAR-100 (10 ep):** `P3_Full(M=16) = 66.64 ± 0.43%` (`-2.55%` so với `DenseMLP 69.19%`), trong khi `P3_wo_Mod = 37.18 ± 0.60%` (`-29.46%`).
3. **Stage 5 `bio_rupprecht2024` (14 phim 2-photon thật):** `Intact lock = 52.7%` vs `KO4 (0.1x input scale) = 51.8%` (`p = 0.916`) — không phân biệt được nhân thang đo đầu vào `0.1x` do `_rms_norm(x)` + `e/sum(e)` bất biến thang đo tuyệt đối (cần mô phỏng KO4 bằng suy giảm độ nhạy astrocyte `alpha`/`1/tau`).

#### B. Điểm thắng Rõ ràng (3 seeds, VRAM thấp hơn DenseMLP)
1. **Split Fashion-MNIST (5 tasks × 2 classes, zero `x_hat`, zero `on_task_end`):**
   - **`P3_Full(M=32, a=50) = 62.95 ± 3.53%`** (`3,449 KB`, `EffRank = 104.0`) — thắng `DenseMLP (19.94%)` **`+43.01%`**, thắng `OnlineEWC (19.95%)` **`+43.00%`**, và **thắng đối chứng công bằng `DenseMLP_TP (31.86 ± 2.46%)` tới `+31.09%`**!
   - Mọi ablation đều dương rõ rệt: `P3_wo_TP = 28.97% (-33.98%)`, `P3_wo_Cons = 40.50% (-22.45%)`, `P3_wo_Mod = 61.20% (-1.75%)`.
2. **Boundary-Free Streaming FMNIST (5 segs × 3 ep):**
   - **`P3_Full(M=32, a=50) = 85.94 ± 0.20%`** (`3,449 KB`) — thắng `DenseMLP (84.07%)` (`+1.87%`), `DenseMLP_TP (84.63%)` (`+1.31%`), `P3_wo_TP (85.62%)`, bám sát `ACIL(2048) (86.19%)` (`-0.25%`) với **ít hơn 11.4× VRAM** và nhanh hơn `1.5×`.
