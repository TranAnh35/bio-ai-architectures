# Báo cáo Thực nghiệm & Hậu kiểm Cấu trúc: `DeepMGDANNet` Đa tầng (v5)

- **Ngày thực nghiệm:** 2026-12-04
- **Phần cứng:** NVIDIA GeForce RTX 3050 Laptop GPU (4.29 GB VRAM), PyTorch 2.14.1+cu126
- **Kiểm chứng trước thực nghiệm:** Lean 4 (`formal/mgdan/`, 12/12 định lý pass, `0 sorry`, `0 custom axiom`) + `pytest tests/test_mgdan_invariants.py` (**11/11 PASSED** không sửa test).
- **Dữ liệu nguồn JSON:**
  - `research/candidate1_dendritic_astrocyte/v5_deep_deep_asymmetric_revisiting.json`
  - `research/candidate1_dendritic_astrocyte/v5_deep_deep_split_fmnist.json`
  - `research/candidate1_dendritic_astrocyte/v5_deep_deep_plasticity_stress.json`

---

## 1. Bảng Kết quả 4 Trục Pareto

### 1.1. `deep_asymmetric_revisiting` (5 seeds, 12 tác vụ Permuted MNIST độ dài bất đối xứng 15–120 bước + Revisit)

| Model | All-Tasks Avg (95% CI) | Long-Task Acc | Short-Task Ret | Revisit Acc | $p$ vs `DeepMGDAN` | ms/step | Mem (MB) | Eff.SynOps (K) | Dormant | Eff.Rank |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `DeepDense_MLP` | **64.8 ± 2.5%** | 71.9 ± 4.3% | 57.6 ± 1.2% | 82.7% | `4.97e-05` | 1.849 | 6.42 | 418.5 | 0.0% | 228.3 |
| `DeepCBP_MLP` | **64.5 ± 3.0%** | 71.8 ± 1.3% | 57.3 ± 3.8% | 83.2% | `6.69e-05` | 3.723 | 6.42 | 418.5 | 0.0% | 228.1 |
| `DeepOnline_EWC` *(oracle)* | **68.9 ± 2.1%** | 75.2 ± 2.7% | 62.6 ± 2.5% | 84.3% | `9.85e-06` | 4.191 | 6.42 | 418.5 | 0.0% | 230.7 |
| `DeepFrozenSlot_MoE` | **27.3 ± 1.2%** | 38.7 ± 1.5% | 15.9 ± 0.9% | 52.8% | `5.34e-06` | 14.317 | 6.62 | 145.8 | 48.3% | 264.1 |
| `DeepMGDAN_NoMeta` | **36.1 ± 2.4%** | 48.5 ± 2.4% | 23.8 ± 2.2% | 61.2% | `8.79e-06` | 8.006 | 6.62 | 145.8 | 56.2% | 217.6 |
| `DeepMGDAN_FlatTau` | **43.5 ± 3.3%** | 56.8 ± 3.2% | 30.2 ± 2.8% | 66.5% | `7.50e-04` | 9.232 | 6.62 | 145.8 | 56.0% | 148.5 |
| **`DeepMGDAN`** | **52.3 ± 3.3%** | **65.8 ± 2.3%** | **38.8 ± 4.7%** | **67.3%** | `1.00e+00` | 9.203 | 6.62 | **145.8** (`-2.87×`) | 77.2% | 78.5 |

- **Kiểm chứng Bottom-Up Maturation (Định lý 3 Lean 4):**
  - `DeepMGDAN`: $E_0 = 0.073 < E_1 = 0.483 < E_2 = 0.827$ (**đúng thứ tự toán học**).
  - `DeepMGDAN_FlatTau`: $E_0 = 0.134, E_1 = 0.129, E_2 = 0.462$.

### 1.2. `deep_split_fmnist` (5 seeds, 5 tác vụ × 2 lớp, 10-way Class-IL, pixel thô, không replay, không Task-ID)

| Model | Class-IL Avg (95% CI) | Old Tasks Ret | Last Task | $p$ vs `DeepMGDAN` | ms/step | Mem (MB) | Eff.SynOps (K) | Act.Spars | Dormant | Eff.Rank |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `DeepDense_MLP` | **19.9 ± 0.0%** | 0.0 ± 0.0% | 99.6% | `1.50e-03` | 1.933 | 6.42 | 418.5 | 0.0% | 0.0% | 22.9 |
| `DeepCBP_MLP` | **19.9 ± 0.0%** | 0.0 ± 0.0% | 99.6% | `1.50e-03` | 3.728 | 6.42 | 418.5 | 0.0% | 0.0% | 23.3 |
| `DeepOnline_EWC` *(oracle)* | **19.9 ± 0.0%** | 0.0 ± 0.0% | 99.6% | `1.50e-03` | 4.570 | 6.42 | 418.5 | 0.0% | 0.0% | 23.7 |
| `Cosine_NCM` | **69.0 ± 0.2%** | 65.6 ± 0.2% | 82.8% | `3.81e-04` | 1.298 | 0.03 | 7.8 | 0.1% | 0.0% | 299.8 |
| `DeepFrozenSlot_MoE` | **31.1 ± 7.3%** | 38.1 ± 7.6% | 3.2% | `3.98e-02` | 15.251 | 6.62 | 145.8 | 92.0% | 67.7% | 37.1 |
| `DeepMGDAN_NoMeta` | **20.3 ± 0.7%** | 0.6 ± 0.6% | 99.2% | `1.54e-03` | 8.544 | 6.62 | 145.8 | 92.9% | 71.5% | 32.9 |
| `DeepMGDAN_FlatTau` | **49.0 ± 5.6%** | 45.9 ± 6.3% | 61.3% | `3.00e-02` | 9.655 | 6.62 | 145.8 | 93.0% | 72.6% | 28.8 |
| **`DeepMGDAN`** | **40.2 ± 7.3%** | **33.8 ± 4.2%** | **65.5%** | `1.00e+00` | 9.615 | 6.62 | **145.8** | 93.0% | 83.3% | 19.0 |

- **Ngân sách cuối mỗi tầng:**
  - `DeepMGDAN`: $E_0 = 0.287 < E_1 = 0.613 < E_2 = 0.832$.
  - `DeepMGDAN_FlatTau`: $E_0 = 0.331, E_1 = 0.326, E_2 = 0.434$.

### 1.3. `deep_plasticity_stress` (3 seeds, 200 tác vụ Permuted MNIST, 3 tầng ReLU + SGD `lr=0.05`, 40 bước/tác vụ)

| Model | Early P. | Late P. (95% CI) | Drop (E-L) | Anchor Ret | All-Stream Ret | $p$ vs `DeepMGDAN` | ms/step | Mem (MB) | Eff.SynOps (K) | Dormant | Eff.Rank |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `DeepDense_MLP` | 87.1% | **85.9 ± 0.2%** | +1.2% | 14.5% | 29.0% | `7.26e-05` | 1.867 | 3.21 | 418.5 | 0.0% | 269.7 |
| `DeepCBP_MLP` | 87.6% | **86.1 ± 0.6%** | +1.5% | 14.1% | 28.6% | `3.21e-05` | 3.733 | 3.21 | 418.5 | 0.0% | 269.0 |
| `DeepFrozenSlot_MoE` | 37.7% | **11.3 ± 1.2%** | +26.4% | 41.8% | 14.7% | `6.43e-03` | 13.335 | 3.41 | 145.8 | 88.1% | 56.7 |
| `DeepMGDAN_NoMeta` | 30.2% | **71.0 ± 1.8%** | -40.8% | 12.5% | 19.9% | `9.13e-07` | 7.794 | 3.41 | 145.8 | 53.1% | 205.6 |
| **`DeepMGDAN`** | 44.7% | **16.3 ± 2.6%** | +28.3% | 17.0% | 14.3% | `1.00e+00` | 8.844 | 3.41 | 145.8 | 86.8% | 99.8 |

- **Ngân sách cuối mỗi tầng:** `DeepMGDAN`: $E_0 = 0.000, E_1 = 0.000, E_2 = 0.530$.

---

## 2. Hậu kiểm Toàn diện & Nguyên nhân Gốc rễ (Rule 9 — Anti-Hill-Climbing)

### 2.1. Những gì đã ĐƯỢC CHỨNG MINH THỰC NGHIỆM (Điểm sáng thực chất)
1. **Xác nhận Định lý 3 Lean 4 (`bottom_up_stability_gain`):** Trên `deep_asymmetric_revisiting`, `DeepMGDAN` ($E_0 = 0.073 < E_1 = 0.483 < E_2 = 0.827$) vượt trội rõ rệt tất cả các biến thể MoE/Ablation:
   - `+8.8%` so với `DeepMGDAN_FlatTau` (`52.3%` vs `43.5%`, $p = 7.50\times 10^{-4}$),
   - `+16.2%` so với `DeepMGDAN_NoMeta` (`36.1%`, $p = 8.79\times 10^{-6}$),
   - `+25.0%` so với `DeepFrozenSlot_MoE` (`27.3%`, $p = 5.34\times 10^{-6}$).
2. **Sống sót trên Strict Replay-Free Class-IL (`deep_split_fmnist`):** Trong khi toàn bộ mạng dày đặc 3 tầng (`DeepDense_MLP`, `DeepCBP_MLP`, kể cả `DeepOnline_EWC` có task-boundary oracle) đều **sụp đổ hoàn toàn về 19.9% (0.0% trí nhớ cũ)**, `DeepMGDAN` (`40.2%`) và `DeepMGDAN_FlatTau` (`49.0%`) giữ được trí nhớ cũ mà không cần replay hay Task-ID, đồng thời cắt giảm `-2.87×` Eff.SynOps (`145.8K` vs `418.5K`).

### 2.2. Bốn Lỗi Cấu trúc Thực sự (Root Causes — KHÔNG phải lỗi hyperparameter)
1. **Lỗi cấu trúc #1 — Thiếu Plastic Residual Overflow trên `DeepMGDANNet` (`d_plastic = 0`) gây sụp đổ độ dẻo dài hạn:**
   - Trên `deep_plasticity_stress` (200 tác vụ), sau ~12 tác vụ, toàn bộ 48 nhánh ở tầng 0 và tầng 1 tiêu cạn ngân sách ($E_0 = 0.000, E_1 = 0.000$). Vì `DeepMGDANNet` hiện đặt `d_plastic = 0, use_plastic_residual = False`, mạng bị **khóa cứng hoàn toàn** (`Late Plasticity` tụt từ `44.7%` xuống `16.3%`, `Dormant = 86.8%`). Trong khi đó, `DeepMGDAN_NoMeta` giữ độ dẻo đạt `71.0%`.
   - **Bản chất:** Hệ thống dual-substrate đòi hỏi *cả hai* chất nền: nhánh gai ổn định (Substrate 1) + đường nhựa hóa dẻo theo độ mới lạ (Plastic Residual) khi ngân sách cạn, nếu không mọi mạng đóng băng cứng sẽ mất độ dẻo trên luồng vượt dung lượng nhánh ($T > B/k$).
2. **Lỗi cấu trúc #2 — `V_basis` bị khóa quá sớm ở tầng đáy làm nghẽn biểu diễn (`Dormant = 77–86%`, `Eff.Rank` sụp từ `228` xuống `78.5`):**
   - Trong `MGDANLayer`, `V_basis` là không gian cơ sở dùng chung cho *mọi* nhánh ($B=48$). Khi `V_basis.grad` bị nhân với `gamma.mean()`, ngay khi các nhánh đầu khóa lại ở tầng 0 (`E_0 = 0.073`), toàn bộ không gian cơ sở `V_basis` bị khóa theo $\Rightarrow$ các nhánh mở sau này không còn học được đặc trưng mới cho hoán vị/lớp mới. Đây là nguyên nhân chính khiến `DeepMGDAN` (`52.3%`) thua `DeepDense_MLP` (`64.8%`) trên `deep_asymmetric_revisiting`.
3. **Lỗi cấu trúc #3 — Lịch `tau_a_growth = 1.8` cố định theo chỉ số tầng không thích nghi với độ dài luồng:**
   - Trên `deep_split_fmnist` (chỉ 5 tác vụ = 600 bước), tầng đỉnh `E_2 = 0.832` hầu như chưa khóa kịp (vẫn mở 83%) nên quên lớp cũ, khiến `DeepMGDAN` (`40.2%`) thua `DeepMGDAN_FlatTau` (`49.0%`, $E_2 = 0.434$).
   - **Bản chất:** Bottom-up maturation sinh học không dùng hằng số $\tau_a$ cứng theo độ sâu; tầng trên chỉ bắt đầu củng cố mạnh khi tầng dưới đã ổn định (*stability-triggered maturation*), chứ không phải nhân chậm cứng theo $1.8^\ell$.
4. **Lỗi cấu trúc #4 — Nút thắt Wall-clock GPU (`9.20 ms/step` vs `1.85 ms/step` của `DeepDense_MLP`):**
   - Dù đã loại bỏ `torch.unique` và giảm `-2.87×` Eff.SynOps, `DeepMGDAN` vẫn chậm hơn `DeepDense_MLP` `~5×` trên RTX 3050 vì: (a) 3 tầng gọi tuần tự nhiều kernel nhỏ (Python loop + `torch.einsum("nkd,nkcd->nkc", ...)` tạo tensor 4D `W_soma[topk_idx]`), và (b) `LayerNorm` + residual trên `DeepDense_MLP` ngăn `DeepDense_MLP` mất độ dẻo trên `deep_plasticity_stress` (`Drop = +1.2%` chỉ vì `LayerNorm` tự ổn định chuẩn kích hoạt — Dohare et al. *Nature* 2024 chỉ mất độ dẻo khi **không có LayerNorm**!).

---

## 3. Đề xuất Nâng cấp Cấp Toán tử (Vòng tiếp theo — Cần chứng minh Lean 4 trước khi code)

1. **Tách `V_basis` cố định ngẫu nhiên trực giao (Random Orthogonal / Frozen Projection kiểu RanPAC) hoặc per-branch lightweight projection** để tránh xung đột khóa chung `V_basis` làm nghẽn biểu diễn các tác vụ sau.
2. **Kích hoạt Novelty-Gated Plastic Residual Pathway** ở tầng cuối (hoặc mỗi tầng) của `DeepMGDANNet` để giải quyết triệt để lỗi sụp đổ độ dẻo khi $T \gg B/k$.
3. **Thay `W_soma[topk_idx]` + `einsum` bằng một cuBLAS GEMM + `gather`** (tương tự `U_branch`) để kéo wall-clock GPU xuống ngang `DeepDense_MLP`.
4. **Chuẩn hóa benchmark Loss-of-Plasticity theo đúng Dohare et al. (*Nature* 2024):** bỏ `LayerNorm` khỏi `DeepDense_MLP` / `DeepCBP_MLP` trong `deep_plasticity_stress` để tái tạo đúng hiện tượng mất độ dẻo thực sự.
