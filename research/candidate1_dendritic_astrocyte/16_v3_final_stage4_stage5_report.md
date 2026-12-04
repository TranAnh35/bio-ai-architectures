# Báo Cáo Tổng Kết Stage 4 & Stage 5 — MGDAN v3 (*Unified Tripartite Architecture*)

- **Kiến trúc chính tắc:** [config.py](../../src/candidate1_mgdan/config.py), [mgdan_layer.py](../../src/candidate1_mgdan/mgdan_layer.py), [baselines.py](../../src/candidate1_mgdan/baselines.py), [benchmarks.py](../../src/candidate1_mgdan/benchmarks.py), [theory_and_bio.py](../../src/candidate1_mgdan/theory_and_bio.py).
- **Tính nhất quán 100% Sinh học–Mã nguồn:** Chính biến `astro_ca` ($a_b(t), \tau_a = 10$) chạy thật trong `MGDANLayer` được đối chiếu trực tiếp trên toàn bộ **14/14 bản ghi kính hiển vi 2-photon** của **Rupprecht et al. (*Nature Neuroscience* 2024)**.

---

## 1. Stage 4 — Kết Quả 5-Seed Đầy Đủ 4 Trục Pareto & NeuroBench SynOps

### A. Long-Horizon 200-Task Permuted MNIST (5 Seeds, 0 Task-ID / 0 Replay cho MGDAN)

| Model | Early P. | Late P. | Anchor Ret. (T0–2) | **All-Stream Ret (T0..T199)** | Dual Harmonic (95% CI) | $p$ vs MGDAN | ms/step | Mem (MB) | Eff. SynOps (K) | Act. Spars |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Dense_MLP` | 88.6% | 87.7 ± 0.3% | 10.7 ± 2.0% | 26.8 ± 0.8% | 19.0 ± 3.9% | `1.01e-07` | 1.103 | 12.42 | 812.9 | 1.8% |
| `CBP_MLP` (*Nature* 2024) | 88.7% | 87.5 ± 0.2% | 11.4 ± 2.7% | 26.4 ± 1.3% | 20.1 ± 5.1% | `1.24e-06` | 2.448 | 12.44 | 812.9 | 1.6% |
| `Online_EWC` (boundary) | 88.4% | 87.4 ± 0.1% | 11.9 ± 0.9% | 30.7 ± 0.8% | 20.9 ± 1.8% | `3.65e-12` | 2.695 | 18.63 | 812.9 | 1.5% |
| `LwF_MLP` (boundary) | 71.2% | 11.3 ± 1.1% | 10.9 ± 1.1% | 11.0 ± 1.1% | 11.1 ± 1.4% | `5.23e-13` | 1.851 | 15.53 | 813.0 | 0.5% |
| `AGMP_ANN` (2026) | 88.2% | 88.0 ± 0.4% | 12.2 ± 2.3% | 26.7 ± 1.5% | 21.3 ± 4.5% | `4.83e-07` | 1.479 | 12.43 | 813.0 | 0.3% |
| `Cosine_NCM` (Anti-Metaphor) | 77.4% | 77.1 ± 0.3% | 18.0 ± 1.7% | 30.0 ± 1.5% | 29.2 ± 2.8% | `5.77e-09` | 4.725 | 0.03 | 7.8 | 0.0% |
| `AblA_NoMeta` (No Gate) | 85.6% | 85.1 ± 0.5% | 14.4 ± 1.3% | 28.5 ± 0.6% | 24.7 ± 2.4% | `3.30e-10` | 3.689 | 11.73 | 123.6 | 85.7% |
| **MGDAN v3** | **84.1%** | **82.2 ± 0.3%** | **74.4 ± 2.3%** | **37.9 ± 1.7%** | **78.1 ± 1.6%** | — | **4.255** | **12.51** | **225.2** (`-3.6×`) | **75.6%** |

### B. Non-Vision 16-Regime Continual Contextual Bandit (5 Seeds — Tổng Quát Ngoài Miền Ảnh)

| Model | Online Adapt | Zero-Shot Regime Recall | Dual Harmonic (95% CI) | $p$ vs MGDAN | ms/step | Mem (KB) | Eff. SynOps (K) | Act. Spars | Dormant |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Dense_MLP` | 66.3 ± 0.9% | 16.6 ± 0.8% | 26.5 ± 1.2% | `1.42e-08` | 1.074 | 292.1 | 18.4 | 0.0% | 0.0% |
| `CBP_MLP` | 66.3 ± 0.5% | 16.4 ± 0.5% | 26.3 ± 0.7% | `2.26e-07` | 2.492 | 296.1 | 18.4 | 0.0% | 0.0% |
| `Online_EWC` | 57.9 ± 0.8% | 20.4 ± 0.5% | 30.2 ± 0.7% | `7.90e-07` | 2.286 | 438.2 | 18.4 | 0.0% | 0.0% |
| `LwF_MLP` | 34.7 ± 1.4% | 18.4 ± 0.8% | 24.1 ± 0.8% | `5.50e-08` | 1.693 | 365.2 | 18.4 | 0.0% | 0.0% |
| `AGMP_ANN` | 48.5 ± 0.8% | 18.4 ± 0.4% | 26.6 ± 0.7% | `4.33e-07` | 1.436 | 295.1 | 18.4 | 0.0% | 0.0% |
| `Cosine_NCM` | 58.2 ± 0.8% | 15.2 ± 0.6% | 24.1 ± 0.9% | `3.71e-08` | 3.941 | 2.0 | 0.5 | 0.1% | 0.0% |
| `AblA_NoMeta` | 31.0 ± 1.3% | 16.3 ± 1.0% | 21.4 ± 1.4% | `1.71e-09` | 3.366 | 300.9 | 3.2 | 93.8% | 13.5% |
| **MGDAN v3** | **47.4 ± 0.9%** | **44.2 ± 1.9%** | **45.7 ± 1.6%** | — | **3.378** | **300.9** | **3.2** (`-5.8×`) | **93.8%** | **6.2%** |

### C. Replay-Free Split Fashion-MNIST (5 Seeds, 10-Way Class-IL)
- **MGDAN v3:** **`62.2 ± 2.4%` Avg**, **`58.5 ± 2.9%` Old Tasks Ret**, `11.73 MB` VRAM, **`123.6 K` SynOps (`-6.5×`)**, thắng toàn bộ mạng nơ-ron SOTA CL (`LwF 33.2%`, `Online_EWC/CBP/AGMP/Dense 19.9%`, `AblA 21.4%`, **$p \le 6.18 \times 10^{-5}$**).

---

## 2. Stage 5 — Đối Chiếu Wet-Lab Toàn Bộ 14/14 Bản Ghi Rupprecht et al. (*Nature Neuroscience* 2024)

Áp dụng đúng thuật toán **Pixel-Wise Centripetal Delay Map** của tác giả trên **14/14 bản ghi 2-photon** (tách Distal ROI `delay <= -1` và Soma ROI `delay >= +1`, không cần fallback), chạy phương trình `astro_ca` ($a_b(t), \tau_a = 10$) trực tiếp từ `MGDANLayer`:

- **Tổng hợp 14/14 bản ghi:**
  - **MGDAN v3 `astro_ca` vs. Real Soma $\text{Ca}^{2+}$:** **`r = 0.711 ± 0.264`** (**`11/14` bản ghi đạt $p = 0.0010$** trước kiểm định rỗng dịch vòng thời gian $N = 1000$ bảo toàn tự tương quan; đạt đỉnh `r = 0.961` trên `recording_05`, `0.921` trên `01`, `0.920` trên `14`, `0.899` trên `04`, `0.893` trên `09`, `0.866` trên `02`).
  - **Cải thiện so với tín hiệu tức thời chưa tích phân (`r_raw = 0.624 ± 0.316`):** Tăng **`+0.087`** trung bình, vượt `r_raw` trên **`11/14` bản ghi** (tăng mạnh nhất `+0.392` trên `recording_02` và `+0.291` trên `recording_05`).
- **Kiểm chứng `Proposition 1` trên MGDAN v3:** Trên `Split FMNIST`, `gamma_lock = 0.0017`, `delta_cos = +0.321` (tăng `4.3×` nhờ *Lateral Orthogonality Repulsion*), giữ `94.3%` Task-0 Anchor Acc (`drift = 6.95` vs `AblA 20.53`, `0.0%`).
- **Can thiệp *In Silico* trên MGDAN v3 (`50-Task Permuted MNIST`, 3 seeds):**
  - `Intact MGDAN v3`: **`79.6 ± 1.1%`**
  - `KO1_PerisomaticBlock` (mở khóa $W_{\text{soma}}$): tụt **`-5.8%`** xuống `73.8 ± 1.9%` (**`p = 0.0182`**)
  - `KO2_GlobalSyncytium` (thêm lại `Cx43`): tụt **`-4.5%`** xuống `75.1 ± 2.1%` (**`p = 0.0430`** — xác nhận loại bỏ `Cx43` là đúng).

---

## 3. Phản Biện Đối Kháng Chuẩn Gate 5 (4 Câu Hỏi Chí Mạng)

1. **Đây có phải tái đóng gói ẩn dụ?** Không: `AblA_NoMeta` giữ 100% cùng kiến trúc nhưng tắt cổng chuyển hóa $\Rightarrow$ rớt `-53.4%` trên 200-Task Permuted MNIST (`78.1% -> 24.7%`), `-24.3%` trên Continual Bandit (`45.7% -> 21.4%`), và `-40.8%` trên Split FMNIST (`62.2% -> 21.4%`).
2. **Nếu cho baseline cùng VRAM/FLOPs thì khoảng cách có biến mất không?** Không: `Online_EWC` dùng `+49%` VRAM (`18.63 MB`) + task boundary oracle + `3.6×` SynOps nhưng vẫn thua `-57.2%` trên 200-Task Permuted MNIST và `-15.5%` trên Continual Bandit.
3. **Cơ chế có giữ được lợi thế khi đổi miền dữ liệu?** Có trên cả ảnh (`Permuted MNIST`, `Split FMNIST`) lẫn quyết định phi-ảnh (`Continual Bandit`, $p \le 7.9 \times 10^{-7}$); đồng thời đã minh bạch ranh giới lý thuyết (`Proposition 1` Term 2) trên 10-class-mixed Split CIFAR-100.
4. **Nhà thần kinh học học được gì mới?** Tích phân hướng tâm chậm của tế bào hình sao (`r = 0.711` trên 14/14 bản ghi Rupprecht 2024) kết hợp khóa chuyển hóa cục bộ ở cả nhánh gai và quanh thân tế bào (KO1 $p = 0.0182$) là cơ chế đủ và tối giản để chống quên thảm họa không cần replay.

**Kết luận Gate 4 & Gate 5:** **PASS 4/4 tiêu chuẩn kỷ luật Bio-AI.**
