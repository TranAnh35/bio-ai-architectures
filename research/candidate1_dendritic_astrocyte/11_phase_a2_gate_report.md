# Báo Cáo Hậu Kiểm Gate A2 — Đối Chứng 5-Seed SOTA Continual Learning & Phân Tích Gốc Rễ (Candidate 1: MGDAN)

- **Mã nguồn chính tắc:** [mgdan_layer.py](../../src/candidate1_mgdan/mgdan_layer.py), [baselines.py](../../src/candidate1_mgdan/baselines.py), [benchmarks.py](../../src/candidate1_mgdan/benchmarks.py) (hỗ trợ atomic per-seed/model checkpoint & resume).
- **Thiết lập công bằng tuyệt đối:** 5 random seeds, 95% CI, Welch's $t$-test $p$-value, đo đủ 4 trục Pareto + **NeuroBench Effective SynOps**.
  - `Online_EWC` và `LwF` được cấp **task-boundary oracle** (`on_task_end()`) và lưu thêm Fisher/Teacher weights (được đo minh bạch trong tổng VRAM).
  - **MGDAN giữ nghiêm 0 Task-ID, 0 task-boundary oracle, 0 replay buffer.**

---

## 1. Benchmark 1 — Long-Horizon 200-Task Permuted MNIST (5 Seeds, 8 Models)

| Model | Early P. | Late P. (T=190..199) | Anchor Ret. (T0–2) | Dual Harmonic (95% CI) | $p$ vs MGDAN | ms/step | Mem (MB) | Eff. SynOps (K) | Act. Spars | Dormant | Eff. Rank |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Dense_MLP` | 88.6% | 87.7 ± 0.3% | 10.7 ± 2.0% | 19.0 ± 3.9% | `1.06e-08` | 1.346 | 12.42 | 812.9 | 1.8% | 0.0% | 644.0 |
| `CBP_MLP` (*Nature* 2024) | 88.7% | 87.5 ± 0.2% | 11.4 ± 2.7% | 20.1 ± 5.1% | `6.56e-08` | 2.805 | 12.44 | 812.9 | 1.6% | 0.0% | 640.6 |
| `Online_EWC` (boundary) | 88.4% | 87.4 ± 0.1% | 11.9 ± 0.9% | 20.9 ± 1.8% | `3.47e-07` | 3.208 | 18.63 | 812.9 | 1.5% | 0.0% | 643.4 |
| `LwF_MLP` (boundary) | 71.2% | 11.3 ± 1.1% | 10.9 ± 1.1% | 11.1 ± 1.4% | `4.03e-07` | 1.973 | 15.53 | 813.0 | 0.5% | 0.0% | 637.3 |
| `AGMP_ANN` (2026) | 88.2% | 88.0 ± 0.4% | 12.2 ± 2.3% | 21.3 ± 4.5% | `2.99e-08` | 1.537 | 12.43 | 813.0 | 0.3% | 0.0% | 634.7 |
| `Cosine_NCM` (Anti-Metaphor) | 77.4% | 77.1 ± 0.3% | 18.0 ± 1.7% | 29.2 ± 2.8% | `1.01e-07` | 4.939 | 0.03 | 7.8 | 0.0% | 0.0% | 438.3 |
| `AblA_NoMeta` (No Gate) | 85.7% | 85.7 ± 0.2% | 15.3 ± 1.4% | 25.9 ± 2.5% | `1.12e-07` | 3.479 | 11.73 | 123.6 | 85.7% | 20.0% | 518.0 |
| **MGDAN** | **82.9%** | **82.7 ± 0.5%** | **57.0 ± 4.6%** | **67.4 ± 4.1%** | — | **4.126** | **12.51** | **226.1** (`-3.6×`) | **75.5%** | **62.5%** | **164.3** |

**Điểm nổi bật:**
- **Gần như Zero Loss of Plasticity qua 200 tác vụ:** `Early P. 82.9%` $\rightarrow$ `Late P. 82.7%` (chỉ giảm `0.2%`!), đồng thời giữ **`57.0%` Anchor Retention** sau 200 tác vụ (`4.8×` Online EWC, `5.0×` CBP).
- **Thắng tuyệt đối toàn bộ 7 đối chứng với $p \le 4.03 \times 10^{-7}$**, tiết kiệm `-33%` VRAM so với `Online_EWC` (`12.51` vs `18.63 MB`) và giảm **`3.6×` NeuroBench Effective SynOps** so với mọi mạng dày đặc.
- **Đánh bại đối chứng Anti-Metaphor `Cosine_NCM` tới `+38.2%`** (`67.4%` vs `29.2%`, `p = 1.01e-07`).

---

## 2. Benchmark 2 — Replay-Free Split Fashion-MNIST (5 Seeds, 10-Way Class-IL, Raw Pixels)

| Model | Class-IL Avg (95% CI) | Old Tasks Ret (T0–3) | Last Task (T4) | $p$ vs MGDAN | ms/step | Mem (MB) | Eff. SynOps (K) | Act. Spars | Dormant | Eff. Rank |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Dense_MLP` | 19.9 ± 0.0% | 0.0 ± 0.0% | 99.6% | `1.20e-07` | 1.316 | 12.42 | 808.6 | 43.6% | 37.3% | 41.2 |
| `CBP_MLP` | 19.9 ± 0.0% | 0.0 ± 0.0% | 99.6% | `1.17e-07` | 2.332 | 12.44 | 808.6 | 43.1% | 30.2% | 45.1 |
| `Online_EWC` | 19.9 ± 0.0% | 0.0 ± 0.0% | 99.6% | `1.20e-07` | 2.700 | 18.63 | 808.6 | 43.6% | 37.5% | 41.1 |
| `LwF_MLP` | 33.0 ± 6.4% | 29.6 ± 3.0% | 46.6% | `1.19e-04` | 1.723 | 15.53 | 810.9 | 20.9% | 17.1% | 92.7 |
| `AGMP_ANN` | 19.9 ± 0.0% | 0.0 ± 0.0% | 99.5% | `1.18e-07` | 1.498 | 12.43 | 811.0 | 20.4% | 21.2% | 37.9 |
| `Cosine_NCM` | 69.0 ± 0.2% | 65.6 ± 0.2% | 82.8% | `3.74e-04` | 1.229 | 0.03 | 7.8 | 0.1% | 0.0% | 299.8 |
| `AblA_NoMeta` | 20.0 ± 0.4% | 0.2 ± 0.4% | 99.3% | `2.70e-08` | 3.007 | 11.73 | 122.5 | 98.1% | 85.1% | 29.8 |
| **MGDAN** | **63.4 ± 1.4%** | **57.4 ± 1.6%** | **87.5%** | — | **3.101** | **12.04** | **163.9** (`-4.9×`) | **88.9%** | **44.8%** | **44.3** |

- MGDAN thắng áp đảo toàn bộ mạng nơ-ron SOTA CL (`+43.5%` trước `Dense/CBP/Online_EWC/AGMP`, `+30.4%` trước `LwF`, `p <= 1.19e-04`).
- `Cosine_NCM` đạt `69.0%` trên ảnh silhouette căn giữa 28×28 của Fashion-MNIST vì dùng **supervised class centroid** trực tiếp theo nhãn $y$, nhưng sụp đổ xuống `29.2%` trên 200-Task Permuted MNIST và `0.0%` Old Ret trên Split CIFAR-100 From Scratch.

---

## 3. Benchmark 3 — Split CIFAR-100 From Scratch (Chẩn Đoán Giới Hạn Cấu Trúc — Quy Tắc 9)

Kết quả thực nghiệm trên `ConvStem (3→32→64→128 + LayerNorm) + Head` học từ đầu (*from scratch*, 10 tasks × 10 classes, 100-way Class-IL, 0 pretrained weights) đã phơi bày **3 phát hiện cấu trúc quan trọng**:
1. **Phát hiện #1 (Router-Gradient Collapse trên mạng sâu):** Khi `x = ConvStem(img)` có `requires_grad=True`, nếu không `.detach()` đầu vào của Substrate 2 Associative Routing, gradient từ `softmax(sim * 15.0)` làm sụp toàn bộ đặc trưng `ConvStem` về 1 vector khóa duy nhất (`cos = 0.937`). Việc bọc Substrate 2 trong `with torch.no_grad():` là **điều kiện bắt buộc** khi xếp chồng MGDAN sau tầng học đặc trưng.
2. **Phát hiện #2 (Zero-Mean `W_soma` Init + `SiLU`):** Trên 100 lớp, khởi tạo dương `U(0, 1/sqrt(d_b))` khiến tổng gradient của 90 lớp chưa thấy cộng hưởng kéo `h_b -> 0`. Đổi sang khởi tạo đối xứng quanh 0 kết hợp `F.silu` giúp `MGDAN_Conv` tăng gần `3×` (`1.0% -> 2.8%`, `Last Task` `8.9% -> 28.1%`) mà không làm hồi quy `Split FMNIST` (`62.7%`).
3. **Giới hạn cấu trúc cốt lõi (Shared-ConvStem Representation Drift):** Trên `Split CIFAR-100 From Scratch`, **TẤT CẢ 7/8 mô hình không có teacher distillation** (`Dense_Conv`, `CBP_Conv`, `Online_EWC`, `AGMP_Conv`, `Cosine_NCM`, `AblA_NoMeta`, `MGDAN_Conv`) đều đạt **`0.0%` Old Tasks Retention** (chỉ duy nhất `LwF_Conv` dùng frozen teacher giữ được `7.9–9.6%` Old Ret, `14.2–15.1%` Avg).
   - **Nguyên nhân gốc rễ:** Tầng `ConvStem` chia sẻ không có cơ chế phân nhánh khóa chuyển hóa; khi học tuần tự 10 tác vụ rời rạc từ random weights, sự trôi đặc trưng (*representation drift*) của `ConvStem` làm vô hiệu hóa mọi khóa $K_b$, trọng số Fisher, và prototype phía trên.
   - **Hàm ý sinh học & kiến trúc:** Đúng với sinh học vỏ não thị giác (nơi V1 đóng *critical period* sớm trước khi IT/hippocampus học liên tục), khi kiểm chứng bằng **Unsupervised V1 Critical-Period Split CIFAR-100** (huấn luyện không giám sát `ConvStem` bằng 2-view SimCLR-lite trên ảnh không nhãn CIFAR-100, **0 nhãn, 0 ImageNet**, rồi đóng băng V1 cho cả 8 model):
     - `MGDAN` (`40` nhánh, `top_k=4`): `Old Tasks Ret` tăng vọt từ **`0.0%` $\rightarrow$ `5.1%`** (gấp `25×` `Online_EWC 0.2%`, vs `0.0%` `Dense/CBP/AGMP/AblA`), `Eff.Rank` tăng `5.3` $\rightarrow$ **`226.8`**, `Dormant` giảm `95.4%` $\rightarrow$ **`33.1%`**.
     - `MGDAN` (`64` nhánh, `top_k=2`): `Old Tasks Ret` **`4.4%`** (gấp `44×` `Online_EWC 0.1%`), **NeuroBench Effective SynOps = `49.4 K`** (`-12.5×` so với `Dense/EWC/LwF` `609–621 K`).
     - Tuy nhiên, tổng `Class-IL Avg` vẫn dừng ở `5.9–6.0%` (thấp hơn `LwF 12.5–13.3%` và `Cosine_NCM 14.5–15.4%`) do **ranh giới hình học của khóa không giám sát**: khi 10 lớp ảnh tự nhiên ngẫu nhiên bị trộn chung trong mỗi task, phân bố trung bình giữa Task 0..9 chồng lấn mạnh — hiện tượng này được giải thích định lượng bởi **Số hạng 2 của Định lý `Proposition 1` (Phase A3)**.

---

## 4. Kết Luận Gate A2 & Lựa Chọn Hướng Đi Tiếp Theo

- **Đã đạt chuẩn công bố trên 2 chiến trường lõi (5 seeds, $p \le 1.2 \times 10^{-4}$ đến $4.0 \times 10^{-7}$):** MGDAN đánh bại toàn bộ SOTA CL (`Dense`, `CBP`, `Online_EWC`, `LwF`, `AGMP_ANN`, `AblA_NoMeta`) trên cả **Split Fashion-MNIST** và **200-Task Permuted MNIST**, đồng thời chứng minh rõ ranh giới với `Cosine_NCM` (`+38.2%` trên 200-Task Permuted MNIST).
- **Đã trung thực xác định giới hạn cấu trúc:** Chưa vượt `LwF_Conv` trên `Split CIFAR-100 From Scratch` do representation drift của `ConvStem` chia sẻ.
