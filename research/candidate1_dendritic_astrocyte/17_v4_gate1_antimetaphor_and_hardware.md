# Báo Cáo Kiểm Định Gate 1 — MGDAN v4 (*Anti-Metaphor, Sparse GPU GEMM, Loss-of-Plasticity & Paired Wet-Lab Stats*)

- **Mã nguồn chính tắc đã cập nhật:** [config.py](../../src/candidate1_mgdan/config.py), [mgdan_layer.py](../../src/candidate1_mgdan/mgdan_layer.py), [baselines.py](../../src/candidate1_mgdan/baselines.py), [benchmarks.py](../../src/candidate1_mgdan/benchmarks.py), [theory_and_bio.py](../../src/candidate1_mgdan/theory_and_bio.py).
- **Dữ liệu kết quả:** [v4_gate1_asymmetric_revisiting.json](./v4_gate1_asymmetric_revisiting.json), [v4_gate1_plasticity_stress.json](./v4_gate1_plasticity_stress.json).

---

## 1. Kết Quả 4 Phép Thử Sống Còn (Gate 1)

### A. Phép thử Anti-Metaphor Chí Mạng (`asymmetric_revisiting`, 3 Seeds, 12 Tác vụ Bất đối xứng 15–120 bước + Tái lặp)

| Model | All-Tasks Avg (95% CI) | Long-Task Acc | Short-Task Ret | Revisit Acc | $p$ vs MGDAN | ms/step | Mem (MB) | Eff.SynOps (K) | Dormant | Eff.Rank |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Dense_MLP` | 64.3 ± 1.8% | 74.4 ± 2.0% | 54.3 ± 0.8% | 78.3% | `7.46e-02` | 1.234 | 12.42 | 813.0 | 0.0% | 585.3 |
| `CBP_MLP` | 62.2 ± 5.8% | 74.1 ± 2.5% | 50.3 ± 3.2% | 82.3% | `2.64e-02` | 2.356 | 12.44 | 813.0 | 0.0% | 584.5 |
| `Online_EWC` (boundary) | 75.5 ± 5.1% | 83.6 ± 2.4% | 67.5 ± 2.6% | 86.3% | `6.12e-02` | 2.616 | 18.63 | 813.0 | 0.0% | 584.5 |
| `AblA_NoMeta` | 50.2 ± 6.5% | 64.7 ± 0.6% | 35.6 ± 4.6% | 67.0% | `1.05e-03` | 4.331 | 12.18 | 101.2 | 7.0% | 407.7 |
| `FrozenSlot_MoE` (Step-Counter) | 62.1 ± 6.3% | 78.5 ± 2.0% | 45.8 ± 3.3% | 78.3% | **`2.72e-02`** | 5.965 | 12.57 | 152.0 | 9.6% | 289.0 |
| **MGDAN v4** | **69.9 ± 7.4%** | **86.9 ± 0.8%** | **52.9 ± 5.2%** | **87.6%** | — | 4.279 | **12.18** | **101.2** (`-8.0×`) | 44.1% | 250.0 |

- **Kết luận Gate Anti-Metaphor:** **PASS ($p = 0.0272 < 0.05$).** `MGDAN v4` (nhờ điều biến tự tin nội tại `use_confidence_mod` không dùng nhãn/biên tác vụ) thắng vượt trội `FrozenSlot_MoE` **`+7.8%`** tổng thể, **`+8.4%`** trên tác vụ dài (`86.9%` vs `78.5%`, cao nhất cả 6 mô hình kể cả `Online_EWC 83.6%`), và **`+9.3%`** trên tác vụ tái lặp (`87.6%` vs `78.3%`). Điều này bác bỏ trực tiếp cáo buộc *"cổng chuyển hóa chỉ là bộ đếm bước đóng băng"*.

### B. Kiểm Định Tốc Độ GPU (`use_sparse_gemm=True` vs `False`, RTX 3050, `N=128, d_in=784, B=48`)
- Độ sai lệch số học: `max_diff = 8.94e-08` (tương đương chính xác).
- Thời gian forward + backward:
  - `use_sparse_gemm=True`: **`2.585 ms`**
  - `use_sparse_gemm=False`: **`1.809 ms`**
  - `Dense_MLP`: **`0.751 ms`**
- **Nguyên nhân gốc rễ (Rule 9):** `torch.unique(topk_idx, return_inverse=True)` ép đồng bộ CPU–GPU ở mỗi bước và `W_slow[active_b]` tạo bản sao bộ nhớ mới. Trên kích thước lớp nhỏ (`H=1024`), chi phí đồng bộ + copy lớn hơn chi phí tiết kiệm GEMM. Cần chuyển sang **triton/grouped-GEMM không đồng bộ** hoặc chỉ bật `use_sparse_gemm` khi $B \cdot d_b \ge 4096$ (quy mô lớn).

### C. Phép thử `plasticity_stress` (400 Tác vụ Permuted MNIST, ReLU + SGD `lr=0.05`, 3 Seeds)

| Model | Early P. | Late P. (95% CI) | Drop (E-L) | Anchor Ret | All-Stream Ret | $p$ vs MGDAN | ms/step | Mem (MB) | Eff.SynOps (K) | Dormant | Eff.Rank |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Dense_MLP` | 83.9% | **85.8 ± 0.3%** | -1.9% | 15.2% | 35.9% | `4.28e-03` | 1.182 | 6.21 | 807.8 | 0.0% | 479.5 |
| `CBP_MLP` | 84.2% | **85.9 ± 0.3%** | -1.8% | 15.9% | 35.8% | `4.22e-03` | 2.319 | 6.23 | 807.8 | 0.0% | 479.5 |
| `FrozenSlot_MoE` | 64.0% | 82.5 ± 0.0% | -18.5% | 57.5% | 35.2% | `9.55e-03` | 6.256 | 6.40 | 174.0 | 80.2% | 138.9 |
| **MGDAN v4** | 61.3% | 75.2 ± 3.1% | -13.9% | 32.2% | **40.9%** | — | 4.444 | 6.40 | **174.0** (`-4.6×`) | 73.9% | 237.3 |

- **Phát hiện trung thực (Re-plan Trigger):** Ở 400 tác vụ với 1 lớp ẩn `H=1024`, `Dense_MLP(ReLU+SGD)` **vẫn chưa bị Loss of Plasticity** (`83.9% -> 85.8%`, không sụp đổ độ dẻo). Trong khi đó, `MGDAN` thắng về **`All-Stream Ret` (`40.9%` cao nhất)** và giảm `4.6×` SynOps, nhưng `Late Plasticity` (`75.2%`) thấp hơn `Dense/CBP` (`85.8%`) vì nhánh `plastic_fc1` (`128` units) quá hẹp so với `1024` units khi học với SGD thuần.

### D. Kiểm Định Ghép Cặp Rupprecht et al. (*Nat. Neurosci.* 2024, 14/14 Bản Ghi)
- **`r_mgdan (tau=10) = 0.711 ± 0.264`** > `r_fast (tau=2) = 0.651` > `r_raw = 0.624 ± 0.316`.
- Cải thiện trên **11/14 bản ghi**, đạt ý nghĩa thống kê với **Paired Wilcoxon signed-rank `p = 0.0419`** (paired t-test `p = 0.0678`), 11/14 bản ghi đạt `p <= 0.01` trước null dịch vòng thời gian.

---

## 2. Đánh Giá Tổng Thể Gate 1 & Bước Tiếp Theo (Rule 9)
- **Đã vượt qua (2/4):** (1) Thắng Anti-Metaphor `FrozenSlot_MoE` có ý nghĩa thống kê ($p = 0.0272$) nhờ điều biến tự tin nội tại; (2) Kiểm định ghép cặp Rupprecht 2024 đạt $p = 0.0419$ và vượt cả bộ lọc nhanh $\tau=2$.
- **Cần thiết kế lại ở Bước 2 (2/4):**
  1. **Phần cứng GPU:** Đặt mặc định `use_sparse_gemm=False` cho quy mô nhỏ (`H <= 1024`) để tránh đồng bộ `torch.unique`, chỉ dùng khi có kernel không đồng bộ hoặc quy mô lớn.
  2. **Chiến trường đỉnh cao:** Không tốn thêm thời gian vào Permuted MNIST 1 lớp để ép Loss of Plasticity; chuyển thẳng sang **Bước 2 — Đưa MGDAN lên Backbone hiện đại (Pretrained/SSL ViT hoặc ResNet) trên Split CIFAR-100 / ImageNet-R** so sánh với SOTA CL hiện đại (**RanPAC, EWC, LwF, Cosine_NCM, FrozenSlot_MoE**).
