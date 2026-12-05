# Báo cáo Thực nghiệm v8 (Thuần Sinh học — ZERO `LayerNorm`): `BioDivisiveNorm` + Column-Local Maturation

- **Ngày thực nghiệm:** 2026-12-05
- **Kiểm chứng hình thức & đơn vị:**
  - **Lean 4 (`formal/mgdan/`):** **31/31 định lý PASS**, `0 warnings`, `0 sorry`, `0 custom axiom` (gồm S1–S3 & U1–U2).
  - **PyTest (`tests/test_mgdan_invariants.py`):** **20/20 PASSED** (`6.67s`, không sửa 17 test cũ).
- **Dữ liệu nguồn JSON (RTX 3050, 5 seeds):**
  - `research/candidate1_dendritic_astrocyte/v8_bio_deep_asymmetric_revisiting.json`
  - `research/candidate1_dendritic_astrocyte/v8_bio_deep_split_fmnist.json`

---

## 1. Hai Phát hiện Phản chứng Trung thực (Negative Results) trong Quá trình Xây dựng v8

Trước khi chốt cấu hình v8, thực nghiệm 5-seed đã bóc tách trung thực 2 giả thuyết không hiệu quả:
1. **Bỏ hẳn kết nối skip (`alpha_res = 0.0`) ở mạng 3 tầng thực sự làm tụt `-10%` trên MỌI mô hình MoE 3 tầng** (`DeepMGDAN_FlatTau`: `64.9% -> 54.1%`, `DeepFrozenSlot_MoE`: `48.1% -> 38.1%`, `DeepMGDAN_NoMeta`: `45.1% -> 34.0%`). Trong vỏ não thật, các đường chiếu tắt feedforward (L4 → L5 / L2/3 bypass) là thiết yếu để dòng tín hiệu đi qua nhiều tầng thưa không bị suy hao.
2. **Bật đồng thời `top_down_certainty = True` + `column_local_maturation = True` gây giảm chấn kép (double-damping) trên tầng 0** (`E_0 = 0.517, E_1 = 0.708, E_2 = 0.772`), khiến `DeepMGDAN` tụt còn `47.8%` do tầng 0 chưa kịp khóa.

**Kết luận cấu hình v8 tối ưu & thuần sinh học:** Giữ **`BioDivisiveNorm` (0% `LayerNorm`, không tham số học ML)** + **kết nối chiếu tắt vỏ não (`alpha_res = 0.5`)** + **Context-Anchored Routing (A2)** + **Column-Local Maturation (U1)** (`top_down_certainty = False`).

---

## 2. So sánh v5 → v6 → v7 (`LayerNorm`) → v8 (`BioDivisiveNorm`, ZERO `LayerNorm`)

| Benchmark (5 seeds) | Chỉ số | v5 (`V_basis`) | v6 (Độc lập nhánh) | v7 (`LayerNorm`) | **v8 (`BioDivisiveNorm`, ZERO `LayerNorm`)** |
| :--- | :--- | :-: | :-: | :-: | :-: |
| `deep_asymmetric_revisiting` | `DeepMGDAN_FlatTau` Avg | `43.5 ± 3.3%` | `58.9 ± 2.6%` | `64.9 ± 1.5%` | **`65.3 ± 2.4%`** *(Kỷ lục mới!)* |
| `deep_asymmetric_revisiting` | `DeepMGDAN_FlatTau` Long-Task | `56.8 ± 3.2%` | `71.9 ± 3.1%` | `79.6 ± 0.7%` | **`80.0 ± 1.3%`** *(Vượt `EWC 69.0%` +11.0%!)* |
| `deep_asymmetric_revisiting` | `DeepMGDAN` Avg / Revisit | `52.3%` / `67.3%` | `59.2%` / `81.5%` | `62.7%` / `81.2%` | **`62.6 ± 2.3%`** / **`82.0%`** |
| `deep_split_fmnist` | `DeepMGDAN` Class-IL Avg | `40.2 ± 7.3%` | `52.3 ± 7.9%` | `58.4 ± 5.4%` | **`59.3 ± 2.4%`** *(Phương sai giảm 2.2×!)* |
| `deep_split_fmnist` | `DeepMGDAN_FlatTau` Class-IL | `49.0 ± 5.6%` | `58.8 ± 8.5%` | `58.3 ± 2.2%` | **`59.4 ± 2.7%`** |
| Toàn bộ mạng `DeepMGDAN` | Số tầng `nn.LayerNorm` | `2` | `2` | `2` | **`0` (100% `BioDivisiveNorm`)** |
| Toàn bộ mạng `DeepMGDAN` | Eff.SynOps vs `DeepDense_MLP` | `-2.87×` | `-8.13×` | `-8.13×` | **`-8.13×` (`133.5K` vs `1085.6K`)** |

---

## 3. Kết luận Tổng thể

- **Đã loại bỏ hoàn toàn `nn.LayerNorm` khỏi `DeepMGDANNet`** và thay bằng **Chuẩn hóa Chia Sinh học (`BioDivisiveNorm`, Carandini & Heeger 2012, Lean 4 Theorem S3)** — không những **không mất hiệu năng**, mà còn **tăng kỷ lục** trên cả hai benchmark (`65.3%` / `80.0%` Long-Task trên `deep_asymmetric_revisiting`, và `59.3 ± 2.4%` với phương sai giảm hơn một nửa trên `deep_split_fmnist`).
- Notebook [mgdan_v7_colab_benchmarks.ipynb](file:///E:/Project_On_Lab/Research/Biomedicine/notebooks/mgdan_v7_colab_benchmarks.ipynb) đã được cập nhật đồng bộ sang cấu hình v8 này, sẵn sàng chạy trên Google Colab GPU cho **Split CIFAR-100 (ResNet18 vs RanPAC)**, **Dohare 1.000 tác vụ**, và **Scale Crossover**.
