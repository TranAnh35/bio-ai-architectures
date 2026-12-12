# Stage 3, 4 & 5 — Anti-Metaphor Ablation, Pareto Matrix & Biological Prediction

- **Tên kiến trúc:** `<Điền tên>`
- **Chiến trường Benchmark mục tiêu:** `<vd: Continual ImageNet 5000 tasks / psMNIST / Super-dim ICL / ARC-AGI / NeuroBench>`

## 1. Thiết kế Anti-Metaphor Ablation (Ngang Tham số & Ngang FLOPs)
| Biến thể mô hình | Thành phần sinh học bị tước bỏ | Thay thế bằng toán tử ML chuẩn | Mục đích kiểm chứng |
| :--- | :--- | :--- | :--- |
| **Full Bio-AI (Đề xuất)** | Không | — | Mô hình đầy đủ |
| **Ablation A (Anti-Metaphor 1)** | `<vd: Trường Ephaptic>` | `<vd: Global Average Pooling>` | Chứng minh động lực học trường thực sự có ích |
| **Ablation B (Anti-Metaphor 2)** | `<vd: Cổng chuyển hóa>` | `<vd: L2 / Shrink-and-Perturb>` | Chứng minh gating theo nợ năng lượng vượt regularization chuẩn |
| **Dense Baseline** | Toàn bộ cấu trúc mới | `<vd: MLP / Transformer ngang params>` | Baseline chuẩn công nghiệp |

## 2. Bảng Báo cáo Đường biên Pareto (Bắt buộc đủ 4 trục)
| Mô hình | Task Metric (Mean ± Std, $\ge 3$ seeds) | Wall-clock GPU (ms/step) | Tổng VRAM (Weights + Aux) | FLOPs / Sparsity / Energy | Chẩn đoán (Dormant % / Eff. Rank) |
| :--- | :-: | :-: | :-: | :-: | :-: |
| Dense Baseline | | | | | |
| Ablation A | | | | | |
| Ablation B | | | | | |
| **Full Bio-AI** | | | | | |

## 3. Dự đoán Sinh học Bác bỏ được (Stage 5 — Bidirectional Value)
- **Hiện tượng / Dữ liệu sinh học đối chiếu:** `<vd: Sóng Ca2+ astrocyte, LFP đa điện cực, hồ sơ GPCR đơn bào, hành vi người>`
- **Dự đoán cụ thể có thể kiểm chứng hoặc bác bỏ trong lab:**
  > Nếu can thiệp `<X>` trên hệ sinh học thật, mô hình dự đoán kết quả `<Y>` sẽ xảy ra; nếu quan sát `<không-Y>`, giả thuyết bị bác bỏ.

## 4. Checklist Phản biện Đối kháng (Gate 5)
- [ ] Đã vượt qua toàn bộ biến thể Anti-Metaphor Ablation ngang tham số & FLOPs.
- [ ] Đã báo cáo tường minh cả Wall-clock time và VRAM của tham số/trạng thái phụ trợ.
- [ ] Không dùng benchmark tĩnh bão hòa làm luận điểm trung tâm.
- [ ] Đã có ít nhất 1 dự đoán sinh học bác bỏ được rõ ràng.
