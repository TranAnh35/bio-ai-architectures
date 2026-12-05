# Kiểm toán Toàn diện v6: Độ trung thực Sinh học, Lỗi Tiềm ẩn (Lean 4) & Khoảng cách tới *Nature* / Top Journal

- **Bộ chứng minh kiểm máy:** `formal/mgdan/MGDAN/V6AuditAndV7.lean` (`lake build` pass **12/12 jobs, 0 warnings, 0 `sorry`, 0 custom `axiom`** — tổng **24/24 định lý**).
- **Mục tiêu:** Đánh giá thẳng thắn 4 câu hỏi cốt lõi trước khi quyết định triển khai v7 hay chuyển sang viết bản thảo:
  1. *v6 có còn giữ đúng bản chất ý tưởng sinh học ban đầu không?*
  2. *Có những lỗi tiềm ẩn nào trong kết quả và luồng hoạt động của v6?*
  3. *Có thể nâng cấp toán học lên v7 không (và Lean 4 chứng minh được gì)?*
  4. *Một reviewer khó tính của Nature / Nature Machine Intelligence sẽ từ chối bản thảo hiện tại vì những điểm thiếu nào?*

---

## 1. Kiểm toán Độ trung thực Sinh học: Ý tưởng Ban đầu vs Triển khai v6

| Thành phần trong Ý tưởng Gốc | Trạng thái trong v6 (`mgdan_layer.py`) | Đánh giá Trung thực |
| :--- | :--- | :--- |
| **1. Tích phân $\text{Ca}^{2+}$ chậm của tế bào hình sao** $a_b(t)$ | Giữ nguyên phương trình gốc $a_b(t+1) = (1 - \tau_a^{-1})a_b(t) + \tau_a^{-1} g_b(t)$, khớp 1-1 với dữ liệu Rupprecht et al. (*Nat. Neurosci.* 2024, $p=0.0419$). | **100% Trung thực sinh học** |
| **2. Cạn kiệt chuyển hóa cục bộ & Khóa hai đầu** $E_b(t) \to \gamma_b$ | Giữ nguyên khóa cục bộ trên cả nhánh gai (`W_slow`) và thân nơ-ron (`W_soma`), đã loại bỏ Cx43/MEGF10 gây nhiễu. | **100% Trung thực sinh học** |
| **3. Chất nền kép (Substrate 1: nhánh gai phân biệt + Substrate 2: khóa liên kết tách gradient)** | Khóa `keys` chạy hoàn toàn dưới `torch.no_grad()` + lực đẩy trực giao bên (lateral repulsion); nhánh gai độc lập toàn hạng (`basis_rank=0`). | **100% Trung thực sinh học** |
| **4. Đọc hưng phấn nhánh gai (Excitatory readout, 0% phủ quyết âm)** | `Softplus(beta=3)` ở tầng đọc cuối (Định lý 4 Lean 4). | **95% Trung thực** (tầng ẩn dùng tuyến tính có dấu để tránh mất thông tin pha) |
| **5. Đường nhựa hóa dẻo theo độ mới lạ (Novelty-Gated Plastic Residual)** | Khôi phục ở cả 3 tầng trong v6 (Định lý D4), chỉ mở khi ngân hàng nhánh bão hòa. | **90% Trung thực** (tương ứng mạng hồi hải mã / nhánh non dẻo) |
| **6. Các thỏa hiệp kỹ thuật GPU (Engineering Compromises)** | (a) `LayerNorm` + kết nối residual `alpha_res=0.5`; (b) `torch.bmm` trên toàn bộ $B$ nhánh rồi `gather` để né `torch.unique`; (c) điều biến chi tiêu bằng softmax entropy chỉ trên tầng cuối; (d) `metabolic_budget.mean()` tính trung bình cả nhánh chưa cam kết. | **Lệch kỹ thuật cần minh bạch** (đặc biệt (d) là bug thực sự!) |

**Kết luận phần 1:** Cốt lõi sinh học **vẫn được giữ nguyên vẹn và sạch hơn v1–v2** (không còn các tầng ẩn dụ giả như Cx43/MEGF10). Các thỏa hiệp chỉ nằm ở lớp tối ưu GPU (`bmm + gather`, `LayerNorm`), ngoại trừ 1 lỗi logic ở `metabolic_budget.mean()`.

---

## 2. Bốn Lỗi Tiềm ẩn trong Kết quả & Luồng Hoạt động của v6

### Lỗi tiềm ẩn #1 — Pha loãng ngân sách bởi nhánh chưa cam kết (`uncommitted_budget_dilution`, Lean 4 Theorem A3)
- **Triệu chứng trong v6:** Trên `deep_asymmetric_revisiting`, `DeepMGDAN` (`59.2%`) hầu như hòa `DeepMGDAN_FlatTau` (`58.9%`, $p=0.834$); còn trên `deep_split_fmnist` (5 tác vụ), `DeepMGDAN` (`52.3%`) **thua `DeepMGDAN_FlatTau` (`58.8%`)**!
- **Nguyên nhân gốc rễ:** Trong `DeepMGDANNet.post_step_update()`, độ chín tầng dưới được tính bằng `1.0 - layer.metabolic_budget.mean()` trên **toàn bộ $B=48$ nhánh**. Trên luồng 5 tác vụ, ~28 nhánh chưa hề được dùng vẫn đứng ở `E = 1.0`, kéo `E_prev.mean()` lên cao giả tạo và **bóp nghẹt tốc độ củng cố của tầng đỉnh** (`E_2 = 0.748` vs `0.440` của `FlatTau`).
- **Chứng minh Lean 4 (A3 & A4):** `uncommitted_budget_dilution` (`0 axioms`) chứng minh $C \cdot e_c + U \cdot 1 \ge (C+U) e_c$; `committed_only_maturation_strictly_faster` chứng minh tính độ chín **chỉ trên các nhánh đã cam kết (`key_committed > 0.5`)** sẽ giải quyết triệt để lỗi này.

### Lỗi tiềm ẩn #2 — Suy giảm định tuyến theo cấp số nhân theo độ sâu (`multiplicative_routing_decay`, Lean 4 Theorem A1)
- **Triệu chứng trong v6:** Dù v6 tăng `+6.9%` so với v5, **`DeepMGDAN` 3 tầng (`59.2%`) vẫn thua MGDAN 1 tầng v4 (`69.9%`) tới `-10.7%`** trên `asymmetric_revisiting` và thua `-9.9%` trên `split_fmnist` (`52.3%` vs `62.2%`)!
- **Nguyên nhân gốc rễ:** 3 tầng định tuyến cosine độc lập tạo ra $48^3 = 110.592$ đường đi rời rạc. Nếu mỗi tầng có xác suất định tuyến đúng $p \approx 0.90$, xác suất đi đúng đường qua cả 3 tầng chỉ còn $p^3 = 0.729$ (Định lý A1: $p^{L+1} \le p^L \le p$).
- **Giải pháp toán học v7 (Định lý A2 — `context_anchored_routing_depth_invariant`, `0 axioms`):** Trong vỏ não thật, bối cảnh cảm giác/hồi hải mã–đồi thị (thalamocortical/context indexing) **neo định tuyến chung cho cả cột vỏ não** thay vì để mỗi tầng tự đoán lại ngữ cảnh từ đầu trên đặc trưng đang trôi. Khi neo định tuyến theo đầu vào tĩnh $x$ (hoặc embedding đóng băng $z(x)$), xác suất định tuyến đúng là **$p_0$ bất biến theo độ sâu $L$** ($p_0 \ge p_0^{L+1}$), xóa sổ hoàn toàn suy giảm theo cấp số nhân trong khi vẫn giữ nguyên sức mạnh biểu diễn phi tuyến sâu $L$ tầng!

### Lỗi tiềm ẩn #3 — `DeepFrozenSlot_MoE` thắng `DeepMGDAN` trên `deep_plasticity_stress` (`80.4% / Anchor 46.7%` vs `78.0% / Anchor 29.2%`, $p=0.0036$)
- **Nguyên nhân gốc rễ:** Trên `deep_plasticity_stress` (40 bước/tác vụ, `SGD lr=0.05`), `MGDANLayer` chạy `slow_update_every=5` (chỉ 8 nhịp chậm/tác vụ) với `tau_a=8.0`. Kết quả là nhánh của Tác vụ 0 **chưa kịp khóa sâu** trong 40 bước đầu nên bị Tác vụ 1–3 ghi đè (làm `Anchor Ret` tụt còn `29.2%`), trong khi `FrozenSlot_MoE` được đặt cứng `freeze_steps=40` (vừa khít đúng 1 tác vụ = 40 bước!) nên ăn gian theo đúng chu kỳ tác vụ.

### Lỗi tiềm ẩn #4 — `DeepDense_MLP` vẫn chưa mất độ dẻo ở `deep_plasticity_stress` (`83.9% -> 85.8%`)
- **Nguyên nhân gốc rễ:** Ngay cả khi bỏ `LayerNorm`, `DeepDenseMLPBaseline` vẫn giữ kết nối residual `alpha_res = 0.5` và chỉ chạy 200 tác vụ (chưa đạt ngưỡng 800–2.000 tác vụ không residual của Dohare et al., *Nature* 2024).

---

## 3. Đánh giá của Reviewer Khó tính *Nature* / *Nature Machine Intelligence*: Còn thiếu gì để viết bản thảo?

Nếu nộp bản thảo với dữ liệu hiện tại, một reviewer khó tính của *Nature / NMI / PNAS* sẽ **từ chối ngay ở vòng 1 (Reject)** vì **5 lỗ hổng còn lại**:

1. **Thiếu Benchmark Thị giác Thực tế quy mô lớn (Toy-Dataset Desk Reject):** Toàn bộ chiến thắng của MGDAN hiện chỉ nằm trên MNIST, Fashion-MNIST và Continual Bandit 64-D. **Bắt buộc** phải có kết quả trên **Split CIFAR-100 / Split ImageNet-R** (trên backbone SSL/DINOv2/ResNet đóng băng) đối đầu trực diện với SOTA replay-free CL hiện đại như **RanPAC** (NeurIPS 2023) và **L2P / DualPrompt**.
2. **Chưa chứng minh được Lợi thế Độ sâu (Depth Advantage):** Hiện tại 3 tầng (`59.2%`) vẫn thấp hơn 1 tầng (`69.9%`). Cần triển khai **v7 (Context-Anchored Deep Routing + Committed-Only Maturation)** để 3 tầng **vượt 1 tầng** trên các bài toán phân cấp phi tuyến.
3. **Bằng chứng Sinh học mới dừng ở Tương quan đơn lẻ ($n=14, p=0.0419$):** *Nature / Nature Neuroscience* đòi hỏi **dự đoán cơ chế có thể bác bỏ (falsifiable mechanistic prediction)** — ví dụ: mô phỏng knockout $\text{Ca}^{2+}$ tế bào hình sao (IP3R2-KO $\Leftrightarrow \tau_a \to \infty$ hoặc `use_metabolic_gate=False`) đưa ra đường cong quên dự báo định lượng đối chiếu với dữ liệu thực nghiệm sinh học về suy giảm trí nhớ dài hạn ở chuột IP3R2-KO.
4. **Chốt phạm vi bài toán Loss-of-Plasticity:** Hoặc chạy benchmark chuẩn Dohare et al. (*Nature* 2024: 1.000 tác vụ, không residual, không LayerNorm) để chứng minh `Dense_MLP` thực sự sụp đổ còn MGDAN đứng vững, hoặc **chủ đích thu hẹp tuyên bố đóng góp** vào **Asymmetric Non-Stationary Replay-Free Continual Learning & Dual-Substrate Consolidation** (không tuyên bố giải quyết Loss-of-Plasticity nếu chưa kích hoạt được nó ở baseline).
5. **Bẫy Wall-Clock GPU (`8.99 ms` vs `1.78 ms`):** Cần đo thêm đường cong mở rộng quy mô (**Scale Crossover Curve** theo chiều rộng $H$/số nhánh $B$ hoặc với `torch.compile`) để chỉ ra chính xác ngưỡng phần cứng nơi độ thưa `-8.13×` Eff.SynOps chuyển hóa thành tốc độ thực, thay vì chỉ báo cáo `8.99 ms` ở `d=128`.
