---
name: bio-ai-research-pipeline
description: >-
  End-to-end 6-stage Stage-Gate research pipeline for translating biomedical
  mechanisms into publication-grade AI architectures (Nature, Science, PNAS,
  NMI). Use when starting a new Bio-AI research direction, translating a
  biological paper into a mathematical operator, designing experiments or
  Anti-Metaphor ablations, or reviewing a Bio-AI proposal/manuscript.
---

# Bio-AI Research Pipeline (Stage-Gate Protocol)

Quy trình 6 giai đoạn giúp chuyển hóa một cơ chế y sinh thành kiến trúc AI có tính mới cấp toán tử, chạy hiệu quả trên phần cứng, và vượt qua thẩm định khắt khe của các tạp chí hàng đầu.

Mỗi giai đoạn kết thúc bằng một **Go/No-Go Gate**. Không chuyển sang giai đoạn sau nếu cổng hiện tại chưa đạt. Tiêu chí gate được chốt *trước* khi chạy — không được sửa ngược để ép pass.

> **Phiếu mẫu đính kèm:** [01_gap_scorecard.md](./resources/01_gap_scorecard.md) (Stage 0), [02_operator_spec.md](./resources/02_operator_spec.md) (Stage 1–2), [03_ablation_matrix.md](./resources/03_ablation_matrix.md) (Stage 3–5). Điền phiếu vào `docs/` (không ghi `.md` vào `research/<candidate>/` vì CI guardrail chỉ cho phép JSON ở đó).

---

## Stage 0: Literature & Novelty Triage (Sàng lọc Tài liệu & Khoảng trống)
**Mục tiêu:** Khóa đúng tử huyệt AI và xác nhận cơ chế y sinh chưa bị "AI-hóa" hoàn toàn.
1. Chọn rõ **1 trong 4 tử huyệt AI** (Mất độ dẻo, Quên thảm họa/xung đột tri thức, Định tuyến $O(N^2)$/Hiện thân, Nút thắt Backprop/năng lượng).
2. Khảo sát đa chiều bằng công cụ tra cứu hiện có (web search, paper database, full-text/DOI):
   - Cơ chế y sinh gốc (2023–2026) kèm citation.
   - Hiện trạng mô hình hóa AI SOTA để tránh trùng lặp.
   - Cạm bẫy / kết quả âm tính / giới hạn phần cứng.
3. Điền phiếu [01_gap_scorecard.md](./resources/01_gap_scorecard.md).

**Go/No-Go Gate 0:**
- [ ] Có bằng chứng y sinh cụ thể (không phải suy đoán mơ hồ).
- [ ] Giải quyết trực tiếp ít nhất 1 tử huyệt AI, không đánh trực diện MLP trên benchmark tĩnh.
- [ ] Xác định được khoảng trống nghiên cứu (Research Gap) rõ ràng so với SOTA AI hiện tại.

---

## Stage 1: Dynamical Invariant Extraction (Bóc tách Bất biến Động lực học)
**Mục tiêu:** Tách quy luật toán học lõi khỏi chi tiết sinh hóa ("phần cứng ướt").

**Triage trước khi viết spec (kill sớm nếu thất bại):**
- [ ] Cơ chế này có rút ra được **ít nhất 1 bất biến toán học cốt lõi** không? Nếu không → NO-GO ngay, không cần đến Gate 1.
- [ ] Delta của toán tử so với **ML analog gần nhất** (EMA, EWC-anchor, MoE gating, slow weights...) là gì, và có theorem nào chứng minh delta đó tạo lợi thế không? Nếu delta chỉ là tên gọi sinh học → đây là component, không phải contribution.

1. Liệt kê toàn bộ thành phần của cơ chế y sinh và chia làm 2 cột:
   - **Giữ lại:** Thành phần trực tiếp tạo lợi thế biểu diễn, định tuyến, bộ nhớ hoặc tối ưu hóa (vd: tương tác 2 thang thời gian sinh tích bậc bốn $T_{ijkl}$, tách trạng thái sinh/suy luận, nhân quả vòng lặp trường điện).
   - **Cắt bỏ:** Chi tiết hóa học chỉ phục vụ duy trì tế bào sống.
2. Viết phương trình trạng thái tối giản (discrete hoặc continuous-time) và phân tích độ phức tạp lý thuyết (thời gian & bộ nhớ).
3. Ghi đặc tả vào mẫu [02_operator_spec.md](./resources/02_operator_spec.md).

**Go/No-Go Gate 1:**
- [ ] Có thể viết gọn cơ chế thành hệ phương trình toán tử tường minh.
- [ ] Trả lời rõ ràng câu hỏi: *"Tại sao một MLP/Transformer lớn hơn + regularization không thể tái tạo đặc tính này?"*
- [ ] Các bất biến toán học cốt lõi và định lý cận trên đã được **chứng minh kiểm máy bằng Lean 4** trong `formal/<candidate>/` (`lake build` pass, `0 sorry`, `0 custom axiom`) trước khi viết code PyTorch/JAX.

> **Ranh giới Gate 1:** Lean chứng minh bất biến của **spec toán** trích xuất từ sinh học — KHÔNG chứng minh cơ chế sinh học. Bằng chứng sinh học được kiểm tại Gate 0; độ trung thực của spec so với sinh học được grade L1/L2/L3 (xem Provenance Table trong `02_operator_spec.md`) và kiểm chứng falsifiable tại Stage 5.

---

## Stage 2: Hardware-Compatible Operator Leap (Cú nhảy Tương thích Phần cứng)
**Mục tiêu:** Đảm bảo toán tử chạy thực tế được trên GPU (hoặc đạt chuẩn NeuroBench nếu nhắm neuromorphic).
1. Kiểm tra nút thắt phần cứng:
   - Vòng lặp ODE / thư giãn chậm (LTC, PCN, EP) $\rightarrow$ tìm **xấp xỉ dạng đóng (closed-form)** hoặc cập nhật 1–2 bước không cân bằng.
   - Tương tác toàn cục $O(N^2)$ $\rightarrow$ chuyển sang **FFT $O(N \log N)$** hoặc **low-rank / hub broadcast $O(M \cdot N)$**.
   - Độ thưa phi cấu trúc $\rightarrow$ chuyển sang **block-sparse tensor ops** trên PyTorch/JAX.
2. **Kiểm tra bẫy bộ nhớ phụ trợ:** Tính tổng bộ nhớ của trọng số + trạng thái/tham số phụ trợ (delay table, metabolic state, synaptic cache). Nếu vượt baseline dày đặc, phải có cơ chế cắt tỉa đạt ngưỡng hòa vốn hoặc gom nhóm tập thể (như điều biến độ trễ ephaptic).

**Go/No-Go Gate 2:**
- [ ] Độ phức tạp tính toán $\le O(N \log N)$ hoặc thưa theo khối tận dụng tốt GPU.
- [ ] Đã lượng hóa dấu chân bộ nhớ của mọi biến phụ trợ và có phương án hòa vốn.

---

## Stage 3: Fail-Fast Micro-Prototype & Anti-Metaphor Ablation
**Mục tiêu:** Kiểm chứng nhanh tín hiệu sống trên bài toán nhỏ trước khi đốt GPU quy mô lớn.
1. Cài đặt toán tử cốt lõi bằng PyTorch/JAX (module sạch, tách biệt rõ trạng thái nhanh/trung/chậm).
2. Chạy **Toy Sanity Check** (chuỗi thời gian tổng hợp, luồng không dừng mini, hoặc ICL quy mô nhỏ) để kiểm tra:
   - Độ ổn định gradient (không nổ/triệt tiêu).
   - Wall-clock time thực tế so với baseline cùng số tham số.
3. Thiết lập và chạy **Anti-Metaphor Ablation** đầu tiên theo mẫu [03_ablation_matrix.md](./resources/03_ablation_matrix.md) (ngang tham số & ngang FLOPs).

**Go/No-Go Gate 3:**
- [ ] Bộ kiểm thử bao quát `tests/` (`pytest`) pass 100% kiểm chứng khớp 1-1 giữa đặc tả Lean 4 và code PyTorch/JAX (**tuyệt đối không sửa test / nới lỏng assertion để ép pass**).
- [ ] Toán tử chạy ổn định qua $\ge 3$ random seeds.
- [ ] Thể hiện ưu thế rõ ràng (định lượng hoặc định tính) so với bản cắt bỏ cấu trúc sinh học (Anti-Metaphor baseline). Nếu không thắng ở đây $\rightarrow$ **DỪNG hoặc quay lại Stage 1/2**.

---

## Stage 4: Survival Benchmarks & Pareto Profiling
**Mục tiêu:** Chứng minh sức mạnh trên "thước đo sống còn" và báo cáo trung thực đường biên đánh đổi.
1. Chạy thực nghiệm chính trên bộ benchmark phù hợp với tử huyệt đã chọn:
   - *Mất độ dẻo / Quên:* Continual ImageNet ($\ge 2.000$–$5.000$ tác vụ), Split CIFAR-100/EMNIST (replay-free).
   - *Ngữ cảnh dài / Định tuyến:* psMNIST, nsCIFAR-10, Super-dimensional ICL, OOD embodied control.
   - *Suy luận cấu trúc / Tự phục hồi:* ARC-AGI, damage-recovery tests.
   - *Năng lượng / Cục bộ:* NeuroBench (activation sparsity, synaptic ops).
2. Tuân thủ **Benchmark Fidelity Protocol** trong `docs/specs/06_benchmark_fidelity_spec.md`: protocol đóng băng trước khi chạy, baseline phân tầng (lower bound / SOTA replay-free / replay upper bound), và reproduction check cho mọi baseline tái lập.
3. Log và báo cáo đầy đủ **4 trục Pareto**: Accuracy/Task Metric, Wall-clock GPU time, Tổng VRAM (gồm auxiliary states), và FLOPs/Sparsity/Energy.
4. Log thêm chỉ số chẩn đoán: seed variance, dormant neuron ratio, effective rank (hoặc Hessian flatness nếu có pha ngủ/ổn định).

**Go/No-Go Gate 4:**
- [ ] Bảng Pareto đầy đủ 4 trục, không giấu chi phí bộ nhớ hay thời gian chạy.
- [ ] Anti-Metaphor Ablation giữ vững ý nghĩa thống kê trên benchmark quy mô thực.
- [ ] Mọi baseline SOTA đều có reproduction check PASS trong `baseline_fidelity.json`.

---

## Stage 5: Bidirectional Biological Prediction & Adversarial Review
**Mục tiêu:** Nâng tầm đóng góp từ bài kỹ thuật ML thuần túy lên chuẩn tạp chí liên ngành (*Nature / Science / PNAS*).
1. **Đề xuất dự đoán sinh học bác bỏ được:** Rút ra ít nhất 1 dự đoán cụ thể có thể kiểm chứng trong phòng thí nghiệm (vd: tắt tín hiệu $\text{Ca}^{2+}$ tế bào hình sao làm suy giảm kiểu hồi tưởng nào; chặn kênh GPCR làm mất khả năng chuyển tác vụ zero-shot như thế nào; đối chiếu trạng thái ẩn với LFP hoặc dữ liệu hành vi người). Đối chiếu với bộ dữ liệu y sinh công khai và thí nghiệm can thiệp (knockout/optogenetics) làm đối chứng.
2. **Phản biện đối kháng (Adversarial Review):** Tự kiểm tra bản thảo bằng 4 câu hỏi chí mạng của reviewer:
   - *Đây có phải chỉ là tái đóng gói ẩn dụ của một cơ chế ML đã biết không?*
   - *Nếu cho MLP/Transformer thêm cùng lượng tham số/VRAM phụ trợ và thời gian chạy, khoảng cách có biến mất không?*
   - *Cơ chế có giữ được lợi thế khi tăng quy mô hoặc đổi phân phối dữ liệu (OOD) không?*
   - *Nhà thần kinh học/y sinh học thực nghiệm học được gì mới từ mô hình này?*

**Go/No-Go Gate 5:**
- [ ] Đạt 7/7 nguyên tắc kỷ luật trong `GEMINI.md`.
- [ ] Có ít nhất 1 dự đoán sinh học kiểm chứng/bác bỏ được rõ ràng.
