# Bio-AI Research Standards & Guardrails

Tiêu chuẩn khoa học bắt buộc cho mọi ý tưởng, kiến trúc, thực nghiệm và bản thảo trong workspace này (các luật cơ học về tên file, Lean 4 và `pytest` được kiểm tra tự động trong `tests/test_repo_guardrails.py`).

## 1. Chiến trường Hợp lệ (Problem Framing)
- **KHÔNG** định vị đóng góp chính là vượt MLP/Transformer trên benchmark học có giám sát tĩnh đã bão hòa (MNIST, CIFAR-10/100 tĩnh, ImageNet tĩnh).
- **BẮT BUỘC** neo vào ít nhất 1 trong **4 tử huyệt cấu trúc**:
  1. **Mất độ dẻo (Loss of Plasticity)** trên luồng không dừng (vd: Continual ImageNet $\ge 2.000$ tác vụ).
  2. **Quên thảm họa & Xung đột tri thức** khi nhồi tri thức định lượng và suy luận vào chung ma trận trọng số.
  3. **Định tuyến $O(N^2)$ & Thiếu hiện thân OOD** (ngữ cảnh dài, tương tác cảm giác–vận động ít dữ liệu).
  4. **Khóa cập nhật Backprop tuần tự & Nút thắt năng lượng** (thiếu tính thưa hoạt động cục bộ).

## 2. Chống Ẩn dụ (Anti-Metaphor Discipline)
- **Cấm tái đóng gói ẩn dụ:** Không đổi tên toán tử ML cũ (gating, attention, dropout, L2) sang thuật ngữ sinh học.
- Mọi cơ chế y sinh phải chỉ rõ **bất biến động lực học** và **tính mới cấp toán tử** mà MLP/Transformer lớn hơn + regularization không tái tạo được.
- **Bắt buộc** có ít nhất 1 **Anti-Metaphor Ablation** ngang số tham số và FLOPs (thay cấu trúc sinh học bằng toán tử ML chuẩn tương đương).

## 3. Tương thích Phần cứng & Bộ nhớ Phụ trợ
- Tránh bẫy **Hardware Lottery**: ưu tiên xấp xỉ dạng đóng (closed-form), FFT $O(N \log N)$, hoặc block-sparse trên GPU thay vì vòng thư giãn dài/ODE tuần tự/thưa phi cấu trúc.
- Luôn tính **tổng dấu chân bộ nhớ** gồm cả trạng thái phụ trợ (`buffers()`, bảng độ trễ, biến chuyển hóa) và kiểm tra điểm hòa vốn so với baseline dày đặc.

## 4. Thực nghiệm & Đường biên Pareto 4 Trục
- Ưu tiên **thước đo sống còn**: Continual ImageNet, Split CIFAR-100/FMNIST replay-free, psMNIST/nsCIFAR-10, Super-dimensional ICL, ARC-AGI, NeuroBench.
- Mọi bảng kết quả bắt buộc báo cáo đủ **4 trục Pareto**: (1) Hiệu năng tác vụ, (2) Wall-clock time, (3) Tổng bộ nhớ (trọng số + phụ trợ), (4) FLOPs / EffSynOps; kèm $\ge 3$–$5$ seeds, dormant unit ratio và effective rank.

## 5. Đóng góp Hai chiều (Bidirectional Scientific Value)
- Bản thảo nhắm *Nature / Science / PNAS / NMI* phải kèm ít nhất **1 dự đoán sinh học bác bỏ được** (falsifiable prediction) đối chiếu dữ liệu thực (sóng $\text{Ca}^{2+}$, LFP, knockout, hành vi người).
