---
trigger: always_on
description: Core research standards, anti-patterns, and publication-grade validation guardrails for Biomedical-inspired AI (Bio-AI) architecture research targeting Nature, Science, PNAS, and Nature Machine Intelligence.
---

# Bio-AI Research Standards & Guardrails

Mọi ý tưởng, thiết kế kiến trúc, code thực nghiệm (PyTorch/JAX), và bản thảo nghiên cứu trong workspace này **bắt buộc** tuân thủ các nguyên tắc kỷ luật sau đây.

## 1. Chiến trường Hợp lệ (Problem Framing)
- **KHÔNG** định vị đóng góp chính là vượt qua MLP hoặc Transformer trên các benchmark học có giám sát tĩnh đã bão hòa (như MNIST, CIFAR-10/100 tĩnh, ImageNet tĩnh).
- **BẮT BUỘC** neo bài toán vào ít nhất một trong **4 tử huyệt cấu trúc** của học sâu đương đại:
  1. **Mất độ dẻo (Loss of Plasticity):** Suy giảm khả năng học dữ liệu mới trên luồng không dừng (vd: Continual ImageNet $\ge 2.000$–$5.000$ tác vụ).
  2. **Quên thảm họa & Xung đột tri thức:** Xung đột khi nhồi cả dữ kiện định lượng (generative/facts) lẫn suy luận xấp xỉ vào chung ma trận trọng số $W$.
  3. **Định tuyến $O(N^2)$ & Thiếu hiện thân (Embodied Turing Test):** Chi phí toàn phương cho ngữ cảnh dài hoặc yếu trong tương tác cảm giác–vận động ít dữ liệu, biến đổi OOD.
  4. **Khóa cập nhật tuần tự & Nút thắt năng lượng:** Phụ thuộc Backpropagation toàn cục, tiêu tốn năng lượng cao, thiếu tính thưa hoạt động cục bộ.

## 2. Quy tắc Chống Ẩn dụ (Anti-Metaphor Discipline)
- **KHÔNG** chấp nhận "tái đóng gói ẩn dụ" (đổi tên toán tử cũ như gating, attention, dropout, L2 decay sang thuật ngữ sinh học mà không thay đổi bản chất toán học).
- Mọi cơ chế y sinh đề xuất phải chỉ rõ **bất biến động lực học** và **tính mới cấp toán tử** mà MLP/Transformer lớn hơn + regularization tiêu chuẩn không thể tái tạo (vd: ổn định phương sai hạt giống, tự phục hồi cấu trúc, duy trì effective rank qua hàng nghìn tác vụ).
- **BẮT BUỘC** thiết kế ít nhất một **Anti-Metaphor Ablation** ngang số tham số và FLOPs: tước bỏ cấu trúc sinh học đặc trưng và thay bằng toán tử ML chuẩn tương đương (vd: thay trường ephaptic bằng global average pooling, thay nhánh gai bằng MLP 2 tầng cùng số tham số, thay cổng chuyển hóa bằng L2 / Shrink-and-Perturb).

## 3. Tương thích Phần cứng & Bẫy Bộ nhớ Phụ trợ
- Luôn đánh giá trước tác động của **Xổ số phần cứng (Hardware Lottery)**. Nếu cơ chế gốc yêu cầu vòng lặp thư giãn dài (PCN/EP), bộ giải ODE tuần tự (LTC) hoặc độ thưa phi cấu trúc (SNN), phải ưu tiên tìm **phép xấp xỉ dạng đóng (closed-form)**, **toán tử miền tần số (FFT $O(N \log N)$)**, hoặc **thưa theo khối (block-sparse)** chạy tốt trên GPU.
- **KHÔNG** chỉ báo cáo số tham số trọng số danh nghĩa. Bắt buộc tính cả **dấu chân bộ nhớ của tham số/trạng thái phụ trợ** (auxiliary states, bảng độ trễ, bộ đệm khớp thần kinh, biến chuyển hóa) và kiểm tra điểm hòa vốn bộ nhớ so với baseline dày đặc (ví dụ: độ trễ sợi trục cần độ thưa $\ge 43\%$, độ trễ khớp thần kinh cần $\ge 74\%$ mới hòa vốn).

## 4. Kỷ luật Thực nghiệm & Báo cáo Pareto
- **Thước đo Sống còn:** Ưu tiên đánh giá trên *Continual ImageNet* ($\ge 2.000$–$5.000$ tác vụ), *Split CIFAR-100/EMNIST replay-free*, *psMNIST/nsCIFAR-10*, *Super-dimensional ICL*, *ARC-AGI*, hoặc *NeuroBench*.
- **Đường biên Pareto bắt buộc:** Mọi bảng kết quả thí nghiệm phải báo cáo đồng thời ít nhất 4 trục:
  1. Hiệu năng tác vụ (Accuracy / Plasticity / Forgetting / OOD generalization).
  2. Thời gian chạy thực tế trên phần cứng (Wall-clock time).
  3. Tổng dấu chân bộ nhớ (trọng số + trạng thái phụ trợ).
  4. Chi phí tính toán/năng lượng (FLOPs, activation sparsity, hoặc chỉ số NeuroBench).
- **Chỉ số chẩn đoán trong code:** Khi viết script huấn luyện/đánh giá cho học liên tục hoặc kiến trúc động, mặc định log thêm: phương sai qua nhiều seed ($\ge 3$–$5$ seeds), tỷ lệ nơ-ron bất hoạt (dormant unit ratio) hoặc effective rank của biểu diễn.

## 5. Đóng góp Hai chiều (Bidirectional Scientific Value)
- Khi đề xuất kiến trúc hoặc viết bản thảo nhắm tạp chí liên ngành (*Nature, Science, PNAS, Nature Neuroscience*), phải kèm ít nhất **1 dự đoán sinh học có thể kiểm chứng hoặc bác bỏ được** (falsifiable biological prediction) đối chiếu với dữ liệu thực (sóng $\text{Ca}^{2+}$, LFP, hồ sơ GPCR, hoặc hành vi người).

## 6. Kỷ luật Chứng minh Hình thức (Lean 4) & Kiểm thử Không Khoan Nhượng
- **Formal Verification First (Lean 4):** Mọi định lý cận trên, bất biến trạng thái, và tương đương toán tử cốt lõi phải được chứng minh kiểm máy trong `formal/<candidate>/` bằng **Lean 4** (`0 sorry`, `0 custom axiom`, `lake build` pass) **trước khi** triển khai code huấn luyện/benchmark.
- **Non-Gamed Test Suite (`pytest`):** Mã nguồn PyTorch/JAX phải có bộ `tests/` bao quát kiểm chứng khớp 1-1 với các bất biến đã chứng minh trong Lean 4. **Cấm tuyệt đối sửa test hoặc nới lỏng điều kiện kiểm tra để ép pass** — mọi lỗi test phải được xử lý ở implementation hoặc giả thiết toán học.
