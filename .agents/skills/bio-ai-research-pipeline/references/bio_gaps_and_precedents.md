# Reference: 7 Biomedical Research Gaps, 5 Precedents & 3 Candidate Blueprints

Tổng hợp kiến thức nền (2022–2026) trích xuất từ báo cáo chiến lược Bio-AI làm tài liệu tra cứu cho `bio-ai-research-pipeline`.

---

## 1. Bảy Khoảng Trống Y Sinh Chưa Khai Thác Đúng Mức

| # | Cơ chế Y sinh | GPU / Độ mới | Khoảng trống Nghiên cứu Thực sự (Research Gap) | Chiến trường Mục tiêu |
| :-: | :--- | :-: | :--- | :--- |
| **1** | **Tế bào hình sao & Cổng chuyển hóa** *(PNAS 2023+, Nat. Metab. 2025)* | 9.0 / 8.5 | Kết hợp sóng $\text{Ca}^{2+}$ bán cục bộ trên lưới đồng bào với **Cổng chuyển hóa (Metabolic Gating)** & bộ đệm khớp thần kinh: dùng biến nợ năng lượng để khóa tính dẻo cụm bão hòa (chống quên) và chuyển hướng sang nhánh dự phòng (chống mất độ dẻo). | Continual ImageNet ($\ge 5.000$ tác vụ), thay Attention $O(N^2)$ bằng tương tác đồng bào bậc thấp. |
| **2** | **Điện trường Ephaptic & Neuropeptide GPCR** *(Cereb. Cortex 2023/2026, Neuron 2023)* | 8.2 / 9.4 | **Kiến trúc Truyền thông Kép (Wired + Wireless):** xương sống thưa $O(N)$ + trường điện ngoại bào giải bằng FFT $O(N \log N)$ (nhân quả vòng lặp) + kênh quảng bá định tuyến qua véc-tơ thụ thể GPCR để đổi tác vụ tức thì không sửa trọng số. | Ngữ cảnh dài $O(N \log N)$, zero-shot task switching, tổng quát hóa OOD. |
| **3** | **Nhánh gai Chủ động & Ống nano DNT** *(Nat. Comm. 2025, Nature 2026, bioRxiv 2025)* | 8.8 / 8.2 | Toán tử khả vi quy mô lớn cho **tính dẻo cấu trúc gom cụm khớp thần kinh lên nhánh** và liên kết ngang kiểu **ống nano nhánh gai (DNTs)** nối trực tiếp các khoang nhánh gai lân cận không qua thân tế bào. | Super-dimensional ICL, giảm phương sai seed, học ít tham số chống quá khớp. |
| **4** | **Mã Trí nhớ Phân tử Nội bào** *(Gershman, BioSystems 2023)* | 7.4 / 9.2 | **Kiến trúc Đa chất nền (Dual-Substrate):** mỗi nút có bộ nhớ nội bào riêng lưu tham số mô hình sinh (dữ kiện định lượng), tách biệt hoàn toàn khỏi trọng số khớp thần kinh chỉ làm suy luận nhanh (amortized inference). | Cập nhật tri thức tức thời (instant fact editing), học liên tục không méo mạng nhận diện. |
| **5** | **Cấu hình Tiên đoán & Pha Ngủ Vật lý** *(Nat. Neurosci. 2024, PLOS Comp. Biol. 2026)* | 5.5 / 9.0 | Phép cập nhật **dạng đóng hoặc không cân bằng 1–2 bước** cho Cấu hình Tiên đoán (loại bỏ vòng lặp thư giãn chậm) kết hợp chu kỳ ngủ ngoại tuyến giải phóng bộ đệm và giữ phổ Hessian phẳng. | Gán tín dụng cục bộ không dùng Backprop, phần cứng analog/neuromorphic, chống quên. |
| **6** | **Trí tuệ Phi-nơ-ron & Miễn dịch** *(iScience 2025, Deep AIN 2026)* | 6.4 / 9.5 | Tích hợp tiến hóa quần thể theo pha kiểu **Trung tâm Mầm miễn dịch** và **tái tổ chức tọa độ thích ứng** (cho phép không gian ẩn tiến hóa miễn mẫu cũ vẫn khôi phục khi tái nhúng) vào tầng sâu. | Học liên tục replay-free, ARC-AGI, mạng tự phục hồi sau hư hại. |
| **7** | **Myelin hóa Thích ứng & Độ trễ Dẫn truyền** *(Front. Neurosci. 2023, IEEE TASLP 2025, 2026)* | 7.2 / 8.0 | Mở rộng tính dẻo độ trễ sang mô hình liên tục phi-xung ($\tau$-GRU / CfC) và dùng **điều biến độ trễ ephaptic** (độ trễ tập thể theo bó sợi) để né ngưỡng hòa vốn bộ nhớ 43–74% của bảng độ trễ từng khớp. | Chuỗi thời gian lấy mẫu bất quy tắc, tín hiệu âm thanh/y sinh biên tài nguyên thấp. |

---

## 2. Năm Công Trình Tiền Lệ Thành Công Trên Top Journal

| Công trình | Phép trừu tượng hóa toán học | Yếu tố thuyết phục hội đồng |
| :--- | :--- | :--- |
| **CfC** *(Hasani et al., NMI 2022)* | Nghiệm dạng đóng có cận sai số chặt cho hệ ODE Liquid Time-Constant (nhanh hơn $\ge 100\times$). | Chứng minh toán học độ chặt + mở rộng GPU thực tế. |
| **Astrocyte-DAM** *(Kozachkov et al., PNAS 2023+)* | Hệ động lực Lagrangian nơ-ron–astrocyte sinh tương tác bậc bốn $T_{ijkl}$ ($\sim N^2$ đơn vị), thống nhất Transformer & DAM. | Dự đoán thực nghiệm bác bỏ được (tắt $\text{Ca}^{2+}$ làm giảm hồi tưởng). |
| **Prospective Config.** *(Song et al., Nat. Neurosci. 2024)* | Thư giãn trạng thái hoạt động về cực tiểu năng lượng *trước* cập nhật Hebb cục bộ. | Khớp định lượng dữ liệu hành vi suy luận ngữ cảnh ở người. |
| **Continual Backprop** *(Dohare, Sutton et al., Nature 2024)* | Bổ sung thành phần ngẫu nhiên tái khởi tạo chọn lọc đơn vị ít hữu ích qua $\ge 5.000$ tác vụ. | Khảo sát hệ thống trên Continual ImageNet & CIFAR-100. |
| **dANN** *(Chavlis & Poirazi, Nat. Comm. 2025)* | Kiến trúc 2 tầng thưa có cấu trúc (nhánh gai $\rightarrow$ thân tế bào). | Chạy chuẩn trên PyTorch/JAX kèm phân tích chiến lược học. |

---

## 3. Ba Bản Thiết Kế Kiến Trúc Ứng Viên (2026–2028)

1. **Ứng viên 1 — Mạng Đa Chất Nền Nhánh Gai – Tế Bào Hình Sao có Cổng Chuyển Hóa** *(GPU cao nhất • Nature / NMI)*
   - *Hợp nhất:* Khoảng trống #1 + #3 + #4.
   - *3 thang thời gian:* Nhánh gai thưa có cấu trúc (ms) $\leftrightarrow$ Bộ đệm khớp thần kinh / trạng thái sinh nội bào (giây/phút) $\leftrightarrow$ Mặt phẳng tế bào hình sao bậc thấp & biến nợ chuyển hóa (giờ).
   - *Benchmarks:* Continual ImageNet ($\ge 5.000$ tác vụ), Split CIFAR-100/EMNIST replay-free, Super-dimensional ICL.
2. **Ứng viên 2 — Mạng Truyền Thông Kép Có Dây Thưa + Trường Ephaptic & Thụ Thể** *(Hậu-Transformer • Nat. Comm. / PNAS)*
   - *Hợp nhất:* Khoảng trống #2 + #7.
   - *3 kênh:* Xương sống thưa $O(N)$ có điều biến độ trễ tập thể $\leftrightarrow$ Lớp trường điện ngoại bào FFT $O(N \log N)$ $\leftrightarrow$ Kênh neuropeptide định tuyến GPCR $O(M \cdot N)$ ($M \ll N$).
   - *Benchmarks:* psMNIST, nsCIFAR-10, Zero-shot task switching, OOD embodied control.
3. **Ứng viên 3 — Mạng Tự Tổ Chức Tiên Đoán Dạng Đóng + Trưởng Thành Ái Lực Theo Pha** *(Hậu-Backprop • Nature / Science)*
   - *Hợp nhất:* Khoảng trống #5 + #6.
   - *3 pha:* Cấu hình Tiên đoán 1–2 bước $\leftrightarrow$ Tiến hóa quần thể kiểu Trung tâm Mầm & Tái tổ chức tọa độ $\leftrightarrow$ Chu kỳ ngủ ngoại tuyến làm phẳng Hessian.
   - *Benchmarks:* Physical AI / OOD autonomous control, ARC-AGI, NeuroBench.
