# Stage 1 & 2 — Mathematical Operator & Hardware Compatibility Spec

- **Tên toán tử / Kiến trúc:** `<Điền tên>`
- **Liên kết Scorecard:** `<path/to/scorecard.md>`

## 1. Bóc tách Bất biến Động lực học (Stage 1)
| Thành phần y sinh | Giữ hay Bỏ? | Vai trò toán học / Lý do |
| :--- | :-: | :--- |
| `<Thành phần 1>` | Giữ | ... |
| `<Thành phần 2>` | Bỏ | Chỉ phục vụ duy trì tế bào sống |

### Phương trình trạng thái tối giản
```text
# Viết phương trình cập nhật trạng thái nhanh / trung / chậm và quy tắc học cục bộ (nếu có)
```

### Lập luận Tính mới Cấp Toán tử (Chống tái đóng gói ẩn dụ)
- **Tại sao không thể tái tạo bằng MLP/Transformer lớn hơn + regularization (L2, Dropout, Shrink-and-Perturb)?**
  > ...
- **Đặc tính định tính kỳ vọng (vd: ổn định seed, giữ effective rank, tự phục hồi):**
  > ...

## 2. Cú nhảy Tương thích Phần cứng (Stage 2)
- **Nút thắt gốc (nếu có):** `[ ] ODE tuần tự` `[ ] Vòng lặp thư giãn` `[ ] Attention O(N^2)` `[ ] Độ thưa phi cấu trúc`
- **Phép xấp xỉ / Biến đổi phần cứng áp dụng:**
  > (vd: Closed-form CfC, FFT $O(N \log N)$, Block-sparse matrix op, 1-step non-equilibrium update)
- **Độ phức tạp tính toán:** Thời gian `O(...)` | Bộ nhớ `O(...)`

## 3. Kiểm toán Bộ nhớ Tham số Phụ trợ (Memory Break-Even Audit)
| Thành phần lưu trữ | Kích thước tensor | % so với baseline dày đặc | Ghi chú tối ưu / Độ thưa cần thiết |
| :--- | :--- | :-: | :--- |
| Trọng số chính ($W$) | | | |
| Trạng thái / Tham số phụ trợ (delay, cache, metabolic...) | | | |
| **Tổng dấu chân bộ nhớ** | | **...%** | *(Mục tiêu hòa vốn $\le 100\%$ hoặc chứng minh Pareto vượt trội)* |

## 4. Quyết định Go/No-Go Gate 1 & 2
- **Trạng thái:** `[ ] GO` / `[ ] REVISE` / `[ ] NO-GO`
