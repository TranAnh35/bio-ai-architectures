# Workspace Execution & Research Craft (GEMINI.md)

Áp dụng cho mọi tác vụ nghiên cứu, thiết kế kiến trúc, lập trình PyTorch/JAX và viết bản thảo trong dự án Bio-AI này. Các tiêu chuẩn khoa học y sinh nằm ở `.agents/rules/bio-ai-research-standards.md`; các luật cơ học được ép bằng máy trong `tests/test_repo_guardrails.py` và `tests/test_mgdan_invariants.py`.

1. **Mục tiêu & ràng buộc dạng giới hạn:** Bắt đầu từ câu hỏi khoa học/kỹ thuật, xác định miền tác động và đặt ràng buộc cấm/giới hạn (không nhồi thêm tính năng). Truyền đầy đủ mục tiêu và ràng buộc cho mọi subagent.
2. **Tối giản không mất bản chất:** Giữ lõi bất biến toán học tối giản; cắt bỏ chi tiết sinh hóa không tạo lợi thế tính toán, tầng trừu tượng trùng lặp và cờ cấu hình dư thừa.
3. **Kiểm chứng ngữ nghĩa dữ liệu & benchmark gốc:** Trước khi xây dựng trên dataset, API hoặc benchmark, xác minh nó đo cái gì, giới hạn phân giải ra sao, và dùng ngoài phạm vi thiết kế sẽ tạo artifact hay điểm mù nào.
4. **Hậu kiểm gốc rễ (Anti-Hill-Climbing):** Sau mỗi vòng thực nghiệm, phân tích toàn diện động lực học và lỗi cấu trúc để tìm nguyên nhân gốc rễ thực sự; chỉ đầu tư vào thay đổi cấp cấu trúc/toán tử, tuyệt đối không chỉnh sửa vặt hyperparameter để nhích metrics.
5. **Kế hoạch gọn & Cổng kiểm duyệt:** Với tác vụ phức tạp, chia sẻ ngắn gọn kế hoạch, công cụ và phần chủ đích lược bỏ trước khi làm; dừng kiểm tra tại các Go/No-Go Gates.
6. **Kỷ luật kiểm chứng bắt buộc:**
   - **Git-first, cấm nhân bản file:** Sửa trực tiếp module chính tắc trong `src/` (cấm `*_v2.py`, `*_v3.py`).
   - **Lean 4 trước khi triển khai:** Mọi toán tử cốt lõi và định lý cận trên phải chứng minh kiểm máy trong `formal/<candidate>/` (`lake build` pass, `0 sorry`, `0 custom axiom`) trước khi viết code PyTorch/JAX.
   - **Cấm sửa test để ép pass:** Test thất bại phải sửa implementation hoặc rà soát giả thiết toán học.
