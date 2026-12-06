# Tripartite-MGDAN — Master Specification Suite (`docs/specs/`)

> **Trạng thái:** Phase 0 — Đặc tả chi tiết toàn diện trước khi tái cơ cấu mã nguồn (`src/`, `formal/`, `tests/`, `notebooks/` **chưa bị chỉnh sửa**).
> **Nguyên tắc tối cao:** Không tin lời tóm tắt — mọi thiết kế, định lý, baseline, dữ liệu, epoch hội tụ và bài kiểm tra đều phải được khóa cứng bằng đặc tả toán học và kiểm chứng cơ học (Lean 4 + PyTest Contract Suite).

---

## 1. Tầm nhìn Khoa học (4 Trụ cột Không thỏa hiệp)

1. **Giải quyết bài toán mà mô hình tĩnh thất bại:** Học liên tục không replay (**Replay-Free Class-IL**), giữ dẻo dài hạn (**Long-Horizon Plasticity** chống Loss of Plasticity), và học lặp bất đối xứng (**Asymmetric Revisiting**) — **không dùng Task-ID, không dùng nhãn ở inference**.
2. **Đánh giá tính toàn diện so với MLP & các kiến trúc nền tảng:** `MLP` là khối xây dựng phổ quát cho mọi bài toán. Kiến trúc mới phải được đặt lên bàn cân công bằng với các kiến trúc nguyên bản (`Dense MLP`, `Standard Transformer`, `1D-ResNet`, `ViT-B/16`) trên **cả Static IID lẫn Continual Learning** để chứng minh nó có đủ sức làm khối xây dựng đa miền hay không.
3. **Bản sắc kiến trúc đa tầng thực sự mới:** Các kiến trúc AI hiện tại không có **mạng lưới tế bào hình sao liên tầng (Cross-Layer Tripartite Astrocyte Syncytium)** — nơi một mạng syncytium duy nhất vừa điều biến khuếch đại/triệt tiêu không gian con ở chiều xuôi (forward) xuyên suốt $L$ tầng, vừa đồng bộ khóa chuyển hóa $\text{IP}_3\text{R}2$ ở chiều ngược (backward).
4. **Thiết kế thực nghiệm 2 Nhánh tách biệt (Two-Track Evaluation):**
   - **Track 1 — Native Architecture vs. Native Architecture:** So sánh các kiến trúc **nguyên bản** với nhau (`Tripartite-MGDAN` nguyên bản vs `Dense MLP`, `Standard Transformer`, `1D-ResNet`, `ViT-B/16`, và các baseline CL/Bio chuẩn gốc) trên cả Static IID (Track 1A) lẫn Continual Learning (Track 1B).
   - **Track 2 — Drop-In Architectural Integration:** Lấy các kiến trúc nền tảng hiện có (`Dense MLP`, `Standard Transformer` có $W_Q, W_K, W_V, W_O$ thật, `1D-ResNet`) và **tích hợp mô-đun `TripartiteAstrocyteSyncytium`** vào chúng để đo chính xác tác động nhân quả ($\Delta\text{IID}, \Delta\text{Class-IL}, \Delta\text{Plasticity}, \Delta\text{Compute}$).

---

## 2. Danh mục 5 Tài liệu Đặc tả Chi tiết

| # | Tài liệu | Phạm vi quy định |
|---|---|---|
| **01** | [01_architecture_and_lean4_spec.md](file:///E:/Project_On_Lab/Research/Biomedicine/docs/specs/01_architecture_and_lean4_spec.md) | Kiểm toán trung thực toàn bộ Lean 4 hiện có (`Basic.lean`, `TripartiteSyncytium.lean`), đặc tả 6 định lý Lean 4 mới không tầm thường, và đặc tả toán học + PyTorch đầy đủ cho cả `Tripartite-MGDAN` nguyên bản lẫn mô-đun Drop-In cho Track 2. |
| **02** | [02_baseline_models_spec.md](file:///E:/Project_On_Lab/Research/Biomedicine/docs/specs/02_baseline_models_spec.md) | Luật xác thực tuyệt đối cho mọi baseline. Đặc tả chính xác từng mô hình chuẩn gốc (`Dense MLP`, `Standard Transformer`, `1D-ResNet`, `Online-EWC`, `SI`, `CBP`, `Cosine-NCM`, `RanPAC`, `XdG+SI`, `Active Dendrites`, `L2P` trên ViT-B/16 thật, `Neuron-Astrocyte Transformer` PNAS 2023 trên chuỗi thật). |
| **03** | [03_domain_tasks_and_benchmarks_spec.md](file:///E:/Project_On_Lab/Research/Biomedicine/docs/specs/03_domain_tasks_and_benchmarks_spec.md) | Thiết kế 2 nhánh Track 1 & Track 2, đặc tả 4 miền dữ liệu sử dụng **100% tập train & 100% tập test**, giao thức **hội tụ có kiểm chứng** (cấm chọn epoch tùy tiện, cấm `torch.randint`, cấm cắt `[:512]`/`[:2000]`), Audit Stamp bắt buộc, và các cổng Go/No-Go định lượng. |
| **04** | [04_verification_and_test_suite_spec.md](file:///E:/Project_On_Lab/Research/Biomedicine/docs/specs/04_verification_and_test_suite_spec.md) | Kiến trúc 5 bộ test Zero-Trust xây dựng từ **tiêu chuẩn khoa học bên ngoài** (không viết theo code sẵn có): Guardrails, Math Invariants 1-1 với Lean 4, Baseline Fidelity (khớp `sklearn Ridge`, phương trình gốc), Protocol Contracts, và Convergence Sanity. |
| **05** | [05_repo_restructure_and_roadmap_spec.md](file:///E:/Project_On_Lab/Research/Biomedicine/docs/specs/05_repo_restructure_and_roadmap_spec.md) | Kế hoạch tái cơ cấu mạnh tay toàn bộ cấu trúc thư mục (dọn sạch mã di sản v1–v7 rối rắm, dựa vào lịch sử Git) và lộ trình 6 Phase có cổng duyệt bắt buộc của người dùng sau từng Phase. |

---

## 3. Luật Bất khả xâm phạm (Scientific Integrity Laws)

1. **Cấm baseline tự chế dưới tên paper Top Journal:** Nếu một baseline mang tên bài báo (`L2P`, `RanPAC`, `Neuron-Astrocyte`, `XdG`, `CBP`, `SI`, `EWC`, `Active Dendrites`), nó **bắt buộc** triển khai đúng cơ chế cốt lõi của bài báo đó. Không tồn tại tên lai tự chế (cấm `L2P-PromptPool`, cấm `NeuronAstrocyte` 2D). Nếu miền bài toán không phù hợp với bài báo gốc, **không đưa baseline đó vào miền đó**.
2. **Cấm cắt xén dữ liệu:** `100%` tập train phải đi qua vòng duyệt full-epoch; `on_task_end` nhận `100%` dữ liệu của task; đánh giá cuối cùng chạy trên `100%` tập test.
3. **Cấm chọn epoch tùy tiện:** Số epoch không được bịa cho vừa giờ chạy. Phải kiểm chứng hội tụ thực tế trên `Dense (Static)` (loss đi ngang + khớp mốc accuracy tài liệu) trước khi đóng băng cấu hình benchmark.
4. **Lean 4 thật trước PyTorch:** Mọi định lý phải chứng minh bằng quy nạp / bất đẳng thức thực sự khớp 1-1 với toán tử PyTorch (`0 sorry`, `0 custom axiom`, cấm định lý 1 dòng tầm thường).
5. **Contract Tests trước Implementation:** Viết bộ test khóa hợp đồng trước, chạy chứng minh nó **FAIL** trên code lỗi, rồi mới sửa code cho đến khi **100% PASS**.
6. **Báo cáo lỗi và điểm yếu trước:** Mọi báo cáo kết quả bắt buộc mở đầu bằng mục **Điểm yếu / Chỗ model thua / Giới hạn** trước khi nêu bất kỳ ưu điểm nào.
