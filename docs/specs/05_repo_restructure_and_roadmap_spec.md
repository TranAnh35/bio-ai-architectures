# Spec 05: Kế hoạch Tái cơ cấu Toàn diện Repository & Lộ trình 6 Phase Có Cổng Duyệt

---

## 1. Tái cơ cấu Mạnh tay Cấu trúc Repository (Git-Protected Clean Slate)

Toàn bộ lịch sử v1–v7 đã được lưu an toàn trên Git (`origin/dev`). Do đó, ta **tái cơ cấu mạnh tay**, xóa bỏ sự chồng chéo của các file cũ phình to (`baselines.py` 55 KB, `benchmarks.py` 48 KB, `colab_runner.py` 52 KB, `mgdan_layer.py` 40 KB) và tách thành các module **đơn trách nhiệm, ngắn gọn, dễ đọc kiểm toán trong 5 phút**:

### 1.1. Cấu trúc Đích (`src/candidate1_mgdan/`)

| File mới | Trách nhiệm duy nhất | Thay thế / Dọn bỏ file cũ |
|---|---|---|
| `syncytium.py` | Lõi `TripartiteAstrocyteSyncytium` + `BioDivisiveNorm` (khớp 1-1 Lean 4 T1–T6, 0 `.item()` sync, `tanh` readout, zeroable forward gate). | Rút gọn từ `tripartite_syncytium.py` + trích `BioDivisiveNorm` từ `mgdan_layer.py`. |
| `models_native.py` | Track 1 Native: `TripartiteMGDANNet` (có `d_plastic` overflow cho Permuted MNIST), `DenseMLP`, `StandardTransformer` (real QKV), `ResNet1D`. | Thay thế phần chồng chéo trong `tripartite_syncytium.py`, `baselines.py`, `transformer_dropin.py`, `biosignal_backbone.py`. |
| `models_dropin.py` | Track 2 Drop-In: `MLPWithAstrocyte`, `TransformerWithAstrocyte` (QKV+FFN & FFN-only), `ResNet1DWithAstrocyte`. | **Mới hoàn toàn** cho Benchmark Track 2. |
| `baselines_cl.py` | CL chuẩn gốc: `OnlineEWC`, `SynapticIntelligenceWrapper`, `CBP`, `CosineNCM`, `RanPAC` (100% data mini-batch Gram matrix). | Dọn sạch mã v1–v7 dư thừa trong `baselines.py`. |
| `baselines_bio.py` | Bio-AI & Prompt Top Journal chuẩn gốc: `XdG` (param-matched Oracle), `ActiveDendrites` (k-WTA + boosting), `L2P` (chỉ trên `ViT-B/16` thật), `NeuronAstrocyteTransformer` (chỉ trên Sequence thật — PNAS 2023). | Thay thế bản tự chế trong `published_baselines.py`. |
| `datasets.py` | Bộ tải dữ liệu 100% chuẩn xác cho 4 miền: CIFAR-100 (ViT-B/16 & ResNet-18), Fashion-MNIST, 20 Newsgroups (real token sequences, bỏ Hashing+SVD), UCI HAR (raw `[N, 9, 128]`), MNIST. | Gom gọn và chuẩn hóa từ 3 file rải rác cũ. |
| `protocols.py` | Giao thức huấn luyện & đánh giá chuẩn: `eval_static_iid`, `eval_split_class_il`, `eval_plasticity_stress`, `eval_asymmetric_revisiting` — **full-epoch `randperm`**, `CosineAnnealingLR`, **100% `on_task_end`**, **100% `X_te`**, **Audit Stamp bắt buộc**. | Thay thế hoàn toàn `benchmarks.py` cũ (xóa `[:512]`, `[:2000]`, `randint`). |
| `knockouts.py` | Thí nghiệm sinh học `KO4_IP3R2` chạy trực tiếp trên `TripartiteMGDANNet` mới. | Thay thế `theory_and_bio.py` cũ (vốn chạy `MGDANLayer` 1 tầng). |
| `diagnostics.py` | Giữ nguyên: Welch t-test, CI95, dormant ratio, effective rank, VRAM/FLOPs/EffSynOps audit. | Giữ nguyên. |
| `runner.py` | Điều phối sạch sẽ cho **Track 1** và **Track 2**, in Audit Stamp, lưu checkpoint crash-safe lên Drive, xuất báo cáo Markdown/JSON có timestamp. | Thay thế `colab_runner.py` cũ (xóa hoàn toàn mọi gọi `DeepMGDANNet`). |

* **Các file di sản bị xóa sạch khỏi `dev`** (lịch sử vẫn còn nguyên trên Git commit cũ): `mgdan_layer.py`, `config.py`, `transformer_dropin.py`, `biosignal_backbone.py`, `published_baselines.py`, `baselines.py`, `benchmarks.py`, `colab_runner.py`, `theory_and_bio.py`, `tests/test_mgdan_invariants.py`, `tests/test_baselines_authenticity.py`.
* **Notebook:** [notebooks/mgdan_colab_benchmarks.ipynb](file:///E:/Project_On_Lab/Research/Biomedicine/notebooks/mgdan_colab_benchmarks.ipynb) được viết lại gọn gàng theo đúng cấu trúc **Track 1A → Track 1B → Track 2 → Knockouts → Cell cuối in báo cáo ~3 KB** (không script phụ, không git push).

---

## 2. Lộ trình 6 Phase Có Cổng Duyệt Bắt buộc (Dừng sau MỖI Phase)

Tuyệt đối **không gộp nhiều Phase**. Kết thúc mỗi Phase, dừng lại báo cáo diff + kết quả tự kiểm chứng để bạn duyệt trước khi sang Phase kế tiếp:

| Phase | Nội dung thực hiện | Điều kiện vào (Entry) | Tiêu chí hoàn thành (Exit) |
|---|---|---|---|
| **Phase 0** *(Hiện tại)* | Viết trọn bộ 6 file đặc tả chi tiết trong `docs/specs/` (chưa sửa dòng code nào). | Yêu cầu đặc tả chi tiết của người dùng. | Người dùng đọc, góp ý và duyệt toàn bộ 5 file Spec 01–05. |
| **Phase 1** | Nâng cấp `formal/mgdan/MGDAN/TripartiteSyncytium.lean` chứng minh đủ 6 định lý thật `T1`–`T6` (Spec 01). | Phase 0 được duyệt. | `lake build` pass `0 errors, 0 warnings, 0 sorry, 0 axiom`; bạn duyệt chữ ký 6 định lý. |
| **Phase 2** | Viết trước 5 bộ test Zero-Trust (`tests/`, Spec 04) — chạy chứng minh Contract Tests **FAIL (đỏ)** trên code cũ. | Phase 1 được duyệt. | Bạn tự đọc & chạy `pytest` xác nhận bộ test thực sự khóa chặt yêu cầu. |
| **Phase 3** | Tái cơ cấu `src/candidate1_mgdan/`: xây dựng `syncytium.py`, `models_native.py`, `models_dropin.py`, `baselines_cl.py`, `baselines_bio.py` (Spec 01 & 02). | Phase 2 được duyệt. | `test_tripartite_math_invariants.py` và `test_baselines_fidelity.py` pass **100%**. |
| **Phase 4** | Xây dựng `datasets.py`, `protocols.py`, `knockouts.py`, `runner.py` và cập nhật `mgdan_colab_benchmarks.ipynb` (Spec 03). Dọn sạch file di sản. | Phase 3 được duyệt. | **100% cả 5 bộ PyTest PASS (`0 warnings`)** + chạy Calibration 1-seed xác minh hội tụ `Dense (Static)` + in đủ Audit Stamp. |
| **Phase 5** | Chạy thực nghiệm Track 1 & Track 2 trên Colab T4, trích xuất riêng output Cell cuối và viết **Báo cáo Phân tích Trung thực** (mở đầu bằng điểm yếu / chỗ thua / giới hạn). | Phase 4 được duyệt. | Đánh giá rõ ràng PASS/FAIL trên từng Gate 1–3 mà không che giấu. |
