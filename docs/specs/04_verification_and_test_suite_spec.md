# Spec 04: Kiến trúc Hệ thống Kiểm thử Zero-Trust (`tests/`)

---

## 1. Nguyên tắc Xây dựng Test (Viết từ Tiêu chuẩn Bên ngoài — Cấm Viết theo Code Có Sẵn)

Lỗi lớn nhất trước đây là viết test chỉ kiểm tra `output.shape` và `torch.isfinite` sau khi đã viết code. Toàn bộ hệ thống test mới được chia thành **5 file độc lập**, xây dựng trực tiếp từ **đặc tả toán học (Spec 01), phương trình paper gốc (Spec 02) và hợp đồng giao thức (Spec 03)** — và **phải được viết & chạy FAIL (đỏ) TRƯỚC khi sửa code thực thi**.

---

## 2. Chi tiết 5 Bộ Test Bắt buộc

### Suite 1: `tests/test_repo_guardrails.py` (Kỷ luật Repo & Lean 4)
* `test_no_versioned_file_clones`: Cấm mọi file `*_v2.py`, `*_v3.py`, `*_old.py` trong `src/`.
* `test_lean4_zero_sorry_and_zero_custom_axiom`: Quét toàn bộ `formal/mgdan/MGDAN/*.lean` — bắt buộc `0 sorry`, `0 axiom` toàn cục.
* `test_always_loaded_rules_budget`: Kiểm tra ngân sách byte của `GEMINI.md` + `.agents/rules/bio-ai-research-standards.md` $\le 5{,}500$ bytes.

### Suite 2: `tests/test_tripartite_math_invariants.py` (Khớp 1-1 với Lean 4 T1–T6)
* `test_t1_multilayer_exact_static_equivalence`: Khởi tạo `TripartiteMGDANNet` với `u_gain=0, b_shift=0, V_mem=0` (dùng `tanh` readout) → đầu ra khớp tuyệt đối (`atol=1e-6`) với thân tĩnh nhiều tầng (không còn sai số bias `0.5 * L_max`).
* `test_t2a_hard_zeroable_subspace_suppression`: Với `u_gain << 0`, cổng nhân `ReLU(1 + tanh(g))` thực sự tiến về `0.0` (`< 1e-4`), chứng minh giả thiết T2a đúng trong PyTorch.
* `test_t3_cross_layer_metabolic_lock_suppresses_all_layers`: Khóa lãnh thổ $m$ ($E_m = 0$) → gradient của `u_gain[:, m, :]`, `b_shift[:, m, :]`, và `V_mem[m]` ở **tất cả $L$ tầng** đều bị nén `< 0.05`.
* `test_t4_forward_gain_strict_separation`: Hai ngữ cảnh có cùng pre-activation `z` nhưng gain khác nhau tạo khoảng tách đầu ra khớp đẳng thức $|z \cdot \alpha \cdot (g_B - g_A)|$.
* `test_t5_full_parameter_audit_matches_formula`: Tổng `trainable_params` khớp chính xác công thức `T5` (tính đủ `u_gain`, `b_shift`, `V_mem`, `keys`).
* `test_t6_vectorized_welford_exact_and_zero_item_sync`: (1) `inspect.getsource` cấm `.item()` trong `route()` và `_vectorized_key_update()`; (2) kết quả `index_add_` khớp tuyệt đối (`atol=1e-6`) với trung bình tuần tự trên batch ngẫu nhiên có lặp lớp.
* `test_strict_zero_label_zero_taskid_at_eval`: Ở `model.eval()`, gọi `model(x)` và `model(x, targets=fake_targets)` phải cho đầu ra **giống nhau từng bit (`torch.equal`)** và không làm thay đổi bất kỳ buffer nào (`keys`, `raw_key_sum`, `metabolic_budget`).

### Suite 3: `tests/test_baselines_fidelity.py` (Xác thực Đúng Paper Gốc — Không Chấp nhận Bản Tự Chế)
* `test_ranpac_matches_sklearn_ridge_exact`: Chạy `RanPACBaseline.on_task_end` trên **100% tập dữ liệu** (chia 2 task tuần tự) → kiểm tra `W_out` khớp `sklearn.linear_model.Ridge(alpha=ridge_lambda, fit_intercept=False)` với sai số `< 1e-4`.
* `test_online_ewc_full_data_fisher_exact`: Kiểm tra `Online-EWC` ước lượng Fisher trên **toàn bộ `N` mẫu** của task (không cắt 512) và phạt đúng $\frac{\lambda}{2} \sum F_k (\theta_k - \theta_k^*)^2$.
* `test_si_path_integral_exact`: Kiểm tra tích lũy $\Omega_k > 0$ và phạt bậc hai chính xác sau `on_task_end`.
* `test_cbp_unit_replacement_exact`: Kiểm tra sau `maturity_threshold` bước, đơn vị có `utility` thấp nhất bị reset trọng số vào ngẫu nhiên và trọng số ra bằng `0.0`.
* `test_standard_transformer_has_trainable_qkv`: Kiểm tra `StandardTransformer` và `TransformerWithAstrocyte` có `nn.MultiheadAttention` với trọng số $W_Q, W_K, W_V, W_O$ nhận gradient khác 0 sau `backward()`.
* `test_active_dendrites_kwta_and_boosting`: Kiểm tra k-WTA chính xác VÀ cơ chế **boosting** tăng điểm ưu tiên cho các neuron ít hoạt động (duty cycle thấp).
* `test_xdg_param_match_and_mask_orthogonality`: Kiểm tra `XdG` khớp số tham số $\le 5\%$ với `Tripartite-MGDAN` và mặt nạ 80%-sparse khác biệt giữa các `task_id`.
* `test_l2p_real_vit_prompt_prepending_and_class_mask`: Kiểm tra `L2P` bọc backbone `ViT` thật (backbone đóng băng `requires_grad=False`, chỉ `prompt_keys`, `prompts`, `head` có `requires_grad=True`), chèn prompt vào chuỗi patch token, và class-masked CE chặn gradient lớp cũ.
* `test_neuron_astrocyte_pnas2023_sequence_state_recurrence`: Kiểm tra `NeuronAstrocyteTransformer` thực sự tích lũy trạng thái astrocyte theo chiều thời gian chuỗi (`L` bước), đầu ra tại vị trí $t$ phụ thuộc nhân quả vào các token trước đó qua ma trận trạng thái $G_t$, và **không** áp dụng cho input 2D.

### Suite 4: `tests/test_benchmark_protocol_contracts.py` (Khóa Hợp Đồng Giao thức Thực nghiệm)
* `test_no_randint_subsampling_full_epoch_coverage`: Dùng mock dataset đếm số lần từng chỉ số mẫu $i \in \{0, \dots, N-1\}$ được thấy sau $E$ epochs → bắt buộc **mỗi mẫu được thấy đúng $E$ lần** (`train_samples_seen == E * N`).
* `test_on_task_end_receives_100_percent_task_data`: Dùng spy model ghi nhận `x_task.shape[0]` trong `on_task_end` → bắt buộc bằng **100% số mẫu của task** (bắt chết lỗi `Xt[:512]`).
* `test_eval_uses_100_percent_test_set`: Kiểm tra `test_samples_eval == len(X_te)` trên cả `eval_static_iid`, `eval_split_class_il`, và `eval_plasticity_stress` (bắt chết lỗi `X_te[:2000]`).
* `test_audit_stamp_mandatory_fields`: Mọi hàm eval bắt buộc trả về đủ các trường: `model_class`, `trainable_params`, `epochs_completed`, `train_samples_seen`, `train_dataset_size`, `test_samples_eval`, `test_dataset_size`, `final_train_loss`.
* `test_single_unified_architecture_across_all_suites`: Quét mã nguồn `runner.py` — **cấm** sự xuất hiện của `DeepMGDANNet` hay `MGDANLayer` cũ trong bất kỳ suite nào; mọi suite Track 1 đều dùng `TripartiteMGDANNet` / `TransformerTripartiteMGDAN`.
* `test_track2_dropin_registry_complete`: Xác minh Track 2 có đủ cả 3 cặp A/B (`MLP` vs `MLPWithAstrocyte`, `Transformer` vs `TransformerWithAstrocyte`, `1D-ResNet` vs `ResNet1DWithAstrocyte`).

### Suite 5: `tests/test_convergence_sanity.py` (Kiểm chứng Hội tụ Thực tế)
* `test_dense_converges_on_synthetic_and_small_real`: Chạy `eval_static_iid` với `CosineAnnealingLR` → xác minh `final_train_loss < 0.2 * initial_train_loss` và accuracy vượt ngưỡng hội tụ.
* `test_l2p_and_ranpac_no_artificial_collapse`: Trên bài toán 2-task tách biệt, xác minh `RanPAC` và `L2P` đều giữ `old_tasks_ret > 0.50` (chứng minh không bị cắt dữ liệu hay thiếu class-mask).

---

## 3. Lệnh Tự Kiểm chứng Cho Người Dùng
Người dùng có thể tự chạy độc lập bất cứ lúc nào để xác nhận 100% không có gian lận:
```powershell
cd formal\mgdan; C:\Users\VoDanhDay\.elan\bin\lake.exe build
cd E:\Project_On_Lab\Research\Biomedicine
C:\Users\VoDanhDay\miniconda3\envs\da_har\python.exe -m pytest tests\ -v
```
**Tiêu chí Hoàn thành (Done Criteria — Spec 04):** 100% test ở cả 5 suite PASS với `0 warnings`, `0 skipped`, và **không sửa test để ép pass**.
