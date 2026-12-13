# P3 Multi-Session Research Ledger

> **Quy tắc mở phiên:** Mọi phiên làm việc mới phải đọc `docs/p3_equation_spec.md` và file này trước tiên để tránh trôi ngữ cảnh và không lặp lại các hướng đã thất bại.

---

## 1. Trạng thái Hiện tại

- **Mốc hiện tại:** Hoàn tất **Mốc 1 & Mốc 2** — đã đóng băng hệ phương trình P3 trong `docs/p3_equation_spec.md` (kèm ADR #3: thống nhất $\lambda_m = \gamma_m^{-1} - 1 = \operatorname{expm1}(\min(\alpha \tilde{a}_m, 16))$ và Step-Level Woodbury Projection bảo toàn trực giao dưới AdamW), cài đặt `src/candidate1_mgdan/p3_syncytium.py` (`P3Layer`, `P3Net`), khóa whitelist tham số bằng máy trong `tests/test_repo_guardrails.py`, và pass toàn bộ bộ test 5 tầng trong `tests/test_p3_syncytium.py`.
- **Việc duy nhất tiếp theo (Mốc 3):** Chạy thực nghiệm "sống còn" không shortcut trên RTX 3050 (Static CIFAR-100, Split FMNIST, Streaming FMNIST, Permuted MNIST & Ablations `P3 Full` vs `w/o Modulation` vs `w/o Interlaminar` vs `DenseMLP`/`ACIL`/`CBP`).

---

## 2. Mốc Lịch sử & Hạ tầng Tái sử dụng

- **Checkpoint lịch sử MGDAN cũ:** commit `1890e18` trên nhánh `dev` (82/82 tests pass, ruff sạch).
- **Tài sản sạch giữ lại cho P3:**
  - Bộ baselines SOTA đã sửa sạch bug: `src/candidate1_mgdan/baselines_cl.py` (`OnlineEWC`, `SI`, `LwF`, `AGEM`, `DER`, `RanPAC`, `ACIL`, `CBP`, `DenseMLP`) và `baselines_bio.py` (`ActiveDendrites`, `XdG`, `NeuronAstrocyte`).
  - Bộ datasets & protocols đã sửa lỗi (không leakage, có streaming không boundary): `src/candidate1_mgdan/datasets.py`, `protocols.py`, `diagnostics.py`, `docs/specs/06_benchmark_fidelity_spec.md`.
  - Hạ tầng kiểm chứng sinh học Stage 5 trên 14 phim 2-photon thật: `src/candidate1_mgdan/bio_validation.py`, `scripts/validate_rupprecht2024.py`, `data/rupprecht2024/*.tif`.

---

## 3. Các Bài học Thất bại của MGDAN Cũ (Cấm lặp lại)

| Lỗi gốc rễ đã đo trên RTX 3050 | Bằng chứng thực nghiệm (commit `1890e18`) | Bài học bắt buộc cho P3 |
|---|---|---|
| **Shortcut `x_hat` che lỗi biểu diễn** | Split FMNIST `dual`: `sens=80.2%` nhưng `glia=55.6%`, kéo tổng xuống `77.4%` | Cấm hoàn toàn nhánh tắt `x_hat` trong đánh giá lõi P3 |
| **`top_k` hard-routing vứt 75% chiều** | Trên `DC3_local` (không `x_hat`), tắt `ForwardGain` tăng acc `67.7% → 72.9% (+5.2%)` | Dùng điều biến mềm thay vì cắt cứng `top_k` |
| **Xẹp hạng `W_down` dưới CE 2-lớp tuần tự** | Feature tĩnh `DC3` đạt `78.4%`, nhưng học liên tiếp tụt xuống `67.7%` | Phương trình P3 phải chống rank collapse ở cấp biểu diễn/cập nhật |
| **>20 tham số heuristic nhạy thang đo** | `local_decay_k=7e-4` chỉ khớp ~4.000 step CIFAR-100; `loss_thresh=0.85` vô nghĩa với MSE | Khóa whitelist tối đa ~2–4 tham số vật lý bằng unit test |
| **Lean toy không bảo đảm accuracy sâu** | 15 module Lean `0 sorry` nhưng vẫn thua `DenseMLP` (-5% IID), `ACIL` (-10%), `CBP` (-5.2%) | Dùng Differential Reference Test (`float64`) + `gradcheck` + thực nghiệm sạch làm thước đo chính |

---

## 4. Nhật ký Thí nghiệm P3

*(Chưa có thí nghiệm P3 — sẽ điền từ Mốc 3 kèm commit SHA, seed, 4 trục Pareto và báo cáo điểm thua trước.)*
