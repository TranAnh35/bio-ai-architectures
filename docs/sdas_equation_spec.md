# SDAS Frozen Equation Specification — Superposed Dendrite–Astrocyte Syncytium

**Trạng thái:** `FROZEN — ADR #1–#5 APPROVED & IMPLEMENTED`  
**Code & Proofs:** `src/sdas/syncytium.py` (`SyncytiumLayer`, `SDASNet`), `formal/mgdan/MGDAN/SDASTheorems.lean` (5 theorems, 0 `sorry`), `tests/test_sdas_syncytium.py`  
**Tầm nhìn gốc:** Ứng viên 1 trong `b_n_chi_n_l_c_bio_ai_chu_n_nature.html` — hợp nhất nhánh gai dùng chung và mạng lưới Syncytium $M$ tế bào hình sao chồng chập không gian con xuyên tầng trong **1 hệ phương trình duy nhất với đúng 2 tham số vật lý (`tau`, `alpha`)**.

---

## 1. Hệ Phương trình Hợp nhất (4 phương trình, 0 tham số heuristic, 0 `x_hat` shortcut)

### (Eq. 1) Forward — Syncytium Xuyên tầng & Điều biến Bậc bốn $T_{ijkl}$ (`train == eval` bit-exact)
Đặt $\hat{x}^{(l)} = \text{RMSNorm}(x^{(l)})$. Với $M$ tế bào hình sao ($q^{(0)} = 0$):
$$r^{(l)}(x) = U^{(l)} \hat{x}^{(l)} \in \mathbb{R}^M, \qquad q^{(l)}(x) = \text{RMSNorm}\!\big(r^{(l)}(x) + q^{(l-1)}(x)\big) \in \mathbb{R}^M$$
$$u^{(l)}(x) = \phi\!\big(W^{(l)} \hat{x}^{(l)}\big), \qquad g^{(l)}(x) = 1 + \tanh\!\big(B^{(l)} q^{(l)}(x)\big), \qquad y^{(l)}(x) = g^{(l)}(x) \odot u^{(l)}(x)$$
*(với $\phi = \text{SiLU}$ ở tầng ẩn, $\phi = \text{Identity}$ ở tầng logits cuối `is_output=True`; $B^{(l)}(0) = 0 \implies g^{(l)} \equiv 1$ lúc khởi tạo).*

### (Eq. 2) Động lực học Astrocyte Chậm — Sanger/Oja Trực giao & Nợ Chuyển hóa (`training=True`)
$$R = \hat{X}(U^{(l)})^\top, \qquad e_m = \frac{1}{B}\sum_{b=1}^B R_{b,m}^2$$
$$U^{(l)} \leftarrow \text{row-normalize}\!\left(U^{(l)} + \frac{1}{\tau}\text{diag}(\gamma^{(l)})\Big[\frac{1}{B}R^\top\hat{X} - \text{tril}\!\left(\frac{1}{B}R^\top R\right)U^{(l)}\Big]\right)$$
$$a_m^{(l)} \leftarrow a_m^{(l)} + \frac{1}{\tau}\,\gamma_m^{(l)}\,\frac{e_m}{\sum_j e_j + \varepsilon}$$

### (Eq. 3) Cân bằng Nội môi Syncytium & Step-Level Woodbury (Lean `SDAS_2`, `SDAS_3`)
$$\tilde{a}_m^{(l)} = a_m^{(l)} - \min_j a_j^{(l)} \ge 0, \qquad \gamma_m^{(l)} = \exp(-\alpha \tilde{a}_m^{(l)}) \in (0, 1]$$
$$\lambda_m = \gamma_m^{-1} - 1 = \operatorname{expm1}\!\big(\min(\alpha \tilde{a}_m^{(l)}, 16)\big), \qquad \tilde{U} = \text{diag}(\sqrt{\lambda})\, U^{(l)}$$
$$\Delta W^{\text{eff}} = \Delta W - (\Delta W \tilde{U}^\top)(I_M + \tilde{U}\tilde{U}^\top)^{-1}\tilde{U}, \qquad \Delta B_{:, m}^{\text{eff}} = \gamma_m^{(l)} \Delta B_{:, m}$$

### (Eq. 4) Coverage-Adaptive WP + TP Fusion & Batch-Active Local CE (ADR #4 & #5, Lean `SDAS_1`, `SDAS_4`)
- Cập nhật trực tuyến không dùng `on_task_end`, dùng chính hằng thời gian `1/tau` của SDAS:
  $$\text{cov}_{\text{ema}} \leftarrow \left(1 - \frac{1}{\tau}\right)\text{cov}_{\text{ema}} + \frac{1}{\tau}\,\frac{|S_b|}{C}, \qquad \mu_c \leftarrow \left(1 - \frac{1}{\tau}\right)\mu_c + \frac{1}{\tau}\,\overline{\hat{h}}_c \quad (\forall c \in S_b)$$
- Loss cục bộ zero-sync: $\mathcal{L}_{\text{local}} = \text{CE}(\text{mask}_{S_b}(\text{logits}), y)$.
- Suy luận `eval()` hợp nhất thích nghi theo độ phủ (0 tham số mới):
  $$\text{score}(x) = w_{\text{WP}}\,\text{zscore}(\text{WP}(x)) + (1 - w_{\text{WP}})\,\text{zscore}(\hat{h}(x)\hat{\mu}^\top), \qquad w_{\text{WP}} = \text{clip}(\text{cov}_{\text{ema}}, 0, 1)$$

---

## 2. Whitelist Tham số Đóng băng (`SyncytiumLayer.__init__`)

| Tham số | Loại | Ý nghĩa | Miền |
|---|---|---|---|
| `d_in`, `d_out` | Kiến trúc | Chiều vào / ra | `int >= 1` |
| `num_astrocytes` ($M$) | Kiến trúc | Số tế bào hình sao | `int >= 1` |
| `is_output` | Kiến trúc | Tắt `SiLU` cho tầng logits cuối | `bool` |
| `tau` ($\tau$) | **Vật lý (1/2)** | Hằng thời gian chậm | `float > 1.0` |
| `alpha` ($\alpha$) | **Vật lý (2/2)** | Cường độ củng cố chuyển hóa | `float >= 0.0` |
| `use_modulation`, `use_interlaminar` | Cờ Ablation | Bật/tắt $T_{ijkl}$ & liên thông dọc | `bool` |

---

## 3. Decision Log (ADR #1–#5)

| Ngày | Quyết định | Lý do | Trạng thái |
|---|---|---|---|
| 2026-12-13 | **ADR #1:** Chọn hướng 1 hệ phương trình hợp nhất (trước gọi là P3), bỏ Lean-first rời rạc & hard speed gate | MGDAN cũ chắp vá >20 tham số heuristic & phụ thuộc `x_hat` | Accepted |
| 2026-12-13 | **ADR #2:** Trí nhớ chồng chập không gian con ($U \in \mathbb{R}^{M \times d}$) + mạng Syncytium $M$ tế bào hình sao xuyên tầng | Bỏ chia ô cố định (PackNet/MoE), giữ 100% nơ-ron dùng chung, giảm RAM $H/M$ lần | Accepted |
| 2026-12-13 | **ADR #3:** $\lambda_m = \gamma_m^{-1} - 1 = \operatorname{expm1}(\min(\alpha \tilde{a}_m, 16))$ + Step-Level Woodbury Projection $\Delta W^{\text{eff}}$ | Bảo toàn trực giao chính xác dưới AdamW (`0.0% -> 93.8%` trên 2-task shared-bg, Lean `SDAS_2`) | Accepted |
| 2026-12-13 | **ADR #4:** Online `1/tau` hidden prototype TP (+10 KB trên `h`, zero `x_hat`) + vectorized Batch-Active CE | Giải bài toán WP × TP (Lean `SDAS_1`): Split FMNIST 3-seed đạt `62.95%` vs `DenseMLP_TP 31.86%` (`+31.1%`) | Accepted |
| 2026-12-13 | **ADR #5:** Chính thức đổi tên thành **SDAS (`SyncytiumLayer`, `SDASNet`)**, thêm Coverage-Adaptive Blending `w_wp = cov_ema` (Lean `SDAS_4`), và Stage 5 IP3R2-KO `0.1x alpha` (Lean `SDAS_5`) | Khôi phục Permuted MNIST (`94.36% -> 96.69%`), nâng Split FMNIST (`62.95% -> 68.51%`) & CIFAR-100 (`66.64% -> 68.18%`) với **0 tham số mới**, đồng thời xóa sạch code MGDAN cũ | Accepted |
