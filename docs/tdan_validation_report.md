# TDAN (`ADR-009`) — Báo Cáo Thẩm Định Khoa Học Toàn Diện & Hồ Sơ Xuất Bản

> **Kiến trúc Hoạt động Duy nhất:** `TDAN` — Zero-Magic-Number Canonical `TripartiteRecurrentNet` & `CanonicalAstrocyte` (`src/tdan/core.py`, `src/tdan/triton_kernels.py`, nhánh `feat/dual-compartment-scale`, mã nguồn khóa cứng bởi **AST ML Blacklist** + **AST Zero-Magic-Number Guardrail** trong `tests/test_repo_guardrails.py`).  
> **Chứng nhận Hình thức Lean 4:** `formal/tdan/` — **4 module đồng bộ 1–1 với mã nguồn hiện hành** (`CanonicalCore.lean`, `AsymmetricLiRinzel.lean`, `LocalPlasticity.lean`, `Ca2Dynamics.lean`), `lake build` PASS (`6578 jobs`, `0 sorry / 0 admit / 0 custom axiom`, `#print axioms`: `[propext, Classical.choice, Quot.sound]`).  
> **Nguồn số liệu tái lập bất biến:**
> - Tier-1 Bio-Native Core (5 seeds, Colab Pro T4, commit `76db829`): `outputs/benchmark_suite_76db829/{summary.md, results_store.json, tier1_paired_stats.json, pharmacology_5seed.json, trajectories_real_eeg.json}`
> - Tier-2 Frozen Honest Boundary (3 seeds, 0 tinh chỉnh, commit `7fe2d16`) & Tăng tốc CUDA Graph CHB-MIT: `outputs/benchmark_suite_7fe2d16/{summary.md, results_store.json, chbmit_speedup.json}`
> - Bộ 4 hình vector chuẩn xuất bản (PDF + 300-DPI PNG): `outputs/paper_figures_76db829/fig{1..4}_*.{pdf,png}` (tái sinh 100% từ JSON qua `scripts/generate_paper_figures.py`).

---

## 1. Điểm Yếu, Kết Quả Âm Tính & Biên Giới Trung Thực (Weaknesses First)

Tuân thủ nguyên tắc báo cáo điểm yếu trước điểm mạnh (`AGENTS.md` §3 & `GEMINI.md` #7), toàn bộ đóng góp của TDAN phải được đọc trong đúng **biên giới thực nghiệm đã xác nhận qua 5 seeds**:

1. **Giới hạn trần của Học Cục Bộ Kolen–Pollack trên Phân lớp Tĩnh Phi-Sinh-Học (Tier-2 Frozen Boundary — 0 tinh chỉnh):**
   - Trên cả 3 tập phi-sinh-học (`SHD`, `pMNIST`, `sCIFAR-10`, 3 seeds, `~286k–395k` tham số, 0 tinh chỉnh), `TripartiteRecurrentNet` thua rõ đối thủ Backprop/BPTT+AdamW (`SmallGRU`: `0.2297 vs 0.8009` trên SHD, `0.6772 vs 0.9481` trên pMNIST, `0.3139 vs 0.6046` trên sCIFAR-10) và thua cả `EPropRSNN` (dùng cùng 1 bộ siêu tham số cố định `alpha=0.90, lr=0.015` và kết nối dày 1 tầng truyền phản hồi trực tiếp `B_fb`, tránh suy hao chiều sâu Kolen–Pollack 2 tầng trên pMNIST/sCIFAR-10 và tránh gather thưa `branch_idx` trên SHD 700 kênh).
   - Ngay trên pha đầu tiên `A0` của `Sleep-EDF-20` (trước khi đảo luật), `TDAN_Full` (`0.5837`) vẫn thấp hơn `SmallGRU` (`0.7859`) và `DenseMLP` (`0.7394`).
2. **Độ tin cậy sinh học trên chuột thật Duss et al. (2026) giữ trung thực cấp `L2` (chưa lên `L1`):**
   - Khi dùng hoàn toàn 0 tham số khớp theo dữ liệu (`CanonicalAstrocyte(6)` khởi tạo nhị phân + readout NNLS 6 kênh 60/40 trên 16/16 phiên chuột thật), `LiRinzel_Astrocyte6` (`Comb r = 0.7814 / R² = +0.4341, Opto r = 0.8739 / R² = -0.7147, DesMAE = 0.5233`) đạt `PASS` Anti-Tautology (`WorstNull = +0.0355 <= 0.05`) nhưng vẫn kém nhẹ `LinearEMA_Astrocyte6` (`Comb r = 0.7984 / R² = +0.4831, DesMAE = 0.5200`).
   - Lợi thế của `CanonicalAstrocyte` bộc lộ rõ nhất ở **điều biến mạch có phản hồi khép kín** (5/5 đấu trường chuỗi có giám sát) thay vì khớp open-loop biên độ huỳnh quang FOV quần thể.
3. **Phân vai Nhánh gai vs Tế bào hình sao & Phương sai giữa các Seed trên 5 Seeds:**
   - **CHB-MIT 65h (5 seeds):** `TDAN_wo_Dendrite` (`0.3241 ± 0.0476` AUPRC) nhỉnh nhẹ hơn `TDAN_Full` (`0.3108 ± 0.0476`, `p = 0.177`), cho thấy trên bài toán phát hiện cơn động kinh đơn pha dài giờ, **chính `CanonicalAstrocyte` là động lực chủ đạo** (`+14.0 pts` vs `Point_LocalOnly`, `p = 0.0285`), còn nhánh gai cộng hưởng đóng vai trò chính ở bài toán chuyển mạch/chống quên (`Sleep-EDF`). Ngoài ra, `TDAN_Full` có `Event F1 = 0.3031 / FAR/h = 0.73`, thấp hơn `EPropRSNN (0.4938 / 0.31)` và `wo_Astro (0.4377 / 0.28)`; và `DenseMLP` giữ AUROC cao nhất (`0.9146`, `p = 0.0072`). Chênh lệch AUPRC `TDAN_Full` vs `LinearEMA` (`+0.0797, p = 0.185`) và `wo_Astro` (`+0.0964, p = 0.102`) có độ lớn hiệu ứng cao nhưng bị phương sai chéo seed lớn ở nhóm kiểm soát (`sd = 0.073–0.086`) kéo về vùng cận biên ở `n = 5`.
   - **Sleep-EDF-20 Hard Rule-Flip (5 seeds):** `TDAN_Full` thắng có ý nghĩa thống kê trước `LinearEMA_Astro` (`p = 0.0271` Avg F1, `p = 0.0190` BWT) và cả 3 đối thủ ML (`p <= 0.0070`), nhưng hiệu ứng `Avg F1` trước `wo_Dendrite` (`+0.0378, p = 0.123`), `wo_Astro` (`+0.0268, p = 0.148`), và tương tác 2×2 (`+0.0307, p = 0.171`, dương trên `4/5` seeds) vẫn mang phương sai `sd = 0.033–0.043` ở `n = 5`.
   - **Can thiệp Cx43 trên tác vụ focal 5 seeds:** Khóa khe nối Cx43 gây ứ đọng đỉnh `a=0` có ý nghĩa cao (`+0.0940, p = 0.0025`) và triệt tiêu `100.0%` sóng nút xa trên `5/5` seeds, còn độ sụt chính xác tác vụ (`0.7852 -> 0.5859`, `delta = +0.1992`) ở mức `p = 0.0747` vì 1/5 seed (`seed 1`) tự dựa vào lãnh thổ `a=0` thay vì sóng xa.
   - **Tầng đọc ra & Tốc độ tuyệt đối:** Tầng đọc ra cuối PV-WTA tương đương đại số `softmax`+CE và được khai báo trung thực cấp **L3** (cô lập hoàn toàn khỏi lõi L2). Tốc độ huấn luyện `CHB-MIT 65h` sau hợp nhất Triton + CUDA Graph đạt `87.32 s` (`7.81×` nhanh hơn eager), nhưng vẫn chậm hơn cuDNN `SmallGRU` (`10.9 s`) do phép gather thưa `branch_idx`.

---

## 2. Kiến Trúc Cốt Lõi `ADR-009` & Chứng Nhận Hình Thức Lean 4

`src/tdan/core.py` và `src/tdan/triton_kernels.py` vượt qua kiểm toán máy tĩnh **AST ML Blacklist** (0 `Adam/AdamW/LayerNorm/RMSNorm/ReLU/softmax/cross_entropy/.backward()`) và **AST Zero-Magic-Number Guardrail** (chỉ cho phép `{0, 0.5, 1, 2, 3, 4}`, `eps <= 1e-6`, và đúng 2 tham số tối ưu mặc định `lr, wd`; cấm toàn bộ hằng số float cấp module và `.clamp()` đóng khung):

| Module Lean 4 (`formal/tdan/TDAN/`) | Mã nguồn khớp 1–1 | Định lý sâu đã chứng nhận (`0 sorry / 0 admit / 0 axiom`) |
| :--- | :--- | :--- |
| `CanonicalCore.lean` | `src/tdan/core.py` | **Định lý #7:** Ổn định nghỉ Hill-4 ($\phi(0)=\phi'(0)=0$), kẹp Taylor $1-s/2 \le \phi_1(s) \le 1$, bất biến lồi $[0,1]^2$ không điều kiện (0 clamp, 0 CFL) & tiêu tán $L^2$ có trọng số chuỗi 1D Cx43 ($\kappa$ đồng nhất). **Định lý #8:** Co RMS chặt $<1$ và chặn phổ $[S^{-3}, S^{-1}]$ của shunting mượt $v/\sqrt{1+\overline{v^2}}$, tính đơn vị $d'(0)=1$ & 1 nhánh $u/(1+u^4)$ tuân Luật Dale giải XOR (vs bất khả thi của mọi nơ-ron điểm đơn điệu/phản đơn điệu). |
| `AsymmetricLiRinzel.lean` | `src/tdan/core.py`, `src/tdan/astrocyte_ca.py` | **Định lý #6:** Trần sắc toàn cục $\frac{R^R}{(R+1)^{R+1}}$ & trần ràng buộc $\alpha(1-\alpha)^R$ của pha trơ đối xứng vs khả đạt kiến thiết tổng quát của ODE bất đối xứng $\dot{r} = k_{\text{inact}}c(1-r) - k_{\text{rec}}r$ và định luật giao cắt $c^* > 1 - 1/\rho$. |
| `LocalPlasticity.lean` | `src/tdan/core.py` | **Định lý #3:** Co mũ căn chỉnh tương hỗ Kolen–Pollack $\|W^+ - B^+\|_2^2 = (1-\eta\Phi\lambda_{\text{kp}})^2\|W-B\|_2^2$ (0 weight transport) và hạ giảm Lyapunov cục bộ dưới metaplasticity Benna–Fusi $1/(1+\gamma_m W^2)$ (áp dụng tại $\Phi=1, \gamma_m=1$). |
| `Ca2Dynamics.lean` | `src/tdan/astrocyte_ca.py` | **Định lý #2:** Dạng Dirichlet đồ thị Cx43, nguyên lý cực đại rời rạc, tiêu tán Lyapunov dưới ngưỡng và bất khả khóa cứng trạng thái dừng của hệ 2 biến $(c, r)$. |

---

## 3. Kết Quả Thực Nghiệm 5-Seed Tier-1 (Colab Pro T4, `76db829`)

### 3.1 `Sleep-EDF-20` Hard Rule-Flip Continual Shift (`H = 384, ~232k params`, 5 seeds)

| Model | Params | Avg Macro-F1 (5 seeds) | BWT (5 seeds) | A0 → A1 | B1 | Paired `p` vs `TDAN_Full` (Avg F1 / BWT) |
| :--- | ---: | ---: | ---: | :---: | ---: | :---: |
| **`TDAN_Full`** | **232,361** | **`0.5475 ± 0.0276`** | **`-0.1271 ± 0.0729`** | `0.5837 → 0.4565` | `0.6384` | — |
| `TDAN_wo_Astro` | 233,245 | `0.5207 ± 0.0128` | `-0.2332 ± 0.0246` | `0.6460 → 0.4128` | `0.6286` | `0.1479` / **`0.0483`** |
| `TDAN_Point_LocalOnly` | 233,477 | `0.5135 ± 0.0177` | `-0.2425 ± 0.0409` | `0.6451 → 0.4026` | `0.6245` | `0.0928` / **`0.0279`** |
| `TDAN_LinearEMA_Astro` | 232,331 | `0.5122 ± 0.0126` | `-0.2172 ± 0.0294` | `0.6144 → 0.3971` | `0.6273` | **`0.0271`** / **`0.0190`** |
| `TDAN_wo_Dendrite` | 232,369 | `0.5096 ± 0.0331` | `-0.2305 ± 0.0700` | `0.6176 → 0.3870` | `0.6322` | `0.1228` / `0.0937` |
| `SmallGRU` *(BPTT+AdamW)* | 232,923 | `0.4811 ± 0.0055` | `-0.4771 ± 0.0219` | `0.7859 → 0.3088` | `0.6534` | **`0.0070`** / **`0.0010`** |
| `EPropRSNN` *(Local)* | 232,565 | `0.4694 ± 0.0259` | `-0.4188 ± 0.0280` | `0.7352 → 0.3164` | `0.6223` | **`0.0030`** / **`0.0006`** |
| `DenseMLP` *(BP+AdamW)* | 232,055 | `0.4343 ± 0.0036` | `-0.4888 ± 0.0096` | `0.7394 → 0.2506` | `0.6179` | **`0.0008`** / **`0.0004`** |

- **Phân rã nhân tố 2×2 (5 seeds):** `Full - Point_LocalOnly = +0.0339`, `Full - LinearEMA = +0.0352 (p = 0.0271, 95% CI [+0.0065, +0.0639])`, `2×2 Interaction = +0.0307 (dương trên 4/5 seeds, p = 0.171)`, quên ít hơn **`3.75×`** so với `SmallGRU` (`-0.1271` vs `-0.4771`).

### 3.2 `CHB-MIT 65h` Real Clinical EEG (`H = 512, ~374k params, T = 3610`, 5 seeds)

| Model | Params | Test AUPRC (5 seeds) | Test AUROC (5 seeds) | Event F1 | FAR/h | Peak VRAM (MB) | Paired `p` vs `TDAN_Full` (AUPRC) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `SmallGRU` *(BPTT+AdamW)* | 373,878 | `0.3277 ± 0.0865` | `0.9048 ± 0.0158` | `0.4002` | `0.38` | `313.6` | `0.6416` *(hòa thống kê)* |
| `TDAN_wo_Dendrite` | 375,338 | `0.3241 ± 0.0476` | `0.8943 ± 0.0137` | `0.3154` | `0.72` | `71.6` | `0.1766` |
| **`TDAN_Full`** | **373,798** | **`0.3108 ± 0.0476`** | **`0.8972 ± 0.0051`** | `0.3031` | `0.73` | **`69.5`** *(46.1 standalone)* | — |
| `DenseMLP` *(BP+AdamW)* | 373,862 | `0.2814 ± 0.0181` | `0.9146 ± 0.0057` | `0.3361` | `0.41` | `386.2` | `0.2745` |
| `TDAN_LinearEMA_Astro` | 373,768 | `0.2311 ± 0.0859` | `0.8683 ± 0.0250` | `0.3532` | `0.41` | `74.4` | `0.1850` (`+0.0797`) |
| `TDAN_wo_Astro` | 374,402 | `0.2143 ± 0.0734` | `0.8933 ± 0.0103` | `0.4377` | `0.28` | `77.5` | `0.1016` (`+0.0964`) |
| `EPropRSNN` *(Local)* | 373,304 | `0.1841 ± 0.0387` | `0.8439 ± 0.0836` | `0.4938` | `0.31` | `71.9` | **`0.0061`** (`+0.1267`) |
| `TDAN_Point_LocalOnly` | 371,966 | `0.1708 ± 0.0622` | `0.8715 ± 0.0161` | `0.3332` | `0.45` | `79.5` | **`0.0285`** (`+0.1400`) |

- **Phân tích cơ chế trên EEG lâm sàng thật (`chb23_09.edf`, 244 giây động kinh / 14,182 giây nền):** Qua học cục bộ e-prop (0 magic numbers), `CanonicalAstrocyte` tự phân hóa thành vi miền nhanh (`a=0: lam_c=0.804, theta=0.057, k_rec=1.830`, `ca=0.967, ref=0.027`) và 5 lãnh thổ thân tích hợp chậm bất đối xứng mạnh (`a=1..5: k_in=2.08..2.47, k_rec=0.0029..0.0148`, tỷ số bất đối xứng $\rho_a \approx 150\times\text{–}765\times$, `ref=0.989..0.994`), duy trì nền điều biến độ lợi ổn định (`gain = 1.221 ± 0.400`). Khi đóng băng Ca²⁺ lúc `eval()`, hiệu chuẩn xác suất đầu ra bị lệch mạnh trên `chb23_09.edf` (cả nền inter-ictal `0.00873 → 0.32734` [`37.5×`] lẫn ictal `0.02239 → 0.86518` [`38.6×`] đều bị thổi phồng). Xét trung thực trên toàn bộ 5 seeds, sự mất ổn định hiệu chuẩn này không gây tăng `FAR/h` đồng đều trên 5/5 seeds (`live vs frozen`: AUPRC `0.3108 → 0.3005, p = 0.667`; `FAR/h` trung bình `0.73 → 1.55/h, p = 0.603`, trong đó 4/5 seeds hạ về `0.21/h` còn riêng `seed 1` sụp đổ nghiêm trọng `0.28 → 6.94/h`, thể hiện rõ qua các chấm từng seed ở Fig. 3B). *(Lưu ý phương pháp thống kê: với `n = 5` seeds, sàn p-value của kiểm định Wilcoxon 2 phía là `2/2^5 = 0.0625`; suy luận chính dùng paired `t`-test 2 phía chưa hiệu chỉnh đa so sánh kèm khoảng tin cậy 95% CI trong `tier1_paired_stats.json`.)*
- **Tăng tốc Triton + CUDA Graph (`7fe2d16`):** Rút thời gian huấn luyện `CHB-MIT 65h` từ `682.2 s` → **`87.32 s`** (**`7.81×` nhanh hơn**), VRAM **`46.14 MB`** (`6.8×` nhỏ hơn `SmallGRU`), khớp số học tuyệt đối (`max_param_diff = 0.00e+00`).

### 3.3 `bio_duss2026` (16/16 phiên chuột thật Duss et al. 2026, 0 tham số fit)

| Variant | Comb ALL r / R² | Opto ALL r / R² | Opto DesMAE | Worst Null Gain (3 họ) | Anti-Tautology | Fidelity |
| :--- | :---: | :---: | ---: | ---: | :---: | :---: |
| `LiRinzel_Astrocyte6` | `0.7814 / +0.4341` | `0.8739 / -0.7147` | `0.5233` | `+0.0355` | **PASS** | **L2** |
| `LinearEMA_Astrocyte6` | `0.7984 / +0.4831` | `0.8781 / -0.9319` | `0.5200` | `+0.0355` | **PASS** | — |

---

## 4. Bốn Thí Nghiệm Can Thiệp Dược Lý *In-Silico* Trên Chính Lõi `ADR-009` (5 Seeds)

Chạy trực tiếp trên `TripartiteRecurrentNet` & `CanonicalAstrocyte` **nguyên bản không chỉnh sửa** (`src/tdan/baselines/pharmacology_suite.py`, `outputs/benchmark_suite_76db829/pharmacology_5seed.json`, Fig. 1):

| # | Can thiệp *In-Silico* (Tham chiếu Sinh học) | Tác động vật lý trên `ADR-009` | Kết quả 5 seeds (Paired `t`-test) | Dự đoán bác bỏ được trong phòng thí nghiệm ướt |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **IP₃R2-KO** (*Srinivasan et al., Nat. Neurosci. 2015*) | `theta_th = +100` ($\phi_{\text{Hill-4}} \equiv 0$ cấp tính lúc `eval()`) | Chuyển mạch ngữ cảnh sụp **`1.0000 → 0.5203`** (`p = 7.69e-6`); **1-neuron XOR bảo toàn `1.000 → 1.000`** | Xóa kênh IP₃R2 đánh sập chuyển mạch ngữ cảnh trễ nhưng giữ nguyên 100% tính toán XOR tức thời ở nhánh gai cộng hưởng. |
| **2** | **Carbenoxolone / Cx43 Block** (*Pannasch et al., PNAS 2011*) | `theta_kappa = -100` ($\kappa_a \to 0$ trên chuỗi 1D `A=4`) | Đỉnh nút kích `a=0` **tăng `0.6115 → 0.7055`** (`+0.0940, p = 0.0025`); sóng nút xa tắt **`100.0%`**; tác vụ focal giảm `0.7852 → 0.5859` (`p = 0.0747`) | Chặn khe nối Cx43 làm ứ đọng Ca²⁺ cục bộ tại vi miền kích thích nhưng triệt tiêu toàn bộ sóng lan vào thân tế bào xa. |
| **3** | **D-APV / Dendritic dCaAP Block** (*Gidon et al., Science 2020*) | `monotone_mask = 1.0` (chỉ giữ `tanh` đơn điệu: cấu trúc trên XOR & cấp tính trên chuỗi) | 1-neuron XOR sụp **`1.000 → 0.750`** (`5/5` seeds, `p < 1e-12`); **sóng Ca²⁺ bảo toàn `100.0%`** *(bất biến kiến trúc chính xác do astrocyte cảm biến `\|a_syn\| + ext_drive` tiền-khớp)* | **Phân ly kép đối xứng với IP₃R2-KO:** Chặn xung cộng hưởng hậu-khớp nhánh gai đánh sập XOR trong khi cảm biến tiền-khớp & sóng Ca²⁺ điều biến thần kinh nguyên vẹn 100%. |
| **4** | **Norepinephrine α₁-AR Sweep** (*Rupprecht et al., Nat. Neurosci. 2024*) | Quét nền NE (Prazosin `0×` vs Sinh lý `1×` vs Stress nền cao) | Chữ U ngược (Yerkes–Dodson): **`0.5203 < 1.0000 > 0.4828`** (`p_praz = 7.69e-6`, `p_stress = 2.76e-7`); Stress đẩy `r_pre: 0.000 → 0.807` | Cả thiếu hụt NE (dưới ngưỡng Hill-4) lẫn stress mãn tính (bão hòa biến trơ IP₃R2 $r_{\text{pre}}$ làm mất tương phản $\Delta c$) đều đánh sập chuyển mạch ngữ cảnh. |

---

## 5. Tier-2 Frozen Honest Boundary (3 Seeds, 0 Tinh Chỉnh, `7fe2d16`)

| Arena (Scale, 0 tuning) | `TripartiteRec_Full` | `wo_EvalCa` (đóng băng Ca²⁺) | `wo_Astro` | `DenseMLP` | `EPropRSNN` | `SmallGRU` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SHD`** (`~361k p`) | `0.2297 ± 0.0363` | `0.0732` (`-15.65 pts`) | `0.1453` (`+8.44 pts`) | `0.1702` | `0.3486` | `0.8009` |
| **`pMNIST`** (`~286k p`, 2 tầng) | `0.6772 ± 0.0088` | `0.6031` (`-7.41 pts`) | `0.5764` (`+10.08 pts`) | `0.9321` | `0.7553` | `0.9481` |
| **`sCIFAR-10`** (`~395k p`, 2 tầng) | `0.3139 ± 0.0039` | `0.2615` (`-5.24 pts`) | `0.2842` (`+2.97 pts`) | `0.4548` | `0.3796` | `0.6046` |

**Kết luận tổng hợp:** Dù hoàn toàn không tinh chỉnh theo Tier-2, `CanonicalAstrocyte` sống lúc `eval()` tạo bước tăng dương trên **9/9 seeds** (`+2.97..+10.08` điểm trước `wo_Astro`, và sụt `-5.24..-15.65` điểm khi đóng băng Ca²⁺ lúc `eval()`), xác nhận lợi ích cơ chế tổng quát của động lực Ca²⁺ ba thành phần song hành với ranh giới trung thực của học cục bộ Kolen–Pollack 2 tầng trước BPTT+AdamW.

---

## 6. Bộ 4 Hình Vector Chuẩn Xuất Bản (`outputs/paper_figures_76db829/`)

1. **`fig1_in_silico_pharmacology.{pdf,png}`:** Phân ly kép IP₃R2-KO vs D-APV, ứ đọng/triệt tiêu sóng Cx43, chữ U ngược NE α₁-AR và cơ chế bão hòa pha trơ `r_pre` (5 seeds, unmodified `ADR-009`).
2. **`fig2_sleep_continual_synergy.{pdf,png}`:** Bảng 5-seed `Sleep-EDF-20`, biên chống quên `BWT vs Avg F1` kèm tương tác 2×2, và phân tầng đa thang thời gian `(c_a, r_a)` trên đêm ngủ thật `SC4141`.
3. **`fig3_chbmit_pareto_and_mechanisms.{pdf,png}`:** Pareto 5-seed `AUPRC–VRAM` trên `CHB-MIT 65h`, tác động của việc đóng băng `eval()` Ca²⁺ lên hiệu chuẩn `FAR/h` (kèm chấm từng seed `0..4`), và quỹ đạo thật `chb23_09.edf` (4 cơn động kinh khớp đỉnh `P(seiz) Live` vs lệch hiệu chuẩn nền `37.5×` ở `P(seiz) Frozen`).
4. **`fig4_tier2_boundary_and_duss2026.{pdf,png}`:** Biên giới trung thực Tier-2 (`SHD`, `pMNIST`, `sCIFAR-10`) và kiểm định chuột thật Duss et al. (2026) + 3-Surrogate Anti-Tautology.
