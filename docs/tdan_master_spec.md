# Đặc Tả Triển Khai Kiến Trúc TDAN (`src/tdan/`)
**Tripartite Dendrite–Astrocyte Network với Động Lực Ca²⁺ Hưng Phấn & Học Cục Bộ 3 Nhân Tố**

> **Trạng thái:** `TDAN v1.0 TAGGED (Gates 0–7 PASS @ 1878239) — BRANCH feat/cortical-ecosystem: TASK 8 PASS (GATE 8 REVIEWER #2 ROUND-2 PASS), NEXT: TASK 9 (L1 MULTIMODAL BIO-VALIDATION)`  
> **Quản lý phiên bản:** Kiến trúc sạch duy nhất trong `src/tdan/`. Mọi nghiên cứu/kiến trúc trước đó (`MGDAN`, `SDAS`) được lưu trong lịch sử Git/GitHub, không giữ thư mục đóng băng trong working tree và tuyệt đối không đặt hậu tố phiên bản (`_v2`, `_new`, `_old`) cho file/thư mục/class.  
> **Quy ước chống trôi:** Mọi task phải tuân thủ 6 nguyên tắc trong `AGENTS.md` và vượt qua **Go/No-Go Gate** cứng trước khi mở khóa task tiếp theo. **Cấm sửa tiêu chí Pass/Fail sau khi đã chạy thực nghiệm.**

---

## 1. Tuyên Ngôn Kiến Trúc & Ranh Giới Tuyệt Đối Với MLP / MoE

### 1.1 Mục tiêu Khoa học (Đánh đúng 1 cụm tử huyệt liên kết)
Thay vì đánh dàn trải trên các benchmark ảnh tĩnh đông cứng (nơi MLP + `AdamW` hoặc `ACIL` Ridge thống trị do Hardware Lottery), **TDAN (`src/tdan/`)** tập trung giải quyết bài toán nền tảng mà **cả MLP, MoE lẫn Backprop+AdamW đều bế tắc về cấu trúc**:

> **Làm thế nào một mạng sinh học nhỏ gọn thực hiện được (1) tính toán phi tuyến bậc cao ngay trong từng nơ-ron, (2) tích hợp và chuyển mạch ngữ cảnh đa thang thời gian liên tục ngay cả khi suy luận (`eval()`), và (3) học trực tuyến cục bộ có độ trễ phần thưởng / chống quên mà KHÔNG CẦN `AdamW` hay Backpropagation toàn cục?**

### 1.2 Ba Trụ Cột Toán Tử Cốt Lõi (Không thể giản lược về MLP/MoE)

#### Trụ cột 1 — Nơ-ron Nhánh Gai NMDA + Cân bằng E/I Divisive Normalization (Zero ReLU, Có đủ tín hiệu Âm/Dương)
Mỗi nơ-ron hình tháp $i \in \{1, \dots, H\}$ sở hữu **$K$ nhánh gai Basal độc lập** kết nối thưa vào các cụm đầu vào $\mathcal{B}_{ik}$ (mặt nạ giải phẫu cố định hoặc tái nối bởi MEGF10) và **1 khoang đỉnh Apical** riêng biệt:

1. **Tích hợp cục bộ thưa nén (`[H, K, F]`) & Phi tuyến dCaAP/NMDA + Điều biến ngưỡng D-serine (*Gidon et al., Science 2020*; *Henneberger et al., Nature 2010*):**
   $$a_{ik}(t) = \sum_{f=1}^{F} W^{\text{struct}}_{ikf}\, x_{\text{idx}(i,k,f)}(t) + \psi_{ik}(t)\sum_{f=1}^{F} W^{\text{mod}}_{ikf}\, x_{\text{idx}(i,k,f)}(t) + b_{ik}$$
   $$\theta^{\text{eff}}_{ik}(t) = \max\!\big(0.2\theta_d,\; \theta_d(1 + \beta_\theta \psi_{ik}(t))\big), \qquad d_{ik}(t) = \frac{a_{ik}}{\theta^{\text{eff}}_{ik}}\exp\!\left(\frac{1 - (a_{ik}/\theta^{\text{eff}}_{ik})^4}{4}\right) + \alpha_{\text{tail}}\tanh\!\left(\frac{a_{ik}}{\theta^{\text{eff}}_{ik}}\right)$$
   *(Lưu trữ thưa nén `O(H K F)` không nhân phần tử 0; dùng đúng 1 ma trận $W^{\text{struct}}$ cho đường cấu trúc nên 1 nhánh 3 tham số giải 100% XOR khi nghỉ $\psi=0$, và **cộng hưởng Trụ cột 1 × Trụ cột 2**: khi sóng Ca²⁺ nâng $\theta^{\text{eff}}_{ik}$, **chính nhánh gai 3 tham số cố định trọng số đó tự đảo hàm logic `XOR -> OR` ngay trong `eval()`** rồi quay lại `XOR` sau pha trơ! Luật Dale áp dụng chặt ở tầng đầu vào tốc độ bắn không âm $x \ge 0$; các tầng ẩn có tín hiệu E/I có dấu dùng trọng số hiệu dụng có dấu.)*
2. **Tích hợp thân tế bào (Basal Soma) & Ức chế chia cục bộ E/I (Shunting / Divisive Normalization, *Carandini & Heeger 2012*):**
   $$v_i^{\text{basal}}(t) = \frac{1}{\sqrt{K}}\sum_{k=1}^{K} d_{ik}(t) + b_i^{\text{soma}}, \qquad r_i^{\text{basal}}(t) = \frac{v_i^{\text{basal}}(t)}{\sigma_0 + \sqrt{\frac{1}{P}\sum_{j \in N_P(i)} \big(v_j^{\text{basal}}(t)\big)^2 + \varepsilon}}$$
   *(Cửa sổ lân cận đối xứng zero-padded kích thước lẻ $P$ — không ghép vòng biên — có đạo hàm chéo cục bộ chính xác $J_{\text{EI}}^\top \delta$; trạng thái `0` = cân bằng E/I im lặng; `> 0` = trội hưng phấn Glutamate; `< 0` = trội ức chế GABA; 0% dead neurons, không cần `RMSNorm`/`LayerNorm`.)*
3. **Khoang đỉnh Apical & Trùng hợp siêu tuyến tính bảo toàn dấu BAC-firing (*Larkum, TINS 2013*):**
   $$v_i^{\text{soma}}(t) = v_i^{\text{basal}}(t) + \big(\lambda_{\text{ap}} + \lambda_{\text{coinc}}\,|v_i^{\text{basal}}(t)|\big)\tanh\!\big(u_i^{\text{apical}}(t)\big)$$
   Đảm bảo $\frac{\partial v_i^{\text{soma}}}{\partial u_i^{\text{apical}}} > 0$ **ở mọi nơ-ron kể cả khi bị ức chế mạnh ($v_i^{\text{basal}} < -1$)**, triệt tiêu hoàn toàn nguy cơ đảo dấu sai số (gradient ascent) ở mạng nhiều tầng trong Task 3, đồng thời giữ nguyên khuếch đại siêu tuyến tính khi đồng kích hoạt và tách biệt tuyệt đối với `v_basal`.

#### Trụ cột 2 — Tế Bào Hình Sao Ca²⁺ 2 Biến Hưng Phấn + Khuếch Tán Connexin-43 + Điều Biến Cấp Khớp (Chạy CẢ LÚC `eval()`)
Đặt $A$ tế bào hình sao trên đồ thị không gian thưa (lưới 1D vòng hoặc 2D torus, mỗi nút nối 2–4 láng giềng qua ma trận Laplacian thưa $L_{\text{Cx43}}$). Mỗi tế bào hình sao $a$ bao phủ một lãnh thổ các **nhánh gai/khớp thần kinh** $\mathcal{T}_a$:

1. **Tích phân vi miền (Microdomain Glutamate Sensing):**
   $$I_a^{\text{micro}}(t) = \frac{1}{|\mathcal{T}_a|} \sum_{(i,k) \in \mathcal{T}_a} |d_{ik}(t)|$$
   *(Ở các tầng đọc ra chung cột vỏ não có cùng số lãnh thổ $A_l = A_0$ khi không có tín hiệu ngữ cảnh ngoài, tế bào hình sao của tầng sau chia sẻ trực tiếp trường vi miền cảm giác $I_a^{(0)}(t)$ của cột vỏ não đó để đồng bộ hóa cổng $\Phi_{\text{cap}}$ và $\psi$ dọc cột).*
2. **Hệ động lực Ca²⁺ 2 biến giản lược từ Li–Rinzel (1994) & Rupprecht (2024):**
   $$c_a(t+1) = \text{clip}_{[0,1]}\!\left(c_a(t) + \Delta t \left[ -v_{\text{serca}} \frac{c_a(t)^2}{K_s^2 + c_a(t)^2} - \lambda_{\text{leak}} c_a(t) + \big(1 - r_a(t)\big)\cdot \phi_{\text{cicr}}\!\Big(I_a^{\text{micro}}(t) + \gamma_{\text{cicr}} c_a(t) + \kappa_{\text{NE}}\,\text{surp}(t)\Big) - \kappa_{\text{gap}} (L_{\text{Cx43}}\, c(t))_a \right]\right)$$
   $$r_a(t+1) = \text{clip}_{[0,1]}\!\left(r_a(t) + \frac{\Delta t}{\tau_{\text{ref}}}\big(c_a(t) - r_a(t)\big)\right), \qquad \phi_{\text{cicr}}(z) = \text{clip}_{\ge 0}\!\left(\frac{\sigma(g_{\text{cicr}}(z - \theta_{\text{cicr}})) - \sigma(-g_{\text{cicr}}\theta_{\text{cicr}})}{1 - \sigma(-g_{\text{cicr}}\theta_{\text{cicr}})}\right)$$
   - **Đặc tính bắt buộc (chứng minh trong Micro-Lab 2):** (i) Điểm cân bằng nghỉ chính xác $(c, r) = (0, 0)$ và tiêu tán năng lượng Lyapunov toàn cục khi không kích thích ($I = 0$), (ii) Lọc nhiễu dưới ngưỡng $\theta_{\text{cicr}}$ nhờ bơm Hill SERCA + thanh thải nền PMCA, (iii) Bùng nổ CICR tự khuếch đại ($\gamma_{\text{cicr}} c_a$) khi vượt ngưỡng, (iv) Biến bất hoạt $r_a$ tạo **pha trơ** kéo $c_a$ giảm $\ge 30\%$ ngay dưới kích thích hằng số liên tục chống khóa cứng, (v) Sóng lan sang láng giềng qua $L_{\text{Cx43}}$ với vận tốc hữu hạn, (vi) **Chạy liên tục trong cả `train()` và `eval()` với $\text{surp}(t)$ không dùng nhãn!**
3. **Điều biến Cấp Khớp Ba Thành Phần & Khớp Nối Hai Ngưỡng Ca²⁺ ($c_{\text{cap}}$ vs $c_{\text{base}}$ — *Bazargani & Attwell, Nat. Neurosci. 2016*; *Pascual et al., Science 2005*):**
   $$W^{\text{eff}}_{ikj}(t) = W^{\text{struct}}_{ikj} + \psi\big(c_{a(i,k)}(t)\big) \cdot W^{\text{mod}}_{ikj}, \qquad \psi(c) = \tanh\!\big(\alpha_c \cdot \max(0, c - c_{\text{base}})\big)$$
   Mỗi tế bào hình sao điều biến trực tiếp **độ dẫn nhánh/khớp** bên trong lãnh thổ $\mathcal{T}_a$ (tạo tương tác bậc 3–4 thời gian thực), đồng thời phân tách hai thang sinh lý: ngưỡng củng cố cục bộ $c_{\text{cap}}$ cho $\Phi_{\text{cap}}(c_a)$ và ngưỡng phát chất dẫn truyền thần kinh đệm $c_{\text{base}}$ cho $\psi(c_a)$ (khi $c_a > c_{\text{base}}$, giải phóng ATP/Adenosine qua thụ thể A1R còn ổn định dị khớp $W^{\text{struct}}$ theo hệ số $(1 - \alpha_{\text{A1R}}\psi_{ik})$ để tránh ghi đè trí nhớ dài hạn trong pha điều biến ngắn hạn).

#### Trụ cột 3 — Quy Tắc Học Cục Bộ 3 Nhân Tố (Bio-Native Optimizer — ZERO `AdamW`, ZERO Global Backprop)
Kiến trúc và thuật toán tối ưu hóa hợp nhất thành 1 hệ phương trình duy nhất (đối chiếu *Bellec et al., Nat. Comm. 2020 (e-prop)*; *Payeur et al., Nat. Neurosci. 2021*; *Kolen & Pollack 1994*):

1. **Sai số cục bộ tại khoang Apical & Căn chỉnh tương hỗ cấp nhánh $B_{\text{eff}}^{(l)} = B^{(l)} + \psi^{(l+1)} B_{\text{mod}}^{(l)}$ (Dendritic Credit Assignment):**
   $$\delta_i^{\text{local},(l)}(t) = \frac{r_i^{\text{soma},(l)}(t) - r_i^{\text{basal},(l)}(t)}{\lambda_{\text{ap}}^{(l)}}, \qquad \delta_i^{v,(l)}(t) = \big(J_{\text{EI}}^{(l)\top} \delta^{\text{local},(l)}(t)\big)_i, \qquad \delta_{ik}^{a,(l)}(t) = \frac{1}{\sqrt{K}}\,\frac{\partial d_{ik}^{(l)}}{\partial a_{ik}^{(l)}}(t)\,\delta_i^{v,(l)}(t)$$
   - Ở tầng cuối, $u^{\text{apical},(L)} = g_{\text{ap}}(y - r^{\text{basal},(L)})$; ở các tầng ẩn, tín hiệu đỉnh phản hồi qua khớp thưa cấp nhánh đồng hình `[H_{l+1}, K, F]` (không đọc $W^{(l+1)}$ hay $W^{\text{mod},(l+1)}$ — **zero weight transport**, **zero `loss.backward()`**):
     $$u_j^{\text{apical},(l)}(t) = g_{\text{ap}} \sum_{i,k,f:\;\text{idx}(i,k,f)=j} \big(B^{(l)}_{ikf} + \psi^{(l+1)}_{ik}(t)\, B^{\text{mod},(l)}_{ikf}\big)\,\delta_{ik}^{a,(l+1)}(t)$$
2. **Thẻ Khớp Thần Kinh Cục Bộ & Gán Tín Dụng Thưởng Trễ (Early-LTP Eligibility Trace, cấp khớp thưa nén $(i,k,f)$):**
   $$e_{ikf}^{\text{struct}}(t) = (1 - \lambda_e)\, e_{ikf}^{\text{struct}}(t-1) + \mathbb{E}_b\!\big[\delta_{ik}^{a}(t)\cdot x_{\text{idx}(i,k,f)}(t)\big]$$
   $$e_{ikf}^{\text{mod}}(t) = (1 - \lambda_e)\, e_{ikf}^{\text{mod}}(t-1) + \mathbb{E}_b\!\big[\delta_{ik}^{a}(t)\cdot \psi_{ik}(t)\cdot x_{\text{idx}(i,k,f)}(t)\big]$$
   *(cùng trace bias $e^{b,\text{branch}}_{ik}, e^{b,\text{soma}}_i$ cập nhật theo $\mathbb{E}_b[\delta^a_{ik}], \mathbb{E}_b[\delta^v_i]$ với cùng hệ số suy giảm $1-\lambda_e$). Khi phần thưởng/nhãn đến trễ $T_{\text{delay}}$ bước sau kích thích thăm dò $x(t_{\text{probe}})$, mạng gắn thẻ độ nhạy cục bộ không nhãn $z_{ikf}(t_{\text{probe}})$ ứng với xung đỉnh đơn vị $u^{\text{apical},(L)}=+1$, cho suy giảm đều $z(t+1) = (1-\lambda_e)z(t)$ trong suốt pha trễ, rồi nhân vô hướng với sai số thưởng trễ $R_{\text{err}}(t_{\text{reward}})$ để tạo $e = \mathbb{E}_b[R_{\text{err},b}\cdot z_b(t_{\text{reward}})]$ trước khi mở cổng $\Phi_{\text{cap}}(c_a)$.*
3. **Củng Cố Có Cổng Ca²⁺ ($\Phi_{\text{cap}}$) + Ổn Định Dị Khớp A1R ($\alpha_{\text{A1R}}$) + Học $W^{\text{mod}}$ + Căn Chỉnh Tương Hỗ $B, B^{\text{mod}}$ + Metaplasticity 2 Chiều + Homeostatic Scaling:**
   $$\Phi_{\text{cap}}(c) = \text{clip}_{[0,1]}\!\left(\frac{\max(0, c - c_{\text{cap}})}{1 - c_{\text{cap}}}\right), \qquad g^{\text{struct}}_{ik} = \Phi_{\text{cap}}(c_{a(i,k)})\cdot\text{clip}_{[0,1]}\!\big(1 - \alpha_{\text{A1R}}\,\psi_{ik}\big), \qquad g^{\text{soma}}_i = \frac{1}{K}\sum_{k=1}^K g^{\text{struct}}_{ik}$$
   $$\Delta W^{\text{struct},(l)}_{ikf} = g^{\text{struct}}_{ik}\cdot \eta_w \left[\frac{e_{ikf}^{\text{struct}}}{1 + \gamma_m (W^{\text{struct}}_{ikf})^2} - \eta_{\text{homeo}} \big(\|W^{\text{struct}}_{ik}\|_2^2 - \rho_0\big) W^{\text{struct}}_{ikf} - \mathbb{1}_{l>0}\,\lambda_{\text{kp}}\, W^{\text{struct}}_{ikf}\right]$$
   $$\Delta W^{\text{mod},(l)}_{ikf} = \Phi_{\text{cap}}\cdot \eta_{\text{mod}}\big[e_{ikf}^{\text{mod}} - \lambda_{\text{mod}}\, W^{\text{mod}}_{ikf}\big], \qquad \Delta b^{\text{branch}}_{ik} = g^{\text{struct}}_{ik}\eta_w e^{b,\text{branch}}_{ik}, \qquad \Delta b^{\text{soma}}_i = g^{\text{soma}}_i \eta_w e^{b,\text{soma}}_i$$
   $$\Delta B^{(l-1)}_{ikf} = g^{\text{struct}}_{ik}\cdot \eta_w \left[\frac{e_{ikf}^{\text{struct},(l)}}{1 + \gamma_m (B^{(l-1)}_{ikf})^2} - \eta_{\text{homeo}} \big(\|B^{(l-1)}_{ik}\|_2^2 - \rho_0\big) B^{(l-1)}_{ikf} - \lambda_{\text{kp}}\, B^{(l-1)}_{ikf}\right], \quad \Delta B^{\text{mod},(l-1)}_{ikf} = \Phi_{\text{cap}}\cdot \eta_{\text{mod}}\big[e_{ikf}^{\text{mod},(l)} - \lambda_{\text{mod}}\, B^{\text{mod},(l-1)}_{ikf}\big]$$
   - Khi cổng $\Phi_{\text{cap}}(c_a) = 0$: **tất cả $W^{\text{struct}}, W^{\text{mod}}, b^{\text{branch}}, b^{\text{soma}}, B, B^{\text{mod}}$ bất biến tuyệt đối (`0.0` drift)**, đồng nhất 100% với Gate 3 Test #3.
   - **Tái cấu trúc khớp thưa MEGF10 theo lãnh thổ tế bào hình sao (*Chung et al., Nature 2013* — Task 5):**
     $$u_{ikf}(t) = (1 - \beta_u)\,u_{ikf}(t-1) + \beta_u\,\frac{|W^{\text{struct}}_{ikf}|}{1 + \alpha_{\text{sat}}(W^{\text{struct}}_{ikf})^2}\,\mathbb{E}_b\!\big[|x_{\text{idx}(i,k,f)}|\cdot(|d'_{ik}| + \epsilon_d)\big], \quad m_a = \min\!\Big(|\mathcal{E}_a|,\;\big\lfloor \rho_{\text{prune}}(1 + \kappa_{\text{ca}}\bar{c}_a)|\mathcal{E}_a|\big\rfloor\Big)$$
     Mỗi lãnh thổ $\mathcal{T}_a$ độc lập chấm điểm các khớp đã trưởng thành ($\text{age}_{ikf} \ge T_{\text{mature}}$), thực bào đúng hạn mức cục bộ $m_a$ khớp thấp nhất: đổi dây `branch_idx[i,k,f]` sang kênh tiền-khớp chưa dùng $j_{\text{new}} \notin \text{branch\_idx}[i,k]$ (chọn đều `uniform` khi phương sai các kênh bằng nhau hoặc theo hoạt động tiền-khớp cục bộ $w_j = a^{\text{in}}_j + 0.1(\bar{a}^{\text{in}} + 10^{-4})$), khởi tạo lại $W^{\text{struct}}_{ikf}$ bảo toàn Luật Dale (kèm cân bằng $n_E/n_I$), xóa `W_mod`/`e_struct`/`e_mod` và đặt lại `age = 0, u = 0`, khởi tạo độc lập phản hồi Apical $B_{ikf}$ (zero weight transport), đồng thời nới lỏng bias nhánh bão hòa $b^{\text{branch}}_{ik} \leftarrow (1 - \beta_{\text{relax}}) b^{\text{branch}}_{ik}$ cùng trace $e^{b,\text{branch}}_{ik}$ để chống mất độ dẻo qua $\ge 200$ chế độ không dừng.
   - **Không tồn tại `AdamW` hay bất kỳ momentum buffer bên ngoài nào mâu thuẫn với trạng thái khớp!**

---

## 2. De-Biologization Matrix (Bắt buộc — Kiểm máy bởi `test_repo_guardrails.py`)

| Tên Bio | Công thức thuần Toán (đã xóa tên Bio) | ML Analog gần nhất | Chứng minh khác biệt cấp toán tử (Delta) |
| :--- | :--- | :--- | :--- |
| Nhánh gai dCaAP/NMDA (Basal Subunits) | Tổng $K$ tiểu khối thưa dùng **1 ma trận khớp duy nhất** $d_{ik} = \frac{a_{ik}}{\theta_d}\exp(\frac{1-(a_{ik}/\theta_d)^4}{4}) + \alpha_{\text{tail}}\tanh(\frac{a_{ik}}{\theta_d})$ trên cùng 1 đơn vị đầu ra | Không phải SwiGLU/GLU (chỉ 1 ma trận trọng số, không nhân 2 nhánh tuyến tính); gần bộ lọc cộng hưởng không đơn điệu nội tại cấp nhánh | **1 nhánh đơn (`K=1`, đúng 3 tham số ngang nơ-ron điểm!)** giải 100% hàm XOR — điều bất khả thi với mọi nơ-ron điểm đơn điệu hay SwiGLU 3 tham số; tuân thủ 100% Luật Dale trên mọi khớp. |
| Cân bằng E/I Divisive Normalization | $r_i = v_i / (\sigma_0 + \sqrt{\frac{1}{\|N(i)\|}\sum_{j \in N(i)} v_j^2})$ trên vùng lân cận cục bộ $N(i)$ | Local Response Normalization có dấu (không cắt ReLU) | Bảo toàn đầy đủ dấu âm/dương (`0` = im lặng, `<0` = ức chế chủ động, `>0` = hưng phấn), triệt tiêu 100% dead neurons mà không cần `RMSNorm`/`LayerNorm` toàn cục. |
| Hệ Ca²⁺ 2 biến + Cx43 Diffusion | Hệ ODE rời rạc 2 biến $(c, r)$ có bơm Hill $-c^2/(K^2+c^2)$, hồi phục trơ $r$, và khuếch tán Laplacian thưa $-\kappa L c$ | Không có tương đương trong MLP/MoE; gần hệ FitzHugh–Nagumo / reaction–diffusion trên đồ thị | Có 3 tính chất phi tầm thường mà EMA/RNN tuyến tính không có: lọc nhiễu dưới ngưỡng, bùng nổ CICR có pha trơ chống bão hòa, và lan truyền trạng thái thời gian thực ngay trong `eval()` không dùng nhãn. |
| Điều biến Tripartite Cấp Khớp + D-Serine | $a_{ik} = a^{\text{struct}}_{ik} + \psi(c_a) a^{\text{mod}}_{ik}$ và $\theta^{\text{eff}}_{ik} = \theta_d(1 + \beta_\theta \psi(c_a))$ trên lưu trữ thưa nén `[H,K,F]` | Fast Weights (Ba 2016), Kozachkov et al. (*PNAS* 2023 / *NMI* 2025), FiLM | Khác Soft-MoE, FiLM và Kozachkov (không có nhánh gai cộng hưởng không đơn điệu): 1 sóng Ca²⁺ dịch ngưỡng D-serine $\theta^{\text{eff}}$ đủ để **đảo trực tiếp hàm logic của 1 nhánh gai 3 tham số (`XOR <-> OR`) trong 1 bước lúc `eval()`**, với pha trơ `r` chống khóa cứng ngữ cảnh. |
| Học Cục Bộ 3 Nhân Tố + Thưởng Trễ + Ổn Định A1R | Eligibility trace $e^{\text{struct}}, e^{\text{mod}}$ (và thẻ trễ $z(t+1)=(1-\lambda_e)z(t)$ nhân sai số trễ $R_{\text{err}}$) qua $J_{\text{EI}}^\top \delta^{\text{local}}$, căn chỉnh tương hỗ $B^{(l)}$, cổng $\Phi_{\text{cap}}(c_a)$, ổn định dị khớp $(1-\alpha_{\text{A1R}}\psi)$ trên $W^{\text{struct}}$, và metaplasticity $1/(1+\gamma_m W^2)$ | e-prop (*Bellec, Nat. Comm. 2020*) + Kolen–Pollack + elastic-weight protection | Không dùng BPTT (bộ nhớ $O(1)$ theo độ trễ $T$) và không dùng Task-ID hay `AdamW`: chính trường Ca²⁺ hưng phấn nội sinh vừa bảo vệ $W^{\text{struct}}$ khi $\psi$ cao (chuyển tải sang $W^{\text{mod}}$), vừa đóng chặt $\Phi_{\text{cap}}=0$ ở lãnh thổ không cộng hưởng. |
| Tái cấu trúc MEGF10 | Cắt tỉa & tái nối cục bộ trên bảng chỉ mục thưa `[H,K,F]` theo lãnh thổ $\mathcal{T}_a$ với độ hữu ích đơn đỉnh $u_{ikf} \leftarrow (1-\beta_u)u_{ikf} + \beta_u \frac{\lvert W_{ikf}\rvert}{1+\alpha_{\text{sat}} W_{ikf}^2}\mathbb{E}[\lvert x\rvert\cdot(\lvert d'_{ik}\rvert+\epsilon_d)]$ và tuổi trưởng thành $T_{\text{mature}}$ | Sparse structural rewiring / Continual Backprop (Dohare 2024) | Khác CBP (reset cả nơ-ron điểm dày bằng Backprop+AdamW) và SET (global top-k): cắt/đổi dây `branch_idx` đúng **cấp khớp trên từng nhánh gai dCaAP thưa**, đồng bộ phản hồi Apical $B$ **không weight-transport**, chạy 100% cục bộ theo lãnh thổ $\mathcal{T}_a$ không Backprop/AdamW. |
| Nhánh gai Lai (Hybrid Basal NMDA + Resonant dCaAP) *(Phase 2 — Task 8)* | Phân hoạch $K = K_{\text{res}} + K_{\text{mono}}$ trên cùng 1 thân nơ-ron dưới **cùng ngưỡng động D-serine $\theta^{\text{eff}}_{ik}(c_a)$**: nhóm $K_{\text{res}}$ giữ cộng hưởng dCaAP không đơn điệu; nhóm $K_{\text{mono}}$ dùng hợp tác NMDA bậc 2 đơn điệu chặt $d_{ik} = \tanh(u_{ik})\big(1 - \frac{\beta_{\text{nmda}}}{1 + u_{ik}^2}\big)$ với $\beta_{\text{nmda}} \in (0.25, 0.85]$ (siêu tuyến tính $d(2u) > 2d(u)$ đúng khi $\beta > 1/4$ trên miền dưới ngưỡng $u \in (0, u^*(\beta))$) | Kết hợp đơn vị đơn điệu + không đơn điệu trên cùng nơ-ron (không phải SwiGLU hay MoE) | Một nơ-ron duy nhất vừa giải XOR/cục bộ hóa dải bán kính (nhờ $K_{\text{res}}$) vừa tích hợp đơn điệu biên độ lâm sàng (nhờ $K_{\text{mono}}$ siêu tuyến tính dưới ngưỡng) dưới chung điều biến $\theta^{\text{eff}}(c_a)$, khắc phục giới hạn hình thái đơn điệu đã bác bỏ ở `ADR-002`. |
| Cạnh tranh Chia Tỷ lệ Bờ ngang (Quadratic Divisive Soft-WTA) + Metaplasticity Bias *(Phase 2 — Task 8)* | Tốc độ bắn dương đại số mượt $q_c = \frac{1}{2}(v_c + \sqrt{v_c^2 + \varepsilon_q})$, chuẩn hóa chia bậc 2 $p_c = q_c^2 / (\sigma_{\text{wta}}^2 + \sum_j q_j^2)$, cập nhật cục bộ chính xác cho phân kỳ chia $-\sum_i y_i \ln p_i$: $\delta_j^v = \frac{2}{\sqrt{v_j^2 + \varepsilon_q}}(y_j - p_j)$ (thay trực tiếp `ei_norm` ở tầng đọc ra $L$, không nhân đôi Jacobian) + metaplasticity bias $\Delta b = g\eta_w(\frac{e^b}{1+\gamma_m b^2} - \eta_{\text{homeo}} b)$ | Divisive Normalization / Competitive Soft-WTA (KHÔNG dùng `exp`, `softmax` hay `cross_entropy`) | Khác `softmax + CrossEntropy` và triệt tiêu bẫy tắt gradient $\varepsilon_q^2/\lvert v_j\rvert^3$ hay yên ngựa sai tự tin $(1-p_m)\to 0$ của MSE: hoàn toàn đại số, bounded $\sum p_c < 1$, tín hiệu sai số cục bộ tại thân $j$ luôn khác không kể cả khi mọi $v_c < 0$; chặn trôi bias dài hạn mà vẫn giữ `0.0` drift khi $\Phi_{\text{cap}}=0$. |
| *(ĐÃ BÁC BỎ Ở BẢN NHÁP)* Per-Synapse Trace-Variance Gain $e_{ikf}/\sqrt{v_{ikf}+\varepsilon}$ | Chia vết học từng khớp bởi căn trung bình bình phương $v_{ikf} \leftarrow (1-\beta)v_{ikf} + \beta e_{ikf}^2$ | **Trùng >85% với RMSProp cục bộ** (chỉ đổi gradient thành trace) | **BÁC BỎ THEO NGUYÊN TẮC 1 (De-Biologization First):** Không có delta cấp toán tử thực sự so với RMSProp; bị loại khỏi thiết kế Phase 2 để chống trôi ML. |

---

## 3. Biological Provenance & Reduction Table (Bắt buộc — Kiểm máy bởi `test_repo_guardrails.py`)

| Toán tử | Paper gốc (DOI) | Phương trình / Cơ chế gốc | Biến sinh hóa đã lược bỏ | Chứng minh không mất tính chất lõi | Fidelity Grade |
| :--- | :--- | :--- | :--- | :--- | :---: |
| Nhánh gai dCaAP/NMDA Basal + D-Serine | Gidon et al., *Science* 2020 (`10.1126/science.aax6239`); Chavlis & Poirazi, *Nat. Comm.* 2025 (`10.1038/s41467-025-56297-9`); Henneberger et al., *Nature* 2010 (`10.1038/nature08673`) | Điện thế hoạt động nhánh gai dCaAP không đơn điệu kết hợp đồng vận D-serine của tế bào hình sao điều biến ngưỡng NMDA | Dòng ion Na⁺/K⁺ chi tiết, hình thái học 3D trục nhánh gai | Giữ nguyên đường cong cộng hưởng bậc 4 với ngưỡng động $\theta^{\text{eff}}(c_a)$ trên lưu trữ thưa nén `[H,K,F]`: **1 nhánh gai 3 tham số** giải 100% XOR khi nghỉ và tự đảo sang 100% OR khi sóng Ca²⁺ đi qua lúc `eval()`. | **L2** |
| E/I Divisive Normalization | Carandini & Heeger, *Nat. Rev. Neurosci.* 2012 (`10.1038/nrn3136`); Cornford et al., *ICLR* 2021 (`10.48550/arXiv.2010.02460`) | Chuẩn hóa chia bởi quần thể interneuron ức chế PV và phân tách cột Dale 80% E / 20% I | Chi tiết động học kênh GABA_A/GABA_B từng mili-giây | Giữ nguyên bất biến tỷ lệ cục bộ, phân biệt ức chế chủ động với im lặng và ổn định biên độ đa tầng không cần `RMSNorm`. | **L2** |
| Sóng Ca²⁺ 2 biến + SERCA + Cx43 | Li & Rinzel, *J. Theor. Biol.* 1994 (`10.1006/jtbi.1994.1041`); Rupprecht et al., *Nat. Neurosci.* 2024 (`10.1038/s41593-024-01612-8`) | Hệ Li–Rinzel $(c, h, \text{IP}_3)$ với bơm Hill SERCA, thanh thải PMCA, bất hoạt kênh IP₃R2 và khuếch tán $\text{IP}_3$/Ca²⁺ qua Cx43 | Phương trình động học từng tiểu đơn vị thụ thể IP₃R và trao đổi Ca²⁺ ty thể | Giữ nguyên 2 biến ghép nối $(c, r)$ + bơm Hill + CICR tự khuếch đại ($\gamma_{\text{cicr}} c$) + Laplacian Cx43 nên đạt đủ 4 tính chất hưng phấn & bám sát tích phân hướng tâm trên 14 bản ghi 2-photon thật (`LORO r ~ 0.88`, `14/14` độ trễ dương); hạ cấp trung thực xuống **L2** vì tập trích đoạn video `FOV_excerpt` không có kênh xung nơ-ron/NE thô nên chưa tách được phi tuyến CICR khỏi Linear EMA (`p > 0.05`). | **L2** *(trung thực trên video-only excerpts)* |
| Học cục bộ Apical + 3 Nhân tố STC + Ổn định A1R | Larkum, *TINS* 2013 (`10.1016/j.tins.2012.11.006`); Frey & Morris, *Nature* 1997 (`10.1038/385533a0`); Pascual et al., *Science* 2005 (`10.1126/science.1116916`); Bazargani & Attwell, *Nat. Neurosci.* 2016 (`10.1038/nn.4201`); Bellec et al., *Nat. Comm.* 2020 (`10.1038/s41467-020-17236-y`); Payeur et al., *Nat. Neurosci.* 2021 (`10.1038/s41593-021-00857-x`); Benna & Fusi, *Nat. Neurosci.* 2016 (`10.1038/nn.4401`); Kozachkov et al., *PNAS* 2023 (`10.1073/pnas.2219150120`) | Burst-dependent apical error propagation + e-prop delayed eligibility trace + Synaptic Tagging & Capture + hai ngưỡng Ca²⁺ vi miền/thân + ức chế dị khớp A1R bởi adenosine từ tế bào hình sao | Tổng hợp protein PRP nội bào, động học phân giải ATP→adenosine ngoại bào, và nút cổ chai sợi trục đơn (khai báo trung thực: truyền ngược đạo hàm nhánh $\phi'_{ik}$ qua $B_{ikf}$ là phép giản lược L2 để bảo toàn dấu nhánh dCaAP không đơn điệu) | Giữ nguyên cấu trúc 3 nhân tố (`(r_soma-r_basal)/lambda_ap` → `J_EI^T` × thẻ trễ $z(t)$ × `Phi_cap(c_a)`) + ổn định dị khớp $(1-\alpha_{\text{A1R}}\psi)$ + căn chỉnh tương hỗ $B, B^{\text{mod}}$ không weight-transport + metaplasticity 2 chiều + homeostatic trong cổng (kiểm chứng `float64` `atol <= 1e-8`). | **L2** |
| Cắt tỉa khớp MEGF10 | Chung et al., *Nature* 2013 (`10.1038/nature12776`) | Thực bào khớp yếu qua thụ thể MEGF10/MERTK của tế bào hình sao | Con đường tín hiệu nội bào thực bào lysosome | Giữ nguyên quy luật chọn lọc cắt tỉa khớp ít hoạt động theo lãnh thổ và tái sinh kết nối thưa trên chính ma trận $W$ (Task 5). | **L2** |
| Nhánh gai Lai Basal NMDA + dCaAP *(Phase 2)* | Polsky, Mel & Schiller, *Nat. Neurosci.* 2004 (`10.1038/nn1253`); Gidon et al., *Science* 2020 (`10.1126/science.aax6239`); Larkum, *TINS* 2013 (`10.1016/j.tins.2012.11.006`) | Tích hợp siêu tuyến tính NMDA đơn điệu ở nhánh nền Basal ghép song song với xung cộng hưởng dCaAP không đơn điệu ở nhánh xa trên cùng nơ-ron tháp | Động học gỡ khóa Mg²⁺ tức thời theo điện thế màng chi tiết từng mili-giây và bất đối xứng khử cực đơn chiều (giản lược đối xứng lẻ $d(-u)=-d(u)$ để bảo toàn cân bằng E/I có dấu) | Với $\beta_{\text{nmda}} \in (0.25, 0.85]$, giữ nguyên tính siêu tuyến tính hợp tác ($d(2u) > 2d(u)$ trên miền dưới ngưỡng $(0, u^*(\beta))$) và đơn điệu chặt $d'(u) > 0$ toàn miền song hành cùng dCaAP cộng hưởng dưới chung ngưỡng D-serine $\theta^{\text{eff}}(c_a)$. | **L2** |
| Cạnh tranh Bờ ngang Divisive Soft-WTA + Homeostasis Bias *(Phase 2)* | Carandini & Heeger, *Nat. Rev. Neurosci.* 2012 (`10.1038/nrn3136`); Douglas & Martin, *Annu. Rev. Neurosci.* 2004 (`10.1146/annurev.neuro.27.070203.144152`); Turrigiano, *Cell* 2008 (`10.1016/j.cell.2008.10.008`) | Chuẩn hóa chia bậc 2 qua bể tế bào ức chế PV dùng chung trong cột vỏ não (Canonical WTA microcircuit) + nội cân bằng ngưỡng kích thích nội tại | Mạng động học từng xung GABAergic nhanh giữa các cột | Giữ nguyên cạnh tranh thắng-dẫn mềm với cập nhật cục bộ chính xác $\delta_j^v = \frac{2}{\sqrt{v_j^2+\varepsilon_q}}(y_j - p_j)$ không cần `softmax`/`exp`, miễn nhiễm bẫy tắt lớp âm, và ổn định bias dài hạn dưới cổng Ca²⁺. | **L2** |
| Kiểm định Đa phương thức LC-NE/Arousal + Astrocyte Ca²⁺ *(Phase 2)* | Duss, Rupprecht, Helmchen & Bohacek, *Zenodo* (`10.5281/zenodo.18672975`); Reitman, Poskanzer et al., *Nat. Neurosci.* 2023 (`10.7272/Q6XK8CS6`, `10.1038/s41593-023-01284-w`) | Ghi đồng thời kích thích quang di truyền LC-NE (`1/3/5/10/20/40 Hz`, 10 s), đồng tử/vận động và huỳnh quang Ca²⁺ 2-photon quần thể tế bào hình sao hồi hải mã (`16 phiên A+B`, 4 chuột độc lập) | Giữ biến pha trơ đối xứng 1 hằng số thời gian $\tau_{\text{ref}}$ (lược bỏ động học bất đối xứng nạp-nhanh/hồi-phục-chậm $h_\infty(c), \tau_h(c)$ của Li–Rinzel) và 1 ngăn đơn ngưỡng sắc thay vì quần thể dị thể ~200 ROIs | Đạt 3-surrogate Anti-Tautology (`<= 0.05`) và Synthetic LC-NE Positive Control (`R² > 0.90`, `p < 1e-10` vượt cả 4 đối thủ); trên dữ liệu thật Duss et al. (2026) thắng trung bình 3 đối thủ tuyến tính/LN ở chế độ gây mê tinh khiết (`A`: `R² = +0.641, r = 0.896`), nhưng hòa `wo_Refractory` và thua `Linear EMA` trên quần thể thức `B` + không giữ được chai đáp ứng `144 s` → **giữ trung thực cấp L2 theo `ADR-003`**. | **L2** *(giữ nguyên L2 theo `ADR-003`)* |

---

## 4. Vai Trò Đúng Của Toán Giải Tích, Hệ Động Lực & Lean 4

- **Giai đoạn Task 0 → Task 5 (Khám phá & Kiểm chứng Động lực):**
  - Dùng **Toán giải tích + Phân tích Hệ Động lực** (điểm cân bằng, ma trận Jacobian, đường pha $(c, r)$, năng lượng khuếch tán, cosine alignment với gradient thực) + **Differential Reference Test `float64`** (`atol <= 1e-8`) + **Falsification Micro-Lab** để trả lời câu hỏi *"thêm thành phần mới có thật sự tạo ra lợi thế định tính/định lượng hay không?"*.
  - **Cấm viết Lean 4 trong Task 0–5** để tránh bị kéo về công thức tuyến tính tầm thường dễ chứng minh `by ring/linarith`.
- **Giai đoạn Task 6 (Chứng nhận Hình thức — Late-Stage Certification Only):**
  - Chỉ mở `formal/tdan/` sau khi **Tasks 1–5 đều PASS Go/No-Go Gate**.
  - Giới hạn tối đa **2–3 định lý sâu không tầm thường** (`0 sorry`, `0 admit`, `0 custom axiom`), vượt qua bộ lọc **Anti-Triviality** trong `tests/test_repo_guardrails.py`.

---

## 5. Danh Mục Chi Tiết 8 Tasks — Triển Khai, Kiểm Thử & Tiêu Chí Đảm Bảo (Go/No-Go Gates)

> **Quy tắc chuyển Task:** Chỉ chuyển sang Task $k+1$ khi **100% test của Task $k$ PASS**, **Tiêu chí Đảm bảo đạt đầy đủ**, và **đã qua 1 lượt Phản biện Thù địch (Reviewer #2)**.

---

### Task 0 — Hạ Tầng Chống Trôi ML, Dọn Sạch Repo & Bộ Khung `src/tdan/`
- **Trạng thái:** `HOÀN TẤT`
- **Các file triển khai:**
  - `GEMINI.md` (≤ 2000 bytes), `AGENTS.md` (6 nguyên tắc chống trôi ML + luật quản lý Git-first + vai trò Lean 4).
  - `docs/tdan_master_spec.md` (file này) & `src/tdan/__init__.py`.
  - `tests/test_repo_guardrails.py` (chặn tên có hậu tố phiên bản trên cả folder lẫn file, ép 1 kiến trúc duy nhất trong `src/`, AST ML Blacklist linter trên `src/tdan/`, kiểm máy De-Biologization & Provenance tables, Anti-Tautology contract, Anti-Trivial Lean guard).
- **Test kiểm chứng:**
  - `pytest tests/test_repo_guardrails.py -v`
  - `ruff check src/tdan tests scripts`
- **Kết quả đảm bảo (Gate 0):**
  - 100% guardrails PASS, 0 lỗi ruff, `GEMINI.md <= 2000 bytes`, `src/` chỉ chứa duy nhất `tdan`, AST linter tự kiểm chứng chặn được `AdamW`/`RMSNorm`/`ReLU`/`.backward()` và chặn được tautology.

---

### Task 1 — Micro-Lab 1: Nơ-ron Nhánh Gai NMDA + E/I Divisive Normalization
- **Mục tiêu:** Chứng minh 1 nơ-ron nhánh gai thực sự vượt năng lực biểu diễn của nơ-ron điểm MLP, và cơ chế E/I Divisive Normalization thay thế hoàn toàn `RMSNorm + ReLU` mà không gây chết nơ-ron hay bùng nổ biên độ ở mạng sâu.
- **Các file triển khai:**
  - `src/tdan/dendrite.py`: `DendriticNMDAUnit`, `EIDivisiveNorm`, `DendriticLayer` (tách biệt rõ khoang Basal và khoang Apical; tuân thủ phân tách Dale E/I hoặc dòng có dấu).
  - `tests/test_tdan_dendrite.py`
- **Các bài test bắt buộc:**
  1. `test_dendrite_float64_differential`: So khớp 1–1 `DendriticLayer` với công thức toán thuần `float64` (`atol=1e-9`).
  2. `test_single_neuron_xor_parameter_parity_heldout_and_boundedness`: Huấn luyện **đúng 1 nơ-ron đầu ra 1 nhánh dCaAP** `DendriticNMDAUnit(K=1, use_dale_ei=True, excitatory_frac=1.0)` (**đúng 3 tham số**, ngang nơ-ron điểm) trên XOR sạch & tập test tách rời XOR nhiễu 2D qua 5 seeds + kiểm thử bị chặn qua `10,000` bước, đối chiếu với 1 nơ-ron điểm 3 tham số.
  3. `test_ei_divisive_signed_signal_and_zero_dead_units`: Kiểm tra phân biệt rõ 3 trạng thái (`x=0 → r=0`, `x>0 → r>0`, `x<0 → r<0`), chứng minh tỷ lệ dormant/dead neuron = `0.0%` và độ lớn tín hiệu ổn định qua **6 tầng sâu** (`0.2 <= norm_ratio <= 5.0` ở mọi tầng).
  4. `test_apical_basal_compartment_separation`: Chứng minh thay đổi đầu vào Apical thay đổi `v_soma` mà **không làm biến đổi `v_basal`**.
- **Kết quả đảm bảo (Gate 1 — GO/NO-GO):**
  - 1 nơ-ron nhánh gai NMDA đạt **100% accuracy trên XOR ở 5/5 seeds** (trong khi 1 nơ-ron điểm bị chặn lý thuyết ở `≤ 75%`).
  - Mạng 6 tầng E/I Divisive có **0% dead neurons**, hữu hạn hoàn toàn, không dùng `RMSNorm`, `LayerNorm`, hay `ReLU` cắt cụt.
  - **Falsification Trigger (NO-GO):** Nếu 1 nơ-ron nhánh gai không giải được XOR ổn định 5/5 seeds, hoặc mạng 6 tầng bị nổ/triệt tiêu biên độ → **DỪNG, sửa phương trình nhánh gai/Divisive Norm trước khi sang Task 2**.

---

### Task 2 — Micro-Lab 2: Hệ Động Lực Ca²⁺ 2 Biến (CICR + Pha Trơ + Cx43) & Kiểm Chứng Thật Rupprecht 2024
- **Mục tiêu:** Xây dựng hệ động lực Ca²⁺ hưng phấn thực thụ (chạy cả lúc `eval()` không nhãn) và thay thế hoàn toàn phép kiểm chứng tautology trước đây bằng phép đối chiếu định lượng không tầm thường trên 14 bản ghi 2-photon thật *Rupprecht et al. (2024)*.
- **Các file triển khai:**
  - `src/tdan/astrocyte_ca.py`: `ExcitableAstrocyteSyncytium` (đồ thị Cx43 Laplacian thưa, động lực 2 biến `(c, r)` với bơm Hill SERCA + CICR + pha trơ, hàm `step(micro_input, surprise=0.0)` chạy cả trong `eval()`).
  - `src/tdan/bio_validation.py`: Kiểm chứng dự đoán out-of-sample trên `data/rupprecht2024/` — lấy tín hiệu ngoại vi (peripheral microdomains) làm đầu vào dự đoán đáp ứng hướng tâm ở thân/lõi (centripetal soma integration), so sánh trực tiếp với 3 đối chứng: **(1) Linear EMA bậc 1**, **(2) White noise input**, **(3) Phase-shuffled surrogate**.
  - `tests/test_tdan_astrocyte_ca.py`
- **Các bài test bắt buộc:**
  1. `test_ca2_float64_differential`: Khớp 1–1 phương trình rời rạc `(c, r)` ở `float64` (`atol=1e-9`).
  2. `test_ca2_four_excitable_properties`:
     - *Subthreshold noise filtering:* Kích thích dưới ngưỡng $\theta_{\text{cicr}}$ bị bơm SERCA dập tắt (`max(c) < 0.15`).
     - *Suprathreshold CICR burst:* Kích thích vượt ngưỡng tạo đỉnh bùng nổ rõ rệt (`peak(c) > 0.6`).
     - *Refractory recovery:* Ngay cả khi giữ kích thích hằng số liên tục, biến trơ $r$ kéo $c$ giảm xuống ít nhất `30%` so với đỉnh (chứng minh **không khóa cứng vĩnh viễn**!).
     - *Finite-speed Cx43 propagation:* Kích thích duy nhất 1 nút `a=0` làm sóng lan sang láng giềng `a=1` sớm hơn `a=2` (`t_peak[0] < t_peak[1] < t_peak[2]`).
  3. `test_ca2_alive_during_eval_without_labels`: Đặt `model.eval()`, đưa chuỗi thời gian không nhãn → xác nhận `c` biến thiên thật theo ngữ cảnh và quay về nền khi dừng kích thích.
  4. `test_anti_tautology_white_noise_and_phase_shuffle`: Chạy `bio_validation` trên white noise và phase-shuffled surrogate → **bắt buộc** điểm vượt trội so với EMA phải `<= 0.05` (không báo tín hiệu giả).
  5. `test_rupprecht2024_out_of_sample_beats_linear_ema` *(chạy khi có `data/rupprecht2024/*.tif`)*: Out-of-sample $R^2$ / Pearson $r$ trên 14 bản ghi thật (không rò rỉ tương lai).
- **Kết quả đảm bảo (Gate 2 — GO/NO-GO):**
  - Đạt **4/4 tính chất hưng phấn** và chạy ổn định qua `10,000` bước liên tục không NaN/Inf.
  - **Anti-Tautology PASS 100%** (tự động bị kiểm bởi `test_repo_guardrails.py`).
  - Trên dữ liệu thật *Rupprecht 2024* (`n=14`): hệ Ca²⁺ 2 biến đạt **out-of-sample $R^2$ (hoặc Pearson $r$) cao hơn có ý nghĩa thống kê (`p < 0.05`, paired test) so với Linear EMA bậc 1** ở chế độ tích phân hướng tâm.
  - **Falsification Trigger (NO-GO):** Nếu hệ 2 biến không dự đoán dữ liệu 2-photon thật tốt hơn Linear EMA → phải rà soát lại phương trình SERCA/CICR/pha trơ trước khi tích hợp vào mạng AI.
- **ADR-001 (Tu chính Minh bạch cho Gate 2 — Không sửa ngầm tiêu chí):**
  - **Kết quả thực nghiệm trung thực trên 14 bản ghi `data/rupprecht2024/FOV_excerpt_recording_*.tif`:** Phân rã độc lập mô hình (*Leave-One-Recording-Out*, `n=14`) chứng minh cả hệ 2 cực tuyến tính (`R² = +0.688, r = 0.888`) lẫn hệ 2 biến có hồi phục trơ tuyến tính (`R² = +0.689, r = 0.890`) đều **không vượt được Linear EMA 1 biến (`R² = +0.690, r = 0.891`)** trên cặp `ngoại vi GCaMP6f -> thân GCaMP6f`, dù 14/14 bản ghi đều có độ trễ hướng tâm dương (`+10.1` khung hình). Nguyên nhân vật lý: 14 file trích đoạn video 556 khung hình chỉ chứa huỳnh quang Ca²⁺ *hậu-CICR* của 1 sóng đơn lẻ, hoàn toàn thiếu kênh đầu vào xung nơ-ron/Glutamate và kênh kích hoạt Locus Coeruleus Norepinephrine (NE).
  - **Quyết định trung thực (Nguyên tắc 6 `AGENTS.md`):** Giữ nguyên tiêu chí L1 gốc chưa đạt (`L1 BLOCKED BY DATASET MODALITY`), hạ cấp trung thực mô-đun xuống **Fidelity Grade L2**, KHÔNG chỉnh metric ép `p < 0.05`, đồng thời bổ sung (1) kiểm chứng dương tính (*positive control*) trên chế độ đầu vào thô có nhiễu dưới ngưỡng + bùng nổ CICR + pha trơ (TDAN vượt EMA `> +0.20`, `p < 0.01`), (2) sóng đơn độc tái sinh không suy giảm qua 6 nút Cx43 (vượt bản cắt CICR `> 10×`), và (3) bộ lọc Anti-Tautology 3 tầng (gồm cả `joint multivariate phase-shuffle`). L1 sẽ chỉ được mở khóa khi có dữ liệu đa kênh Neuronal/NE + Ca²⁺ hoặc đối chiếu định lượng 4 can thiệp dược lý ở Task 7.

---

### Task 3 — Micro-Lab 3: Quy Tắc Học Cục Bộ 3 Nhân Tố (Zero `AdamW`, Zero Global Backprop)
- **Mục tiêu:** Chứng minh mạng 2–3 tầng học hội tụ hoàn toàn bằng **Apical Local Error × Synaptic Eligibility Trace × Ca²⁺ Capture + Metaplasticity 2 chiều**, không gọi `loss.backward()`, không dùng `AdamW`, không over-freeze và không khuếch đại nhiễu `√τ×`.
- **Các file triển khai:**
  - `src/tdan/plasticity.py`: `ThreeFactorSynapticPlasticity` (Apical local error, Eligibility Trace `e_ikj`, Capture có cổng Ca²⁺, Metaplasticity chia $1 + \gamma_m W^2$, Homeostatic Scaling).
  - `tests/test_tdan_plasticity.py`
- **Các bài test bắt buộc:**
  1. `test_zero_autograd_zero_adamw_learning`: Chạy toàn bộ vòng học trong `with torch.no_grad():` — xác nhận autograd **không được gọi lần nào** và loss giảm mạnh, accuracy hội tụ trên bài toán phân lớp phi tuyến 2–3 tầng.
  2. `test_local_update_alignment_with_true_gradient`: So sánh hướng cập nhật cục bộ $\Delta W_{\text{3-factor}}$ với đạo hàm ngược giải tích $-\nabla_W \mathcal{L}$ trên mạng 2 tầng → xác nhận **cosine similarity trung bình dương (`> 0.35`)**.
  3. `test_no_noise_amplification_under_gate_zero`: Khi cổng Ca²⁺ đóng ($\Phi_{\text{cap}} = 0$), `||W_struct(t+100) - W_struct(t)|| == 0` tuyệt đối.
  4. `test_bidirectional_metaplasticity_no_overfreeze`: Học tuần tự 10 phân phối liên tiếp → task #10 đạt `>= 90%` hiệu năng của task #1.
- **Kết quả đảm bảo (Gate 3 — GO/NO-GO):**
  - Học 100% trong `torch.no_grad()`, đạt **≥ 95% accuracy** trên bài toán phi tuyến tổng hợp 2–3 tầng qua **5/5 seeds**.
  - Cosine alignment **`> 0.35`**, zero drift khi gate đóng, zero over-freeze qua 10 tác vụ liên tiếp.
  - **Falsification Trigger (NO-GO):** Nếu mạng 3 tầng học cục bộ không hội tụ hoặc alignment `<= 0` → phải xử lý bài toán *weight alignment* ở đường phản hồi Apical (Kolen–Pollack / local reciprocal plasticity trên $B^{(l)}$) trước khi sang Task 4.

---

### Task 4 — Tích Hợp Toán Tử Thống Nhất TDAN & Đấu Trường Sống Còn Đúng Bản Chất Bio
- **Mục tiêu:** Hợp nhất Trụ cột 1 + 2 + 3 thành mạng đa tầng `TDANNet` (`src/tdan/network.py`) có điều biến **Tripartite Cấp Khớp** ($W^{\text{eff}} = W^{\text{struct}} + \psi(c_a) W^{\text{mod}}$) và kiểm chứng trên **3 đấu trường sống còn đúng bản chất sinh học** kèm **Anti-Metaphor Ablation** nghiêm ngặt ngay lập tức.
- **Các file triển khai:**
  - `src/tdan/network.py`: `TDANLayer`, `TDANNet` (`memory_audit()` gồm toàn bộ aux states `c, r, e_trace, W_mod`, `flops_per_sample()`, `effective_synops()`).
  - `src/tdan/benchmarks.py`: 3 đấu trường chuẩn Bio:
    1. **Suite B1 — Multi-Timescale Context Reversal:** Cùng kích thích $x(t)$, quy tắc ánh xạ $f_A(x)$ vs $f_B(x)$ đảo ngược theo ngữ cảnh ẩn kéo dài $T \in [20, 100]$ bước (test **Ca²⁺ chạy lúc `eval()`** + Tripartite modulation).
    2. **Suite B2 — Delayed Cue–Reward Credit Assignment (T-Maze / Delayed Match-to-Sample):** Nhãn/phần thưởng trễ $T \in [10, 40]$ bước (test **Eligibility Trace × Ca²⁺ tích phân hướng tâm**).
    3. **Suite B3 — Single-Pass Boundary-Free Online Continual Learning:** 1 lượt duy nhất, không trộn batch toàn cục, không Task-ID, không replay.
  - `src/tdan/baselines/`: Đối chứng ngang tham số & FLOPs (`DenseMLP`, `SoftMoE`, `FastWeightsFiLM`, `GRU` nhỏ).
  - `tests/test_tdan_network.py`
- **Anti-Metaphor Ablation Matrix bắt buộc tại Task 4 (≥ 5 seeds, ngang tham số ≤ 5%):**
  - `TDAN_Full` vs `TDAN_wo_Dendrite` (nơ-ron điểm) vs `TDAN_wo_ExcitableCa` (Linear EMA) vs `TDAN_wo_TripartiteSynapse` (FiLM mức nơ-ron) vs `TDAN_wo_EvalCa` (tắt `c(t)` khi `eval()`) vs `DenseMLP` vs `SoftMoE`.
- **Kết quả đảm bảo (Gate 4 — CỔNG QUYẾT ĐỊNH SỐNG CÒN):**
  - **MỌI biến thể Ablation bắt buộc THUA `TDAN_Full` (`p < 0.05`, Welch t-test, ≥ 5 seeds)** trên ít nhất 1 trong 3 suite B1/B2/B3 tương ứng với chức năng sinh học của nó.
  - Trên **B1** và **B2**: `TDAN_Full` vượt `DenseMLP` và `SoftMoE` tối thiểu **`+15%` accuracy** (hoặc ngang `GRU` với **ít hơn ≥ 50% tổng VRAM/SynOps** và **không cần BPTT**).
  - Trên **B3**: `TDAN_Full` (zero Backprop, zero `AdamW`) thắng `DenseMLP` & `SoftMoE` (`p < 0.01`) với **forgetting giảm ≥ 30%**.
  - **Falsification Trigger (NO-GO):** Nếu `TDAN_wo_TripartiteSynapse` (FiLM) hoặc `TDAN_wo_ExcitableCa` (EMA) ngang/thắng `TDAN_Full` → **DỪNG NGAY, quay lại sửa phương trình lõi**.

---

### Task 5 — Cắt Tỉa Khớp MEGF10 Thực Thụ & Mở Rộng Dữ Liệu Thực + Pareto 4 Trục
- **Mục tiêu:** Cài đặt cắt tỉa & tái sinh khớp thưa MEGF10 trực tiếp trên ma trận $W^{\text{struct}}$ chống mất độ dẻo dài hạn (*Dohare et al., Nature 2024*) và kiểm chứng trên dữ liệu thực tuần tự / không dừng với báo cáo **4 trục Pareto**.
- **Các file triển khai:**
  - `src/tdan/megf10_rewiring.py` & `tests/test_tdan_megf10.py`
  - `scripts/run_tdan_suite.py`: Runner ghi `run_manifest.json` và bảng Pareto 4 trục (Metric + Macro-F1, Wall-clock `ms/step`, Total VRAM KB gồm aux states, Effective SynOps / Sparsity, Dormant Ratio, Effective Rank).
- **Đấu trường Dữ liệu Thực:**
  1. **Streaming Clinical ECG (`PTB-XL 12-Lead`, zero patient leakage):** Chuỗi thời gian thực, đo Macro-F1.
  2. **Long-Horizon Loss of Plasticity (200+ Non-Stationary Regimes):** Đối chiếu `CBP` (*Dohare, Nature 2024*) & `DenseMLP`.
  3. **Memory Break-Even Audit:** Tổng bộ nhớ (trọng số thưa + `W_mod` + `e_trace` + trạng thái astrocyte) phấn đấu $\le 1.2\times$ DenseMLP hoặc minh bạch đường biên Pareto.
- **Kết quả đảm bảo (Gate 5 — GO/NO-GO):**
  - 5 seeds độc lập, đủ 4 trục Pareto; `plasticity_drop <= 2%` qua 200 chế độ không dừng, `dormant_ratio < 5%`; vượt `DenseMLP` về **Macro-F1** trên `PTB-XL` streaming (`p < 0.05`).
- **ADR-002 (Tu chính Minh bạch cho Gate 5 — Ghi nhận Bác bỏ Thực nghiệm trên `PTB-XL` & Đường biên Pareto Bộ nhớ):**
  - **1. Kết quả vượt chuẩn trên 300 chế độ Không dừng (`Suite B4`, đẳng phương sai 100%, `activity_weighted_regrow=False`, chu kỳ nguyên tố `% 13`, 8 seeds độc lập):** `TDAN_Full (+MEGF10)` (159 tham số, zero Backprop/AdamW) đạt `early = 0.702 -> late = 0.703 ± 0.022` (**`plasticity_drop = 0.00%` trên đường trung bình và `per_seed_plasticity_drop = 0.99% <= 2%`**, all-layer `dormant_ratio = 0.0%`, `EffRank = 10.72`, `120` synaptic MACs ít hơn `-14.3%` so với `140` của MLP/CBP), thắng có ý nghĩa thống kê rất mạnh cả `TDAN_wo_MEGF10` (`late = 0.544, drop = 16.3%, dormant = 6.25%, p_late = 4.9e-4, p_mean = 0.0375`), `DenseMLP lr=1e-2` (`late = 0.518, 93.1% dead ReLU, EffRank = 2.03, p_late = 2.5e-10`), lẫn `DenseMLP lr=5e-3` (`late = 0.526, 64.4% dead ReLU, p_late = 3.7e-10`), và đạt 94.1% mức `CBP` (*Dohare, Nature 2024*, `late = 0.747`) với không cần Backprop/AdamW.
  - **2. Kết quả bác bỏ thực nghiệm trung thực trên `PTB-XL 12-Lead` (`Suite B5`, 600 bản ghi thật tách bệnh nhân `patient_overlap = 0`, 2.7% tập PTB-XL v1.0.3, 8 seeds):**
    - Trên **kiến trúc đa tầng TDAN nguyên vẹn (`dims=[36, 16, 5]`, không cắt bias, không oracle ranh giới ca bệnh)**: `TDAN_Full` đạt `Macro-F1 = 0.146` (so với `DenseMLP lr=1e-3 = 0.165`, `DenseMLP_Slow lr=1e-4 = 0.358`; `TDAN_wo_MEGF10 = 0.139`, `TDAN_wo_EvalCa = 0.141`). Ngay cả khi thử nghiệm bản 1 tầng tối giản không bias (`dims=[36, 5]`), `TDAN` chỉ đạt `0.299` (vẫn thua `DenseMLP_Slow lr=1e-4 = 0.371, p = 0.006`) và trên ngoại tuyến i.i.d. đạt `0.422` so với `DenseMLP (CrossEntropy+AdamW) = 0.503`.
    - **Nguyên nhân toán học – vật lý rõ ràng:** Phân loại 5 siêu lớp hình thái ECG trên khung `1.0s` là bài toán phân lớp đa lớp có tính đơn điệu theo biên độ (ví dụ ST chênh lên ở `MI`, điện thế QRS ở `HYP`) với mất mát tối ưu là `CrossEntropyLoss + AdamW`; ngược lại, học cục bộ 3 nhân tố không Backprop bằng sai số MSE đỉnh trên nhánh gai dCaAP không đơn điệu + bias thân không có metaplasticity không vượt được `CrossEntropy + AdamW` tốc độ nhỏ (`1e-4`).
  - **3. Minh bạch Đường biên Bộ nhớ (Memory Break-Even Audit):** Ở chế độ online `B = 1` trong PyTorch (chỉ mục thưa `branch_idx` lưu `int64` = `8 B/khớp`), `TDAN_Full (+MEGF10)` chiếm `1.35×` DenseMLP trên B5 (`33.14 KB` vs `24.55 KB`; `TDAN_wo_MEGF10 = 1.11× <= 1.2×`) và `1.91×` trên B4 (`5.70 KB` vs `2.98 KB`), còn ở mini-batch `B = 10..16` là `2.32× – 2.79×` do tensor trung gian thu gom nhánh `[B, H, K, F]`.
  - **Quyết định trung thực (Nguyên tắc 4 & 6 `AGENTS.md`, ĐÃ KÝ DUYỆT bởi Reviewer #2 Round-2 & Nhà nghiên cứu):** Giữ nguyên tiêu chí gốc của Gate 5 và đánh dấu rõ nhánh **`PTB-XL > DenseMLP` là `FALSIFIED (ADR-002)`** (không bóp kiến trúc, không che `DenseMLP_Slow`), đồng thời xác định đúng biên hiệu năng đã chứng minh thực nghiệm của TDAN: **động lực học hưng phấn lúc `eval()` + gán tín dụng thưởng trễ $O(1)$ VRAM + học trực tuyến không ranh giới + bảo toàn độ dẻo 300 chế độ (Suites B1–B4, zero Backprop/AdamW)**, còn phân lớp đa lớp hình thái lâm sàng tĩnh vẫn là lãnh địa của `CrossEntropy + AdamW`. Các cơ chế mở rộng sinh học nhằm thu hẹp khoảng cách phân lớp đa lớp quy mô lớn được lưu vào §7 (Giai đoạn Mở rộng Tiếp theo) để triển khai sau khi hoàn tất trọn vẹn Task 6–7.

---

### Task 6 — Chứng Minh Lý Thuyết Sâu & Kiểm Máy Lean 4 (`formal/tdan/` — Late-Stage Only)
- **Điều kiện mở khóa:** **CHỈ BẮT ĐẦU KHI GATES 1–5 ĐỀU PASS 100%.**
- **Mục tiêu:** Chứng minh kiểm máy bằng Lean 4 + Mathlib (`0 sorry`, `0 admit`, `0 custom axiom`) đúng **3 định lý sâu không tầm thường**:
  1. `TDAN_Expressivity_Separation`: Tách biệt biểu diễn giữa 1 đơn vị nhánh gai NMDA (giải XOR phân cụm với $O(K)$ tham số) vs mọi nơ-ron điểm tuyến tính đơn điệu.
  2. `TDAN_Ca2_Diffusion_Dissipation_and_Invariance`: Bảo toàn miền không âm $c \ge 0$, tiêu tán năng lượng $E(c) = \frac{1}{2}\|c\|_2^2$ dưới đồng thời bơm Hill SERCA + Laplacian $L_{\text{Cx43}} \succeq 0$, và điểm cân bằng pha trơ chống khóa cứng vĩnh viễn.
  3. `TDAN_Local_3Factor_Lyapunov_Descent`: Điều kiện đủ góc căn chỉnh Apical + metaplasticity dương đảm bảo giảm chặt hàm mất mát cục bộ không cần Backprop, và bất biến tuyệt đối tại $\Phi_{\text{cap}} = 0$.
- **Kết quả đảm bảo (Gate 6):** `lake --dir formal/tdan build` PASS, `0 sorry/admit/axiom`, vượt qua bộ lọc Anti-Triviality.

---

### Task 7 — Dự Đoán Sinh Học Hai Chiều (In-Silico Knockouts) & Phản Biện Đối Kháng Chuẩn Nature
- **Triển khai:**
  1. **4 Thí nghiệm can thiệp *in-silico* bác bỏ được trong phòng thí nghiệm ướt:** IP₃R2-KO, Carbenoxolone (chặn Cx43), APV (chặn NMDA nhánh gai), và điều biến Norepinephrine ($\kappa_{\text{NE}}$) đối chiếu dữ liệu thực *Rupprecht 2024* (`n=14`).
  2. **Vòng Phản biện Thù địch (Adversarial Review — 4 câu hỏi chí mạng Nature).**
- **Kết quả đảm bảo (Gate 7 — SUBMISSION READY):** 7/7 nguyên tắc `GEMINI.md`, 6/6 nguyên tắc `AGENTS.md`, CI xanh 100%, 4 dự đoán sinh học bác bỏ được rõ ràng.

---

## 6. Bảng Tóm Tắt Tiến Độ (Master Tracker)

| Task | Tên hạng mục | File code / test chính | Tiêu chí PASS cốt lõi | Trạng thái |
| :---: | :--- | :--- | :--- | :---: |
| **0** | Guardrails Chống Trôi ML & Bộ khung `src/tdan/` | `GEMINI.md`, `AGENTS.md`, `tests/test_repo_guardrails.py` | 100% guardrails + AST blacklist + Git-first hygiene PASS | **HOÀN TẤT** |
| **1** | Micro-Lab 1: Nhánh gai dCaAP/NMDA + E/I Divisive | `src/tdan/dendrite.py`, `tests/test_tdan_dendrite.py` | 1 nhánh dCaAP 3 tham số XOR 100% & held-out ≥95% (5/5 seeds); 6 tầng sau học 0% dead units; Reviewer #2 PASS | **PASS (Gate 1)** |
| **2** | Micro-Lab 2: Ca²⁺ 2 biến + Cx43 + Rupprecht 2024 | `src/tdan/astrocyte_ca.py`, `src/tdan/bio_validation.py`, `tests/test_tdan_astrocyte_ca.py` | 4 tính chất hưng phấn + sóng tái sinh 6 nút + thắng 2-pole linear SNR `>5×` + 3-surrogate Anti-Tautology + Positive Control PASS; ADR-001 hạ cấp trung thực L2 trên video-only excerpts | **PASS Micro-Lab / L2 (ADR-001)** |
| **3** | Micro-Lab 3: Học Cục Bộ 3 Nhân Tố (Zero AdamW/BP) | `src/tdan/plasticity.py`, `tests/test_tdan_plasticity.py` | 2–3 tầng học 100% trong `no_grad()` ≥95% (5/5 seeds, vượt ELM ẩn đóng băng); cos `>0.35` cả khởi tạo nghịch pha; `0.0` drift gate=0; 10 tác vụ không `reset_traces()` + Killer Test đảo ngữ cảnh kép `B_mod`; Reviewer #2 PASS | **PASS (Gate 3)** |
| **4** | Tích hợp TDAN + 3 Đấu trường Bio + Ablation | `src/tdan/network.py`, `src/tdan/benchmarks.py`, `src/tdan/baselines/models.py`, `tests/test_tdan_network.py` | 5-seed `TDAN_Full` thắng MỌI ablation (`p<0.05`) trên đấu trường chức năng, `<=5%` tham số, `+15%` vượt `DenseMLP`/`SoftMoE` & giảm `>=50%` VRAM so với BPTT `SmallGRU`/`FastWeightsFiLM` trên B1/B2 (kèm thưởng trễ 10 bước & sóng Cx43 nút đơn), B3 không oracle giảm quên `>50%`; Reviewer #2 Round-2 PASS | **PASS (Gate 4)** |
| **5** | MEGF10 Rewiring + Dữ liệu Thực + Pareto 4 trục | `src/tdan/megf10_rewiring.py`, `src/tdan/continual_and_ecg.py`, `scripts/run_tdan_suite.py`, `tests/test_tdan_megf10.py` | B4 đẳng phương sai 300 chế độ × 8 seeds: `drop = 0.0%` (`per-seed 0.99%`), `dormant = 0.0%`, thắng `wo_MEGF10` (`p=4.9e-4`) & `DenseMLP` (`p=2.5e-10`); B5 `PTB-XL` (600 bệnh nhân, `overlap=0`) ghi nhận bác bỏ trung thực **`ADR-002`**; bảng Pareto 4 trục đầy đủ | **PASS (Gate 5 — B4 + ADR-002 APPROVED)** |
| **6** | Chứng nhận Hình thức Lean 4 (3 định lý sâu) | `formal/tdan/` | `lake build` PASS, `0 sorry/axiom`, vượt Anti-Triviality | **PASS (Gate 6 — 6570 jobs, Reviewer #2 PASS)** |
| **7** | 4 Can thiệp In-Silico + Adversarial Review | `src/tdan/in_silico_knockouts.py`, `tests/test_tdan_knockouts.py`, `docs/tdan_validation_report.md` | 4 dự đoán bác bỏ được (`p < 0.02`, phân ly kép IP₃R2-KO vs D-APV trên `TDANNet` thật, NE chữ U ngược cùng `c_cap=0.08` + Rupprecht `n=14`) + Pre-Task-7 Hardening + Reviewer #2 Round-2 PASS | **PASS (Gate 7 — v1 COMPLETE)** |

---

## 7. Giai Đoạn 2 — Hệ Sinh Thái Vỏ Não & Mỏ Neo Dữ Liệu Thực (`feat/cortical-ecosystem`, Tasks 8–12)

> **Quản lý Git & Nguyên tắc Khóa cứng:** Mốc TDAN v1 đã được đóng băng bất biến tại tag **`tdan-v1.0`** (commit `1878239`, Gates 0–7 PASS, CI GREEN). Toàn bộ Giai đoạn 2 phát triển trên nhánh **`feat/cortical-ecosystem`** với đúng 1 gói lõi duy nhất `src/tdan/`, tuyệt đối không gắn hậu tố `_v2`/`_new` và tuân thủ 100% ML Blacklist AST (cấm `AdamW`, `RMSprop`, `ReLU`, `softmax`, `cross_entropy`, `.backward()`, `.item()`).
>
> **Quyết định De-Biologization ngay tại bản nháp:** Cơ chế *"Per-Synapse Trace-Variance Gain"* ($e_{ikf}/\sqrt{v_{ikf}+\varepsilon}$) được **chính thức bác bỏ trước khi viết code** vì trùng >85% với `RMSProp` cục bộ (vi phạm Nguyên tắc 1 `AGENTS.md`). Giai đoạn 2 chỉ triển khai các toán tử có delta sinh học–toán học sạch kết hợp 3 **Real-World Positive Anchors** hướng tới tạp chí *Nature Communications / PNAS / Nature Machine Intelligence*.

### Task 8 — Micro-Lab Hệ Sinh Thái Vỏ Não (`Hybrid Basal NMDA + dCaAP`, `Quadratic Divisive Soft-WTA`, `Bias Metaplasticity` & CUDA Parity)
- **Triển khai (`src/tdan/dendrite.py`, `src/tdan/plasticity.py`, `src/tdan/network.py`, `tests/test_tdan_ecosystem.py`):**
  1. **Hybrid Basal NMDA + Resonant dCaAP (`num_monotone_branches=0` mặc định, `beta_nmda=0.50`):** Mỗi `DendriticLayer` hỗ trợ đồng thời $K_{\text{res}} = K - K_{\text{mono}}$ nhánh cộng hưởng dCaAP và $K_{\text{mono}}$ nhánh Basal NMDA hợp tác đơn điệu chặt $d_{ik} = \tanh(u_{ik})\big(1 - \frac{\beta_{\text{nmda}}}{1 + u_{ik}^2}\big)$ với miền hợp tác hợp lệ $\beta_{\text{nmda}} \in (0.25, 0.85]$ (chọn mặc định `0.50` nhằm cân bằng độ dốc khởi tạo $d'_{\text{mono}}(0)=0.50$ với nhánh dCaAP trong tỷ lệ giải phẫu vỏ não 75/25 `K_mono=3, K_res=1` trong khi vẫn bảo đảm $d'(u) > 0$ mọi $u \in \mathbb{R}$ và siêu tuyến tính chặt $d(2u) > 2d(u)$ trên miền dưới ngưỡng $(0, u^*(\beta))$). Mặc định `num_monotone_branches=0` bảo toàn 100% tương thích ngược 46/46 test mốc `tdan-v1.0`.
  2. **Quadratic Divisive Soft-WTA Readout (`readout_mode="ei_divisive"` mặc định; `"divisive_wta"` cho đa lớp $C \ge 2$):** Thay thế trực tiếp `ei_norm` tại tầng đọc ra cuối $L$ (tuyệt đối không nhân đôi Jacobian qua `r_soma - r_basal`; các tầng ẩn $l < L$ giữ nguyên BAC-firing + $J_{\text{EI}}^\top$):
     $$q_c = \frac{1}{2}\big(v_c + \sqrt{v_c^2 + \varepsilon_q}\big) > 0,\qquad p_c = \frac{q_c^2}{\sigma_{\text{wta}}^2 + \sum_{k=1}^C q_k^2} \in (0, 1),\qquad \delta_j^{v,(L)} = \frac{2}{\sqrt{v_j^2 + \varepsilon_q}}\,(y_j - p_j)$$
     (đạo hàm đại số chính xác của phân kỳ chia $-\sum_i y_i \ln p_i$ với $\sum_i y_i = 1$, **0 `exp` / 0 `softmax` / 0 `cross_entropy`**, miễn nhiễm hoàn toàn bẫy tắt gradient $\varepsilon_q^2/|v_j|^3$ khi $v_j < 0$ và bẫy yên ngựa sai tự tin $(1-p_m)\to 0$).
  3. **Metaplasticity & Homeostasis cho Bias (`bias_metaplasticity=False` mặc định):** Khi bật (`True`), áp dụng $\Delta b = g\eta_w(\frac{e^b}{1+\gamma_m b^2} - \eta_{\text{homeo}} b)$ lên $b^{\text{branch}}, b^{\text{soma}}$ (bảo toàn tuyệt đối `0.0` drift khi $\Phi_{\text{cap}} = 0$).
  4. **CUDA GPU Execution Path:** Đảm bảo 100% toán tử lõi + `MEGF10SynapticRewiring` chạy mượt không host-sync trên `NVIDIA RTX 3050` (`torch 2.14.1+cu126`, kiểm tra thực tế từ môi trường máy) với kiểm chứng khớp số học `CUDA vs CPU`.
- **Kết quả đảm bảo (Gate 8 — Hard Go/No-Go):**
  - Differential `float64` (`atol <= 1e-8`) khớp 100% phương trình thuận & đạo hàm `Hybrid NMDA+dCaAP`, `Divisive Soft-WTA` (bao gồm khớp chính xác gradient số học của $-\sum_i y_i \ln p_i$ ở cả chế độ $v_c < 0\ \forall c$ và lớp sai tự tin $p_m \to 1$), và `Bias Metaplasticity` (`0.0` drift tại $\Phi_{\text{cap}}=0$).
  - Bảo toàn 100% không hồi quy toàn bộ 46/46 test mốc `tdan-v1.0` (và không sinh tên biểu tượng mang hậu tố `_v1`/`_v2`).
  - **Micro-Lab Kép + Phân ly Kép theo Từng Thành Phần (5 seeds, cùng 1 cấu hình thống nhất, cân bằng tổng $K = K_{\text{res}} + K_{\text{mono}}$ trong biên `<= 5%` tham số, zero Backprop/AdamW/softmax/cross_entropy):**
    - Trên bài toán 5 lớp đơn điệu theo biên độ: `TDAN_Ecosystem` vượt mốc nền thuần dCaAP+MSE `>= +15%` Macro-F1 (`p < 0.01`), đồng thời báo cáo đầy đủ 3 ablation tách lẻ (`wo_HybridBranch`, `wo_SoftWTA`, `wo_BiasMeta`) để chứng minh từng thành phần đóng góp thực chất.
    - **Phân ly kép nhánh gai:** Bản thuần đơn điệu ($K_{\text{res}} = 0$) sụp ở bài toán XOR đơn nơ-ron ($\le 75\%$), bản thuần dCaAP ($K_{\text{mono}} = 0$) tụt hậu ở bài 5 lớp đơn điệu, còn cấu hình lai `TDAN_Ecosystem` đạt đồng thời **`>= 95%` XOR** và vượt chuẩn trên 5 lớp đơn điệu.
  - Khớp `CUDA vs CPU` (`atol <= 1e-5` fp32) trên mọi tầng khi có GPU.

### Task 9 — Mỏ Neo Thực #1 (Nâng Cấp Bio-Validation `L2 → L1`): Dữ Liệu Đa Phương Thức Thật LC-NE / Arousal + Astrocyte Ca²⁺
- **Triển khai (`src/tdan/bio_validation.py`, `scripts/fetch_neuro_l1_data.py`, `tests/test_tdan_bio_l1.py`):**
  - Tải và nạp dữ liệu công khai có **đồng thời đầu vào sinh học bên ngoài thật (LC-NE / đồng tử / hoạt độ nơ-ron) và huỳnh quang Ca²⁺ tế bào hình sao thật**: ưu tiên **Duss, Rupprecht, Helmchen & Bohacek (Zenodo `10.5281/zenodo.18672975`)** và/hoặc **Reitman, Poskanzer et al. (*Nat. Neurosci.* 2023, Dryad `10.7272/Q6XK8CS6`)** (chỉ dùng bộ đọc thuần Python/`scipy`/`numpy` có sẵn trong CI; test trên tập ngoài tự động `skip` khi chưa có file trên Ubuntu CI nhưng mọi bài test differential + Anti-Tautology + synthetic positive-control vẫn chạy 100% trên CI).
  - Đánh giá **strictly causal out-of-sample** (tách theo bản ghi / phiên, siêu tham số chỉ tối ưu trên tập train, đường nền nhân quả $F_0(t)$, không nhìn tương lai) dự đoán chuỗi Ca²⁺ tế bào hình sao từ kích thích ngoài thật, so sánh ngang tham số với **4 đối thủ bắt buộc**: (1) **Linear EMA**, (2) **Linear 2-Pole Filter**, (3) **Static-Threshold LN (Linear 2-Pole + static sigmoid/Hill)** để loại trừ giả thuyết "chỉ cần ngưỡng tĩnh không cần CICR", và (4) **`ExcitableCa_wo_Refractory` ($r \equiv 0$)** để cô lập vai trò pha trơ IP₃R2; đồng thời chạy qua **Anti-Tautology 3 họ nhiễu giả**.
- **Kết quả đảm bảo (Gate 9 — Hard Go/No-Go):**
  - `ExcitableAstrocyteSyncytium` vượt **Linear 2-Pole**, **Linear EMA**, **LN (2-Pole + ngưỡng tĩnh)** VÀ **`ExcitableCa_wo_Refractory` ($r \equiv 0$)** trên tập kiểm thử ngoài mẫu (`p < 0.05` theo bản ghi/phiên), tái tạo đúng chai đáp ứng (refractory desensitization) dưới kích thích LC-NE lặp/mãn tính, VÀ đạt điểm `<= 0.05` trên cả 3 họ surrogate vô nghĩa. *(Nếu dữ liệu thật cho kết quả âm tính ở đối thủ LN hoặc $r \equiv 0$, bắt buộc ghi nhận trung thực bằng `ADR-003` và giữ nguyên cấp L2 — cấm chọn lọc phiên thuận lợi.)*
- **Bản ghi Quyết định Kiến trúc `ADR-003` (Kết quả Thẩm định Thực nghiệm Trung thực trên Duss et al. 2026 — Zenodo `10.5281/zenodo.18672975`, giữ nguyên cấp `L2`):**
  - **Cơ sở dữ liệu & Giao thức:** Trích xuất đầy đủ `22/22` phiên 2-photon tế bào hình sao hồi hải mã từ `astromice_sian_batch2` (`9.06 MB` compact bundle qua `scripts/fetch_neuro_l1_data.py`, lọc sạch MATLAB `[0, 0]` placeholders), loại trừ khách quan `6` phiên can thiệp dược lý (`P1–P3`), đánh giá toàn bộ **`16/16` phiên sinh lý** (`4` phiên gây mê `A` + `12` phiên thức tự nhiên `B`, **`4` con chuột độc lập `Mouse_4364/4381/4389/4413`**) bằng Leave-One-Mouse-Out nhân quả tuyệt đối (`1.0 Hz`, đầu vào kích thích LC tuyến tính theo tần số $f_{\text{Hz}}/20$ trong đúng cửa sổ `10 s`, chuẩn hóa đồng tử/vận động bằng **causal running-MAD** không nhìn tương lai, ngân sách lưới ngang nhau `10 cấu hình/mô hình` chỉ chọn trên chuột train, kiểm định ý nghĩa thống kê ở **cấp chuột độc lập `n=4` (`p_grp`)** chống pseudoreplication, và tỷ số chai đáp ứng trừ nền cục bộ bất biến dịch chuyển).
  - **Kiểm chứng nội bộ (PASS 100%):** Differential `float64` (`atol <= 1e-8`), bất biến nhân quả tuyệt đối (`atol <= 1e-12` cho cả fixed-scale lẫn causal running-MAD `scale=None`), **Anti-Tautology 3 họ surrogate `<= 0.05`** (bao gồm cả cấp cohort có tìm kiếm lưới trên `evaluate_multimodal_l1_cohort` và đối chứng `wo_refractory`), và **In-Family Positive Control** (`n=8` phiên trong cửa sổ pha trơ tương đối `gap=95`) đạt `R² > 0.90`, vượt cả 4 đối thủ ở cấp nhóm (`p_grp < 0.01`) với phân tách 3 chiều tỷ số chai đáp ứng (`TDAN ~0.45` vs `wo_Refractory 0.00` vs `Static-LN 1.00`).
  - **Bảng Kết quả Thực nghiệm Toàn diện trên Quần thể FOV Não Chuột Sống (Leave-One-Mouse-Out, `n=4` chuột độc lập, 0 chọn lọc phiên):**
    - **Anesthesia `A` (`n=4` phiên / `4` chuột, `opto_only`):** `TDAN` đạt **`R² = +0.6407` (`r = 0.8955`)**, vượt trung bình `Static-LN` (`+0.5670`, `p_grp = 0.0920`), `Linear 2-Pole` (`+0.5623`, `p_grp = 0.2110`) và `Linear EMA` (`+0.5464`, `p_grp = 0.1879`) nhờ bão hòa tự nhiên `20 Hz ≈ 40 Hz`, nhưng chưa đạt `p_grp < 0.05` (`n=4`), **hòa `wo_Refractory`** (`+0.6370`, `r = 0.8961`, `p_grp = 0.3032`), và chưa tái tạo được chai đáp ứng trừ nền cục bộ ở `+144 s` (`target = 0.481` vs `TDAN = 1.071`, `err = 0.590`).
    - **Awake `B` (`n=12` phiên / `4` chuột, `opto_only`):** `TDAN` đạt `R² = +0.2123` (`r = 0.6841`), cứu sụp đổ so với `wo_Refractory` (`R² = -4.4539`, `r = 0.6440`), ngang `Static-LN` (`+0.2227`), nhưng **thua `Linear EMA`** (`+0.3525`, `r = 0.7788`, `p_grp = 0.0913`, `p_r_grp = 0.0162`) và `Linear 2-Pole` (`+0.2771`); chai đáp ứng trừ nền `target = 0.545` vs `TDAN = 0.951` (`err = 0.406`, thấp hơn `Static-LN 0.451` và `wo_Refractory 0.520` nhưng vẫn xa thực tế).
    - **ALL `A+B` (`n=16` phiên / `4` chuột, `opto_only`):** `TDAN` đạt `R² = +0.1422` (`r = 0.7305`) vs `wo_Refractory` (`-5.5418` / `0.6901`), `Static-LN` (`+0.2264` / `0.7274`), `Linear 2-Pole` (`+0.2760` / `0.7629`), `Linear EMA` (`+0.3220` / `0.7918`, `p_grp = 0.1287`, `p_r_grp = 0.0351`); chai đáp ứng trừ nền `target = 0.529` vs `TDAN = 0.953`.
    - **Combined (`opto + causal running-MAD pupil/paw`, `ALL 16` / `Awake 12`):** `TDAN` đạt `R² = -0.1427` (`r = 0.1478`) / `-0.1388` (`r = 0.1132`) thua có ý nghĩa thống kê ở cấp chuột (`p_grp <= 0.019`) so với `Linear EMA` (`+0.2836` / `r = 0.7377`), `Linear 2-Pole` (`+0.2136` / `r = 0.6688`) và `Static-LN` (`+0.1362` / `r = 0.6055`).
  - **Chẩn đoán Cơ chế Cấp Phương trình & Kiểm chứng Bổ sung Đơn Tế bào (`somata_dFF`):** Hai phép giản lược L2 được khai báo ở §3 Provenance giải thích trực tiếp kết quả âm tính trên quần thể FOV thật: (1) biến pha trơ đối xứng đơn hằng số $\dot{r} = (c - r)/\tau_{\text{ref}}$ không thể đồng thời nạp nhanh trong xung `10 s` và duy trì chai đáp ứng qua khoảng nghỉ `144 s` (khác động học bất đối xứng $h_\infty(c), \tau_h(c)$ của Li–Rinzel 1994); (2) ngưỡng đơn ngăn sắc `g_cicr = 14` kích nổ giả trên nhiễu đồng tử/vận động (`combined`) và bỏ lỡ tuyển mộ mượt cấp quần thể ~200 ROIs (`FOV_dFF`) ở xung yếu `1/3/5 Hz` (`B`). Đáng chú ý, phép thử bác bỏ chéo **trên từng thân tế bào đơn lẻ** (`120` accepted somata ROIs trên 3/3 chuột `B3` đủ 6 tần số `1–40 Hz`, `opto_only`) xác nhận trực tiếp cơ chế này: ở cấp đơn tế bào, `TDAN` đảo chiều vượt cả 3 đối thủ trên **3/3 con chuột** (pooled `r = 0.7203` vs `Linear EMA = 0.6826`, `Linear 2-Pole = 0.6149`, `Static-LN = 0.5973`). **Phán quyết:** Không sửa yếu hay đổi đề bài Gate 9; **chính thức giữ nguyên Fidelity Grade `L2`** (tuyệt đối không tự phong `L1`) và đóng Task 9 theo điều khoản `ADR-003`.

### Task 10 — Mỏ Neo Thực #2 (Thử Thách Vượt `ADR-002`): Streaming `PTB-XL 12-Lead` Quy Mô Lớn Trên GPU
- **Triển khai (`src/tdan/continual_and_ecg.py`, `scripts/fetch_ptbxl_scaled.py`, `tests/test_tdan_scaled_ecg.py`):**
  - Mở rộng cohort bệnh nhân tách biệt hoàn toàn (`strat_fold 1–8` train, `9–10` test, `patient_overlap == 0`, **5 siêu lớp chẩn đoán đơn nhãn loại trừ lẫn nhau `NORM/MI/STTC/CD/HYP`** khớp chặt $\sum p_c < 1$ của Divisive Soft-WTA) từ `600` lên **`>= 2,500` bản ghi** (tới toàn bộ `21.8k` nếu tải gọn) và mở rộng `TDAN_Ecosystem` lên **`10k–30k` tham số** trên CUDA GPU (`RTX 3050`), so sánh ngang tham số (`<= 5%`) với `DenseMLP` (quét LR `1e-3` & `1e-4`), `SmallGRU` (BPTT) và **`EPropRSNN`** (đối thủ học cục bộ sinh học ngang hàng) trên đủ 4 trục Pareto.
- **Kết quả đảm bảo (Gate 10 — Hard Go/No-Go):**
  - `TDAN_Ecosystem` (zero Backprop/AdamW/softmax/cross_entropy) phải vượt mốc `tdan-v1.0` (`0.146`) tối thiểu **`+0.20` Macro-F1** (`>= 0.35` trên cùng tập 600 ca đối chứng và `>= 0.45` trên cohort `>= 2,500` ca, 5 seeds, `p < 0.01`), thắng `EPropRSNN` trên cùng tập mở rộng, `dormant_ratio < 5%`, và báo cáo trung thực tỷ số hiệu năng so với `DenseMLP_Slow (CrossEntropy + AdamW)` và `SmallGRU` trên 4 trục Pareto.

### Task 11 — Mỏ Neo Thực #3 (Đấu Trường Lâm Sàng Bản Địa Cho Sóng Ca²⁺ Chậm): Whole-Night Streaming `Sleep-EDF`
- **Triển khai (`src/tdan/sleep_staging.py`, `scripts/fetch_sleep_edf.py`, `tests/test_tdan_sleep_edf.py`):**
  - Tải tập **Sleep-EDF Expanded (`sleep-edfx`, PhysioNet)** bằng bộ đọc EDF thuần Python không phụ thuộc thư viện ngoài CI, tách tuyệt đối theo bệnh nhân (`subject_overlap == 0`, tối thiểu `>= 20` đêm toàn giấc $\approx 25,000+$ epoch `30s`, **cắt chuẩn in-bed `±30 phút` quanh giờ ngủ** để loại bỏ >65% giai đoạn thức ban ngày làm phồng giả bộ lọc chậm).
  - **Chế độ kiểm thử đóng băng trọng số (`model.eval()`, không truyền nhãn)** trên toàn bộ các đêm test để kiểm định trực tiếp vai trò sống của trạng thái $(c(t), r(t))$ và làn sóng Cx43 xuyên các chu kỳ ngủ `W/N1/N2/N3/REM`, so sánh ngang tham số (`<= 5%`, 5 seeds) giữa `TDAN_Ecosystem`, đầy đủ **5 Ablations** (`wo_EvalCa`, **`wo_ExcitableCa` dùng 2-timescale Linear EMA đã tinh chỉnh công bằng $\tau_{\text{fast}} \approx 2\text{ phút}, \tau_{\text{slow}} \approx 20\text{ phút}$**, `wo_HybridBranch`, `wo_SoftWTA`, `wo_MEGF10`), và **Baselines** (`DenseMLP`, `SmallGRU` dùng **Truncated BPTT `T=64`/`128` kèm đường cong VRAM-theo-chân-trời** để tránh strawman `T=1000+`, `EPropRSNN`, `FastWeightsFiLM`).
- **Kết quả đảm bảo (Gate 11 — Hard Go/No-Go & Thí Nghiệm Bác Bỏ Chí Mạng):**
  - `TDAN_Ecosystem` thắng `DenseMLP` (`p < 0.01`, 5 seeds) VÀ thắng cả `TDAN_wo_EvalCa` lẫn **`TDAN_wo_ExcitableCa` (2-timescale Linear EMA)** (`p < 0.05`) trên Macro-F1 toàn đêm ở `eval()` đóng băng — trực tiếp vượt qua phép thử bác bỏ *"2-Timescale Linear-Nonlinear Decoupling"*.
  - Giảm **`>= 50%` training VRAM** so với `SmallGRU` ở TBPTT `T=64`/`128` (báo cáo đủ đường cong VRAM theo $T$ cùng $O(1)$ `EPropRSNN`) trong khi giữ Macro-F1 cạnh tranh (zero Backprop/AdamW/softmax/cross_entropy). *(Nếu không thắng được 2-timescale Linear EMA ở Sleep-EDF, ghi nhận trung thực bằng `ADR-004` — cấm làm yếu EMA.)*

### Task 12 — Mở Rộng Chứng Nhận Lean 4 (`formal/tdan/`) & Báo Cáo Tổng Hợp Giai Đoạn 2
- **Điều kiện mở khóa:** Chỉ chạy sau khi **Gates 8–11 đều PASS** (hoặc chốt ADR trung thực).
- **Triển khai:** Bổ sung 2 định lý sâu không tầm thường vào `formal/tdan/` (`0 sorry / 0 admit / 0 custom axiom`, vượt bộ lọc Anti-Triviality):
  1. `TDAN_Hybrid_NMDA_Monotonicity_and_Cooperativity`: Chứng minh với mọi $\beta \in (1/4, 1)$ rằng $d'(u) > 0\ \forall u \in \mathbb{R}$, tồn tại khoảng dưới ngưỡng tường minh $u \in (0, u_0(\beta))$ thỏa mãn siêu tuyến tính chặt $d(2u) > 2d(u)$, và tồn tại nơ-ron lai có cả nhánh cộng hưởng lẫn nhánh NMDA hoạt động khác không ($W_{\text{mono}} \ne 0$) giải tách biệt XOR.
  2. `TDAN_Divisive_SoftWTA_Simplex_and_Descent`: Chứng minh với $\varepsilon_q > 0, \sigma_{\text{wta}} > 0$, đầu ra Quadratic Divisive Soft-WTA nằm chặt trong miền mở $\Delta_C^{\circ}$ ($p_c > 0, \sum_c p_c < 1$) không dùng `exp`/`softmax`, độ lợi cập nhật cục bộ $\frac{2}{\sqrt{v_j^2+\varepsilon_q}}$ có chặn dưới dương chặt trên mọi tập compact (triệt tiêu bẫy tắt lớp âm $v_c < 0$), và bước cập nhật $+\eta\delta^v$ đảm bảo giảm chặt hàm phân kỳ chia $\mathcal{L}_{\text{div}} = -\sum_i y_i \ln p_i$ dưới điều kiện bước Lipschitz.
- **Kết quả đảm bảo (Gate 12):** `lake build` PASS (`0 sorry / 0 axiom`), Reviewer #2 PASS, GitHub Actions CI xanh 100%, và báo cáo thẩm định cập nhật đầy đủ 4 trục Pareto + 3 mỏ neo dữ liệu thực.

### Bảng Theo Dõi Giai Đoạn 2 (`feat/cortical-ecosystem`)

| Task | Tên hạng mục | File code / test dự kiến | Tiêu chí PASS cốt lõi | Trạng thái |
| :---: | :--- | :--- | :--- | :---: |
| **8** | Micro-Lab Hệ Sinh Thái Vỏ Não (Hybrid NMDA+dCaAP + Divisive Soft-WTA + Bias Meta + CUDA) | `src/tdan/dendrite.py`, `src/tdan/plasticity.py`, `src/tdan/network.py`, `tests/test_tdan_ecosystem.py` | `float64` `atol<=1e-8`; 46/46 test `tdan-v1.0` xanh; Micro-Lab kép + phân ly kép (`<=5%` parity, `+18.4%` ID / `+53.3%` Severe `p=3.3e-4`, 3/3 ablations `p<0.05`, `100%` Dale XOR vs `75%`); RTX 3050 CUDA parity | **PASS (Gate 8 — Reviewer #2 Round-2 PASS)** |
| **9** | Mỏ Neo Thực #1: Đa phương thức LC-NE/Arousal + Astrocyte Ca²⁺ (`L2 → L1`) | `src/tdan/bio_validation.py`, `scripts/fetch_neuro_l1_data.py`, `tests/test_tdan_bio_l1.py` | Thắng Linear 2-Pole, EMA, LN tĩnh & $r\equiv 0$ ngoài mẫu (`p<0.05`), tái tạo pha trơ, pass 3 họ Anti-Tautology (`<=0.05`); trên Duss et al. (2026) ghi nhận bác bỏ trung thực **`ADR-003`** (giữ cấp `L2`) | **PASS (Gate 9 — ADR-003, L2 retained, Reviewer #2 Round-2 PASS)** |
| **10** | Mỏ Neo Thực #2: Streaming `PTB-XL 12-Lead` Quy Mô Lớn GPU (`10k–30k` params) | `src/tdan/continual_and_ecg.py`, `scripts/fetch_ptbxl_scaled.py`, `tests/test_tdan_scaled_ecg.py` | Vượt `tdan-v1.0` `>= +0.20` Macro-F1 (`>=0.35` trên 600 ca, `>=0.45` trên `>=2.5k` đơn nhãn, `p<0.01`), thắng `EPropRSNN`, `dormant < 5%`, đủ Pareto 4 trục | `PENDING` |
| **11** | Mỏ Neo Thực #3: Whole-Night Streaming `Sleep-EDF` (`sleep-edfx`) | `src/tdan/sleep_staging.py`, `scripts/fetch_sleep_edf.py`, `tests/test_tdan_sleep_edf.py` | Cắt in-bed `±30m`, `eval()` đóng băng: thắng `DenseMLP` (`p<0.01`) & `wo_EvalCa` / `2-timescale Linear EMA` (`p<0.05`); giảm `>=50%` VRAM vs TBPTT `SmallGRU` (`T=64/128`) | `PENDING` |
| **12** | Mở rộng Lean 4 & Báo cáo Tổng hợp Giai đoạn 2 | `formal/tdan/`, `docs/tdan_validation_report.md` | `lake build` PASS (`0 sorry/axiom`), Reviewer #2 PASS, CI xanh 100% | `PENDING` |
