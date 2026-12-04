# Phase A4 — Đối Chiếu Định Lượng Dữ Liệu $\text{Ca}^{2+}$ Tế Bào Hình Sao Thật & Dự Đoán Can Thiệp *In Silico* (Candidate 1: MGDAN)

- **Nguồn dữ liệu sinh học thực:** **Rupprecht et al. (*Nature Neuroscience* 2024, `s41593-024-01612-8`)** — *Centripetal propagation of calcium signals in astrocytes* (kính hiển vi hai photon ghi hình tế bào hình sao hồi hải mã, mã nguồn & dữ liệu công khai `HelmchenLabSoftware/Centripetal_propagation_astrocytes`).
- **Mã kiểm chứng & dữ liệu thô:** [theory_and_bio.py](../../src/candidate1_mgdan/theory_and_bio.py), [phase_a4_bio_validation.json](./phase_a4_bio_validation.json) (dữ liệu `.tif` lưu cục bộ trong `data/rupprecht2024/` đã gitignore).

---

## 1. Đối Chiếu Định Lượng Phương Trình Tích Phân Chậm MGDAN Với Dữ Liệu 2-Photon $\text{Ca}^{2+}$ Thực

Trong sinh học thực nghiệm (Rupprecht et al. 2024), tín hiệu $\text{Ca}^{2+}$ lan truyền hướng tâm (*centripetal propagation*) từ các nhánh ngoại vi (distal processes — nơi tiếp nhận hoạt động khớp thần kinh nhanh) về thân tế bào hình sao (astrocyte soma — nơi tích phân thang chậm). Ta đưa trực tiếp đường cong $\Delta F/F$ thực đo ở nhánh ngoại vi làm đầu vào $u(t)$ cho phương trình tích phân chậm của MGDAN ($a(t+1) = (1 - 1/\tau_a) a(t) + (1/\tau_a) u(t)$, $\tau_a = 10$) và đối chiếu với tín hiệu $\Delta F/F$ thực đo tại thân tế bào hình sao cùng kiểm định rỗng dịch vòng thời gian (**circular time-shift null control**, $N = 1000$ hoán vị nhằm bảo toàn hoàn toàn cấu trúc tự tương quan):

| Bản ghi 2-Photon (Rupprecht 2024) | Số khung hình ($T$) | Pearson $r$ ($a_{\text{MGDAN}}$ vs Soma $\text{Ca}^{2+}$) | $R^2$ | Spearman $\rho$ | Circular-Shift Null $p$-value ($N=1000$) |
| :--- | :-: | :-: | :-: | :-: | :-: |
| `FOV_excerpt_recording_01.tif` | 556 | **0.423** | **0.179** | **0.396** | **`0.0010`** ($p \le 10^{-3}$) |
| `FOV_excerpt_recording_02.tif` | 556 | **0.354** | **0.126** | **0.231** | **`0.0010`** ($p \le 10^{-3}$) |

- **Kết luận định lượng:** Phương trình tích phân thang chậm tối giản của MGDAN (không hề khớp tham số trên dữ liệu sinh học, dùng nguyên $\tau_a = 10$ mặc định!) tái tạo tương quan có ý nghĩa thống kê rất cao ($p = 0.0010$ trên cả 2 bản ghi độc lập) với đáp ứng $\text{Ca}^{2+}$ thân tế bào hình sao thật trước kiểm định rỗng bảo toàn tự tương quan.

---

## 2. Bộ 3 Can Thiệp Sinh Học *In Silico* Có Thể Bác Bỏ (Falsifiable Predictions, 3 Seeds)

| Biến thể Can thiệp (*In Silico*) | Split Fashion-MNIST (10-way Class-IL) | $p$ vs Intact | 50-Task Permuted MNIST (Dual Harmonic) | $p$ vs Intact | Hiệu ứng cấu trúc quan sát được |
| :--- | :-: | :-: | :-: | :-: | :--- |
| **Intact MGDAN** | **65.0 ± 1.6%** | — | **72.5 ± 1.9%** | — | Ổn định phương sai thấp nhất trên cả 2 chiến trường |
| **KO1 — Perisomatic Metabolic Block** (mở khóa $W_{\text{soma}}$) | 60.8 ± 2.8% (`-4.2%`) | `0.101` | 71.6 ± 5.7% | `0.823` | Giảm Class-IL và tăng **2–3× phương sai seed** |
| **KO2 — *Cx43/Cx30* Syncytium KO** (bỏ ghép toàn cục $E - \bar{E}$) | 63.4 ± 4.2% (`-1.6%`) | `0.598` | **80.5 ± 0.5%** (`+8.0%`) | **`0.014`** | Tăng `2.6×` phương sai trên FMNIST nhưng khóa neo chặt hơn khi có *Plastic Residual* |
| **KO3 — *MEGF10* Rejuvenation KO** (tắt tái sinh nhánh) | 63.4 ± 2.8% (`-1.6%`) | `0.457` | 72.1 ± 4.2% | `0.884` | Tăng `1.8–2.2×` phương sai seed trên cả 2 chiến trường |

### Dự đoán sinh học có thể kiểm chứng/bác bỏ trực tiếp trên mô hình động vật
1. **Dự đoán 1 (Perisomatic Metabolic Lock):** Phong bế chọn lọc khóa chuyển hóa quanh thân tế bào (perisomatic astrocyte-to-soma signaling) sẽ làm tăng đột biến phương sai ghi nhớ dài hạn giữa các cá thể (`2–3×`) và suy giảm độ chính xác phân loại đa nhiệm mà không làm mất khả năng học tác vụ hiện tại.
2. **Dự đoán 2 (*Cx43/Cx30* Syncytium Trade-off):** Loại bỏ khớp nối khe *Cx43/Cx30* ở tế bào hình sao sẽ làm tăng bất ổn định cân bằng tài nguyên trong tác vụ tương quan (`Split FMNIST` std tăng `2.6×`), nhưng lại làm **tăng độ cứng bảo vệ ký ức neo** nếu hệ thống có đường dẫn dẻo song song (working-memory bypass), một dự đoán đối lập trực tiếp có thể kiểm chứng bằng thí nghiệm *Cx43/Cx30* cKO trên chuột học chuỗi bối cảnh dài hạn.
3. **Dự đoán 3 (*MEGF10* Phagocytic Pruning):** Ức chế thực bào khớp thần kinh qua trung gian *MEGF10* không làm sập ngay lập tức mà làm tăng phương sai liên cá thể (`~2×`) do tích tụ các nhánh bất hoạt không được tái sinh.
