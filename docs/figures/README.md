# Tripartite-MGDAN — Methodology Figure Suite

Bộ **5 hình Tripartite-MGDAN** được vẽ lại theo hướng *methodology diagram*: panel nền màu, module có icon,
input/output trực quan, và **neuron/spine nhìn thấy được** thay vì chỉ các hộp “layer”.

> **Phạm vi:** chỉ còn **Tripartite-MGDAN** (`TripartiteMGDANNet` hiện tại). MGDAN v1 đã được bỏ khỏi bộ hình;
> lý do: hai phiên bản không còn là một dây chuyền kế thừa trực tiếp, nên vẽ “MGDAN → Tripartite-MGDAN” gây
> hiểu nhầm. Nếu cần tư liệu lịch sử, xem commit `eefb941`.

| Thuộc tính | Giá trị |
|---|---|
| Khổ | **7.16 in** = IEEE double-column `figure*` |
| Font | Arial/Helvetica + STIX-Sans math |
| Định dạng | vector **PDF** (fonttype 42), **SVG**, **PNG 600 dpi** |
| Ngôn ngữ | nhãn tiếng Anh; caption tiếng Anh; ghi chú tiếng Việt trong tài liệu |
| Quy ước | nét liền = forward; nét đứt cam = plasticity/gradient gate; xám = inactive/free; màu theo territory |

---

## 1. Bộ hình

| # | Hình | Nội dung chính | Tệp |
|---|---|---|---|
| 1 | **Tripartite-MGDAN block** | M territory × S spine neuron; `w_s`, `g_s`, `W_up`, soma, astrocyte; zoom 1 spine | [PDF](fig1_block_structure.pdf) · [PNG](fig1_block_structure.png) |
| 2 | **Tripartite-MGDAN network** | `L` block, neuron grid theo territory, `C`, control plane, `f_glia`, dual readout | [PDF](fig2_deep_network.pdf) · [PNG](fig2_deep_network.png) |
| 3 | **Forward pipeline** | Routing `K/C` → `π`; `πA_owner` → `g`; `W_down/u/⊙/W_up` → `c`; residual + readout | [PDF](fig3_forward_pipeline.pdf) · [PNG](fig3_forward_pipeline.png) |
| 4 | **Learning system** | Metabolic `E_m/Ca/γ_m`; structural grow/prune; local-clock optimizer; closed loop | [PDF](fig4_learning_system.pdf) · [PNG](fig4_learning_system.png) |
| 5 | **MLP vs Tripartite-MGDAN** | MLP dense vs territory-routed spine neurons; drop-in strip | [PDF](fig5_mlp_vs_deep.pdf) · [PNG](fig5_mlp_vs_deep.png) |

`manifest.json` chứa kích thước, dung lượng và SHA-256 của từng PDF.

---

## 2. Caption tiếng Anh (dán vào bản thảo)

**Fig. 1.** One Tripartite-MGDAN block at neuron level. The block contains `M` territories (illustrated with
`M = 3`) and `S` spine neurons (four per territory). Each spine computes
`u_s = φ(w_s^T h + b_s)`, receives the gate `g_s = (π A_owner)_s`, and writes
`z_s = u_s g_s` through its axon weight `W_up[s]` to the soma. The soma adds the residual `h` and
applies RMS divisive normalisation. An astrocyte controller sets `E_m`, Ca²⁺ and `γ_m`; `γ_m` gates
the gradients (dashed), not the forward activations. The right panel zooms into one spine neuron.

**Fig. 2.** The Tripartite-MGDAN network. `L` blocks are shown with their spine neurons coloured by
territory; routing selects the top-k territories in each block, and `C` couples routing across blocks.
A per-layer astrocyte control plane supplies `E_m`, Ca²⁺ and `γ_m`. The glial code `f_glia` and the
PV+ anchored stream `x̂` feed a dual-stream readout that combines a fast head `W_fast` with a
ridge-regularised associative memory `(G, M)`. `h^(L)` and `f_glia` drive the readout.

**Fig. 3.** Forward pipeline of one block. (A) Routing: `h` is centred/normalised, compared with
territory keys `K`, combined with the inter-laminar term `λπ^(l-1)C`, and sparsified by top-k softmax
into `π`. (B) Spine gate: `g = πA_owner`; `u = φ(W_down h + b)`; `z = u ⊙ g`; `c = W_up z`.
(C) Residual and readout: `h' = norm(h + αc)`; `f_glia` and `x̂` are combined by the fast head during
training and by the associative memory during the sleep phase.

**Fig. 4.** Learning system. (a) Metabolic gate: `E_m` budget, Ca²⁺ integration, `γ_m` gate, regime-shift
spend and LC-NE reset. (b) Structural plasticity: `A_owner`, `r_m`, spine-pool conservation, grow/prune,
and zero-initialised `W_up` on birth. (c) Local-clock optimizer: `θ`, `θ_a`, `θ_p` cascade, per-spine
age, `γ = 0` bit-exact freeze and reset. (d) Closed loop: fast step → shift detection → consolidation →
sleep phase, with no task ID and no replay.

**Fig. 5.** Neuron-level comparison with the MLP baseline. The MLP uses dense edges and one hyperplane
per neuron, with every weight updated. The Tripartite-MGDAN block routes each token to a sparse set of
territories, activates a subset of spine neurons, and gates plasticity through the astrocyte. The
bottom strip shows the same spine module `S` dropped into MLP, Transformer and 1D-ResNet backbones.

---

## 3. LaTeX

```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/fig2_deep_network.pdf}
  \caption{The Tripartite-MGDAN network. ...}
  \label{fig:deep-network}
\end{figure*}
```

Bản dựng sẵn cho cả 5 hình: [`figures_ieee.tex`](figures_ieee.tex).

---

## 4. Tái lập

```bash
python -m scripts.visualize.build_all
python -m scripts.visualize.build_all --only fig2 fig5
```

Code:

- [`method.py`](../../scripts/visualize/method.py) — palette, panel lane, icon neuron/spine/astro,
  neuron row, vector/matrix, zoom.
- [`ieee.py`](../../scripts/visualize/ieee.py) — canvas inch, export PDF/SVG/PNG, font embedding.
- `fig1…fig5*.py` — mỗi hình một module.
- [`build_all.py`](../../scripts/visualize/build_all.py) — build + manifest.

---

## 5. Cách đọc hình (rất quan trọng khi present)

- **Nét liền** = forward computation.
- **Nét đứt cam** = `γ`/plasticity gate đi vào **gradient**, không đi vào forward.
- **Màu** = territory (blue/orange/purple). Xám = territory không được chọn hoặc spine free.
- **Vòng tròn nhỏ** = spine neuron; **dấu gai** = spine sinh học; **ngôi sao** = astrocyte.
- **Ma trận** = `K` (territory keys), `C` (inter-laminar), `A_owner` (ownership), `W_down/W_up`
  (dendrite/axon weights).
- Hình 1 & 2 cố ý cho **neuron nhìn thấy được**; Hình 3 đi vào tensor/matrix; Hình 4 đi vào learning;
  Hình 5 đặt cạnh MLP để thấy khác biệt.

---

## 6. Neo mã nguồn

| Cơ chế | Nơi cài đặt |
|---|---|
| `DynamicSpineSyncytiumLayer` (spine pool, `A_owner`, forward) | [syncytium.py L87](../../src/candidate1_mgdan/syncytium.py#L87) |
| Routing / top-k / inter-laminar `C` | [syncytium.py L325](../../src/candidate1_mgdan/syncytium.py#L325) |
| BCM / OOD / territory recruitment | [syncytium.py L335](../../src/candidate1_mgdan/syncytium.py#L335) |
| `forward`: spine gate, `W_down/W_up`, RMS norm | [syncytium.py L386](../../src/candidate1_mgdan/syncytium.py#L386) |
| Ca²⁺, `E_m`, LC-NE, grow/prune | [syncytium.py L456](../../src/candidate1_mgdan/syncytium.py#L456) |
| Dual-stream readout `(G,M)` | [syncytium.py L582](../../src/candidate1_mgdan/syncytium.py#L582) |
| Local-clock cascade optimizer | [syncytium.py L830](../../src/candidate1_mgdan/syncytium.py#L830) |
| `TripartiteMGDANNet` / `encode_glia` | [models_native.py L92](../../src/candidate1_mgdan/models_native.py#L92) |
| Drop-in MLP / Transformer / ResNet | [models_dropin.py L82](../../src/candidate1_mgdan/models_dropin.py#L82) |

---

## 7. Gợi ý lời trình bày

1. **Hình 1:** “Đây không phải một layer trừu tượng. Đây là `M` territory, mỗi territory sở hữu một
   nhóm spine neuron. Mỗi spine có trọng số dendrite `w_s`, một cổng `g_s`, và một trọng số axon
   `W_up[s]`; chỉ các spine được chọn mới đóng góp vào soma.”
2. **Hình 2:** “Xếp `L` block như vậy. Mỗi block có lưới neuron riêng; `C` nối routing giữa các block;
   astrocyte control plane giữ `E_m/Ca/γ_m`; readout nhận `f_glia` và `x̂`.”
3. **Hình 3:** “Đường đi của một token: routing chọn territory → `πA_owner` chọn spine → `W_down`,
   `W_up` → residual + norm. Đây là toàn bộ forward.”
4. **Hình 4:** “Astrocyte không bật/tắt forward. Nó quyết định territory nào còn được học
   (`γ_m`), có mọc/cắt spine không, và optimizer chạy theo local clock.”
5. **Hình 5:** “MLP là một hyperplane/neuron, cạnh dày đặc, mọi weight đều cập nhật. Tripartite-MGDAN là
   hỗn hợp spine thưa, có router và astrocyte điều khiển plasticity.”

---

## 8. Giới hạn / lưu ý học thuật

- Hình là **schematic**: số territory/spine được rút gọn (3 territory × 4 spine) để nhìn được neuron;
  cấu hình thật là `M`, `S` trong code.
- Mỗi block có `A_owner`, `E_m`, `keys`, `C_laminar` **riêng**; Hình 2 vẽ gom thành một control plane
  cho gọn. Caption ghi “per-layer”.
- `C` là buffer cập nhật Hebbian, không phải ma trận học bằng backprop.
- `γ` nhân vào gradient, không nhân vào forward; hình dùng nét đứt để phân biệt.
- Hình không chứa số liệu benchmark; không dùng để chứng minh vượt MLP.
- Các hình trước (MGDAN v1, “MGDAN → Tripartite-MGDAN”, 7 hình cũ) đã được xoá khỏi `docs/figures/`.
