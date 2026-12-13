"""Fig. 2 -- Tripartite-MGDAN network: L blocks with visible spine neurons, C coupling, control plane, readout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.patches import Circle

try:
    from .method import M, MCanvas
except ImportError:  # pragma: no cover
    from method import M, MCanvas

W, H = 7.16, 4.35


def _block(c: MCanvas, x: float, y: float, w: float, h: float, title: str, seed: int, selected: tuple[int, ...]) -> None:
    c.box(x, y, w, h, fc=M["blue_l"], ec=M["blue"], lw=0.6, rounding=0.05)
    c.text(x + 0.08, y + h - 0.13, title, fs=6.2, weight="bold", color=M["blue_d"], ha="left")
    c.text(x + w - 0.08, y + h - 0.13, r"$S$ spines", fs=4.9, color=M["muted"], ha="right")

    # 3 territories x 4 spines
    terr_cols = [M["blue"], M["orange"], M["purple"]]
    for r in range(3):
        cy = y + 1.02 - r * 0.25
        c.line([(x + 0.10, cy), (x + w - 0.10, cy)], color=terr_cols[r] if r in selected else M["grid"], lw=0.4, ls="-" if r in selected else (0, (1.4, 1.1)))
        for s in range(4):
            cx = x + 0.18 + s * 0.235
            cy = y + 1.02 - r * 0.25
            on = r in selected
            col = terr_cols[r] if on else M["gray"]
            c.ax.add_patch(Circle((cx, cy), 0.040, facecolor=M["white"] if on else M["gray_l"], edgecolor=col, lw=0.45, zorder=9))
            c.ax.plot([cx - 0.06, cx - 0.06], [cy - 0.06, cy + 0.06], color=col if on else M["grid"], lw=0.35, zorder=8)
        c.text(x + 0.98, y + 1.02 - r * 0.25, rf"$r_{r + 1}$", fs=4.4, color=terr_cols[r] if r in selected else M["faint"], ha="left")

    # mini pi distribution
    pi = np.array([0.52 if 0 in selected else 0.06, 0.52 if 1 in selected else 0.06, 0.52 if 2 in selected else 0.06])
    pi = pi / pi.sum()
    c.gate_bar(x + 0.12, y + 0.18, 0.70, 0.16, pi, color=M["blue"])
    c.text(x + 0.86, y + 0.22, r"$\pi$", fs=5.2, color=M["blue_d"], ha="left")
    c.text(x + 0.10, y + 0.08, r"$g_s=\pi A_{\mathrm{owner}}$", fs=3.9, color=M["muted"], ha="left")


def build() -> MCanvas:
    c = MCanvas(W, H)

    # ------------------------------------------------------------------ control plane
    c.lane(1.42, 3.62, 4.40, 0.62, "astrocyte control plane", sub=r"per layer: $E_m$ budget, Ca$^{2+}$, $\gamma_m$ gate", accent=M["orange"], fill=M["orange_l"], fs=6.8, sub_fs=5.2)
    c.icon_astro(5.55, 3.93, 0.13, M["orange"])
    c.gate_bar(4.25, 3.72, 0.80, 0.18, np.array([0.85, 0.42, 0.65, 0.30]), color=M["orange"])
    c.text(4.65, 3.94, r"$E_m$", fs=4.9, color=M["muted"])

    # ------------------------------------------------------------------ input + bridge
    c.vector(0.15, 2.22, 8, w=0.048, h=0.048, gap=0.010, color=M["blue"], label=None)
    c.text(0.20, 2.82, r"$x$", fs=7.0, weight="bold", color=M["blue_d"], ha="left")
    c.text(0.20, 2.68, r"$d_{\mathrm{in}}$", fs=5.2, color=M["muted"], ha="left")
    c.module(0.58, 2.18, 0.78, 0.34, "bridge", sub=r"$W_{\mathrm{bridge}}$", accent=M["blue"], fs=5.6, sub_fs=4.8, icon="layers")
    c.arrow((0.38, 2.38), (0.58, 2.35), color=M["ink"], lw=0.6, mutation=4.8)
    c.arrow((1.36, 2.35), (1.45, 2.35), color=M["ink"], lw=0.6, mutation=4.8)

    # ------------------------------------------------------------------ blocks
    block_x = [1.45, 2.95, 4.45]
    block_sel = [(0, 2), (1, 2), (0, 1)]
    block_titles = [r"block $l=0$", r"block $l=1$", r"block $l=L-1$"]
    for x, sel, title in zip(block_x, block_sel, block_titles):
        _block(c, x, 1.92, 1.30, 1.52, title, 0, sel)

    # C coupling
    for x0, x1, lab in [(2.75, 2.95, r"$C^{0\to1}$"), (4.25, 4.45, r"$C^{l-1\to l}$")]:
        c.arrow((x0, 2.68), (x1, 2.68), color=M["blue"], lw=0.9, mutation=6.0)
        c.tag((x0 + x1) / 2, 2.80, lab, fs=4.7, color=M["blue_d"])

    # control arrows
    for x in [2.10, 3.60, 5.10]:
        c.arrow((x, 3.62), (x, 3.44), color=M["orange"], lw=0.55, ls=(0, (1.7, 1.1)), mutation=4.6, shrink_b=0.0)
        c.arrow((x + 0.11, 3.44), (x + 0.11, 3.62), color=M["faint"], lw=0.45, ls=(0, (0.8, 1.3)), shrink_b=0.0)
    c.text(3.80, 3.52, r"$\gamma_m$", fs=4.8, color=M["orange_d"])
    c.text(4.02, 3.52, r"$\bar\pi_m$", fs=4.6, color=M["muted"])

    # ------------------------------------------------------------------ glial bus
    for x in [2.10, 3.60, 5.10]:
        c.line([(x, 1.92), (x, 1.58)], color=M["blue"], lw=0.55)
    c.bus(2.10, 5.10, 1.58, color=M["blue"], lw=0.9)
    c.text(3.60, 1.46, r"$f_{\mathrm{glia}}=[z^{(0)},\ldots,z^{(L-1)}]$", fs=5.0, color=M["blue_d"])

    # ------------------------------------------------------------------ anchored stream
    c.line([(0.28, 2.22), (0.28, 0.83), (5.92, 0.83)], color=M["green"], lw=0.7)
    c.arrow((5.92, 0.83), (6.00, 0.83), color=M["green"], lw=0.7, shrink_a=0.0)
    c.text(0.36, 1.18, r"$\hat{x}$", fs=6.0, color=M["green_d"], rotation=90)
    c.text(2.20, 0.72, "PV+ anchored stream", fs=4.9, color=M["green_d"])

    # ------------------------------------------------------------------ hL + readout
    c.line([(5.45, 1.92), (5.45, 1.66)], color=M["blue"], lw=0.7)
    c.arrow((5.45, 1.66), (6.00, 1.66), color=M["blue"], lw=0.7, mutation=4.8)
    c.text(5.51, 1.78, r"$h^{(L)}$", fs=5.0, color=M["blue_d"])

    c.lane(6.00, 0.42, 1.02, 1.40, "readout", accent=M["green"], fill=M["green_l"], fs=6.2)
    c.module(6.08, 1.18, 0.86, 0.30, "fast head", sub=r"$W_{\mathrm{fast}}$", accent=M["green"], fs=5.0, sub_fs=4.2)
    c.module(6.08, 0.78, 0.86, 0.30, "memory", sub=r"$G,M$ ridge", accent=M["green"], fs=5.0, sub_fs=4.2)
    c.arrow((6.94, 0.92), (7.08, 0.92), color=M["ink"], lw=0.6, mutation=4.8)
    c.text(7.10, 0.92, r"$y$", fs=6.4, weight="bold", ha="left")

    # f_glia into readout
    c.line([(4.86, 1.58), (4.86, 1.10), (6.00, 1.10), (6.00, 1.00)], color=M["blue"], lw=0.55)
    c.arrow((6.00, 1.00), (6.08, 1.00), color=M["blue"], lw=0.55, mutation=4.4)

    # ------------------------------------------------------------------ legend
    c.text(0.15, 1.92, "neuron states", fs=5.0, weight="bold", color=M["muted"], ha="left")
    c.ax.add_patch(Circle((0.22, 1.76), 0.040, facecolor=M["white"], edgecolor=M["blue"], lw=0.45))
    c.text(0.30, 1.76, "selected", fs=4.7, color=M["muted"], ha="left")
    c.ax.add_patch(Circle((0.22, 1.62), 0.040, facecolor=M["gray_l"], edgecolor=M["gray"], lw=0.45))
    c.text(0.30, 1.62, "inactive", fs=4.7, color=M["muted"], ha="left")
    c.text(0.15, 1.32, r"$L$ blocks $\times$ $M$ territories", fs=4.8, color=M["muted"], ha="left")

    return c


def main(out_dir: Path) -> None:
    c = build()
    c.save([out_dir / "fig2_deep_network.pdf", out_dir / "fig2_deep_network.svg", out_dir / "fig2_deep_network.png"])
    c.close()


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[2] / "docs" / "figures")
