"""Fig. 1 -- Tripartite-MGDAN block at neuron level: territories, spine neurons, soma, astrocyte."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.patches import Circle

try:
    from .method import M, MCanvas
except ImportError:  # pragma: no cover
    from method import M, MCanvas

W, H = 7.16, 4.65


def build() -> MCanvas:
    c = MCanvas(W, H)

    # ------------------------------------------------------------------ panel (a)
    c.lane(0.06, 0.06, 4.98, 4.52, "One Tripartite-MGDAN block", sub=r"$M$ territories $\times$ $S$ spine neurons", accent=M["blue"], fill=M["blue_l"], fs=8.0)

    # input vector + bus
    c.vector(0.16, 1.92, 8, w=0.050, h=0.050, gap=0.012, color=M["blue"], label=None)
    c.text(0.22, 2.52, r"$h\in\mathbb{R}^{d}$", fs=6.2, color=M["blue_d"], ha="left")
    c.text(0.22, 2.38, "input", fs=5.4, color=M["muted"], ha="left")
    c.line([(0.23, 2.18), (0.46, 2.18)], color=M["blue"], lw=0.8)
    c.line([(0.46, 1.28), (0.46, 4.02)], color=M["blue"], lw=0.8)

    # territories
    territories = [
        (3.42, M["blue"], M["blue_l"], r"$\pi_1=0.62$", True, 4),
        (2.50, M["gray"], M["gray_l"], r"$\pi_2=0.00$", False, 4),
        (1.58, M["purple"], M["purple_l"], r"$\pi_3=0.38$", True, 4),
    ]
    for idx, (yy, col, fill, pi_s, on, r_m) in enumerate(territories, start=1):
        c.box(0.60, yy, 2.84, 0.70, fc=fill, ec=col, lw=0.55, rounding=0.04)
        c.text(0.70, yy + 0.60, f"territory {idx}", fs=6.2, weight="bold", color=col, ha="left")
        c.text(2.62, yy + 0.60, rf"$r_{idx}={r_m}$", fs=5.6, color=M["muted"], ha="left")
        c.text(2.62, yy + 0.48, pi_s, fs=5.4, color=col, ha="left")
        # dendrite cable
        yn = yy + 0.34
        c.line([(0.60, yn), (3.38, yn)], color=col if on else M["grid"], lw=0.55, ls="-" if on else (0, (1.6, 1.2)))
        c.arrow((0.50, yn), (0.60, yn), color=col if on else M["grid"], lw=0.55, mutation=4.5)
        c.neuron_row(0.68, yn, 2.55, 4, r=0.072, selected=[on] * 4, color=col)
        # gate bars under each spine
        gate = np.array([0.55, 0.45, 0.62, 0.38]) * (1.0 if on else 0.0)
        c.gate_bar(0.72, yy + 0.09, 2.30, 0.10, gate, color=col if on else M["grid"])
        c.text(0.67, yy + 0.20, r"$g_s$", fs=4.6, color=col if on else M["muted"], ha="right")
        # output to soma bus
        c.line([(3.38, yn), (3.50, yn)], color=col if on else M["grid"], lw=0.55)

    # small legend in the otherwise empty upper-right corner
    c.text(3.66, 3.56, "spine states", fs=5.4, weight="bold", color=M["muted"], ha="left")
    c.icon_spine(3.72, 3.40, 0.050, M["blue"])
    c.text(3.83, 3.40, "selected", fs=4.9, color=M["muted"], ha="left")
    c.icon_spine(3.72, 3.26, 0.050, M["gray"])
    c.text(3.83, 3.26, "inactive", fs=4.9, color=M["muted"], ha="left")
    c.text(3.66, 3.12, r"top-$k=2$ of $M$", fs=4.9, color=M["blue_d"], ha="left")

    # territory control bus (astrocyte gamma)
    c.line([(3.36, 1.10), (3.36, 3.92)], color=M["orange"], lw=0.65, ls=(0, (2.2, 1.5)))
    for yy in [3.76, 2.84, 1.92]:
        c.arrow((3.36, yy), (3.30, yy), color=M["orange"], lw=0.55, mutation=4.2)
    c.text(3.30, 1.47, r"$\gamma_m$", fs=4.9, color=M["orange_d"], ha="right")

    # output bus + soma
    c.line([(3.50, 1.35), (3.50, 4.00)], color=M["ink"], lw=0.9)
    c.ax.add_patch(Circle((3.72, 2.66), 0.16, facecolor=M["blue_l"], edgecolor=M["blue"], lw=0.8, zorder=10))
    c.text(3.72, 2.66, r"$\Sigma$", fs=8.2, color=M["blue_d"], zorder=11)
    c.text(3.72, 2.38, "soma", fs=5.0, color=M["muted"])
    c.arrow((3.50, 2.66), (3.56, 2.66), color=M["ink"], lw=0.7)

    c.module(3.94, 2.48, 0.48, 0.34, "norm", sub="RMS", accent=M["green"], fs=5.8, sub_fs=4.8)
    c.arrow((3.88, 2.66), (3.94, 2.66), color=M["ink"], lw=0.7)
    c.vector(4.58, 2.42, 6, w=0.045, h=0.045, gap=0.010, color=M["green"], label=None)
    c.arrow((4.42, 2.64), (4.58, 2.64), color=M["ink"], lw=0.7)
    c.text(4.84, 2.65, r"$h'$", fs=7.2, weight="bold", color=M["green_d"], ha="left")

    # residual h + alpha c
    c.line([(0.46, 1.32), (4.18, 1.32), (4.18, 2.48)], color=M["gray"], lw=0.7, ls=(0, (2.0, 1.5)))
    c.arrow((4.18, 2.40), (4.18, 2.48), color=M["gray"], lw=0.7, mutation=4.5)
    c.text(2.18, 1.24, r"$+h$ residual", fs=5.2, color=M["muted"], ha="center")

    # astrocyte controller
    c.lane(0.60, 0.20, 2.84, 0.86, "astrocyte control", sub=r"$E_m$ budget $\cdot$ Ca$^{2+}$ $\cdot$ $\gamma_m$ gate", accent=M["orange"], fill=M["orange_l"], fs=6.4, sub_fs=5.2)
    c.icon_astro(0.86, 0.55, 0.17, M["orange"])
    c.text(1.10, 0.52, r"$E_m\in[0,1]$", fs=5.4, color=M["orange_d"], ha="left")
    c.gate_bar(2.20, 0.40, 0.70, 0.22, np.array([0.85, 0.45, 0.30, 0.70, 0.95]), color=M["orange"])
    c.text(2.55, 0.68, r"$E_m$", fs=4.9, color=M["muted"])

    # ownership matrix
    vals = np.zeros((3, 12))
    for m in range(3):
        vals[m, m * 4 : (m + 1) * 4] = 1.0
    c.matrix(3.86, 0.30, 0.52, 0.62, 3, 12, values=vals, cmap="Blues", vmin=0, vmax=1, lw=0.05, gap=0.06)
    c.text(4.12, 0.98, r"$A_{\mathrm{owner}}$", fs=5.4, color=M["blue_d"], ha="center")
    c.text(4.12, 0.20, r"$M\times S$", fs=4.8, color=M["muted"], ha="center")

    c.text(0.18, 0.12, "spine pool: owned + free", fs=5.0, color=M["muted"], ha="left", style="italic")

    # ------------------------------------------------------------------ panel (b)
    c.lane(5.12, 0.06, 1.96, 4.52, "Spine neuron", sub="zoom: one spine", accent=M["purple"], fill=M["purple_l"], fs=7.6)
    c.zoom_lines(0.88, 3.76, 5.12, 3.72)

    # h input
    c.vector(5.22, 3.38, 5, w=0.042, h=0.042, gap=0.010, color=M["blue"], label=None)
    c.text(5.20, 3.72, r"$h$", fs=6.2, weight="bold", color=M["blue_d"], ha="left")


    c.module(5.35, 3.02, 0.88, 0.27, r"$w_s$", sub="dendrite", accent=M["blue"], fs=5.8, sub_fs=4.7, icon="spine")
    c.arrow((5.35, 3.38), (5.35, 3.29), color=M["blue"], lw=0.55, mutation=4.2)

    c.ax.add_patch(Circle((5.58, 2.78), 0.10, facecolor=M["white"], edgecolor=M["purple"], lw=0.65, zorder=10))
    c.text(5.58, 2.78, r"$\phi$", fs=6.2, color=M["purple_d"], zorder=11)
    c.arrow((5.79, 3.02), (5.63, 2.88), color=M["ink"], lw=0.55, mutation=4.5)

    c.ax.add_patch(Circle((6.06, 2.78), 0.10, facecolor=M["white"], edgecolor=M["red"], lw=0.65, zorder=10))
    c.text(6.06, 2.78, r"$\times$", fs=6.6, color=M["red"], zorder=11)
    c.arrow((5.68, 2.78), (5.96, 2.78), color=M["ink"], lw=0.55, mutation=4.5)

    # gate source
    c.box(6.30, 3.34, 0.62, 0.20, fc=M["blue_l"], ec=M["blue"], lw=0.45, rounding=0.02)
    c.text(6.61, 3.44, r"$\pi_m$", fs=5.8, color=M["blue_d"])
    c.box(6.30, 3.04, 0.62, 0.22, fc=M["white"], ec=M["blue"], lw=0.45, rounding=0.02)
    c.text(6.61, 3.15, r"$A_{m,s}$", fs=5.2, color=M["blue_d"])
    c.text(6.61, 2.94, r"$g_s=\pi_m A_{m,s}$", fs=4.6, color=M["muted"])
    c.arrow((6.30, 2.86), (6.16, 2.80), color=M["blue"], lw=0.55, mutation=4.2)

    # W_up
    c.module(5.35, 2.34, 0.88, 0.27, r"$W^{\uparrow}_{s}$", sub="axon", accent=M["green"], fs=5.8, sub_fs=4.7, icon="neuron")
    c.arrow((6.06, 2.68), (5.80, 2.56), color=M["ink"], lw=0.55, mutation=4.5)

    # sum + output
    c.ax.add_patch(Circle((5.58, 2.05), 0.12, facecolor=M["green_l"], edgecolor=M["green"], lw=0.65, zorder=10))
    c.text(5.58, 2.05, r"$\Sigma$", fs=6.6, color=M["green_d"], zorder=11)
    c.arrow((5.58, 2.34), (5.58, 2.17), color=M["ink"], lw=0.55, mutation=4.5)
    c.vector(5.95, 1.79, 5, w=0.042, h=0.042, gap=0.010, color=M["green"], label=None)
    c.arrow((5.70, 2.00), (5.95, 1.95), color=M["ink"], lw=0.55, mutation=4.5)
    c.text(6.34, 1.94, r"$h'$", fs=6.6, weight="bold", color=M["green_d"], ha="left")

    # astrocyte to gate
    c.icon_astro(6.70, 2.35, 0.13, M["orange"])
    c.text(6.56, 2.17, r"$\gamma_s$", fs=5.0, color=M["orange_d"])
    c.arrow((6.62, 2.43), (6.16, 2.72), color=M["orange"], lw=0.55, ls=(0, (1.8, 1.2)), mutation=4.4)

    # formulas
    c.text(5.20, 1.12, r"$u_s=\phi(w_s^{\top}h+b_s)$", fs=4.9, color=M["ink"], ha="left")
    c.text(5.20, 0.97, r"$g_s=\pi_m A_{m,s}$", fs=4.9, color=M["ink"], ha="left")
    c.text(5.20, 0.82, r"$z_s=u_s\,g_s$", fs=4.9, color=M["ink"], ha="left")
    c.text(5.20, 0.67, r"$h'=\mathrm{norm}(h+\alpha\sum_s z_s W^{\uparrow}_{s})$", fs=4.7, color=M["ink"], ha="left")

    # tripartite note
    c.text(5.20, 0.33, "tripartite synapse: pre - spine - astro", fs=4.5, color=M["muted"], ha="left", style="italic")

    return c


def main(out_dir: Path) -> None:
    c = build()
    c.save([out_dir / "fig1_block_structure.pdf", out_dir / "fig1_block_structure.svg", out_dir / "fig1_block_structure.png"])
    c.close()


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[2] / "docs" / "figures")
