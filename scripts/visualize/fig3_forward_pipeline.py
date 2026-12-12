"""Fig. 3 -- Forward pipeline as three horizontal lanes: routing, spine gate, residual/readout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.patches import Circle

try:
    from .method import M, MCanvas
except ImportError:  # pragma: no cover
    from method import M, MCanvas

W, H = 7.16, 4.55


def build() -> MCanvas:
    c = MCanvas(W, H)
    pi = np.array([0.52, 0.06, 0.36, 0.06])
    g = np.array([0.55, 0.42, 0.70, 0.30, 0.48, 0.62, 0.35, 0.75, 0.50, 0.40, 0.66, 0.28])

    # ================================================================ A. routing
    c.lane(0.06, 3.02, 7.04, 1.44, "Routing", sub="which territory gets this token?", accent=M["blue"], fill=M["blue_l"], fs=7.6)

    c.vector(0.16, 3.46, 8, w=0.040, h=0.040, gap=0.009, color=M["blue"], label=None)
    c.text(0.16, 3.96, r"$h$", fs=6.2, weight="bold", color=M["blue_d"], ha="left")
    c.text(0.28, 3.96, r"$[N,d]$", fs=4.6, color=M["muted"], ha="left")
    c.arrow((0.32, 3.66), (0.48, 3.70), color=M["blue"], lw=0.55, mutation=4.4)

    c.module(0.48, 3.55, 0.86, 0.29, "PV+ center", sub=r"$h-\bar h$, L2", accent=M["blue"], fs=5.2, sub_fs=4.3)
    c.arrow((0.91, 3.55), (0.91, 3.92), color=M["blue"], lw=0.55, mutation=4.4)
    c.arrow((0.91, 3.92), (1.46, 3.70), color=M["blue"], lw=0.55, mutation=4.4)

    kval = np.random.default_rng(3).uniform(0.1, 1.0, size=(4, 8))
    c.matrix(1.46, 3.34, 0.46, 0.52, 4, 8, values=kval, cmap="Blues", vmin=0, vmax=1, lw=0.04, gap=0.02)
    c.text(1.69, 3.25, r"$K\,[M{\times}d]$", fs=4.5, color=M["blue_d"], ha="center")
    cvals = 0.12 + 0.62 * np.eye(4) + 0.14 * (np.eye(4, k=1) + np.eye(4, k=-1))
    c.matrix(1.98, 3.34, 0.40, 0.52, 4, 4, values=cvals, cmap="Purples", vmin=0, vmax=1, lw=0.04, gap=0.02)
    c.text(2.18, 3.25, r"$C$", fs=4.8, color=M["purple_d"], ha="center")
    c.text(1.98, 3.95, r"from $l-1$", fs=4.2, color=M["purple_d"], ha="left")

    c.ax.add_patch(Circle((2.62, 3.61), 0.09, facecolor=M["white"], edgecolor=M["ink"], lw=0.55, zorder=10))
    c.text(2.62, 3.61, r"$+$", fs=6.2, zorder=11)
    c.arrow((2.42, 3.61), (2.53, 3.61), color=M["blue"], lw=0.55, mutation=4.2)
    c.arrow((2.38, 3.58), (2.53, 3.60), color=M["purple"], lw=0.55, mutation=4.2)

    c.module(2.84, 3.46, 0.70, 0.29, "top-k", sub="softmax", accent=M["blue"], fs=5.0, sub_fs=4.2)
    c.arrow((2.71, 3.61), (2.84, 3.61), color=M["ink"], lw=0.55, mutation=4.2)
    c.arrow((3.54, 3.61), (3.62, 3.61), color=M["blue"], lw=0.55, mutation=4.4)
    c.gate_bar(3.64, 3.46, 0.22, 0.30, pi, color=M["blue"])
    c.text(3.88, 3.60, r"$\pi\,[M]$", fs=4.8, color=M["blue_d"], ha="left")

    c.text(4.35, 3.80, r"$\pi=\mathrm{softmax}_k(\tau\,s)$", fs=4.9, color=M["muted"], ha="left")
    c.text(4.35, 3.63, r"$s=-d^2/2\sigma^2+\lambda\,\pi^{(l-1)}C$", fs=4.9, color=M["muted"], ha="left")
    c.text(4.35, 3.46, r"$s$: cosine to $M$ territory keys", fs=4.6, color=M["muted"], ha="left")

    # ================================================================ B. spine gate
    c.lane(0.06, 1.54, 7.04, 1.34, "Spine gate", accent=M["orange"], fill=M["orange_l"], fs=7.4)

    c.gate_bar(0.16, 2.32, 0.22, 0.30, pi, color=M["blue"])
    c.text(0.16, 2.22, r"$\pi$", fs=4.8, color=M["blue_d"], ha="left")
    aval = np.zeros((4, 12))
    for m in range(4):
        aval[m, m * 3 : (m + 1) * 3] = 1.0
    c.matrix(0.48, 2.16, 0.48, 0.52, 4, 12, values=aval, cmap="Oranges", vmin=0, vmax=1, lw=0.03, gap=0.03)
    c.text(0.72, 2.07, r"$A_{\mathrm{owner}}$", fs=4.5, color=M["orange_d"], ha="center")
    c.gate_bar(1.06, 2.32, 0.26, 0.30, g, color=M["orange"])
    c.text(1.19, 2.22, r"$g\,[S]$", fs=4.6, color=M["orange_d"], ha="left")
    c.arrow((0.38, 2.47), (0.48, 2.47), color=M["blue"], lw=0.5, mutation=4.0)
    c.arrow((0.96, 2.47), (1.06, 2.47), color=M["orange"], lw=0.5, mutation=4.0)

    c.vector(1.52, 2.20, 8, w=0.036, h=0.036, gap=0.008, color=M["blue"], label=None)
    c.text(1.52, 2.58, r"$h$", fs=5.2, weight="bold", color=M["blue_d"], ha="left")
    wdown = np.random.default_rng(5).uniform(0.05, 1.0, size=(12, 8))
    c.matrix(1.88, 2.10, 0.48, 0.54, 12, 8, values=wdown, cmap="Blues", vmin=0, vmax=1, lw=0.025, gap=0.02)
    c.text(2.12, 2.01, r"$W_\downarrow$", fs=4.6, color=M["blue_d"], ha="center")
    c.neuron_row(2.52, 2.34, 0.55, 8, r=0.042, selected=[True] * 8, color=M["blue"])
    c.text(2.80, 2.56, r"$u\,[S]$", fs=4.5, color=M["blue_d"], ha="center")

    c.ax.add_patch(Circle((3.34, 2.48), 0.09, facecolor=M["white"], edgecolor=M["red"], lw=0.55, zorder=10))
    c.text(3.34, 2.48, r"$\odot$", fs=6.0, color=M["red"], zorder=11)
    c.arrow((3.10, 2.40), (3.28, 2.45), color=M["blue"], lw=0.5, mutation=4.0)
    c.line([(1.19, 2.62), (1.19, 2.70), (3.28, 2.70), (3.28, 2.58)], color=M["orange"], lw=0.5)
    c.arrow((3.28, 2.70), (3.28, 2.58), color=M["orange"], lw=0.5, mutation=4.0)

    c.gate_bar(3.48, 2.14, 0.22, 0.28, g, color=M["blue"])
    c.text(3.58, 2.56, r"$z\,[S]$", fs=4.5, color=M["blue_d"], ha="left")
    c.arrow((3.34, 2.39), (3.48, 2.35), color=M["ink"], lw=0.5, mutation=4.0)

    wup = np.random.default_rng(7).uniform(0.05, 1.0, size=(12, 4))
    c.matrix(3.82, 2.10, 0.34, 0.44, 12, 4, values=wup, cmap="Greens", vmin=0, vmax=1, lw=0.025, gap=0.02)
    c.text(3.99, 2.01, r"$W_\uparrow$", fs=4.5, color=M["green_d"], ha="center")
    c.arrow((3.70, 2.30), (3.82, 2.30), color=M["ink"], lw=0.5, mutation=4.0)
    c.vector(4.36, 1.90, 4, w=0.038, h=0.038, gap=0.008, color=M["green"], label=None)
    c.text(4.28, 1.80, r"$c\,[d_{\mathrm{out}}]$", fs=4.4, color=M["green_d"], ha="left")
    c.arrow((3.99, 2.10), (3.99, 2.06), color=M["ink"], lw=0.5, mutation=4.0)

    c.text(4.70, 2.62, r"$g=\pi A_{\mathrm{owner}}$", fs=4.7, color=M["muted"], ha="left")
    c.text(4.70, 2.44, r"$u=\phi(W_\downarrow h+b)$", fs=4.7, color=M["muted"], ha="left")
    c.text(4.70, 2.26, r"$z=u\odot g$", fs=4.7, color=M["muted"], ha="left")
    c.text(4.70, 2.08, r"$c=W_\uparrow z$", fs=4.7, color=M["muted"], ha="left")

    # ================================================================ C. residual/readout
    c.lane(0.06, 0.06, 7.04, 1.32, "Residual + readout", accent=M["green"], fill=M["green_l"], fs=7.2)

    c.vector(0.16, 0.48, 6, w=0.038, h=0.038, gap=0.008, color=M["blue"], label=None)
    c.text(0.10, 0.60, r"$h$", fs=5.4, weight="bold", color=M["blue_d"], ha="right")
    c.vector(0.16, 0.84, 4, w=0.038, h=0.038, gap=0.008, color=M["green"], label=None)
    c.text(0.10, 0.92, r"$c$", fs=5.2, weight="bold", color=M["green_d"], ha="right")
    c.ax.add_patch(Circle((0.58, 0.86), 0.09, facecolor=M["white"], edgecolor=M["ink"], lw=0.55, zorder=10))
    c.text(0.58, 0.86, r"$+$", fs=6.0, zorder=11)
    c.arrow((0.30, 0.87), (0.49, 0.87), color=M["blue"], lw=0.5, mutation=4.0)
    c.arrow((0.30, 0.84), (0.50, 0.86), color=M["green"], lw=0.5, mutation=4.0)
    c.module(0.72, 0.72, 0.40, 0.26, "norm", sub="RMS", accent=M["green"], fs=4.8, sub_fs=4.0)
    c.arrow((0.67, 0.86), (0.72, 0.86), color=M["ink"], lw=0.5, mutation=4.0)
    c.vector(1.36, 0.70, 5, w=0.038, h=0.038, gap=0.008, color=M["green"], label=None)
    c.arrow((1.12, 0.86), (1.36, 0.86), color=M["ink"], lw=0.5, mutation=4.0)
    c.text(1.70, 0.86, r"$h'$", fs=5.6, weight="bold", color=M["green_d"], ha="left")
    c.text(0.16, 0.30, r"$h'=\mathrm{norm}(h+\alpha c)$", fs=4.6, color=M["muted"], ha="left")

    c.text(1.90, 0.94, r"$f_{\mathrm{glia}}$", fs=4.7, color=M["blue_d"], ha="left")
    c.gate_bar(1.90, 0.66, 0.42, 0.18, np.array([0.5, 0.8, 0.4, 0.7, 0.6]), color=M["blue"])
    c.text(2.44, 0.94, r"$\hat{x}$", fs=5.0, color=M["green_d"], ha="left")
    c.vector(2.60, 0.62, 5, w=0.036, h=0.036, gap=0.007, color=M["green"], label=None)

    c.lane(3.10, 0.18, 2.10, 1.02, "readout", accent=M["green"], fill=M["green_l"], fs=5.6)
    c.module(3.18, 0.72, 0.90, 0.30, "fast head", sub=r"$W_{\mathrm{fast}}$", accent=M["green"], fs=4.2, sub_fs=3.6)
    c.module(3.18, 0.38, 0.90, 0.30, "memory", sub=r"$G,M$ ridge", accent=M["green"], fs=4.2, sub_fs=3.6)
    c.arrow((2.32, 0.84), (3.18, 0.89), color=M["blue"], lw=0.5, mutation=4.2)
    c.arrow((2.94, 0.66), (3.18, 0.57), color=M["green"], lw=0.5, mutation=4.2)
    c.arrow((4.08, 0.86), (4.50, 0.86), color=M["ink"], lw=0.5, mutation=4.2)
    c.text(4.64, 0.86, r"$y$", fs=5.8, weight="bold", ha="left")
    c.text(4.98, 0.95, "fast head: training", fs=4.4, color=M["muted"], ha="left")
    c.text(4.98, 0.78, "memory: sleep phase", fs=4.4, color=M["muted"], ha="left")

    return c


def main(out_dir: Path) -> None:
    c = build()
    c.save([out_dir / "fig3_forward_pipeline.pdf", out_dir / "fig3_forward_pipeline.svg", out_dir / "fig3_forward_pipeline.png"])
    c.close()


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[2] / "docs" / "figures")
