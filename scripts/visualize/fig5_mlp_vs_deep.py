"""Fig. 5 -- Neuron-level comparison: MLP baseline vs Tripartite-MGDAN block, plus drop-in strip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.patches import Circle

try:
    from .method import M, MCanvas
except ImportError:  # pragma: no cover
    from method import M, MCanvas

W, H = 7.16, 4.45


def _neuron(c: MCanvas, x: float, y: float, color: str, r: float = 0.075, spine: bool = False) -> None:
    if spine:
        c.icon_spine(x, y, r, color)
    else:
        c.ax.add_patch(Circle((x, y), r, facecolor=M["white"], edgecolor=color, lw=0.55, zorder=10))
        c.ax.plot([x, x], [y - r, y - 1.8 * r], color=color, lw=0.45, zorder=9)


def build() -> MCanvas:
    c = MCanvas(W, H)

    # ================================================================ MLP baseline
    c.lane(0.06, 0.95, 3.38, 3.42, "MLP baseline", sub="dense: one hyperplane per neuron", accent=M["blue"], fill=M["blue_l"], fs=7.4)

    inp = np.linspace(2.20, 3.55, 5)
    hid = np.linspace(2.10, 3.65, 6)
    out = np.linspace(2.35, 3.40, 4)
    x_in, x_hid, x_out = 0.30, 1.40, 2.55
    for yy in inp:
        _neuron(c, x_in, yy, M["blue"])
        for hh in hid:
            c.ax.plot([x_in + 0.075, x_hid - 0.075], [yy, hh], color=M["blue"], lw=0.22, alpha=0.35, zorder=3)
    for hh in hid:
        _neuron(c, x_hid, hh, M["blue"])
        for oo in out:
            c.ax.plot([x_hid + 0.075, x_out - 0.075], [hh, oo], color=M["blue"], lw=0.22, alpha=0.35, zorder=3)
    for oo in out:
        _neuron(c, x_out, oo, M["green"])

    c.text(x_in, 3.80, "input", fs=5.2, color=M["blue_d"], ha="center")
    c.text(x_hid, 3.90, "hidden", fs=5.2, color=M["blue_d"], ha="center")
    c.text(x_out, 3.62, "logits", fs=5.2, color=M["green_d"], ha="center")
    c.text(x_in, 1.95, r"$x$", fs=6.0, weight="bold", color=M["blue_d"])
    c.text(x_out, 2.18, r"$y$", fs=6.0, weight="bold", color=M["green_d"])

    c.text(0.20, 1.60, r"$y=\phi(W_2\,\phi(W_1x))$", fs=4.9, color=M["ink"], ha="left")
    c.text(0.20, 1.40, "dense edges: every weight updates", fs=4.6, color=M["muted"], ha="left")
    c.text(0.20, 1.24, "no router, no spine, no astrocyte", fs=4.6, color=M["muted"], ha="left")

    # ================================================================ Tripartite-MGDAN block
    c.lane(3.52, 0.95, 3.58, 3.42, "Tripartite-MGDAN block", sub="sparse: territory router + spine neurons", accent=M["orange"], fill=M["orange_l"], fs=7.2)

    c.vector(3.64, 2.42, 8, w=0.036, h=0.036, gap=0.008, color=M["blue"], label=None)
    c.text(3.64, 2.90, r"$h$", fs=5.6, weight="bold", color=M["blue_d"], ha="left")
    c.line([(3.82, 1.69), (3.82, 3.55)], color=M["blue"], lw=0.55)
    c.line([(3.82, 2.60), (3.96, 2.60)], color=M["blue"], lw=0.55)

    rows = [(3.55, M["blue"], True, r"$\pi_1=0.62$"), (2.62, M["gray"], False, r"$\pi_2=0$"), (1.69, M["purple"], True, r"$\pi_3=0.38$")]
    for idx, (yy, col, on, pi_s) in enumerate(rows, start=1):
        c.box(3.96, yy - 0.28, 1.82, 0.56, fc=M["white"] if on else M["gray_l"], ec=col, lw=0.5, rounding=0.03)
        c.text(4.04, yy + 0.22, f"T{idx}", fs=4.8, weight="bold", color=col, ha="left")
        c.text(5.62, yy + 0.22, pi_s, fs=4.4, color=col, ha="right")
        c.line([(3.82, yy), (3.96, yy)], color=col if on else M["grid"], lw=0.5)
        for s in range(4):
            xx = 4.10 + s * 0.36
            _neuron(c, xx, yy, col if on else M["gray"], r=0.055, spine=True)
            c.line([(xx + 0.055, yy), (5.78, yy)], color=col if on else M["grid"], lw=0.25 if on else 0.3, ls="-" if on else (0, (1.4, 1.2)))
        c.gate_bar(4.02, yy - 0.22, 1.20, 0.08, np.array([0.55, 0.45, 0.60, 0.35]) * (1 if on else 0), color=col if on else M["grid"])

    c.line([(5.85, 1.69), (5.85, 3.55)], color=M["ink"], lw=0.65)
    for yy in [3.55, 2.62, 1.69]:
        c.line([(5.78, yy), (5.85, yy)], color=M["ink"], lw=0.55)

    # soma
    c.ax.add_patch(Circle((6.02, 2.60), 0.13, facecolor=M["blue_l"], edgecolor=M["blue"], lw=0.65, zorder=10))
    c.text(6.02, 2.60, r"$\Sigma$", fs=6.6, color=M["blue_d"], zorder=11)
    c.arrow((5.85, 2.60), (5.89, 2.60), color=M["ink"], lw=0.55, mutation=4.2)
    c.module(6.20, 2.48, 0.42, 0.24, "norm", accent=M["green"], fs=4.6)
    c.arrow((6.15, 2.60), (6.20, 2.60), color=M["ink"], lw=0.5, mutation=4.0)
    c.text(6.72, 2.60, r"$h'$", fs=5.4, weight="bold", color=M["green_d"], ha="left")

    c.box(4.02, 1.02, 1.82, 0.38, fc=M["orange_l"], ec=M["orange"], lw=0.5, rounding=0.03)
    c.icon_astro(4.18, 1.21, 0.10, M["orange"])
    c.text(4.32, 1.21, r"$E_m,\gamma_m$: gate gradients", fs=4.2, color=M["orange_d"], ha="left")
    c.arrow((5.00, 1.40), (5.00, 1.42), color=M["orange"], lw=0.5, ls=(0, (1.6, 1.0)), mutation=4.0)



    # ================================================================ drop-in strip
    c.lane(0.06, 0.08, 7.04, 0.76, "Drop-in: the same spine module", accent=M["gray"], fill=M["gray_l"], fs=5.8)

    specs = [("MLP", 0.32), ("Transformer", 2.52), ("ResNet1D", 4.92)]
    for name, x in specs:
        c.box(x, 0.28, 0.95, 0.28, fc=M["white"], ec=M["blue"], lw=0.45, rounding=0.03)
        c.text(x + 0.475, 0.42, name, fs=4.6, color=M["blue_d"])
        c.box(x + 1.05, 0.27, 0.30, 0.30, fc=M["orange_l"], ec=M["orange"], lw=0.45, rounding=0.03)
        c.text(x + 1.20, 0.42, r"$S$", fs=5.2, weight="bold", color=M["orange_d"])
        c.arrow((x + 0.95, 0.42), (x + 1.05, 0.42), color=M["ink"], lw=0.45, mutation=3.8)
    c.text(6.45, 0.42, r"$\pi,\gamma,A_{\mathrm{owner}}$", fs=4.3, color=M["muted"], ha="left")

    return c


def main(out_dir: Path) -> None:
    c = build()
    c.save([out_dir / "fig5_mlp_vs_deep.pdf", out_dir / "fig5_mlp_vs_deep.svg", out_dir / "fig5_mlp_vs_deep.png"])
    c.close()


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[2] / "docs" / "figures")
