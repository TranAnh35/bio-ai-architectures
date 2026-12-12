"""Fig. 4 -- Learning system: metabolic control, structural plasticity, optimizer, closed loop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.patches import Circle

try:
    from .method import M, MCanvas
except ImportError:  # pragma: no cover
    from method import M, MCanvas

W, H = 7.16, 4.58


def build() -> MCanvas:
    c = MCanvas(W, H)

    # ================================================================ (a) metabolic
    c.lane(0.06, 2.40, 3.44, 2.08, "Metabolic gate", sub=r"$E_m$ budget, Ca$^{2+}$, $\gamma_m$", accent=M["orange"], fill=M["orange_l"], fs=7.2)

    c.gate_bar(0.20, 3.66, 0.34, 0.30, np.array([0.6, 0.9, 0.4, 0.7]), color=M["blue"])
    c.text(0.20, 3.55, r"$\bar\pi_m$", fs=4.8, color=M["blue_d"], ha="left")
    c.module(0.62, 3.56, 0.72, 0.28, "Ca", sub=r"$\tau_a$", accent=M["orange"], fs=5.0, sub_fs=4.0)
    c.module(1.42, 3.56, 0.72, 0.28, "$E_m$", sub="budget", accent=M["orange"], fs=5.0, sub_fs=4.0)
    c.module(2.22, 3.56, 0.70, 0.28, r"$\gamma_m$", sub="gate", accent=M["red"], fs=5.0, sub_fs=4.0)
    c.icon_lock(3.12, 3.70, 0.15, M["red"])
    for x0, x1 in [(0.54, 0.62), (1.34, 1.42), (2.14, 2.22), (2.92, 3.04)]:
        c.arrow((x0, 3.70), (x1, 3.70), color=M["ink"], lw=0.55, mutation=4.2)

    c.module(1.38, 2.98, 0.78, 0.26, "shift", sub="loss ratio", accent=M["purple"], fs=4.8, sub_fs=3.9)
    c.module(2.24, 2.98, 0.72, 0.26, "LC-NE", sub="LRU reset", accent=M["red"], fs=4.8, sub_fs=3.9)
    c.arrow((1.77, 3.24), (1.77, 3.56), color=M["purple"], lw=0.5, ls=(0, (1.6, 1.0)), mutation=4.2)
    c.arrow((2.60, 3.24), (2.60, 3.56), color=M["red"], lw=0.5, ls=(0, (1.6, 1.0)), mutation=4.2)

    c.text(0.20, 2.65, r"$\gamma_m=\mathrm{clip}((E_m-0.05)/0.50,0,1)$", fs=4.8, color=M["ink"], ha="left")
    c.text(0.20, 2.49, r"$\gamma_m=0$: freeze; $\gamma_m=1$: plastic", fs=4.5, color=M["muted"], ha="left")

    # ================================================================ (b) structural
    c.lane(3.58, 2.40, 3.52, 2.08, "Structural plasticity", sub=r"$A_{\mathrm{owner}}$, grow and prune", accent=M["purple"], fill=M["purple_l"], fs=7.2)

    aval = np.zeros((4, 12))
    for m in range(4):
        aval[m, m * 3 : (m + 1) * 3] = 1.0
    c.matrix(3.74, 3.34, 0.58, 0.62, 4, 12, values=aval, cmap="Purples", vmin=0, vmax=1, lw=0.03, gap=0.04)
    c.text(4.03, 3.24, r"$A_{\mathrm{owner}}$", fs=4.8, color=M["purple_d"], ha="center")
    rm = np.array([3.0, 3.0, 3.0, 3.0])
    c.gate_bar(4.50, 3.38, 0.24, 0.38, rm, color=M["purple"])
    c.text(4.62, 3.28, r"$r_m$", fs=4.6, color=M["purple_d"], ha="left")
    c.arrow((4.38, 3.62), (4.50, 3.62), color=M["ink"], lw=0.5, mutation=4.2)

    # pool strip
    for s in range(12):
        col = [M["blue"], M["orange"], M["purple"]][min(2, s // 4)] if s < 10 else M["gray"]
        c.ax.add_patch(
            Rectangle(
                (4.88 + s * 0.15, 3.52), 0.13, 0.18, facecolor=col, edgecolor=M["white"], lw=0.25, zorder=8
            )
        )
    c.text(5.75, 3.38, r"$S$ spines", fs=4.5, color=M["muted"], ha="center")
    c.text(5.80, 3.76, r"$\sum_m r_m+r_{\mathrm{free}}=S$", fs=4.5, color=M["muted"], ha="center")

    c.module(3.74, 2.66, 0.90, 0.28, "grow", sub="free + demand", accent=M["green"], fs=4.8, sub_fs=3.8)
    c.module(4.78, 2.66, 0.90, 0.28, "prune", sub="age > 12", accent=M["red"], fs=4.8, sub_fs=3.8)
    c.module(5.86, 2.66, 0.90, 0.28, "zero-init", sub=r"$W_\uparrow=0$", accent=M["blue"], fs=4.8, sub_fs=3.8)
    c.arrow((4.20, 2.94), (4.20, 3.20), color=M["green"], lw=0.5, mutation=4.2)
    c.arrow((5.24, 2.94), (5.24, 3.20), color=M["red"], lw=0.5, mutation=4.2)

    # ================================================================ (c) optimizer
    c.lane(0.06, 0.08, 3.44, 2.10, "Local-clock optimizer", sub=r"$\theta$, $\theta_a$, $\theta_p$ cascade", accent=M["blue"], fill=M["blue_l"], fs=7.0)

    c.icon_clock(0.32, 1.56, 0.13, M["blue"])
    c.text(0.50, 1.65, "per-spine age", fs=4.8, color=M["muted"], ha="left")
    c.text(0.50, 1.50, r"$\beta^{\mathrm{age}}$", fs=4.8, color=M["muted"], ha="left")

    for x, lab, col in [(0.30, r"$\theta$", M["blue"]), (1.20, r"$\theta_a$", M["purple"]), (2.10, r"$\theta_p$", M["orange"])]:
        c.ax.add_patch(Circle((x + 0.18, 1.10), 0.16, facecolor=M["white"], edgecolor=col, lw=0.7, zorder=10))
        c.text(x + 0.18, 1.10, lab, fs=6.2, color=col, zorder=11)
        c.text(x + 0.18, 0.88, "cascade", fs=4.3, color=M["muted"])
    c.arrow((0.64, 1.10), (1.02, 1.10), color=M["purple"], lw=0.55, mutation=4.2)
    c.arrow((1.54, 1.10), (1.92, 1.10), color=M["orange"], lw=0.55, mutation=4.2)
    c.icon_lock(3.02, 1.10, 0.15, M["red"])
    c.text(2.82, 1.32, r"$\gamma=0$", fs=4.6, color=M["red"], ha="right")
    c.text(3.02, 0.86, "bit-exact freeze", fs=4.4, color=M["muted"], ha="center")

    c.text(0.20, 0.58, r"$\theta\leftarrow\theta-\eta\,\hat m/(\sqrt{\hat v}+\epsilon)$", fs=4.6, color=M["muted"], ha="left")
    c.text(0.20, 0.42, r"$\mathrm{reset}\Rightarrow$ clear $m,v,\theta_a,\theta_p$", fs=4.5, color=M["muted"], ha="left")

    # ================================================================ (d) closed loop
    c.lane(3.58, 0.08, 3.52, 2.10, "Closed loop", sub="fast, slow, structural", accent=M["green"], fill=M["green_l"], fs=7.2)

    c.module(4.10, 1.58, 0.90, 0.28, "fast step", sub=r"$\gamma$-gated grad", accent=M["blue"], fs=4.8, sub_fs=3.8)
    c.module(5.30, 1.28, 0.92, 0.28, "shift", sub="loss ratio", accent=M["purple"], fs=4.8, sub_fs=3.8)
    c.module(5.22, 0.56, 1.00, 0.28, "consolidate", sub="E, LC-NE, spines", accent=M["orange"], fs=4.8, sub_fs=3.8)
    c.module(3.94, 0.50, 0.86, 0.28, "sleep", sub=r"$G,M$ ridge", accent=M["green"], fs=4.8, sub_fs=3.8)
    c.arrow((5.00, 1.66), (5.30, 1.52), color=M["blue"], lw=0.55, mutation=4.2)
    c.arrow((5.62, 1.28), (5.62, 0.84), color=M["purple"], lw=0.55, mutation=4.2)
    c.arrow((5.22, 0.70), (4.80, 0.64), color=M["orange"], lw=0.55, mutation=4.2)
    c.arrow((4.36, 0.78), (4.55, 1.58), color=M["green"], lw=0.55, mutation=4.2)
    c.text(4.76, 1.05, "no task ID", fs=4.4, color=M["muted"], style="italic", ha="center")
    c.text(4.76, 0.92, "no replay", fs=4.4, color=M["muted"], style="italic", ha="center")

    return c


def main(out_dir: Path) -> None:
    c = build()
    c.save([out_dir / "fig4_learning_system.pdf", out_dir / "fig4_learning_system.svg", out_dir / "fig4_learning_system.png"])
    c.close()


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[2] / "docs" / "figures")
