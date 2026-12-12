"""Methodology-diagram toolkit for the Deep-MGDAN figure suite.

Visual language (inspired by component-style methodology figures):
* pastel panel lanes with a short title, white module cards, vector icons;
* visible neuron / spine / astrocyte glyphs instead of abstract blocks only;
* Arial/Helvetica labels + STIX-Sans math, IEEE double-column width;
* the same vector PDF / SVG / 600-dpi PNG export as the rest of the suite.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Polygon, Rectangle, Wedge

try:  # package or direct import
    from .ieee import Canvas, C as BASE
except ImportError:  # pragma: no cover
    from ieee import Canvas, C as BASE


# --------------------------------------------------------------------------- palette
M = {
    "ink": "#1F2937",
    "muted": "#5B6472",
    "faint": "#95A0AE",
    "grid": "#D5DBE3",
    "white": "#FFFFFF",
    # blue (neural / routing)
    "blue": "#2F6DB3",
    "blue_d": "#1F4F86",
    "blue_l": "#E8F1FA",
    "blue_m": "#C9DDF1",
    # orange (astrocyte / metabolic)
    "orange": "#D9772B",
    "orange_d": "#A65316",
    "orange_l": "#FDF0E4",
    "orange_m": "#F6D5B8",
    # green (readout / memory)
    "green": "#2E8B57",
    "green_d": "#1E6140",
    "green_l": "#E6F3EC",
    "green_m": "#C8E6D5",
    # purple (optimizer / structure)
    "purple": "#6B4C9A",
    "purple_d": "#4A3170",
    "purple_l": "#EEE8F7",
    "purple_m": "#D8CCEB",
    # red (freeze / prune / alert)
    "red": "#B6403F",
    "red_l": "#F8E5E4",
    # neutral
    "gray": "#6B7280",
    "gray_l": "#F1F3F5",
    "gray_m": "#DCE1E7",
    # yellow
    "yellow": "#B58B1E",
    "yellow_l": "#FBF3D9",
}


def use_method_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
            "font.size": 7.2,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "pdf.compression": 9,
            "svg.fonttype": "none",
            "lines.solid_capstyle": "round",
            "savefig.transparent": False,
        }
    )


class MCanvas(Canvas):
    """Canvas with methodology-diagram primitives (lanes, icons, neuron rows)."""

    def __init__(self, width: float, height: float, dpi: int = 600) -> None:
        use_method_style()
        super().__init__(width, height, dpi=dpi)

    # ------------------------------------------------------------------ containers
    def lane(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str | None = None,
        *,
        accent: str = M["blue"],
        fill: str = M["blue_l"],
        sub: str | None = None,
        fs: float = 7.6,
        sub_fs: float = 5.9,
        lw: float = 0.7,
        round_size: float = 0.07,
        zorder: float = 1,
    ) -> None:
        self.box(x, y, w, h, fc=fill, ec=accent, lw=lw, rounding=round_size, zorder=zorder)
        if title:
            self.text(x + 0.10, y + h - 0.12, title, fs=fs, weight="bold", color=accent, ha="left", zorder=zorder + 2)
        if sub:
            self.text(x + 0.10, y + h - 0.28, sub, fs=sub_fs, color=M["muted"], ha="left", zorder=zorder + 2)

    def module(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        sub: str | None = None,
        *,
        accent: str = M["blue"],
        fill: str = M["white"],
        fs: float = 6.5,
        sub_fs: float = 5.3,
        icon: str | None = None,
        lw: float = 0.6,
        zorder: float = 4,
    ) -> None:
        self.box(x, y, w, h, fc=fill, ec=accent, lw=lw, rounding=0.035, zorder=zorder)
        tx = x + 0.07
        if icon == "neuron":
            self.icon_neuron(x + 0.16, y + h / 2, min(0.09, h / 2 - 0.04), accent, zorder=zorder + 2)
            tx = x + 0.30
        elif icon == "spine":
            self.icon_spine(x + 0.16, y + h / 2, min(0.12, h / 2), accent, zorder=zorder + 2)
            tx = x + 0.30
        elif icon == "astro":
            self.icon_astro(x + 0.16, y + h / 2, min(0.11, h / 2 - 0.02), accent, zorder=zorder + 2)
            tx = x + 0.30
        elif icon == "db":
            self.icon_db(x + 0.10, y + h / 2 - 0.05, 0.10, 0.14, accent, zorder=zorder + 2)
            tx = x + 0.28
        elif icon == "clock":
            self.icon_clock(x + 0.16, y + h / 2, min(0.08, h / 2 - 0.04), accent, zorder=zorder + 2)
            tx = x + 0.30
        if sub is None:
            self.text(tx, y + h / 2, title, fs=fs, weight="bold", color=accent, ha="left", va="center", zorder=zorder + 2)
        else:
            self.text(tx, y + h - 0.09, title, fs=fs, weight="bold", color=accent, ha="left", va="top", zorder=zorder + 2)
            self.text(tx, y + 0.055, sub, fs=sub_fs, color=M["muted"], ha="left", va="bottom", zorder=zorder + 2)

    def badge(self, x: float, y: float, label: str, *, color: str = M["blue"], r: float = 0.10, fs: float = 6.4) -> None:
        self.ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor="none", zorder=20))
        self.text(x, y, label, fs=fs, color=M["white"], weight="bold", zorder=21)

    # ------------------------------------------------------------------ icons
    def icon_neuron(self, x: float, y: float, r: float, color: str, *, zorder: float = 12) -> None:
        self.ax.add_patch(Circle((x, y), r, facecolor=M["white"], edgecolor=color, lw=0.7, zorder=zorder))
        for dx, dy in ((-1.0, 0.45), (-1.0, -0.45), (0.2, -1.0)):
            self.ax.plot(
                [x + dx * r * 0.85, x + dx * r * 2.0],
                [y + dy * r * 0.85, y + dy * r * 1.9],
                color=color,
                lw=0.55,
                zorder=zorder,
                solid_capstyle="round",
            )
        self.ax.plot([x + r, x + 2.2 * r], [y, y], color=color, lw=0.55, zorder=zorder, solid_capstyle="round")

    def icon_spine(self, x: float, y: float, s: float, color: str, *, zorder: float = 12) -> None:
        # mushroom spine: thin neck + round head
        self.ax.plot([x, x], [y - s, y - 0.15 * s], color=color, lw=0.7, zorder=zorder)
        self.ax.add_patch(Circle((x, y + 0.35 * s), 0.55 * s, facecolor=M["white"], edgecolor=color, lw=0.7, zorder=zorder))

    def icon_astro(self, x: float, y: float, r: float, color: str, *, zorder: float = 12) -> None:
        angles = np.deg2rad(np.arange(0, 360, 45) + 12)
        pts = [(x + 0.55 * r * np.cos(a), y + 0.55 * r * np.sin(a)) for a in angles]
        self.ax.add_patch(
            Polygon(pts, closed=True, facecolor=M["white"], edgecolor=color, lw=0.65, zorder=zorder, joinstyle="round")
        )
        for a in angles[1::2]:
            self.ax.plot(
                [x + 0.5 * r * np.cos(a), x + 1.2 * r * np.cos(a)],
                [y + 0.5 * r * np.sin(a), y + 1.2 * r * np.sin(a)],
                color=color,
                lw=0.55,
                zorder=zorder,
                solid_capstyle="round",
            )

    def icon_db(self, x: float, y: float, w: float, h: float, color: str, *, zorder: float = 12) -> None:
        self.ax.add_patch(Rectangle((x, y), w, h * 0.65, facecolor=M["white"], edgecolor=color, lw=0.6, zorder=zorder))
        self.ax.add_patch(Ellipse((x + w / 2, y + h * 0.65), w, h * 0.35, facecolor=M["white"], edgecolor=color, lw=0.6, zorder=zorder))
        self.ax.add_patch(Ellipse((x + w / 2, y), w, h * 0.35, facecolor=M["white"], edgecolor=color, lw=0.6, zorder=zorder))
        self.ax.plot([x, x], [y, y + h * 0.65], color=color, lw=0.6, zorder=zorder)
        self.ax.plot([x + w, x + w], [y, y + h * 0.65], color=color, lw=0.6, zorder=zorder)

    def icon_clock(self, x: float, y: float, r: float, color: str, *, zorder: float = 12) -> None:
        self.ax.add_patch(Circle((x, y), r, facecolor=M["white"], edgecolor=color, lw=0.65, zorder=zorder))
        self.ax.plot([x, x], [y, y + 0.62 * r], color=color, lw=0.6, zorder=zorder)
        self.ax.plot([x, x + 0.48 * r], [y, y - 0.1 * r], color=color, lw=0.6, zorder=zorder)

    def icon_lock(self, x: float, y: float, s: float, color: str, *, zorder: float = 12) -> None:
        self.ax.add_patch(Rectangle((x - 0.45 * s, y - 0.5 * s), 0.9 * s, 0.7 * s, facecolor=M["white"], edgecolor=color, lw=0.6, zorder=zorder))
        self.ax.add_patch(Wedge((x, y + 0.15 * s), 0.34 * s, 0, 180, width=0.12 * s, facecolor="none", edgecolor=color, lw=0.6, zorder=zorder))

    def icon_layers(self, x: float, y: float, w: float, h: float, color: str, *, zorder: float = 12) -> None:
        for k in range(3):
            self.ax.add_patch(
                Rectangle((x + k * 0.05, y + k * 0.05), w, h, facecolor=M["white"], edgecolor=color, lw=0.55, zorder=zorder + k)
            )

    # ------------------------------------------------------------------ data glyphs
    def vector(
        self,
        x: float,
        y: float,
        n: int,
        *,
        w: float = 0.045,
        h: float = 0.045,
        gap: float = 0.012,
        color: str = M["blue"],
        vertical: bool = True,
        highlight: set[int] | None = None,
        label: str | None = None,
        label_fs: float = 5.4,
        zorder: float = 8,
    ) -> float:
        """Draw a small vector of n cells; returns the total length."""
        length = n * (h if vertical else w) + (n - 1) * gap
        for i in range(n):
            xx = x if vertical else x + i * (w + gap)
            yy = y + (n - 1 - i) * (h + gap) if vertical else y
            on = highlight is None or i in highlight
            self.ax.add_patch(
                Rectangle(
                    (xx, yy),
                    w,
                    h,
                    facecolor=color if on else M["gray_m"],
                    edgecolor=M["white"],
                    lw=0.25,
                    zorder=zorder,
                )
            )
        if label:
            if vertical:
                self.text(x - 0.04, y + length / 2, label, fs=label_fs, color=color, ha="right", va="center")
            else:
                self.text(x + length / 2, y - 0.07, label, fs=label_fs, color=color, ha="center", va="top")
        return length

    def neuron_row(
        self,
        x: float,
        y: float,
        w: float,
        n: int,
        *,
        r: float = 0.075,
        selected: list[bool] | None = None,
        color: str = M["blue"],
        gate: np.ndarray | None = None,
        zorder: float = 12,
    ) -> list[float]:
        """A row of spine neurons with input/output stubs and optional gate bars."""
        cx = [x + (i + 0.5) * w / n for i in range(n)]
        for i, xx in enumerate(cx):
            on = True if selected is None else selected[i]
            col = color if on else M["gray"]
            self.icon_spine(xx, y, r, col, zorder=zorder)
            self.ax.plot([x - 0.04, xx], [y - 0.05, y - 0.05], color=col if on else M["grid"], lw=0.45, zorder=zorder - 1)
        if gate is not None:
            bw = w / n * 0.55
            for i, xx in enumerate(cx):
                self.ax.add_patch(
                    Rectangle((xx - bw / 2, y - 0.16), bw, 0.045 * float(gate[i]), facecolor=color, edgecolor="none", zorder=zorder)
                )
        return cx

    def gate_bar(self, x: float, y: float, w: float, h: float, values: np.ndarray, *, color: str = M["blue"], zorder: float = 10) -> None:
        n = len(values)
        vm = max(1e-9, float(np.max(values)))
        bw = w / n
        for i, v in enumerate(values):
            self.ax.add_patch(
                Rectangle((x + i * bw + 0.012, y), bw - 0.024, h * float(v) / vm, facecolor=color, edgecolor="none", zorder=zorder)
            )
        self.ax.plot([x, x + w], [y, y], color=M["ink"], lw=0.4, zorder=zorder + 1)

    def zoom_lines(self, x0: float, y0: float, x1: float, y1: float, *, color: str = M["faint"]) -> None:
        self.ax.plot([x0, x1], [y0, y1], color=color, lw=0.5, ls=(0, (2.0, 1.6)), zorder=2)

    def label_box(self, x: float, y: float, s: str, *, color: str = M["blue"], fill: str = M["white"], fs: float = 5.8, pad: float = 0.03) -> None:
        self.text(
            x,
            y,
            s,
            fs=fs,
            color=color,
            zorder=30,
            bbox=dict(boxstyle=f"round,pad={pad},rounding_size=0.02", facecolor=fill, edgecolor=color, linewidth=0.45),
        )
