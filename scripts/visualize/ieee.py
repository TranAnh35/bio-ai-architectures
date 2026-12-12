"""IEEE-style vector drawing toolkit for the MGDAN / Deep-MGDAN figure suite.

Design rules enforced here
--------------------------
* Exact IEEE column geometry: 3.5 in (single) or 7.16 in (double column).
* Times New Roman text + STIX math, 6.2--8 pt, embedded TrueType in PDF.
* No in-figure titles, no paragraphs: only symbols, short labels and tensor shapes.
* Flat vector primitives (rounded boxes, arrows, matrices, bar glyphs), 0.6--0.9 pt strokes.
* Colour-blind-safe palette that also survives greyscale printing (lightness + line style).

Every figure module imports :class:`Canvas` and the semantic palette ``C`` from here so the
whole suite is visually identical.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
import datetime as _dt

# Keep matplotlib's cache out of the (possibly read-only) user profile.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mgdan_mpl_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MplPath
import numpy as np

# ----------------------------------------------------------------------------- palette
C = {
    "ink": "#1B1B1B",
    "muted": "#5F5F5F",
    "faint": "#9A9A9A",
    "grid": "#CFCFCF",
    "paper": "#FFFFFF",
    # neural trunk / dendrite
    "neural": "#0072B2",
    "neural_d": "#005A8C",
    "neural_fill": "#E9F2F8",
    # dendritic spine pool
    "spine": "#2E86AB",
    "spine_fill": "#E6F0F5",
    # astrocyte / glia
    "astro": "#E69F00",
    "astro_d": "#A87200",
    "astro_fill": "#FCF1DA",
    # metabolic / plasticity gate
    "metab": "#D55E00",
    "metab_d": "#A34700",
    "metab_fill": "#FAE8DE",
    # routing / keys
    "route": "#6B3FA0",
    "route_d": "#4E2C77",
    "route_fill": "#EFE8F6",
    # associative readout / memory
    "read": "#009E73",
    "read_d": "#007355",
    "read_fill": "#E2F3EE",
    # structure / pruning
    "struct": "#8A6D3B",
    "struct_fill": "#F1EADB",
    # neutral
    "gray": "#6D6D6D",
    "gray_fill": "#F1F1F1",
    "white": "#FFFFFF",
}

FONT_STACK = ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"]


def use_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": FONT_STACK,
            "mathtext.fontset": "stix",
            "mathtext.default": "regular",
            "font.size": 7.0,
            "axes.linewidth": 0.6,
            "axes.edgecolor": C["ink"],
            "text.color": C["ink"],
            "xtick.color": C["ink"],
            "ytick.color": C["ink"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "pdf.compression": 9,
            "svg.fonttype": "none",
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "butt",
            "savefig.transparent": True,
        }
    )


use_ieee_style()


def _pt(fs: float) -> float:
    """Font size in points, clamped to a legible IEEE range."""
    return float(np.clip(fs, 4.4, 9.0))


class Canvas:
    """Inch-coordinate canvas: 1 data unit == 1 inch, origin at bottom-left."""

    def __init__(self, width: float, height: float, dpi: int = 600) -> None:
        self.w = float(width)
        self.h = float(height)
        self.dpi = dpi
        self.fig = plt.figure(figsize=(self.w, self.h), dpi=110)
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0])
        self.ax.set_xlim(0.0, self.w)
        self.ax.set_ylim(0.0, self.h)
        self.ax.set_aspect("equal")
        self.ax.axis("off")

    # ------------------------------------------------------------------ text
    def text(
        self,
        x: float,
        y: float,
        s: str,
        *,
        fs: float = 7.0,
        color: str | None = None,
        ha: str = "center",
        va: str = "center",
        weight: str = "normal",
        style: str = "normal",
        rotation: float = 0.0,
        zorder: float = 20,
        bbox: dict | None = None,
        linespacing: float = 1.18,
    ):
        return self.ax.text(
            x,
            y,
            s,
            fontsize=_pt(fs),
            color=color or C["ink"],
            ha=ha,
            va=va,
            fontweight=weight,
            fontstyle=style,
            rotation=rotation,
            zorder=zorder,
            bbox=bbox,
            linespacing=linespacing,
        )

    def tag(
        self,
        x: float,
        y: float,
        s: str,
        *,
        fs: float = 6.4,
        fc: str | None = None,
        ec: str | None = None,
        color: str | None = None,
        pad: float = 1.6,
        weight: str = "normal",
        zorder: float = 30,
    ):
        """Small floating label with a white halo (sits on arrows / boundaries)."""
        return self.text(
            x,
            y,
            s,
            fs=fs,
            color=color or C["ink"],
            weight=weight,
            zorder=zorder,
            bbox=dict(
                boxstyle=f"round,pad={pad / 72.0},rounding_size=0.03",
                facecolor=fc or C["white"],
                edgecolor=ec or "none",
                linewidth=0.5,
                alpha=0.95,
            ),
        )

    # ------------------------------------------------------------------ shapes
    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fc: str | None = None,
        ec: str | None = None,
        lw: float = 0.8,
        rounding: float = 0.055,
        ls: str = "-",
        alpha: float = 1.0,
        zorder: float = 3,
        shadow: bool = False,
    ) -> FancyBboxPatch:
        if shadow:
            self.ax.add_patch(
                FancyBboxPatch(
                    (x + 0.012, y - 0.012),
                    w,
                    h,
                    boxstyle=f"round,pad=0,rounding_size={rounding}",
                    facecolor="#000000",
                    edgecolor="none",
                    alpha=0.055,
                    zorder=zorder - 1,
                )
            )
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={rounding}",
            facecolor=fc or C["white"],
            edgecolor=ec or C["ink"],
            linewidth=lw,
            linestyle=ls,
            alpha=alpha,
            zorder=zorder,
        )
        self.ax.add_patch(patch)
        return patch

    def titled_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        sub: str | None = None,
        *,
        fc: str | None = None,
        ec: str | None = None,
        lw: float = 0.8,
        fs: float = 7.2,
        sub_fs: float = 6.3,
        title_color: str | None = None,
        align: str = "center",
        pad: float = 0.045,
        zorder: float = 4,
        shadow: bool = False,
    ):
        self.box(x, y, w, h, fc=fc, ec=ec, lw=lw, zorder=zorder, shadow=shadow)
        cy = y + h / 2.0 if sub is not None else y + h / 2.0
        if sub is None:
            self.text(
                x + w / 2.0 if align == "center" else x + pad,
                cy,
                title,
                fs=fs,
                color=title_color,
                weight="bold",
                ha="center" if align == "center" else "left",
                zorder=zorder + 2,
            )
            return
        # title sits in the upper half, subtitle under it
        ty = y + h - pad - 0.045
        self.text(
            x + w / 2.0 if align == "center" else x + pad,
            ty,
            title,
            fs=fs,
            color=title_color,
            weight="bold",
            ha="center" if align == "center" else "left",
            zorder=zorder + 2,
        )
        self.text(
            x + w / 2.0 if align == "center" else x + pad,
            y + pad + 0.01,
            sub,
            fs=sub_fs,
            color=C["muted"],
            ha="center" if align == "center" else "left",
            va="bottom",
            zorder=zorder + 2,
        )

    def accent_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        sub: str | None = None,
        *,
        accent: str | None = None,
        fc: str | None = None,
        ec: str | None = None,
        lw: float = 0.6,
        fs: float = 6.8,
        sub_fs: float = 6.2,
        zorder: float = 4,
        bar: float = 0.045,
        pad: float = 0.07,
        title_offset: float = 0.055,
    ):
        """Technical 'card': thin neutral frame + coloured left accent bar, left-aligned labels."""
        self.box(
            x,
            y,
            w,
            h,
            fc=fc or C["white"],
            ec=ec or C["gray"],
            lw=lw,
            rounding=0.025,
            zorder=zorder,
        )
        if accent is not None:
            self.ax.add_patch(
                Rectangle(
                    (x, y),
                    bar,
                    h,
                    facecolor=accent,
                    edgecolor="none",
                    zorder=zorder + 1,
                )
            )
        self.text(
            x + bar + pad,
            y + h - title_offset,
            title,
            fs=fs,
            weight="bold",
            ha="left",
            va="top",
            color=C["ink"],
            zorder=zorder + 2,
        )
        if sub is not None:
            self.text(
                x + bar + pad,
                y + h - title_offset - 0.16,
                sub,
                fs=sub_fs,
                ha="left",
                va="top",
                color=C["muted"],
                zorder=zorder + 2,
                linespacing=1.25,
            )
        return None

    def matrix(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        rows: int,
        cols: int,
        *,
        values: np.ndarray | None = None,
        cmap: str = "Oranges",
        vmin: float = 0.0,
        vmax: float = 1.0,
        ec: str | None = None,
        lw: float = 0.25,
        gap: float = 0.0,
        zorder: float = 5,
        frame: bool = True,
        frame_color: str | None = None,
        frame_lw: float = 0.6,
    ) -> None:
        """Draw a small matrix / grid; ``values`` shape (rows, cols)."""
        if values is None:
            values = np.zeros((rows, cols))
        cw, ch = w / cols, h / rows
        cm = plt.get_cmap(cmap)
        for r in range(rows):
            for c in range(cols):
                v = float(values[r, c])
                face = cm(np.clip((v - vmin) / max(1e-9, vmax - vmin), 0, 1))
                self.ax.add_patch(
                    Rectangle(
                        (x + c * cw + gap / 2, y + (rows - 1 - r) * ch + gap / 2),
                        cw - gap,
                        ch - gap,
                        facecolor=face,
                        edgecolor=ec or "none",
                        linewidth=lw,
                        zorder=zorder,
                    )
                )
        if frame:
            self.ax.add_patch(
                Rectangle(
                    (x, y),
                    w,
                    h,
                    facecolor="none",
                    edgecolor=frame_color or C["ink"],
                    linewidth=frame_lw,
                    zorder=zorder + 1,
                )
            )

    def bars(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        values: np.ndarray,
        *,
        color: str = C["metab"],
        ec: str | None = None,
        lw: float = 0.35,
        gap: float = 0.18,
        vmax: float | None = None,
        baseline: bool = True,
        zorder: float = 5,
    ) -> None:
        n = len(values)
        vm = float(vmax if vmax is not None else max(1e-9, np.max(values)))
        bw = w / max(1, n)
        for i, v in enumerate(values):
            hh = (float(v) / vm) * h
            self.ax.add_patch(
                Rectangle(
                    (x + i * bw + gap * bw / 2, y),
                    bw * (1 - gap),
                    hh,
                    facecolor=color,
                    edgecolor=ec or "none",
                    linewidth=lw,
                    zorder=zorder,
                )
            )
        if baseline:
            self.ax.plot([x, x + w], [y, y], color=C["ink"], lw=0.5, zorder=zorder + 1)

    def arrow(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        *,
        color: str | None = None,
        lw: float = 0.8,
        ls: str = "-",
        style: str = "-|>",
        rad: float = 0.0,
        shrink_a: float = 1.5,
        shrink_b: float = 1.5,
        mutation: float = 6.5,
        zorder: float = 10,
        connection: str | None = None,
        alpha: float = 1.0,
    ) -> FancyArrowPatch:
        if connection is None:
            connection = f"arc3,rad={rad}"
        p = FancyArrowPatch(
            p0,
            p1,
            arrowstyle=style,
            mutation_scale=mutation,
            linewidth=lw,
            linestyle=ls,
            color=color or C["ink"],
            shrinkA=shrink_a,
            shrinkB=shrink_b,
            connectionstyle=connection,
            zorder=zorder,
            alpha=alpha,
            capstyle="round",
            joinstyle="round",
        )
        self.ax.add_patch(p)
        return p

    def elbow(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        *,
        angle_a: float = 0.0,
        angle_b: float = 0.0,
        color: str | None = None,
        lw: float = 0.8,
        ls: str = "-",
        style: str = "-|>",
        rad: float = 0.08,
        mutation: float = 6.5,
        zorder: float = 10,
    ) -> FancyArrowPatch:
        return self.arrow(
            p0,
            p1,
            color=color,
            lw=lw,
            ls=ls,
            style=style,
            mutation=mutation,
            zorder=zorder,
            connection=f"angle,angleA={angle_a},angleB={angle_b},rad={rad}",
        )

    def line(
        self,
        pts: list[tuple[float, float]],
        *,
        color: str | None = None,
        lw: float = 0.7,
        ls: str = "-",
        zorder: float = 8,
        alpha: float = 1.0,
    ) -> None:
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, color=color or C["ink"], lw=lw, ls=ls, zorder=zorder, alpha=alpha)

    def bus(
        self,
        x0: float,
        x1: float,
        y: float,
        *,
        color: str | None = None,
        lw: float = 1.1,
        zorder: float = 6,
    ) -> None:
        self.ax.plot([x0, x1], [y, y], color=color or C["neural"], lw=lw, zorder=zorder, solid_capstyle="round")

    # ------------------------------------------------------------------ glyphs
    def astrocyte(
        self,
        x: float,
        y: float,
        r: float,
        *,
        color: str | None = None,
        fc: str | None = None,
        lw: float = 0.7,
        zorder: float = 9,
        alpha: float = 1.0,
    ) -> None:
        """Minimal star-like astrocyte glyph (no cartoon, prints in greyscale)."""
        col = color or C["astro_d"]
        fills = fc or C["astro_fill"]
        angles = np.deg2rad(np.arange(0, 360, 45) + 10)
        pts = [(x + 0.55 * r * np.cos(a), y + 0.55 * r * np.sin(a)) for a in angles]
        self.ax.add_patch(
            Polygon(
                pts,
                closed=True,
                facecolor=fills,
                edgecolor=col,
                linewidth=lw,
                zorder=zorder,
                alpha=alpha,
                joinstyle="round",
            )
        )
        for a in angles[1::2]:
            self.ax.plot(
                [x + 0.5 * r * np.cos(a), x + 1.15 * r * np.cos(a)],
                [y + 0.5 * r * np.sin(a), y + 1.15 * r * np.sin(a)],
                color=col,
                lw=lw * 0.8,
                zorder=zorder,
                solid_capstyle="round",
                alpha=alpha,
            )

    def neuron(
        self,
        x: float,
        y: float,
        r: float,
        *,
        color: str | None = None,
        fc: str | None = None,
        lw: float = 0.7,
        zorder: float = 9,
    ) -> None:
        """Soma + two dendrite strokes + axon; abstract, one-colour."""
        col = color or C["neural_d"]
        fill = fc or C["neural_fill"]
        self.ax.add_patch(Circle((x, y), r, facecolor=fill, edgecolor=col, lw=lw, zorder=zorder))
        for dx, dy in ((-1.0, 0.55), (-1.0, -0.55), (0.25, -1.0)):
            self.ax.plot(
                [x + dx * r * 0.8, x + dx * r * 2.2],
                [y + dy * r * 0.8, y + dy * r * 2.0],
                color=col,
                lw=lw * 0.9,
                zorder=zorder,
                solid_capstyle="round",
            )
        self.ax.plot([x + r, x + 2.6 * r], [y, y], color=col, lw=lw, zorder=zorder, solid_capstyle="round")

    def spine(
        self,
        x: float,
        y: float,
        s: float,
        *,
        color: str | None = None,
        fc: str | None = None,
        lw: float = 0.55,
        zorder: float = 9,
    ) -> None:
        """Mushroom spine glyph on a dendrite."""
        col = color or C["spine"]
        self.ax.plot([x, x], [y - 1.6 * s, y], color=col, lw=lw, zorder=zorder)
        self.ax.add_patch(
            Circle((x, y + 0.45 * s), 0.62 * s, facecolor=fc or C["spine_fill"], edgecolor=col, lw=lw, zorder=zorder)
        )

    def synapse(
        self,
        x: float,
        y: float,
        s: float,
        *,
        zorder: float = 9,
    ) -> None:
        """Tripartite-synapse motif: bouton + spine head + astrocyte process."""
        self.ax.add_patch(Circle((x - 0.9 * s, y), 0.55 * s, facecolor=C["neural_fill"], edgecolor=C["neural"], lw=0.6, zorder=zorder))
        self.ax.add_patch(Circle((x + 0.15 * s, y), 0.5 * s, facecolor=C["spine_fill"], edgecolor=C["spine"], lw=0.6, zorder=zorder))
        self.ax.plot([x - 0.35 * s, x - 0.1 * s], [y, y], color=C["metab"], lw=0.7, zorder=zorder)
        self.ax.plot(
            [x + 0.15 * s, x + 0.75 * s],
            [y + 0.45 * s, y + 1.15 * s],
            color=C["astro_d"],
            lw=0.6,
            zorder=zorder,
        )
        self.ax.add_patch(
            Circle((x + 0.8 * s, y + 1.2 * s), 0.28 * s, facecolor=C["astro_fill"], edgecolor=C["astro_d"], lw=0.6, zorder=zorder)
        )

    def panel(
        self,
        x: float,
        y: float,
        label: str,
        *,
        fs: float = 8.0,
        color: str | None = None,
    ):
        return self.text(x, y, f"({label})", fs=fs, weight="bold", color=color or C["ink"], ha="left", va="top")

    def legend(
        self,
        x: float,
        y: float,
        items: list[tuple[str, str, str]],
        *,
        fs: float = 6.2,
        dx: float = 1.55,
        dy: float = 0.16,
        ncol: int = 1,
        lw: float = 0.8,
        marker: str = "line",
    ) -> None:
        """Compact legend: ``items`` = [(colour, label, line-style), ...]."""
        for k, (col, lab, ls) in enumerate(items):
            r, c = divmod(k, ncol)
            xx = x + c * dx
            yy = y - r * dy
            if marker == "line":
                self.ax.plot([xx, xx + 0.17], [yy, yy], color=col, lw=lw, ls=ls, solid_capstyle="round")
            elif marker == "box":
                self.ax.add_patch(
                    Rectangle((xx, yy - 0.035), 0.12, 0.07, facecolor=col, edgecolor=col, lw=0.4)
                )
            self.text(xx + 0.22, yy, lab, fs=fs, ha="left", va="center", color=C["muted"])

    # ------------------------------------------------------------------ output
    def crop(self, x0: float, x1: float, y0: float, y1: float) -> None:
        """Trim the canvas to a data window without rescaling (1 unit stays 1 inch)."""
        self.w = float(x1 - x0)
        self.h = float(y1 - y0)
        self.fig.set_size_inches(self.w, self.h)
        self.ax.set_xlim(x0, x1)
        self.ax.set_ylim(y0, y1)

    def save(self, stems: list[Path], *, png_dpi: int | None = None, tight: bool = False) -> list[Path]:
        out: list[Path] = []
        for stem in stems:
            stem = Path(stem)
            stem.parent.mkdir(parents=True, exist_ok=True)
            kwargs = dict(facecolor="white", edgecolor="none")
            if not tight:
                kwargs["bbox_inches"] = None
            if stem.suffix.lower() == ".pdf":
                self.fig.savefig(
                    stem,
                    format="pdf",
                    metadata={
                        "Creator": "MGDAN IEEE figure suite",
                        "CreationDate": _dt.datetime(2026, 1, 1, 0, 0, 0),
                        "ModDate": _dt.datetime(2026, 1, 1, 0, 0, 0),
                    },
                    **kwargs,
                )
            elif stem.suffix.lower() == ".svg":
                self.fig.savefig(stem, format="svg", **kwargs)
            elif stem.suffix.lower() in (".png",):
                self.fig.savefig(stem, format="png", dpi=png_dpi or self.dpi, **kwargs)
            else:
                self.fig.savefig(stem, **kwargs)
            out.append(stem)
        return out

    def close(self) -> None:
        plt.close(self.fig)


# ----------------------------------------------------------------------------- helpers
def rect_edge(box: tuple[float, float, float, float], side: str) -> tuple[float, float]:
    """Return the midpoint of a box side: (x, y, w, h), side in l/r/t/b."""
    x, y, w, h = box
    return {
        "l": (x, y + h / 2),
        "r": (x + w, y + h / 2),
        "t": (x + w / 2, y + h),
        "b": (x + w / 2, y),
    }[side]


def add_arrowhead(ax, x, y, dx, dy, color, size=0.06, zorder=12):
    """Standalone triangular head for hand-drawn flows."""
    import math

    ang = math.atan2(dy, dx)
    left = (x - size * math.cos(ang - 0.45), y - size * math.sin(ang - 0.45))
    right = (x - size * math.cos(ang + 0.45), y - size * math.sin(ang + 0.45))
    ax.add_patch(Polygon([(x, y), left, right], closed=True, facecolor=color, edgecolor="none", zorder=zorder))


def delta_tag(c: Canvas, x: float, y: float, s: str, color: str = C["route"]) -> None:
    c.text(x, y, s, fs=6.1, color=color, ha="center", va="center", style="italic")
