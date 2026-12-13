"""Build the complete IEEE figure suite into ``docs/figures``.

Usage
-----
    python -m scripts.visualize.build_all
    python -m scripts.visualize.build_all --only fig02 fig05

Every figure is written as vector PDF (fonttype 42), editable SVG and 600-dpi PNG.
The script also writes ``docs/figures/manifest.json`` with dimensions and SHA-256 hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

# Keep matplotlib's cache out of the user profile before importing pyplot.
os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TEMP", "/tmp")) / "mgdan_mpl"))
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIGURES = [
    ("fig1", "scripts.visualize.fig1_block_structure", "fig1_block_structure", "Tripartite-MGDAN block (neuron level)"),
    ("fig2", "scripts.visualize.fig2_deep_network", "fig2_deep_network", "Tripartite-MGDAN network (L blocks)"),
    ("fig3", "scripts.visualize.fig3_forward_pipeline", "fig3_forward_pipeline", "Forward pipeline"),
    ("fig4", "scripts.visualize.fig4_learning_system", "fig4_learning_system", "Learning system"),
    ("fig5", "scripts.visualize.fig5_mlp_vs_deep", "fig5_mlp_vs_deep", "MLP vs Tripartite-MGDAN + drop-in"),
]

IEEE_WIDTH_IN = 7.16


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _png_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(path) as im:
            return im.size
    except Exception:  # pragma: no cover - optional dependency
        return (0, 0)


def build(out_dir: Path, only: set[str] | None = None) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    manifest_path = out_dir / "manifest.json"
    previous: dict[str, dict] = {}
    if manifest_path.exists():
        try:
            previous = {f["id"]: f for f in json.loads(manifest_path.read_text(encoding="utf-8")).get("figures", [])}
        except Exception:
            previous = {}
    for key, module_name, stem, title in FIGURES:
        if only and key not in only:
            continue
        module = importlib.import_module(module_name)
        module.main(out_dir)
        pdf = out_dir / f"{stem}.pdf"
        svg = out_dir / f"{stem}.svg"
        png = out_dir / f"{stem}.png"
        for p in (pdf, svg, png):
            if not p.exists() or p.stat().st_size < 1024:
                raise RuntimeError(f"Figure output missing or too small: {p}")
        width_px, height_px = _png_size(png)
        rows.append(
            {
                "id": key,
                "title": title,
                "stem": stem,
                "pdf": pdf.name,
                "svg": svg.name,
                "png": png.name,
                "png_px": [width_px, height_px],
                "width_in": round(width_px / 600.0, 3),
                "height_in": round(height_px / 600.0, 3),
                "pdf_bytes": pdf.stat().st_size,
                "svg_bytes": svg.stat().st_size,
                "png_bytes": png.stat().st_size,
                "sha256_pdf": _sha(pdf),
            }
        )
        print(
            f"{key:5s} {title:38s} {rows[-1]['width_in']:.2f} x {rows[-1]['height_in']:.2f} in"
            f"  pdf {pdf.stat().st_size / 1024:6.1f} kB"
        )

    manifest_path = out_dir / "manifest.json"
    for row in rows:
        previous[row["id"]] = row
    ordered = [previous[k] for k, *_ in FIGURES if k in previous]
    manifest = {"ieee_width_in": IEEE_WIDTH_IN, "dpi": 600, "figures": ordered}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nWrote {len(rows)} figures ({len(ordered)} in manifest) to {out_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Build only these figure ids (e.g. fig02 fig05).",
    )
    args = parser.parse_args()
    only = set(args.only) if args.only else None
    unknown = (only or set()) - {k for k, *_ in FIGURES}
    if unknown:
        parser.error(f"Unknown figure id(s): {sorted(unknown)}")
    return build(ROOT / "docs" / "figures", only)


if __name__ == "__main__":
    raise SystemExit(main())
