"""Standalone niche palette legend — 24 color swatches with short annotations.

Reusable reference so the per-cohort CNV progression figures can drop their
inline legend and rely on this shared key instead.

Writes:
  figures/13_sword_niche_palette_legend.{pdf,png,svg}
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

from figure_style import (
    NICHE_COLORS,
    FONT_SIZE,
    TEXT_DARK,
    apply_figure_style,
    load_niche_annotations,
    scale_figsize,
)

BASE = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data"))
apply_figure_style()


def main():
    short = load_niche_annotations(BASE)
    K = len(short)
    # Single column: 24 rows, one swatch per row with label to its right
    row_h = 0.34
    col_w = 3.6
    fig, ax = plt.subplots(1, 1, figsize=scale_figsize(col_w, row_h * K + 0.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, K + 0.4)
    ax.invert_yaxis()
    ax.set_axis_off()

    swatch_w, swatch_h = 0.18, 0.55
    for k in range(K):
        x0 = 0.05
        y0 = k + 0.3
        ax.add_patch(plt.Rectangle((x0, y0), swatch_w, swatch_h,
                                    facecolor=NICHE_COLORS[k],
                                    edgecolor=TEXT_DARK, lw=0.4))
        ax.text(x0 + swatch_w + 0.05, y0 + swatch_h/2,
                f"N{k}  {short[k]}",
                fontsize=FONT_SIZE, va="center", ha="left",
                color=TEXT_DARK)
    ax.set_title("Sword K=24 niche palette · reference key",
                 fontweight="bold", loc="left", pad=8)

    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{BASE}/figures/13_sword_niche_palette_legend.{ext}",
                    bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print(f"wrote 13_sword_niche_palette_legend to {BASE}/figures/")


if __name__ == "__main__":
    main()
