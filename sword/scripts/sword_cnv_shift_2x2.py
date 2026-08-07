"""2×2 combined CNV niche-shift panel — all 4 cohorts in one figure.

Reads the already-computed sword_cnv_progression_k24.h5 (niche_comp_per_bin,
burden, bin_idx per cohort) plus the global palette + annotations.

Writes:
  figures/14_sword_cnv_progression_niche_shift_2x2.{pdf,png,svg}
"""
from __future__ import annotations
import os
import numpy as np
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt

from figure_style import (
    ADVERSE_COLOR,
    COHORT_COLORS,
    FONT_SIZE,
    NICHE_COLORS,
    apply_figure_style,
    load_niche_annotations,
    scale_figsize,
)

BASE = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data"))
COHORTS = ["BRCA", "COAD", "ESCA", "PRAD"]
HIGHLIGHT_PER_COHORT = {
    "BRCA": [20, 1],   # TLS ↓, CT-Antigen (basal) ↑
    "COAD": [5, 23],   # Goblet-Mucin ↓, WNT-Tumor ↑
    "ESCA": [3, 9],    # Squamous ↓, Neutrophil-Inflamed ↑
    "PRAD": [0, 18],   # AR-Tumor ↓, Immune-Stroma ↑
}
apply_figure_style()


def main():
    niche_short = load_niche_annotations(BASE)
    with h5py.File(f"{BASE}/data/sword_cnv_progression_k24.h5", "r") as f:
        comps = {c: f[f"{c}/niche_comp_per_bin"][:] for c in COHORTS}
    n_bins = next(iter(comps.values())).shape[0]
    K = next(iter(comps.values())).shape[1]
    assert K == len(NICHE_COLORS)
    colors = np.asarray(NICHE_COLORS)

    fig, axes = plt.subplots(2, 2, figsize=scale_figsize(10, 8),
                              gridspec_kw={"wspace": 0.30, "hspace": 0.30})
    axes = axes.flatten()
    for ax, c in zip(axes, COHORTS):
        comp = comps[c]
        bottom = np.zeros(n_bins)
        bottoms_by_k = np.zeros((n_bins, K), dtype=float)
        for k in range(K):
            bottoms_by_k[:, k] = bottom.copy()
            ax.bar(np.arange(n_bins), comp[:, k], bottom=bottom, width=0.9,
                   color=colors[k], edgecolor="white", lw=0.4)
            bottom += comp[:, k]

        # red boundary + arrow label on the highlighted key niches
        last_bi = n_bins - 1
        for k in HIGHLIGHT_PER_COHORT.get(c, []):
            for bi in range(n_bins):
                h = comp[bi, k]
                if h <= 0: continue
                ax.bar(bi, h, bottom=bottoms_by_k[bi, k], width=0.9,
                       color="none", edgecolor=ADVERSE_COLOR, lw=1.4,
                       zorder=5)
            h_last = comp[last_bi, k]
            y_mid = bottoms_by_k[last_bi, k] + h_last / 2 if h_last > 0 else \
                    bottoms_by_k[last_bi, k]
            ax.annotate(niche_short[k],
                        xy=(last_bi + 0.5, y_mid),
                        xytext=(last_bi + 1.1, y_mid),
                        fontsize=FONT_SIZE, color=ADVERSE_COLOR,
                        fontweight="bold",
                        va="center", ha="left",
                        arrowprops=dict(arrowstyle="-", color=ADVERSE_COLOR, lw=0.8))

        ax.set_xlabel("CNV-burden bin (early → late)")
        ax.set_ylabel("niche fraction")
        ax.set_title(c, fontweight="bold", color=COHORT_COLORS[c])
        ax.set_xticks(range(n_bins))
        for s in ("top", "right"): ax.spines[s].set_visible(False)

    fig.suptitle("Sword niche composition along CNV-progression · 4 TCGA cohorts\n"
                 "(red outline = key progression niches; palette key = Fig 3c)",
                 fontweight="bold", y=1.01)
    plt.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{BASE}/figures/14_sword_cnv_progression_niche_shift_2x2.{ext}",
                    bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print("wrote 14_sword_cnv_progression_niche_shift_2x2")


if __name__ == "__main__":
    main()
