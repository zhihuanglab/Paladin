"""Per-patient CNV-burden trajectory, highlighting biology-key niches.

Same as cnv_trajectory_per_patient.py but the key niches are drawn with
thicker lines + text labels at the right edge (so TLS, adipose-normal,
proliferating-tumor etc. jump out). Other niches drawn faded so eye
tracks the highlighted ones without losing context.
"""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt

BASE = os.environ.get("SWORD_ROOT", "./sword_data")
COHORTS = ["BRCA","COAD","ESCA","PRAD"]

import sys
sys.path.insert(0, f"{BASE}/scripts")
from figure_style import (
    COHORT_COLORS, NICHE_COLORS, TEXT_DARK,
    apply_figure_style, scale_figsize,
)
apply_figure_style()

# per-cohort niche IDs to highlight (biology-key ones from ranking)
HIGHLIGHT = {
    "BRCA": [22, 21, 13, 15, 10, 2, 4],
    "COAD": [1, 5, 14, 7, 17],
    "ESCA": [18, 8],
    "PRAD": [23, 19, 9, 0],
}


def main():
    ann = json.load(open(f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json"))["annotations"]
    niche_short = [ann[str(k)]["short"] for k in range(24)]

    fig, axes = plt.subplots(2, 2, figsize=scale_figsize(15, 11),
                              gridspec_kw={"wspace":0.30, "hspace":0.35})
    axes_flat = axes.flatten()
    for ci, c in enumerate(COHORTS):
        ax = axes_flat[ci]
        traj = pd.read_csv(f"{BASE}/data/sword_cnv_trajectory_{c}.csv", index_col=0)
        hi_set = set(HIGHLIGHT.get(c, []))
        x = np.arange(len(traj))
        # first draw faded background lines
        for k in range(24):
            if k in hi_set: continue
            y = traj[f"frac_N{k}"].values
            ax.plot(x, y, "-", linewidth=0.7, color=NICHE_COLORS[k],
                     alpha=0.30, zorder=1)
        # then draw highlighted lines with markers + right-edge labels
        for k in HIGHLIGHT.get(c, []):
            y = traj[f"frac_N{k}"].values
            ax.plot(x, y, "-o", linewidth=2.4, markersize=6,
                     color=NICHE_COLORS[k], alpha=1.0, zorder=3,
                     label=f"N{k}: {niche_short[k]}")
            # text label at right edge
            ax.annotate(f"N{k}: {niche_short[k][:18]}",
                         xy=(x[-1], y[-1]), xytext=(x[-1]+0.3, y[-1]),
                         fontsize=8, color=NICHE_COLORS[k],
                         fontweight="bold", va="center",
                         zorder=4)
        # y = 0 baseline
        ax.axhline(0, color="grey", linewidth=0.5, alpha=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels([f"B{i}" for i in x], fontsize=8)
        ax.set_xlabel("CNV burden decile  →  (low  ...  high)")
        ax.set_ylabel("mean niche fraction / patient")
        ax.set_title(f"{c}", fontweight="bold",
                      color=COHORT_COLORS.get(c, TEXT_DARK))
        ax.grid(True, alpha=0.12, linestyle="--")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.set_xlim(-0.3, len(traj) + 5)   # leave room for right-edge labels

    fig.suptitle("Per-patient CNV-burden trajectory  ·  biology-key niches highlighted\n"
                 f"({sum(len(v) for v in HIGHLIGHT.values())} of 24 niches shown bold; "
                 f"rest faded)", fontweight="bold", y=1.005)
    plt.tight_layout()
    out_dir = f"{BASE}/figures"
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{out_dir}/sword_cnv_trajectory_highlight.{ext}",
                    bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print(f"[cnv-hl] wrote sword_cnv_trajectory_highlight.{{pdf,png,svg}}")


if __name__ == "__main__":
    main()
