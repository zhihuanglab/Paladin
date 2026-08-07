"""Plot-only renderer for the sword_niche_unfiltered_k24_summary figure.

Reads the already-computed sword_niche_unfiltered_k24_summary_table.csv,
sorts rows BRCA→COAD→ESCA→PRAD→shared (tumor% desc), colors labels/bars
with the shared NICHE_COLORS palette, and writes the 3-panel figure. Fast:
no marker recomputation over 20 M patches.
"""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

BASE = os.environ.get("SWORD_ROOT", "./sword_data")
CSV  = f"{BASE}/data/sword_niche_unfiltered_k24_summary_table.csv"
ANN  = f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json"
COHORTS = ["BRCA","COAD","ESCA","PRAD"]

import sys
sys.path.insert(0, f"{BASE}/scripts")
from figure_style import (
    COMPOSITION_CMAP, DIVERGING_CMAP, TUMOR_CMAP, FONT_SIZE, NICHE_COLORS,
    TEXT_DARK, WHITE, apply_figure_style, scale_figsize,
)
apply_figure_style()


def main():
    df = pd.read_csv(CSV)
    K = len(df)
    ann = json.load(open(ANN))["annotations"]
    niche_short = [ann[str(k)]["short"] for k in range(K)]

    # ---- sort order (BRCA→COAD→ESCA→PRAD→shared, tumor% desc) ----
    comp_frac_full = df[[f"frac_{c}" for c in COHORTS]].values / 100.0
    tumor_pct_full = df[[f"tumor%_{c}" for c in COHORTS]].apply(
        pd.to_numeric, errors="coerce").values / 100.0
    dom_idx = comp_frac_full.argmax(axis=1)
    dom_frac = comp_frac_full.max(axis=1)
    # dom_tumor may be NaN when the dominant cell has no tumor label
    dom_tumor = np.array([
        tumor_pct_full[k, dom_idx[k]] if not np.isnan(tumor_pct_full[k, dom_idx[k]]) else 0.0
        for k in range(K)])
    shared = dom_frac < 0.60
    ord_key = np.where(shared, 4, dom_idx)
    row_order = np.lexsort((-dom_tumor, ord_key))

    comp_frac = comp_frac_full[row_order]
    tumor_frac = np.where(np.isnan(tumor_pct_full[row_order]), 0.0,
                           tumor_pct_full[row_order])
    tumor_missing = np.isnan(tumor_pct_full[row_order])
    counts = df["N"].values[row_order]
    y_labels = [f"N{k}: {niche_short[k]}" for k in row_order]
    row_colors = [NICHE_COLORS[k] for k in row_order]
    ord_key_s = ord_key[row_order]
    band_change = [i for i in range(1, K) if ord_key_s[i] != ord_key_s[i-1]]

    # ---- 3-panel figure ----
    fig, axes = plt.subplots(1, 3, figsize=scale_figsize(18, 0.42*K+2.5),
                              gridspec_kw={"width_ratios":[3.0, 2.6, 3.0],
                                            "wspace": 0.10})

    # panel 1: cohort composition — previous sword BLUE palette
    ax = axes[0]
    im1 = ax.imshow(comp_frac, aspect="auto", cmap=COMPOSITION_CMAP, vmin=0, vmax=1)
    plt.colorbar(im1, ax=ax, label="cohort fraction", pad=0.02, shrink=0.9)
    ax.set_xticks(range(len(COHORTS))); ax.set_xticklabels(COHORTS, fontweight="bold")
    ax.set_yticks(range(K)); ax.set_yticklabels(y_labels, fontsize=FONT_SIZE)
    ax.set_title("cohort composition", fontweight="bold")
    for k in range(K):
        for ci in range(len(COHORTS)):
            ax.text(ci, k, f"{comp_frac[k,ci]*100:.0f}", ha="center", va="center",
                     color=WHITE if comp_frac[k,ci]>0.5 else TEXT_DARK,
                     fontsize=FONT_SIZE)
    for by in band_change:
        ax.axhline(by-0.5, color="black", linewidth=0.9, alpha=0.7)
    for tl, rc in zip(ax.get_yticklabels(), row_colors):
        tl.set_color(rc); tl.set_fontweight("bold")

    # panel 2: tumor % — previous sword RED palette, no y labels
    ax = axes[1]
    im2 = ax.imshow(tumor_frac, aspect="auto", cmap=TUMOR_CMAP, vmin=0, vmax=1)
    ax.set_xticks(range(len(COHORTS))); ax.set_xticklabels(COHORTS, fontweight="bold")
    ax.set_yticks([])   # no row labels (shared with panel 1)
    ax.set_title("tumor %", fontweight="bold")
    for k in range(K):
        for ci in range(len(COHORTS)):
            if tumor_missing[k, ci]: continue
            v = tumor_frac[k, ci]
            ax.text(ci, k, f"{v*100:.0f}", ha="center", va="center",
                    color=WHITE if v>0.5 else TEXT_DARK,
                    fontsize=FONT_SIZE)
    for by in band_change:
        ax.axhline(by-0.5, color="black", linewidth=0.9, alpha=0.7)
    plt.colorbar(im2, ax=ax, label="tumor %", pad=0.02, shrink=0.9)

    # panel 3: niche size
    ax = axes[2]
    ax.barh(range(K), counts, color=row_colors, edgecolor="none")
    ax.set_yticks(range(K)); ax.set_yticklabels(y_labels, fontsize=FONT_SIZE)
    ax.invert_yaxis()
    ax.set_xlabel("# patches"); ax.set_title("niche size", fontweight="bold")
    for by in band_change:
        ax.axhline(by-0.5, color="black", linewidth=0.9, alpha=0.7)
    for tl, rc in zip(ax.get_yticklabels(), row_colors):
        tl.set_color(rc); tl.set_fontweight("bold")

    fig.suptitle(f"Sword K={K} niche summary  ·  20,497,811 patches  "
                 f"·  sorted BRCA→COAD→ESCA→PRAD→shared, tumor% desc within band",
                 fontweight="bold", y=1.005)
    plt.tight_layout()
    out = f"{BASE}/figures/sword_niche_unfiltered_k24_summary"
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight",
                    dpi=200 if ext == "png" else None)
    print(f"wrote {out}.{{pdf,png,svg}}")


if __name__ == "__main__":
    main()
