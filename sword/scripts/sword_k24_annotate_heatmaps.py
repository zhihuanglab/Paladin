"""Overlay K=24 unfiltered niche annotations (short names) onto:
  1. The 5 top-marker heatmaps (rnaseq / methy / cnv / mirna / codex)
  2. The 4-panel summary figure

Uses annotation JSON `sword_niche_unfiltered_k24_annotation.json`.
Rewrites row (niche) labels as `N{i}  {short_name}`.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
from figure_style import (
    COHORT_COLORS,
    COMPOSITION_CMAP,
    DIVERGING_CMAP,
    FONT_SIZE,
    SHARED_COLOR,
    TEXT_DARK,
    TUMOR_CMAP,
    WHITE,
    apply_figure_style,
    scale_figsize,
)

import os
BASE = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data"))
apply_figure_style()

with open(f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json") as f:
    ANN = json.load(f)["annotations"]

def short_name(i: int) -> str:
    return ANN[str(i)]["short"]


VIEWS = ["rnaseq_bulk", "methy_bulk", "cnv_bulk", "mirna_bulk", "codex_protein"]
COHORT_ORDER = ["BRCA", "COAD", "ESCA", "PRAD"]

summary = pd.read_csv(f"{BASE}/data/sword_niche_unfiltered_k24_summary_table.csv")

# ---- global sort order shared by all figures ----
_fracs_all = summary[[f"frac_{c}" for c in COHORT_ORDER]].values / 100.0
_tumor_all = summary[[f"tumor%_{c}" for c in COHORT_ORDER]].values / 100.0
_dom_idx  = _fracs_all.argmax(axis=1)
_dom_frac = _fracs_all.max(axis=1)
_dom_tumor= np.array([_tumor_all[i, _dom_idx[i]] for i in range(_fracs_all.shape[0])])
_shared   = _dom_frac < 0.60
GLOBAL_ORD_KEY = np.where(_shared, 4, _dom_idx)
GLOBAL_ORDER   = np.lexsort((-_dom_tumor, GLOBAL_ORD_KEY))

# ---- 1. Redraw heatmaps with names ----
def draw_heatmap(view: str, top_n: int = 20):
    h5p = f"{BASE}/data/sword_niche_unfiltered_k24_markers.h5"
    with h5py.File(h5p, "r") as h:
        grp = h[view]
        M = grp["mean_per_niche"][:]        # (K, D)
        feats = [x.decode() if isinstance(x, bytes) else x for x in grp["feature_names"][:]]
    K, D = M.shape
    # Reorder rows by GLOBAL_ORDER, then pick per-niche top-N features in that order
    row_order = GLOBAL_ORDER
    M = M[row_order]
    sel = []
    for k in range(K):
        top = np.argsort(-np.abs(M[k]))[:top_n]
        sel.extend(top.tolist())
    sel = list(dict.fromkeys(sel))
    Msub = M[:, sel]
    fnames = [feats[j] for j in sel]

    row_labels = [f"N{k:>2}  {short_name(k)}" for k in row_order]
    # z-score across niches per feature (already means; re-standardize columns for viz)
    Z = (Msub - Msub.mean(axis=0)) / (Msub.std(axis=0) + 1e-9)

    fig_w = max(11, 0.14 * len(fnames))
    fig_h = 8.5
    fig, ax = plt.subplots(1, 1, figsize=scale_figsize(fig_w, fig_h))
    vmax = float(np.percentile(np.abs(Z), 98))
    im = ax.imshow(Z, cmap=DIVERGING_CMAP, aspect="auto", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(fnames)))
    ax.set_xticklabels(fnames, rotation=90, fontsize=FONT_SIZE)
    ax.set_yticks(range(K))
    ax.set_yticklabels(row_labels, fontsize=FONT_SIZE)
    ax.set_title(f"{view}: per-niche z-score of top-{top_n} markers   (K=24 unfiltered · Sword)",
                 fontweight="bold", fontsize=FONT_SIZE)
    # color rows by dominant cohort (or gray if shared) — using GLOBAL_ORDER
    ord_key_sorted = GLOBAL_ORD_KEY[row_order]
    for k in range(K):
        orig = int(row_order[k])
        fracs = {c: summary.loc[orig, f"frac_{c}"] for c in COHORT_ORDER}
        dom = max(fracs, key=fracs.get)
        color = SHARED_COLOR if ord_key_sorted[k] == 4 else COHORT_COLORS[dom]
        ax.get_yticklabels()[k].set_color(color)
        ax.get_yticklabels()[k].set_fontweight("bold")
    # group-boundary lines
    for i in range(1, K):
        if ord_key_sorted[i] != ord_key_sorted[i - 1]:
            ax.axhline(i - 0.5, color=TEXT_DARK, linewidth=1.0)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.01)
    cb.set_label("z-score (across niches)", fontsize=FONT_SIZE)
    fig.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{BASE}/figures/sword_niche_unfiltered_k24_named_top_markers_{view}.{ext}",
                    bbox_inches="tight", dpi=180 if ext == "png" else None)
    plt.close(fig)
    print(f"[k24-named] wrote sword_niche_unfiltered_k24_named_top_markers_{view}")


# ---- 2. Redraw the summary panel with names ----
def draw_summary_panel():
    fracs_all = summary[[f"frac_{c}" for c in COHORT_ORDER]].values / 100.0
    tumor_all = summary[[f"tumor%_{c}" for c in COHORT_ORDER]].values / 100.0
    N_all = summary["N"].values

    # ---- sort niches: group by dominant cohort (BRCA→COAD→ESCA→PRAD→shared),
    #      within each group sort by tumor%_dominant descending ----
    K_all = fracs_all.shape[0]
    dom_idx = fracs_all.argmax(axis=1)              # 0-3 = BRCA/COAD/ESCA/PRAD
    dom_frac = fracs_all.max(axis=1)
    dom_tumor = np.array([tumor_all[i, dom_idx[i]] for i in range(K_all)])
    # a niche is "shared" if its top cohort has < 60% of patches
    shared_mask = dom_frac < 0.60
    # cohort ordinal for sort: BRCA=0, COAD=1, ESCA=2, PRAD=3, shared=4
    ord_key = np.where(shared_mask, 4, dom_idx)
    # sort: primary=cohort ordinal ascending, secondary=tumor% descending
    order = np.lexsort((-dom_tumor, ord_key))
    fracs = fracs_all[order]
    tumor = tumor_all[order]
    N = N_all[order]
    row_labels = [f"N{i:>2}  {short_name(i)}" for i in order]

    fig = plt.figure(figsize=scale_figsize(13, 10))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1.3, 1.0], wspace=0.35)

    # (a) cohort composition heatmap
    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(fracs, cmap=COMPOSITION_CMAP, aspect="auto", vmin=0, vmax=1)
    ax0.set_xticks(range(4)); ax0.set_xticklabels(COHORT_ORDER, fontsize=FONT_SIZE)
    ax0.set_yticks(range(24)); ax0.set_yticklabels(row_labels, fontsize=FONT_SIZE)
    ax0.set_title("cohort composition (fraction of patches)", fontweight="bold", fontsize=FONT_SIZE)
    for i in range(24):
        for j in range(4):
            v = fracs[i, j]
            if v > 0.15:
                ax0.text(j, i, f"{v*100:.0f}", ha="center", va="center",
                         fontsize=FONT_SIZE, color=WHITE if v > 0.55 else TEXT_DARK)
    fig.colorbar(im0, ax=ax0, shrink=0.5, pad=0.02, label="fraction")

    # color rows by dominant cohort (or gray if shared)
    ord_key_sorted = ord_key[order]
    for i in range(24):
        j = int(np.argmax(fracs[i]))
        color = SHARED_COLOR if ord_key_sorted[i] == 4 else COHORT_COLORS[COHORT_ORDER[j]]
        ax0.get_yticklabels()[i].set_color(color)
        ax0.get_yticklabels()[i].set_fontweight("bold")
    # group-boundary lines between sorted cohort blocks
    for i in range(1, 24):
        if ord_key_sorted[i] != ord_key_sorted[i - 1]:
            ax0.axhline(i - 0.5, color=TEXT_DARK, linewidth=1.2)

    # (b) tumor % (weighted by cohort composition → single tumor% per niche)
    ax1 = fig.add_subplot(gs[0, 1])
    tumor_weighted = (tumor * fracs).sum(axis=1) / fracs.sum(axis=1).clip(min=1e-6)
    im1 = ax1.imshow(tumor, cmap=TUMOR_CMAP, aspect="auto", vmin=0, vmax=1)
    ax1.set_xticks(range(4)); ax1.set_xticklabels(COHORT_ORDER, fontsize=FONT_SIZE)
    ax1.set_yticks(range(24)); ax1.set_yticklabels([f"{tw*100:4.0f}%" for tw in tumor_weighted],
                                                   fontsize=FONT_SIZE)
    ax1.set_title("tumor % (per cohort in this niche)", fontweight="bold", fontsize=FONT_SIZE)
    for i in range(24):
        for j in range(4):
            v = tumor[i, j]
            if fracs[i, j] > 0.05:
                ax1.text(j, i, f"{v*100:.0f}", ha="center", va="center", fontsize=FONT_SIZE,
                         color=WHITE if v > 0.55 else TEXT_DARK)
    ax1.set_ylabel("weighted-avg tumor%", fontsize=FONT_SIZE, rotation=270, labelpad=15)
    ax1.yaxis.set_label_position("right")
    fig.colorbar(im1, ax=ax1, shrink=0.5, pad=0.02, label="tumor fraction")
    # match group-boundary lines on tumor panel
    for i in range(1, 24):
        if ord_key_sorted[i] != ord_key_sorted[i - 1]:
            ax1.axhline(i - 0.5, color=TEXT_DARK, linewidth=1.2)

    # (c) niche size (log N)
    ax2 = fig.add_subplot(gs[0, 2])
    yy = np.arange(24)
    bar_colors = [SHARED_COLOR if ord_key_sorted[i] == 4
                  else COHORT_COLORS[COHORT_ORDER[int(np.argmax(fracs[i]))]]
                  for i in range(24)]
    ax2.barh(yy, N, color=bar_colors, edgecolor="none")
    ax2.set_yticks(yy)
    ax2.set_yticklabels([f"{n:,}" for n in N], fontsize=FONT_SIZE)
    ax2.set_xscale("log")
    ax2.set_xlabel("N patches (log)", fontsize=FONT_SIZE)
    ax2.set_title("niche size", fontweight="bold", fontsize=FONT_SIZE)
    ax2.grid(axis="x", ls=":", alpha=0.3)

    fig.suptitle("K=24 unfiltered Sword niches · marker-driven annotation "
                 "(row colour denotes dominant cohort; grey denotes shared niches)",
                 fontweight="bold", fontsize=FONT_SIZE, y=1.01)
    # imshow starts with an inverted y-axis while barh does not; flip only the
    # heatmaps so the three panels share one visual row order.
    ax0.invert_yaxis()
    ax1.invert_yaxis()
    fig.tight_layout()

    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{BASE}/figures/sword_niche_unfiltered_k24_named_summary.{ext}",
                    bbox_inches="tight", dpi=180 if ext == "png" else None)
    plt.close(fig)
    print(f"[k24-named] wrote sword_niche_unfiltered_k24_named_summary")


if __name__ == "__main__":
    draw_summary_panel()
    for v in VIEWS:
        try:
            draw_heatmap(v, top_n=20)
        except Exception as e:
            print(f"  view {v} failed: {type(e).__name__}: {e}")
