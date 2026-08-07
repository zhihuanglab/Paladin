"""Spatial scatter of Sword K=24 niches on H&E patch coordinates.

For a curated set of slides across all 4 cohorts, plots each patch as a dot
colored by its niche label (shared NICHE_COLORS palette). Uses the
per-patch niche labels + coords directly (no 1-NN propagation needed — we
have labels for all 20.5 M patches).
"""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt

BASE = os.environ.get("SWORD_ROOT", "./sword_data")
INPUT = f"{BASE}/data/sword_input.h5"
NICHE = f"{BASE}/data/sword_niche_unfiltered_k24.h5"
ANN   = f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json"

COHORTS = ["BRCA","COAD","ESCA","PRAD"]

import sys
sys.path.insert(0, f"{BASE}/scripts")
from figure_style import (
    COHORT_COLORS, NICHE_COLORS, FONT_SIZE, TEXT_DARK,
    apply_figure_style, scale_figsize,
)
apply_figure_style()

# Example slides per cohort — (slide_id, short label)
# BRCA: keep the existing 6 from scatter_pick_slides.txt (span PAM50 + grade)
# COAD/ESCA/PRAD: pick from data (first N in each cohort — we'll refine)
BRCA_PICKS = [
    ("TCGA-3C-AALK-01Z-00-DX1.4E6EB156-BB19-410F-878F-FC0EA7BD0B53", "BRCA LumA Grade 1"),
    ("TCGA-A1-A0SJ-01Z-00-DX1.C196FA66-C376-4016-86BC-3D8E745B3A51", "BRCA LumA Grade 3"),
    ("TCGA-3C-AALJ-01Z-00-DX1.777C0957-255A-42F0-9EEB-A3606BCF0C96", "BRCA LumB Grade 3"),
    ("TCGA-A1-A0SK-01Z-00-DX1.A44D70FA-4D96-43F4-9DD7-A61535786297", "BRCA Basal Grade 3"),
    ("TCGA-3C-AALI-01Z-00-DX1.F6E9A5DF-D8FB-45CF-B4BD-C6B76294C291", "BRCA Her2 Grade 1"),
    ("TCGA-A1-A0SB-01Z-00-DX1.B34C267B-CAAA-4AB6-AD5C-276C26F997A1", "BRCA Normal Grade 1"),
]


def pick_top_slides_per_cohort(c, n=2, min_patches=3000):
    """Pick the top-n LARGEST slides for cohort c (largest = most patches)."""
    with h5py.File(INPUT, "r") as fi:
        sids = fi[f"slide_id/{c}"][:].astype("U80")
    unique_sids, counts = np.unique(sids, return_counts=True)
    # sort by count descending
    order = np.argsort(-counts)
    picks = []
    for i in order:
        if counts[i] >= min_patches and len(picks) < n:
            picks.append((str(unique_sids[i]),
                          f"{c} slide  (N={counts[i]:,} patches)"))
    return picks


def load_slide_data(c, slide_id):
    """Return (coords (N, 2), niche_labels (N,))."""
    with h5py.File(INPUT, "r") as fi:
        sids = fi[f"slide_id/{c}"][:].astype("U80")
        coords_all = fi[f"coords/{c}"][:]
        tumor_all = fi[f"tumor_label/{c}"][:]
    with h5py.File(NICHE, "r") as fn:
        offsets = fn.attrs[f"offset_{c}"]
        labels_all = fn["niche_labels"][int(offsets[0]):int(offsets[1])]
    mask = (sids == slide_id)
    return coords_all[mask], labels_all[mask], tumor_all[mask]


def plot_slide(ax, slide_id, label, niche_short, dot_size=8):
    # slide belongs to which cohort?
    for c in COHORTS:
        with h5py.File(INPUT, "r") as fi:
            sids = fi[f"slide_id/{c}"][:].astype("U80")
        if slide_id in sids:
            break
    coords, labels, tumor = load_slide_data(c, slide_id)
    if coords.shape[0] == 0:
        ax.text(0.5, 0.5, f"no patches\n{slide_id[:24]}", transform=ax.transAxes,
                 ha="center", va="center"); ax.set_axis_off(); return
    for k in np.unique(labels):
        m = labels == k
        ax.scatter(coords[m, 0], coords[m, 1], s=dot_size,
                    c=[NICHE_COLORS[k]], edgecolors="none",
                    alpha=0.90, rasterized=True)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    u, cnt = np.unique(labels, return_counts=True)
    dom_k = int(u[cnt.argmax()])
    dom_pct = cnt.max() / len(labels) * 100
    tum_pct = 100 * (tumor == 1).mean()
    pid = "-".join(slide_id.split("-")[:3])
    ax.set_title(f"{label}\n{pid}   N={len(labels):,}   tumor%={tum_pct:.0f}\n"
                 f"dominant: N{dom_k} {niche_short[dom_k]} ({dom_pct:.0f}%)",
                 fontweight="bold", fontsize=FONT_SIZE, color=TEXT_DARK)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ("top","right","bottom","left"): ax.spines[s].set_visible(False)


def main():
    ann = json.load(open(ANN))["annotations"]
    niche_short = [ann[str(k)]["short"] for k in range(24)]
    out_dir = f"{BASE}/figures"

    # ---------- BRCA-only 2×3 (matches previous figure) ----------
    fig, axes = plt.subplots(2, 3, figsize=scale_figsize(15, 10),
                              gridspec_kw={"wspace":0.20, "hspace":0.35})
    axes = axes.flatten()
    for ax, (slide, label) in zip(axes, BRCA_PICKS):
        plot_slide(ax, slide, label, niche_short)
    fig.suptitle("Sword K=24 niches · BRCA H&E patch-coordinate scatter "
                 "(6 slides across PAM50 subtypes + Nottingham grades)",
                 fontweight="bold", y=1.005)
    plt.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{out_dir}/sword_spatial_scatter_BRCA_2x3.{ext}",
                    bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print(f"[scatter] wrote sword_spatial_scatter_BRCA_2x3.{{pdf,png,svg}}")

    # ---------- 4-cohort combined 4×3 (top-3 largest slides per cohort) ----------
    fig, axes = plt.subplots(4, 3, figsize=scale_figsize(15, 18),
                              gridspec_kw={"wspace":0.20, "hspace":0.40})
    for ri, c in enumerate(COHORTS):
        picks = pick_top_slides_per_cohort(c, n=3)
        for ci, (slide, label) in enumerate(picks):
            ax = axes[ri, ci]
            plot_slide(ax, slide, label, niche_short)
    fig.suptitle("Sword K=24 niches · patch-coordinate scatter · 3 slides × 4 cohorts",
                  fontweight="bold", y=1.002)
    plt.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{out_dir}/sword_spatial_scatter_4cohorts_4x3.{ext}",
                    bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print(f"[scatter] wrote sword_spatial_scatter_4cohorts_4x3.{{pdf,png,svg}}")


if __name__ == "__main__":
    main()
