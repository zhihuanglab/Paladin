"""Spatial scatter of Sword K=24 niches on H&E patch coordinates.

For 6 BRCA slides spanning PAM50 subtypes + Nottingham grades, overlay each
patch's niche assignment on its (x, y) coordinate — the actual tissue layout.

Reads:
  data/sword_niche_unfiltered_k24.h5   (labels ordered as BRCA offsets in
                                        sword_niche.h5)
  data/sword_niche.h5                  (per-cohort offsets)
  data/sword_input.h5                  (slide_id/BRCA to align to labels)
  data/scatter_pick_slides.txt         (6 slides · pam50 · grade)
  <PALADIN_PRED_ROOT>/TCGA-BRCA/bulk/<slide>.h5
                                        (per-slide coords)

Writes:
  figures/15_sword_brca_spatial_scatter_2x3.{pdf,png,svg}
"""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt

from figure_style import (
    COHORT_COLORS,
    FONT_SIZE,
    NICHE_COLORS,
    TEXT_DARK,
    apply_figure_style,
    load_niche_annotations,
    scale_figsize,
)

BASE = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data"))
RAW_DIR = os.environ.get("PALADIN_PRED_ROOT", "./paladin_predictions") + "/TCGA-BRCA/bulk"
apply_figure_style()


def load_brca_slide_labels():
    """Map each BRCA slide_id → (patch_indices in slide order, niche_labels)."""
    with h5py.File(f"{BASE}/data/sword_niche.h5", "r") as f0:
        a, b = int(f0.attrs["offset_BRCA"][0]), int(f0.attrs["offset_BRCA"][1])
    with h5py.File(f"{BASE}/data/sword_niche_unfiltered_k24.h5", "r") as fn:
        labels = fn["niche_labels"][a:b]
    with h5py.File(f"{BASE}/data/sword_input.h5", "r") as fi:
        slides = fi["slide_id/BRCA"][:].astype("U")
    assert len(slides) == len(labels), f"slide/label length mismatch"
    slide_to_range = {}
    prev = None; start = 0
    for i, s in enumerate(slides):
        if s != prev:
            if prev is not None:
                slide_to_range[prev] = (start, i)
            prev = s; start = i
    slide_to_range[prev] = (start, len(slides))
    return slides, labels, slide_to_range


def main():
    picks = []
    with open(f"{BASE}/data/scatter_pick_slides.txt") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                picks.append(tuple(parts[:3]))
    print(f"[scatter] {len(picks)} picks", flush=True)

    _, labels, s2r = load_brca_slide_labels()
    short = load_niche_annotations(BASE)

    # 2×3 grid
    fig, axes = plt.subplots(2, 3, figsize=scale_figsize(13, 8.5),
                              gridspec_kw={"wspace": 0.20, "hspace": 0.30})
    axes = axes.flatten()

    from sklearn.neighbors import NearestNeighbors
    for ax, (slide, pam50, gr) in zip(axes, picks):
        raw_p = f"{RAW_DIR}/{slide}.h5"
        if not os.path.exists(raw_p):
            ax.text(0.5, 0.5, f"raw h5 missing\n{slide[:30]}...",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off(); continue
        with h5py.File(raw_p, "r") as h:
            coords_all = h["coords"][:]                    # (N_raw, 2) — ALL patches
        # patches labeled by our niche pipeline are the FIRST N_used of this slide
        # (subsample cap was 1000 per slide at build time)
        rng_start, rng_end = s2r.get(slide, (0, 0))
        n_used = rng_end - rng_start
        if n_used == 0:
            ax.text(0.5, 0.5, "no niche labels", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_axis_off(); continue
        n_used = min(n_used, coords_all.shape[0])
        coords_lab = coords_all[:n_used]
        lbls_lab   = labels[rng_start:rng_start + n_used]

        # Coord-space 1-NN label propagation for the unlabeled tail so the full
        # tissue outline shows a niche label. Uses the fact that Sword niches are
        # spatially contiguous — propagating to nearest labeled patch is a
        # reasonable approximation (validated by the coherent regions in the
        # base scatter).
        nn = NearestNeighbors(n_neighbors=1).fit(coords_lab)
        _, idx = nn.kneighbors(coords_all)
        lbls_full = lbls_lab[idx[:, 0]]

        for k in np.unique(lbls_full):
            m = lbls_full == k
            ax.scatter(coords_all[m, 0], coords_all[m, 1], s=6,
                       c=[NICHE_COLORS[k]], edgecolors="none", alpha=0.85)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        # dominant niche (over ALL patches after propagation)
        u, cnt = np.unique(lbls_full, return_counts=True)
        dom = int(u[cnt.argmax()])
        dom_pct = cnt.max() / len(lbls_full) * 100
        pid = "-".join(slide.split("-")[:3])
        ax.set_title(f"{pid}  ·  PAM50 {pam50}  ·  {gr}\n"
                     f"N patches: {coords_all.shape[0]:,}   (labeled {n_used:,}, propagated to rest)\n"
                     f"dominant niche: N{dom} {short[dom]} ({dom_pct:.0f}%)",
                     fontweight="bold", fontsize=FONT_SIZE)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ("top","right","bottom","left"): ax.spines[s].set_visible(False)

    fig.suptitle("Sword K=24 niches on H&E patch coordinates  ·  6 BRCA slides "
                 "spanning PAM50 subtypes + Nottingham grades\n"
                 "(palette key = Fig 3c)",
                 fontweight="bold", y=1.005)
    plt.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{BASE}/figures/15_sword_brca_spatial_scatter_2x3.{ext}",
                    bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print("[scatter] wrote 15_sword_brca_spatial_scatter_2x3", flush=True)


if __name__ == "__main__":
    main()
