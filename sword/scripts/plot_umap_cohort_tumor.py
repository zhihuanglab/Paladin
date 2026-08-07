"""2-panel UMAP (cohort + tumor only, no K-means panel).

SVG has vector text (legend, title, axes); scatter dots rasterized as
embedded PNGs inside the SVG to keep file size small.
"""
import os
from __future__ import annotations
import argparse, os, time
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

BASE = os.environ.get("SWORD_ROOT", "./sword_data")

import sys
sys.path.insert(0, f"{BASE}/scripts")
from figure_style import COHORT_COLORS as _COHORT_C_BASE, TUMOR_COLORS as TUMOR_C

# BRCA and COAD were both blues (#253c97 vs #4c5fab) — too close to distinguish
# in a UMAP scatter. Override COAD to a warm orange while keeping BRCA blue,
# so BRCA (blue) / COAD (orange) / ESCA (olive) / PRAD (lilac) are all distinct.
COHORT_C = dict(_COHORT_C_BASE)
COHORT_C["COAD"] = "#d95f02"          # ColorBrewer Dark2 orange

COHORTS = ["BRCA", "COAD", "ESCA", "PRAD"]
TUMOR_NAME = {1:"tumor", 0:"non-tumor", -1:"unlabeled"}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--point_size", type=float, default=0.20)
    ap.add_argument("--title", default="")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    mpl.rcParams.update({"font.family":"sans-serif",
                          "font.sans-serif":["Arial","DejaVu Sans"],
                          "svg.fonttype":"none","pdf.fonttype":42})
    t0 = time.time()
    d = np.load(args.npz)
    emb = d["emb"]; cohort = d["cohort"]; tumor = d["tumor"]
    N = emb.shape[0]
    n_take = int(N * args.frac)
    rng = np.random.default_rng(args.seed)
    sel = rng.choice(N, size=n_take, replace=False)
    emb, cohort, tumor = emb[sel], cohort[sel], tumor[sel]
    print(f"[2p] loaded N={N:,} subsample={n_take:,} ({args.frac*100:.0f}%)  "
          f"t={time.time()-t0:.1f}s", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7),
                              gridspec_kw={"wspace": 0.10})

    # cohort
    t = time.time()
    ax = axes[0]
    order = rng.permutation(len(emb))
    for c in COHORTS:
        m = cohort[order] == c
        ax.scatter(emb[order][m, 0], emb[order][m, 1], s=args.point_size,
                    alpha=0.30, c=COHORT_C[c], edgecolors="none",
                    rasterized=True, label=f"{c} (n={int(m.sum()):,})")
    ax.set_title(f"colored by cohort\n({len(emb):,} of {N:,} patches, "
                  f"{args.frac*100:.0f}%)", fontweight="bold")
    lg = ax.legend(loc="best", fontsize=9, markerscale=10, frameon=True)
    for lh in lg.legend_handles: lh.set_alpha(1.0)
    print(f"[2p] cohort: {time.time()-t:.1f}s", flush=True)

    # tumor
    t = time.time()
    ax = axes[1]
    ordr = rng.permutation(len(emb))
    for lbl in [-1, 0, 1]:
        m = tumor[ordr] == lbl
        if m.sum() == 0: continue
        ax.scatter(emb[ordr][m, 0], emb[ordr][m, 1], s=args.point_size,
                    alpha=0.30, c=TUMOR_C[lbl], edgecolors="none",
                    rasterized=True,
                    label=f"{TUMOR_NAME[lbl]} (n={int(m.sum()):,})")
    ax.set_title("colored by tumor label", fontweight="bold")
    lg = ax.legend(loc="best", fontsize=9, markerscale=10, frameon=True)
    for lh in lg.legend_handles: lh.set_alpha(1.0)
    print(f"[2p] tumor: {time.time()-t:.1f}s", flush=True)

    for ax in axes:
        ax.set_xlabel("UMAP-1", fontweight="bold")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        # NO grid
    axes[0].set_ylabel("UMAP-2", fontweight="bold")

    if args.title:
        fig.suptitle(args.title, fontweight="bold", y=0.995)
    else:
        fig.suptitle(f"UMAP · {args.frac*100:.0f}% subsample "
                      f"({len(emb):,} of {N:,})",
                      fontweight="bold", y=0.995)
    plt.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{args.out}.{ext}", bbox_inches="tight",
                    dpi=200 if ext == "png" else None)
    print(f"[2p] wrote {args.out}.{{pdf,png,svg}}   t={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
