"""Standalone single-panel UMAP colored by K=24 niche only.

SVG format: legend + title are vector, scatter is rasterized (embedded PNG),
same 20% subsample + shared NICHE_COLORS palette as the 3-panel version.
"""
import os
from __future__ import annotations
import argparse, os, time, json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

BASE = os.environ.get("SWORD_ROOT", "./sword_data")

import sys
sys.path.insert(0, f"{BASE}/scripts")
from figure_style import NICHE_COLORS, apply_figure_style
apply_figure_style()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="path to umap_subsample.npz")
    ap.add_argument("--out", required=True, help="output file prefix (no ext)")
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--k", type=int, default=24)
    ap.add_argument("--point_size", type=float, default=0.20)
    ap.add_argument("--title", default="")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    mpl.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42})

    t0 = time.time()
    d = np.load(args.npz)
    emb = d["emb"]; niche = d["niche"]
    N = emb.shape[0]
    n_take = int(N * args.frac)
    rng = np.random.default_rng(args.seed)
    sel = rng.choice(N, size=n_take, replace=False)
    emb = emb[sel]; niche = niche[sel]
    print(f"[niche-only] N={N:,} → subsample={n_take:,} ({args.frac*100:.0f}%)  "
          f"t={time.time()-t0:.1f}s", flush=True)

    ann = json.load(open(f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json"))["annotations"]

    fig, ax = plt.subplots(figsize=(9, 8))
    ordr = rng.permutation(len(emb))
    for k in range(args.k):
        m = niche[ordr] == k
        if m.sum() == 0: continue
        ax.scatter(emb[ordr][m, 0], emb[ordr][m, 1], s=args.point_size,
                    alpha=0.32, c=[NICHE_COLORS[k]], edgecolors="none",
                    rasterized=True, label=f"N{k}: {ann[str(k)]['short'][:20]}")
    ax.set_xlabel("UMAP-1", fontweight="bold")
    ax.set_ylabel("UMAP-2", fontweight="bold")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    # NO grid

    lg = ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
                    fontsize=8, markerscale=10, frameon=True, ncol=1,
                    title="niche (K=24)", title_fontsize=9)
    for lh in lg.legend_handles: lh.set_alpha(1.0)

    if args.title:
        ax.set_title(args.title, fontweight="bold")
    else:
        ax.set_title(f"UMAP · K=24 K-means niches · "
                      f"{n_take:,} of {N:,} patches ({args.frac*100:.0f}% subsample)",
                      fontweight="bold")

    plt.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{args.out}.{ext}", bbox_inches="tight",
                    dpi=200 if ext == "png" else None)
    print(f"[niche-only] wrote {args.out}.{{pdf,png,svg}}   t={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
