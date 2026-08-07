"""Ultra-smooth cuML UMAP: max min_dist + higher spread + more neighbors
to suppress scatter spikes visually.

Two configs:
  A) nn=100  min_dist=1.0  spread=1.5  cosine
  B) nn=200  min_dist=1.0  spread=2.0  cosine

Outputs:
  data/sword_umap_cosine_smoothA.npz  (nn=100)
  data/sword_umap_cosine_smoothB.npz  (nn=200)
  figures/sword_niche_unfiltered_k24_umap_cosine_smoothA.{pdf,png,svg}
  figures/sword_niche_unfiltered_k24_umap_cosine_smoothB.{pdf,png,svg}
"""
from __future__ import annotations
import os, json, time
import numpy as np
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import cm
from figure_style import FONT_SIZE, NICHE_COLORS, apply_figure_style, scale_figsize

BASE = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data"))
COHORTS = ["BRCA", "COAD", "ESCA", "PRAD"]
CONFIGS = [
    ("A", 100, 1.0, 1.5),
    ("B", 200, 1.0, 2.0),
]
METRIC = "cosine"
apply_figure_style()


def main():
    print("[smooth] loading Sword_Z ...", flush=True)
    with h5py.File(f"{BASE}/data/sword_model.hdf5", "r") as fm:
        Zs = [fm[f"expectations/Z/{c.lower()}"][:].T.astype(np.float32) for c in COHORTS]
    Z = np.concatenate(Zs, axis=0)
    N = Z.shape[0]

    import cupy as cp
    from cuml.manifold.umap import UMAP as cuUMAP

    with h5py.File(f"{BASE}/data/sword_niche_unfiltered_k24.h5", "r") as fn:
        K = int(fn.attrs["K"]); labels = fn["niche_labels"][:]
    ann = json.load(open(f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json",
                         encoding="utf-8"))["annotations"]
    short = {int(k): ann[k]["short"] for k in ann}
    if K != len(NICHE_COLORS):
        raise ValueError(f"Main-text niche palette requires K={len(NICHE_COLORS)}, got {K}")
    palette = np.asarray(NICHE_COLORS)

    for tag, nn, md, sp in CONFIGS:
        print(f"[smooth] {tag}: nn={nn} min_dist={md} spread={sp} cosine ...", flush=True)
        t0 = time.time()
        um = cuUMAP(n_neighbors=nn, min_dist=md, spread=sp, metric=METRIC,
                    random_state=0, n_epochs=500)
        emb = um.fit_transform(cp.asarray(Z)).get().astype(np.float32)
        print(f"  t={time.time()-t0:.1f}s  emb={emb.shape}", flush=True)
        np.savez(f"{BASE}/data/sword_umap_cosine_smooth{tag}.npz",
                 emb=emb, nn=np.array([nn]),
                 min_dist=np.array([md]), spread=np.array([sp]))

        fig, ax = plt.subplots(1, 1, figsize=scale_figsize(12, 9))
        rng = np.random.default_rng(0)
        ordr = rng.permutation(N)
        for k in range(K):
            m = labels[ordr] == k
            ax.scatter(emb[ordr][m, 0], emb[ordr][m, 1], s=0.4, alpha=0.30,
                       c=[palette[k]], edgecolors="none", rasterized=True,
                       label=short[k])
        ax.set_xlabel("UMAP-1", fontweight="bold")
        ax.set_ylabel("UMAP-2", fontweight="bold")
        ax.set_title(f"Sword niches (K={K})   ·   cuML UMAP  "
                     f"nn={nn}  min_dist={md}  spread={sp}  metric=cosine   "
                     f"·   ultrasmooth-{tag}",
                     fontweight="bold")
        lg = ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5),
                       fontsize=FONT_SIZE, ncol=1, frameon=True, markerscale=6,
                       handlelength=1.2, handletextpad=0.4)
        for lh in lg.legend_handles: lh.set_alpha(1.0)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for ext in ("pdf", "png", "svg"):
            fig.savefig(f"{BASE}/figures/sword_niche_unfiltered_k24_umap_cosine_smooth{tag}.{ext}",
                        bbox_inches="tight", dpi=200 if ext == "png" else None)
        plt.close(fig)
        print(f"[smooth] wrote sword_niche_unfiltered_k24_umap_cosine_smooth{tag}", flush=True)

    print("[smooth] DONE", flush=True)


if __name__ == "__main__":
    main()
