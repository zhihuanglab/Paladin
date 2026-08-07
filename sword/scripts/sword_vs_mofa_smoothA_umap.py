"""Redraw Sword vs MOFA cohort + tumor UMAP using smoothA params
(nn=100, min_dist=1.0, spread=1.5, cosine) for BOTH.

Reuses cached Sword smoothA emb; fits MOFAFLEX smoothA fresh.

Outputs:
  data/mofaflex_smoothA_umap.npz
  figures/sword_vs_mofa_umap_smoothA.{pdf,png,svg}
"""
from __future__ import annotations
import os, time
import numpy as np
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
from figure_style import (
    COHORT_COLORS,
    FONT_SIZE,
    TUMOR_COLORS,
    apply_figure_style,
    scale_figsize,
)

BASE = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data"))
COHORTS = ["BRCA", "COAD", "ESCA", "PRAD"]
UMAP_NN, UMAP_MIN_DIST, SPREAD = 100, 1.0, 1.5
METRIC = "cosine"
apply_figure_style()


def load_Z_meta(model_path):
    with h5py.File(model_path, "r") as f:
        Zs = [f[f"expectations/Z/{c.lower()}"][:].T.astype(np.float32) for c in COHORTS]
    Z = np.concatenate(Zs, axis=0)
    sizes = [z.shape[0] for z in Zs]
    cohort = np.concatenate([np.array([c] * n) for c, n in zip(COHORTS, sizes)])
    with h5py.File(f"{BASE}/data/sword_input.h5", "r") as fi:
        tumor = np.concatenate([fi[f"tumor_label/{c}"][:] for c in COHORTS])
    return Z, cohort, tumor


def main():
    # -------- Load Sword smoothA cached emb + labels ----------
    print("[smoothA-cmp] loading Sword smoothA UMAP + Sword_Z metadata ...", flush=True)
    Zs, cohort_s, tumor_s = load_Z_meta(f"{BASE}/data/sword_model.hdf5")
    emb_s = np.load(f"{BASE}/data/sword_umap_cosine_smoothA.npz")["emb"]
    print(f"  Sword emb {emb_s.shape}", flush=True)

    # -------- MOFAFLEX Z + fit smoothA UMAP ----------
    print("[smoothA-cmp] loading MOFAFLEX_Z ...", flush=True)
    Zm, cohort_m, tumor_m = load_Z_meta(f"{BASE}/data/mofaflex_model_k15_100ep_sword_baseline.hdf5")
    print(f"  MOFAFLEX Z {Zm.shape}", flush=True)
    assert (cohort_s == cohort_m).all() and (tumor_s == tumor_m).all()

    import cupy as cp
    from cuml.manifold.umap import UMAP as cuUMAP
    print(f"[smoothA-cmp] fitting MOFAFLEX UMAP nn={UMAP_NN} md={UMAP_MIN_DIST} "
          f"spread={SPREAD} cosine ...", flush=True)
    t0 = time.time()
    um = cuUMAP(n_neighbors=UMAP_NN, min_dist=UMAP_MIN_DIST, spread=SPREAD,
                metric=METRIC, random_state=0, n_epochs=500,
                init="spectral", output_type="numpy")
    emb_m = um.fit_transform(cp.asarray(Zm))
    print(f"  MOFAFLEX UMAP t={time.time()-t0:.1f}s", flush=True)
    np.savez(f"{BASE}/data/mofaflex_smoothA_umap.npz",
             emb=emb_m, cohort=cohort_m, tumor=tumor_m)

    # -------- Plot 2×2 ----------
    def scatter_two(ax_c, ax_t, emb, cohort, tumor, seed=0):
        rng = np.random.default_rng(seed)
        ordr = rng.permutation(len(cohort))
        for c in COHORTS:
            m = cohort[ordr] == c
            ax_c.scatter(emb[ordr][m, 0], emb[ordr][m, 1], s=0.3, alpha=0.32,
                         c=COHORT_COLORS[c], edgecolors="none", rasterized=True, label=c)
        lg = ax_c.legend(loc="best", markerscale=10, fontsize=FONT_SIZE, frameon=True)
        for lh in lg.legend_handles: lh.set_alpha(1.0)

        ordr = rng.permutation(len(cohort))
        for lbl in [-1, 0, 1]:
            m = tumor[ordr] == lbl
            if not m.any(): continue
            ax_t.scatter(emb[ordr][m, 0], emb[ordr][m, 1], s=0.3, alpha=0.35,
                         c=TUMOR_COLORS[lbl], edgecolors="none", rasterized=True,
                         label={1: "tumor", 0: "non-tumor", -1: "unlabeled"}[lbl])
        lg = ax_t.legend(loc="best", markerscale=10, fontsize=FONT_SIZE, frameon=True)
        for lh in lg.legend_handles: lh.set_alpha(1.0)

    fig, axes = plt.subplots(2, 2, figsize=scale_figsize(14, 12),
                             gridspec_kw={"wspace": 0.10, "hspace": 0.22})
    scatter_two(axes[0, 0], axes[0, 1], emb_s, cohort_s, tumor_s)
    scatter_two(axes[1, 0], axes[1, 1], emb_m, cohort_m, tumor_m)
    axes[0, 0].set_title("cohort", fontweight="bold")
    axes[0, 1].set_title("tumor label", fontweight="bold")
    axes[0, 0].set_ylabel("Sword-Z (256d)\nnon-linear MAE + spatial attention",
                          fontweight="bold", fontsize=FONT_SIZE, rotation=0, labelpad=100,
                          ha="right", va="center")
    axes[1, 0].set_ylabel("MOFAFLEX-Z (15d)\nlinear factor model · 100 epochs",
                          fontweight="bold", fontsize=FONT_SIZE, rotation=0, labelpad=100,
                          ha="right", va="center")
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.suptitle(f"Sword vs MOFAFLEX  ·  same input (1.81M patches × 5 views × 6816 features)  ·  "
                 f"cuML UMAP nn={UMAP_NN} min_dist={UMAP_MIN_DIST} spread={SPREAD} cosine (smooth-A)",
                 fontweight="bold", y=0.995)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{BASE}/figures/sword_vs_mofa_umap_smoothA.{ext}",
                    bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print(f"[smoothA-cmp] wrote sword_vs_mofa_umap_smoothA", flush=True)


if __name__ == "__main__":
    main()
