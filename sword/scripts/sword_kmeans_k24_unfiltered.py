"""K-means K=24 on UNFILTERED Sword Z, then side-by-side UMAP comparison
    unfiltered (K=24) vs filtered (K=24) — same colormap.

Outputs:
  data/sword_niche_unfiltered_k24.h5
  figures/sword_niche_unfiltered_k24_umap.pdf/png
  figures/sword_niche_k24_paired_umap.pdf/png  — 1x2 side-by-side
"""
from __future__ import annotations
import os, argparse, time
import numpy as np
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import cm
from figure_style import FONT_SIZE, NICHE_COLORS, apply_figure_style, scale_figsize

BASE = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data"))
COHORTS = ["BRCA","COAD","ESCA","PRAD"]
apply_figure_style()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=f"{BASE}/data/sword_model.hdf5")
    ap.add_argument("--umap_full", default=f"{BASE}/data/sword_umap_full_gpu.npz")
    ap.add_argument("--niche_filt",default=f"{BASE}/data/sword_niche_filtered.h5")
    ap.add_argument("--umap_filt", default=f"{BASE}/data/sword_umap_filtered_gpu.npz")
    ap.add_argument("--out_h5",   default=f"{BASE}/data/sword_niche_unfiltered_k24.h5")
    ap.add_argument("--out_dir",  default=f"{BASE}/figures")
    ap.add_argument("--K", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()

    print("[k24-u] loading unfiltered Sword Z ...", flush=True)
    with h5py.File(args.model, "r") as fm:
        Zs = [fm[f"expectations/Z/{c.lower()}"][:].T.astype(np.float32) for c in COHORTS]
    Z = np.concatenate(Zs, axis=0)
    sizes = [z.shape[0] for z in Zs]
    cohort_all = np.concatenate([np.array([c]*n) for c, n in zip(COHORTS, sizes)])
    N = Z.shape[0]
    print(f"  Z={Z.shape}  N={N:,}", flush=True)

    # cuml KMeans K=24
    import cupy as cp
    from cuml.cluster import KMeans as cuKMeans
    from cuml.metrics.cluster import silhouette_score as cu_silhouette

    print(f"[k24-u] cuml.KMeans K={args.K} ...", flush=True)
    t0 = time.time()
    km = cuKMeans(n_clusters=args.K, random_state=args.seed, n_init=4, max_iter=300)
    km.fit(cp.asarray(Z))
    labels = km.labels_.get().astype(np.int16)
    print(f"  fit t={time.time()-t0:.1f}s  cluster sizes  "
          f"min={np.bincount(labels).min()}  max={np.bincount(labels).max()}",
          flush=True)

    # quick silhouette on 100K subsample
    rng = np.random.default_rng(args.seed)
    n_per = 100_000 // args.K
    sub = np.concatenate([rng.choice(np.where(labels == k)[0],
                                       min(n_per, (labels == k).sum()), replace=False)
                          for k in range(args.K)])
    rng.shuffle(sub)
    sil = float(cu_silhouette(cp.asarray(Z[sub]),
                                cp.asarray(labels[sub].astype(np.int32)),
                                metric="euclidean"))
    print(f"[k24-u] silhouette (100K sub) = {sil:.4f}", flush=True)

    # save
    with h5py.File(args.out_h5, "w") as fo:
        fo.attrs["K"] = args.K
        fo.attrs["silhouette"] = sil
        fo.attrs["filtered"] = False
        fo.create_dataset("niche_labels", data=labels)
        fo.create_dataset("cohort_id",
                          data=np.array([COHORTS.index(c) for c in cohort_all], dtype=np.int8))
    print(f"[k24-u] wrote {args.out_h5}", flush=True)

    # -------- paired UMAP figure --------
    print("[k24-u] plotting paired UMAP ...", flush=True)
    # colormap
    if args.K != len(NICHE_COLORS):
        raise ValueError(f"Main-text niche palette requires K={len(NICHE_COLORS)}, got {args.K}")
    colors_k = np.asarray(NICHE_COLORS)

    # unfiltered UMAP + K=24 labels
    z_u = np.load(args.umap_full)
    emb_u = z_u["emb"]
    labels_u = labels                                                # matches emb_u order
    assert emb_u.shape[0] == labels_u.shape[0]

    # filtered UMAP + filtered K=24 labels
    z_f = np.load(args.umap_filt)
    emb_f = z_f["emb"]
    with h5py.File(args.niche_filt, "r") as fn:
        labels_f = fn["niche_labels"][:]
    assert emb_f.shape[0] == labels_f.shape[0]

    fig, axes = plt.subplots(1, 2, figsize=scale_figsize(19, 8),
                              gridspec_kw={"wspace":0.06})
    for ax, emb, lbls, tag in [
        (axes[0], emb_u, labels_u, f"UNFILTERED  ·  N={emb_u.shape[0]:,}"),
        (axes[1], emb_f, labels_f, f"FILTERED (dropped 26 outlier slides)  ·  N={emb_f.shape[0]:,}"),
    ]:
        rng = np.random.default_rng(0)
        ordr = rng.permutation(len(lbls))
        for k in range(args.K):
            m = lbls[ordr] == k
            ax.scatter(emb[ordr][m, 0], emb[ordr][m, 1], s=0.3, alpha=0.30,
                        c=[colors_k[k]], edgecolors="none", rasterized=True,
                        label=f"N{k}")
        ax.set_title(tag, fontweight="bold")
        ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
        for s in ("top","right"): ax.spines[s].set_visible(False)

    # one legend outside right
    handles = [plt.Line2D([0], [0], marker="o", ls="", markersize=6,
                            markerfacecolor=colors_k[k], markeredgecolor="none",
                            label=f"N{k}") for k in range(args.K)]
    axes[1].legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5),
                   fontsize=FONT_SIZE, ncol=2, frameon=True, columnspacing=0.8, handletextpad=0.4)

    fig.suptitle(f"Sword K-means (K={args.K}) niches — paired UMAP  "
                 f"·  unfiltered (left) vs filtered (right)",
                  fontweight="bold", y=1.005)
    for ext in ("pdf","png","svg"):
        fig.savefig(f"{args.out_dir}/sword_niche_k24_paired_umap.{ext}",
                    bbox_inches="tight", dpi=200 if ext=="png" else None)
    plt.close(fig)
    print(f"[k24-u] wrote sword_niche_k24_paired_umap", flush=True)

    # single unfiltered UMAP colored by K=24
    fig, ax = plt.subplots(1, 1, figsize=scale_figsize(11, 9))
    rng = np.random.default_rng(0)
    ordr = rng.permutation(len(labels_u))
    for k in range(args.K):
        m = labels_u[ordr] == k
        ax.scatter(emb_u[ordr][m, 0], emb_u[ordr][m, 1], s=0.4, alpha=0.30,
                    c=[colors_k[k]], edgecolors="none", rasterized=True,
                    label=f"N{k}")
    ax.set_xlabel("UMAP-1", fontweight="bold"); ax.set_ylabel("UMAP-2", fontweight="bold")
    ax.set_title(f"Sword unfiltered  ·  K={args.K}  ·  N={emb_u.shape[0]:,}  "
                 f"·  silhouette {sil:.4f}",
                  fontweight="bold")
    lg = ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5),
                    fontsize=FONT_SIZE, ncol=2, frameon=True, markerscale=6)
    for lh in lg.legend_handles: lh.set_alpha(1.0)
    for s in ("top","right"): ax.spines[s].set_visible(False)
    for ext in ("pdf","png","svg"):
        fig.savefig(f"{args.out_dir}/sword_niche_unfiltered_k24_umap.{ext}",
                    bbox_inches="tight", dpi=200 if ext=="png" else None)
    plt.close(fig)
    print(f"[k24-u] wrote sword_niche_unfiltered_k24_umap", flush=True)
    print("[k24-u] DONE", flush=True)


if __name__ == "__main__":
    main()
