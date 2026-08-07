"""Full-patch cuML pipeline: K=24 K-means on all patches + cuML UMAP on subsample.

Consumes a mofa-compatible hdf5 (Z per cohort at (K, N_c)) — works for both:
  * Sword  → sword_full_allpatch_model.hdf5
  * MOFA   → mofa_stream_allpatch_model.hdf5

Writes:
  {out}/niche_labels_k24.h5     labels per cohort (uint8) + centroids
  {out}/umap_subsample.npz      emb (N_sub, 2), labels, cohort, tumor
  {out}/umap.{pdf,png,svg}      viz (cohort + niche panels)
"""
from __future__ import annotations
import os, sys, argparse, time
import numpy as np
import h5py

COHORTS = ["BRCA", "COAD", "ESCA", "PRAD"]
COHORT_COLOR = {"BRCA":"#e41a1c","COAD":"#377eb8","ESCA":"#4daf4a","PRAD":"#984ea3"}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                     help="path to *_allpatch_model.hdf5 (mofa-compat layout)")
    ap.add_argument("--input", required=True,
                     help="path to sword_input_full.h5 (for tumor_label + slide_id)")
    ap.add_argument("--out",   required=True,
                     help="output directory")
    ap.add_argument("--k",     type=int, default=24)
    ap.add_argument("--umap_n_neighbors", type=int, default=30)
    ap.add_argument("--umap_min_dist",    type=float, default=0.30)
    ap.add_argument("--umap_metric",      default="euclidean")
    ap.add_argument("--umap_subsample",   type=int, default=500_000)
    ap.add_argument("--seed",  type=int, default=0)
    ap.add_argument("--gpu",   default="0")
    return ap.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.makedirs(args.out, exist_ok=True)

    print(f"[uk] loading Z from {args.model}", flush=True)
    t0 = time.time()
    Z_parts, cohort_parts, tumor_parts, cohort_ranges = [], [], [], {}
    cur = 0
    with h5py.File(args.model, "r") as fm, h5py.File(args.input, "r") as fi:
        for c in COHORTS:
            key = f"expectations/Z/{c.lower()}"
            if key not in fm:
                print(f"  warn: no Z for {c}"); continue
            Zc = fm[key][:].T                          # (N_c, K)
            labels = fi[f"tumor_label/{c}"][:]         # (N_c,)
            Z_parts.append(Zc.astype(np.float32))
            cohort_parts.append(np.array([c] * Zc.shape[0]))
            tumor_parts.append(labels)
            cohort_ranges[c] = (cur, cur + Zc.shape[0])
            cur += Zc.shape[0]
            print(f"  {c}: N={Zc.shape[0]:,}", flush=True)
    Z = np.concatenate(Z_parts, axis=0)                 # (N_total, K)
    cohort = np.concatenate(cohort_parts)
    tumor  = np.concatenate(tumor_parts)
    print(f"[uk] Z shape={Z.shape}   load={time.time()-t0:.1f}s", flush=True)

    # --------------------- cuML K-means K=24 (full data) ---------------------
    import cupy as cp
    from cuml.cluster import KMeans as cuKMeans
    print(f"[uk] cuml KMeans K={args.k} on {Z.shape[0]:,} pts ...", flush=True)
    t1 = time.time()
    km = cuKMeans(n_clusters=args.k, random_state=args.seed, n_init=4,
                   max_iter=300, output_type="numpy")
    labels = km.fit_predict(Z).astype(np.int32)
    centroids = km.cluster_centers_
    print(f"[uk] kmeans done  t={time.time()-t1:.1f}s   centroids shape={centroids.shape}",
          flush=True)
    # cluster size table
    uniq, cnt = np.unique(labels, return_counts=True)
    for u, c in zip(uniq, cnt):
        print(f"  cluster {u:2d}: {c:>10,}", flush=True)

    # save niche labels
    lab_path = f"{args.out}/niche_labels_k{args.k}.h5"
    with h5py.File(lab_path, "w") as fo:
        fo.create_dataset("niche_labels", data=labels, dtype=np.int32)
        fo.create_dataset("centroids",    data=centroids)
        for c, (a, b) in cohort_ranges.items():
            fo.attrs[f"offset_{c}"] = np.array([a, b], dtype=np.int64)
        fo.attrs["k"] = args.k
        fo.attrs["model"] = os.path.basename(args.model)
    print(f"[uk] wrote {lab_path}", flush=True)

    # --------------------- cuML UMAP on stratified subsample ---------------------
    from cuml.manifold import UMAP as cuUMAP
    rng = np.random.default_rng(args.seed)
    N = Z.shape[0]
    if args.umap_subsample and args.umap_subsample < N:
        # stratified by cohort (equal fraction from each)
        per_c = args.umap_subsample // len(cohort_ranges)
        sel_parts = []
        for c, (a, b) in cohort_ranges.items():
            n_c = b - a
            take = min(per_c, n_c)
            sel_parts.append(a + rng.choice(n_c, size=take, replace=False))
        sel = np.sort(np.concatenate(sel_parts))
        Z_sub    = Z[sel]
        cohort_s = cohort[sel]
        tumor_s  = tumor[sel]
        label_s  = labels[sel]
        print(f"[uk] UMAP subsample: {len(sel):,} pts (stratified)", flush=True)
    else:
        Z_sub, cohort_s, tumor_s, label_s = Z, cohort, tumor, labels

    print(f"[uk] cuml UMAP n_neighbors={args.umap_n_neighbors} "
          f"min_dist={args.umap_min_dist}  metric={args.umap_metric}", flush=True)
    t2 = time.time()
    reducer = cuUMAP(n_neighbors=args.umap_n_neighbors, min_dist=args.umap_min_dist,
                      metric=args.umap_metric, random_state=args.seed,
                      init="spectral", output_type="numpy", verbose=True)
    emb = reducer.fit_transform(Z_sub)
    print(f"[uk] UMAP done  t={time.time()-t2:.1f}s  emb={emb.shape}", flush=True)

    npz_path = f"{args.out}/umap_subsample.npz"
    np.savez(npz_path, emb=emb, cohort=cohort_s, tumor=tumor_s, niche=label_s)
    print(f"[uk] wrote {npz_path}", flush=True)

    # --------------------- plot ---------------------
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"font.family":"sans-serif",
                          "font.sans-serif":["Arial","DejaVu Sans"],
                          "svg.fonttype":"none","pdf.fonttype":42})

    # 24 distinct colors via HSV
    import colorsys
    def _palette(n):
        return [colorsys.hsv_to_rgb((i / n) % 1.0, 0.55, 0.92) for i in range(n)]
    NICHE_COLORS = _palette(args.k)

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2),
                              gridspec_kw={"wspace": 0.12})
    # panel 1: cohort
    ax = axes[0]
    order = rng.permutation(len(emb))
    for c in COHORTS:
        m = cohort_s[order] == c
        ax.scatter(emb[order][m, 0], emb[order][m, 1], s=0.35, alpha=0.30,
                    c=COHORT_COLOR[c], edgecolors="none", rasterized=True,
                    label=f"{c}  (n={int(m.sum()):,})")
    ax.set_title("colored by cohort", fontweight="bold")
    lg = ax.legend(loc="best", fontsize=9, markerscale=8, frameon=True)
    for lh in lg.legend_handles: lh.set_alpha(1.0)

    # panel 2: tumor
    ax = axes[1]
    tumor_c = {1:"#d62728", 0:"#4a90c0", -1:"#c8c8c8"}
    tumor_name = {1:"tumor", 0:"non-tumor", -1:"unlabeled"}
    ordr = rng.permutation(len(emb))
    for lbl in [-1, 0, 1]:
        m = tumor_s[ordr] == lbl
        if m.sum() == 0: continue
        ax.scatter(emb[ordr][m, 0], emb[ordr][m, 1], s=0.35, alpha=0.30,
                    c=tumor_c[lbl], edgecolors="none", rasterized=True,
                    label=f"{tumor_name[lbl]}  (n={int(m.sum()):,})")
    ax.set_title("colored by tumor label", fontweight="bold")
    lg = ax.legend(loc="best", fontsize=9, markerscale=8, frameon=True)
    for lh in lg.legend_handles: lh.set_alpha(1.0)

    # panel 3: niche
    ax = axes[2]
    ordr = rng.permutation(len(emb))
    for k in range(args.k):
        m = label_s[ordr] == k
        if m.sum() == 0: continue
        ax.scatter(emb[ordr][m, 0], emb[ordr][m, 1], s=0.35, alpha=0.30,
                    c=[NICHE_COLORS[k]], edgecolors="none", rasterized=True,
                    label=f"N{k}")
    ax.set_title(f"colored by K={args.k} niche", fontweight="bold")
    lg = ax.legend(loc="best", fontsize=6, markerscale=5, frameon=True,
                    ncol=3)
    for lh in lg.legend_handles: lh.set_alpha(1.0)

    for ax in axes:
        ax.set_xlabel("UMAP-1", fontweight="bold")
        for s in ("top","right"): ax.spines[s].set_visible(False)
        ax.grid(True, alpha=0.15, linestyle="--")
    axes[0].set_ylabel("UMAP-2", fontweight="bold")

    fig.suptitle(f"{os.path.basename(args.model).replace('.hdf5','')}  "
                 f"·  UMAP on {emb.shape[0]:,} / {Z.shape[0]:,} patches  "
                 f"·  K-means K={args.k} on full data",
                 fontweight="bold", y=1.00)
    plt.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{args.out}/umap.{ext}", bbox_inches="tight",
                    dpi=200 if ext == "png" else None)
    plt.close(fig)
    print(f"[uk] wrote {args.out}/umap.{{pdf,png,svg}}", flush=True)
    print(f"[uk] TOTAL t={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
