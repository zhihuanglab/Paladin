"""Niche marker + summary heatmaps for UNFILTERED K=24 niches (default).

Reads sword_niche_unfiltered_k24.h5 + sword_input.h5 + omics_names.json.
Emits (all with _unfiltered_k24 suffix to avoid clobbering filtered outputs):
  data/sword_niche_unfiltered_k24_markers.h5
  data/sword_niche_unfiltered_k24_summary_table.csv
  figures/sword_niche_unfiltered_k24_summary.{pdf,png,svg}
  figures/sword_niche_unfiltered_k24_umap.{pdf,png,svg}
  figures/sword_niche_unfiltered_k24_top_markers_{view}.{pdf,png}
"""
from __future__ import annotations
import os, json, csv, time, argparse
import numpy as np
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import cm
from figure_style import (
    COMPOSITION_CMAP,
    DIVERGING_CMAP,
    FONT_SIZE,
    NICHE_COLORS,
    TEXT_DARK,
    VIEW_COLORS,
    WHITE,
    apply_figure_style,
    scale_figsize,
)

BASE = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data"))
COHORTS = ["BRCA","COAD","ESCA","PRAD"]
VIEWS   = ["rnaseq_bulk","methy_bulk","cnv_bulk","mirna_bulk","codex_protein"]
VIEW_LABEL = {"rnaseq_bulk":"RNA","methy_bulk":"CpG-b","cnv_bulk":"CNV",
              "mirna_bulk":"miRNA","codex_protein":"CODEX"}
VOCAB_KEY = {"rnaseq_bulk":"rna_shared","methy_bulk":"methy_shared",
             "cnv_bulk":"cnv_shared","mirna_bulk":"mirna_shared",
             "codex_protein":"protein_shared"}
apply_figure_style()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--niche", default=f"{BASE}/data/sword_niche_unfiltered_k24.h5")
    ap.add_argument("--input", default=f"{BASE}/data/sword_input.h5")
    ap.add_argument("--vocab", default=""+BASE+"/data/omics_names.json")
    ap.add_argument("--umap",  default=f"{BASE}/data/sword_umap_sweep_C.npz")
    ap.add_argument("--niche_offsets_ref", default=f"{BASE}/data/sword_niche.h5",
                    help="Reads per-cohort offsets from this file (same order as unfiltered).")
    ap.add_argument("--out_h5", default=f"{BASE}/data/sword_niche_unfiltered_k24_markers.h5")
    ap.add_argument("--out_csv",default=f"{BASE}/data/sword_niche_unfiltered_k24_summary_table.csv")
    ap.add_argument("--out_dir",default=f"{BASE}/figures")
    ap.add_argument("--top", type=int, default=8)
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("[nk24] loading unfiltered niche labels + metadata ...", flush=True)
    with h5py.File(args.niche, "r") as fn:
        K = int(fn.attrs["K"])
        labels = fn["niche_labels"][:]           # (N,) int16
        cohort_id = fn["cohort_id"][:]           # (N,) int8, 0=BRCA...
    N = labels.shape[0]

    with h5py.File(args.niche_offsets_ref, "r") as f0:
        offsets = {c: (int(f0.attrs[f"offset_{c}"][0]),
                       int(f0.attrs[f"offset_{c}"][1])) for c in COHORTS}
    # sanity check: labels must be in cohort blocks
    for ci, c in enumerate(COHORTS):
        a, b = offsets[c]
        assert (cohort_id[a:b] == ci).all(), f"cohort_id mismatch for {c}"
    print(f"  K={K}  N={N:,}  offsets={offsets}", flush=True)

    with h5py.File(args.input, "r") as fi:
        tumor_all = {c: fi[f"tumor_label/{c}"][:] for c in COHORTS}
        feat_idx = {v: fi[f"feature_idx/{v}"][:] for v in VIEWS}

    vocab = json.load(open(args.vocab))
    kept_names = {v: np.array(vocab[VOCAB_KEY[v]])[feat_idx[v]] for v in VIEWS}

    # ---- cohort composition + tumor%
    print("[nk24] composition tables ...", flush=True)
    comp = np.zeros((K, len(COHORTS)), dtype=np.int64)
    tum  = np.zeros((K, len(COHORTS)), dtype=np.int64)
    non  = np.zeros((K, len(COHORTS)), dtype=np.int64)
    for ci, c in enumerate(COHORTS):
        a, b = offsets[c]
        L = labels[a:b]; T = tumor_all[c]
        for k in range(K):
            m = (L == k)
            if not m.any(): continue
            comp[k, ci] = int(m.sum())
            tum[k, ci]  = int(((T == 1) & m).sum())
            non[k, ci]  = int(((T == 0) & m).sum())
    comp_frac = comp / comp.sum(axis=1, keepdims=True).clip(min=1)
    tumor_frac = tum / np.maximum(tum + non, 1)

    # ---- per-niche per-view mean (streaming per cohort per view)
    print("[nk24] per-view mean per niche (streaming) ...", flush=True)
    means_per_view = {v: np.zeros((K, len(feat_idx[v])), dtype=np.float64) for v in VIEWS}
    n_per_view     = {v: np.zeros(K, dtype=np.int64) for v in VIEWS}
    t0 = time.time()
    with h5py.File(args.input, "r") as fi:
        for ci, c in enumerate(COHORTS):
            a, b = offsets[c]
            L_c = labels[a:b]                 # (N_c,)
            n_c = b - a
            print(f"  cohort {c}  n={n_c:,}  ({time.time()-t0:.1f}s)", flush=True)
            for v in VIEWS:
                dset = fi[f"{v}/{c}"]
                Dv = dset.shape[1]
                # chunked read to bound memory ~2 GB
                chunk = max(1, int(2e9 / (Dv * 4)))
                pos = 0
                while pos < n_c:
                    end = min(pos + chunk, n_c)
                    block = dset[pos:end]     # (m, Dv)
                    Lb = L_c[pos:end]
                    for k in range(K):
                        m = (Lb == k)
                        if not m.any(): continue
                        means_per_view[v][k] += block[m].sum(axis=0)
                        if v == VIEWS[0]:
                            n_per_view[v][k] += int(m.sum())
                    pos = end
                # copy niche counts from first view (same across views)
                if v != VIEWS[0]:
                    n_per_view[v] = n_per_view[VIEWS[0]].copy()
    for v in VIEWS:
        n = n_per_view[v].reshape(-1, 1).clip(min=1)
        means_per_view[v] = (means_per_view[v] / n).astype(np.float32)
    print(f"[nk24] means done  t={time.time()-t0:.1f}s", flush=True)

    # ---- save markers h5
    with h5py.File(args.out_h5, "w") as fo:
        fo.attrs["K"] = K
        fo.attrs["filtered"] = False
        fo.create_dataset("comp_count",   data=comp)
        fo.create_dataset("comp_frac",    data=comp_frac.astype(np.float32))
        fo.create_dataset("tumor_frac",   data=tumor_frac.astype(np.float32))
        fo.create_dataset("cohort_names", data=np.array([c.encode() for c in COHORTS]))
        for v in VIEWS:
            g = fo.create_group(v)
            g.create_dataset("mean_per_niche", data=means_per_view[v])
            g.create_dataset("feature_names",
                              data=np.array([s.encode() for s in kept_names[v]]))
            g.create_dataset("n_per_niche", data=n_per_view[v])
    print(f"[nk24] wrote {args.out_h5}", flush=True)

    # ---- CSV summary + top markers per view
    top_marker_names = {v: [] for v in VIEWS}
    for v in VIEWS:
        M = means_per_view[v]
        mu = M.mean(axis=0); sd = M.std(axis=0).clip(min=1e-8)
        Zn = (M - mu) / sd
        for k in range(K):
            order = np.argsort(-Zn[k])[:args.top]
            top_marker_names[v].append(kept_names[v][order].tolist())

    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        header = ["niche","N"] + [f"frac_{c}" for c in COHORTS] + [f"tumor%_{c}" for c in COHORTS]
        for v in VIEWS: header += [f"top_{v}"]
        w.writerow(header)
        for k in range(K):
            row = [k, int(comp[k].sum())]
            row += [f"{comp_frac[k, ci]*100:.1f}" for ci in range(len(COHORTS))]
            row += [f"{tumor_frac[k, ci]*100:.1f}" if (tum[k,ci]+non[k,ci])>0 else "NA"
                    for ci in range(len(COHORTS))]
            for v in VIEWS:
                row += ["; ".join(top_marker_names[v][k][:5])]
            w.writerow(row)
    print(f"[nk24] wrote {args.out_csv}", flush=True)

    # ---- 3-panel annotated summary  (SORTED BRCA→COAD→ESCA→PRAD→shared,
    #      tumor% desc within each band; structural names + niche-palette colors)
    print("[nk24] annotated summary panel ...", flush=True)
    if K != len(NICHE_COLORS):
        raise ValueError(f"Main-text niche palette requires K={len(NICHE_COLORS)}, got {K}")

    # sort order + structural names from annotation JSON
    import json as _json
    ann_path = f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json"
    try:
        ann = _json.load(open(ann_path))["annotations"]
        niche_short = [ann[str(k)]["short"] for k in range(K)]
    except Exception:
        niche_short = [f"N{k}" for k in range(K)]
    dom_idx = comp_frac.argmax(axis=1)
    dom_frac = comp_frac.max(axis=1)
    dom_tumor = np.array([tumor_frac[k, dom_idx[k]] for k in range(K)])
    shared = dom_frac < 0.60
    ord_key = np.where(shared, 4, dom_idx)          # 0..3=cohort, 4=shared
    row_order = np.lexsort((-dom_tumor, ord_key))
    # reorder all matrices
    comp_frac_s = comp_frac[row_order]
    tumor_frac_s = tumor_frac[row_order]
    tum_s = tum[row_order]; non_s = non[row_order]
    comp_s = comp[row_order]
    y_labels = [f"N{k}: {niche_short[k]}" for k in row_order]
    row_colors = [NICHE_COLORS[k] for k in row_order]
    # band separators (index in sorted order where band changes)
    ord_key_s = ord_key[row_order]
    band_change = [i for i in range(1, K) if ord_key_s[i] != ord_key_s[i-1]]

    fig, axes = plt.subplots(1, 3, figsize=scale_figsize(20, 0.42*K+2.5),
                              gridspec_kw={"width_ratios":[3.2, 3.2, 3.0]})
    ax = axes[0]
    im = ax.imshow(comp_frac_s, aspect="auto", cmap=COMPOSITION_CMAP, vmin=0, vmax=1)
    ax.set_xticks(range(len(COHORTS))); ax.set_xticklabels(COHORTS, fontweight="bold")
    ax.set_yticks(range(K)); ax.set_yticklabels(y_labels, fontsize=FONT_SIZE)
    ax.set_title("cohort composition", fontweight="bold")
    for k in range(K):
        for ci in range(len(COHORTS)):
            ax.text(ci, k, f"{comp_frac_s[k,ci]*100:.0f}", ha="center", va="center",
                     color=WHITE if comp_frac_s[k,ci]>0.5 else TEXT_DARK, fontsize=FONT_SIZE)
    for by in band_change:
        ax.axhline(by-0.5, color="black", linewidth=0.9, alpha=0.7)
    # color the y-tick labels with niche color
    for tl, rc in zip(ax.get_yticklabels(), row_colors):
        tl.set_color(rc); tl.set_fontweight("bold")
    plt.colorbar(im, ax=ax, label="fraction")

    ax = axes[1]
    im = ax.imshow(tumor_frac_s, aspect="auto", cmap=DIVERGING_CMAP, vmin=0, vmax=1)
    ax.set_xticks(range(len(COHORTS))); ax.set_xticklabels(COHORTS, fontweight="bold")
    ax.set_yticks(range(K)); ax.set_yticklabels(y_labels, fontsize=FONT_SIZE)
    ax.set_title("tumor %", fontweight="bold")
    for k in range(K):
        for ci in range(len(COHORTS)):
            if (tum_s[k,ci]+non_s[k,ci]) == 0: continue
            v = tumor_frac_s[k,ci]
            ax.text(ci, k, f"{v*100:.0f}", ha="center", va="center",
                    color=WHITE if v>0.7 or v<0.3 else TEXT_DARK, fontsize=FONT_SIZE)
    for by in band_change:
        ax.axhline(by-0.5, color="black", linewidth=0.9, alpha=0.7)
    for tl, rc in zip(ax.get_yticklabels(), row_colors):
        tl.set_color(rc); tl.set_fontweight("bold")
    plt.colorbar(im, ax=ax, label="tumor %")

    ax = axes[2]
    counts_s = comp_s.sum(axis=1)
    ax.barh(range(K), counts_s, color=row_colors, edgecolor="none")
    ax.set_yticks(range(K)); ax.set_yticklabels(y_labels, fontsize=FONT_SIZE)
    ax.invert_yaxis()
    ax.set_xlabel("# patches"); ax.set_title("niche size", fontweight="bold")
    for by in band_change:
        ax.axhline(by-0.5, color="black", linewidth=0.9, alpha=0.7)
    for tl, rc in zip(ax.get_yticklabels(), row_colors):
        tl.set_color(rc); tl.set_fontweight("bold")

    fig.suptitle(f"Sword UNFILTERED niches (K={K})   ·   {N:,} patches",
                  fontweight="bold", y=1.02)
    for ext in ("pdf","png","svg"):
        fig.savefig(f"{args.out_dir}/sword_niche_unfiltered_k24_summary.{ext}",
                    bbox_inches="tight", dpi=200 if ext=="png" else None)
    plt.close(fig)
    print(f"[nk24] wrote sword_niche_unfiltered_k24_summary", flush=True)

    # ---- per-view sorted heatmap (block-diagonal)
    for v in VIEWS:
        M = means_per_view[v]
        mu = M.mean(axis=0); sd = M.std(axis=0).clip(min=1e-8)
        Zn = (M - mu) / sd
        names = kept_names[v]
        picked = []; seen = set()
        for k in range(K):
            top = np.argsort(-Zn[k])
            n_added = 0
            for j in top:
                j = int(j)
                if j in seen: continue
                seen.add(j); picked.append((k, j)); n_added += 1
                if n_added >= args.top: break
        picked.sort(key=lambda x: (x[0], -Zn[x[0], x[1]]))
        col_idx = [p[1] for p in picked]; col_owner = [p[0] for p in picked]
        Zsel = Zn[:, col_idx]
        fig_w = max(11, 0.14 * Zsel.shape[1] + 2)
        fig_h = 0.30 * K + 2.0
        fig, ax = plt.subplots(1, 1, figsize=scale_figsize(fig_w, fig_h))
        vmax = float(np.abs(Zsel).max())
        im = ax.imshow(Zsel, aspect="auto", cmap=DIVERGING_CMAP, vmin=-vmax, vmax=vmax)
        ax.set_yticks(range(K)); ax.set_yticklabels([f"N{k}" for k in range(K)], fontsize=FONT_SIZE)
        ax.set_xticks(range(len(col_idx)))
        ax.set_xticklabels(names[col_idx], rotation=90, fontsize=FONT_SIZE)
        for x_, lbl in enumerate(ax.get_xticklabels()):
            lbl.set_color(colors[col_owner[x_]])
        prev = col_owner[0]
        for x_ in range(1, len(col_owner)):
            if col_owner[x_] != prev:
                ax.axvline(x_ - 0.5, color=TEXT_DARK, lw=0.8, alpha=0.6)
                prev = col_owner[x_]
        ax.set_title(f"Sword UNFILTERED niches (K={K})  ·  top {args.top} markers per niche  "
                     f"·  {VIEW_LABEL[v]}", fontweight="bold", color=VIEW_COLORS[v])
        plt.colorbar(im, ax=ax, label="z-score across niches", shrink=0.7)
        for ext in ("pdf","png"):
            fig.savefig(f"{args.out_dir}/sword_niche_unfiltered_k24_top_markers_{v}.{ext}",
                        bbox_inches="tight", dpi=200 if ext=="png" else None)
        plt.close(fig)
        print(f"  wrote sword_niche_unfiltered_k24_top_markers_{v}", flush=True)

    # ---- niche UMAP overlay (K=24 colors)
    if os.path.exists(args.umap):
        print("[nk24] UMAP overlay ...", flush=True)
        z = np.load(args.umap, allow_pickle=True)
        emb = z["emb"]
        assert emb.shape[0] == N, f"UMAP N={emb.shape[0]} != labels N={N}"
        fig, ax = plt.subplots(1, 1, figsize=scale_figsize(11, 9))
        rng = np.random.default_rng(0)
        ordr = rng.permutation(N)
        colors_k = np.asarray(NICHE_COLORS)
        for k in range(K):
            m = labels[ordr] == k
            ax.scatter(emb[ordr][m, 0], emb[ordr][m, 1], s=0.4, alpha=0.30,
                        c=[colors_k[k]], edgecolors="none", rasterized=True,
                        label=f"N{k}")
        ax.set_xlabel("UMAP-1", fontweight="bold"); ax.set_ylabel("UMAP-2", fontweight="bold")
        ax.set_title(f"Sword UNFILTERED niches on UMAP  ·  K={K}  ·  N={N:,}",
                      fontweight="bold")
        lg = ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5),
                        fontsize=FONT_SIZE, ncol=2, frameon=True, markerscale=6)
        for lh in lg.legend_handles: lh.set_alpha(1.0)
        for s in ("top","right"): ax.spines[s].set_visible(False)
        for ext in ("pdf","png","svg"):
            fig.savefig(f"{args.out_dir}/sword_niche_unfiltered_k24_umap.{ext}",
                        bbox_inches="tight", dpi=200 if ext=="png" else None)
        plt.close(fig)
        print("  wrote sword_niche_unfiltered_k24_umap", flush=True)

    print("[nk24] DONE", flush=True)


if __name__ == "__main__":
    main()
