"""One-vs-rest Welch t-test per (niche × feature), GPU-accelerated (matmul).

Full 20.5 M patches, no subsample. For each of 24 niches vs the rest,
computes log2FC + Cohen's d + Welch's t → two-sided p → BH-FDR per niche.
Filters to significantly UPregulated features (FDR < 0.05 and effect > 0.5)
and renders the same K=24 multi-modal signature heatmap.

Complexity: O(N × D × K) via `onehot.T @ X` (matmul) — no argsort. Runs in
seconds per view (vs ~10 min for rank-sum). VRAM stays under ~4 GB per chunk.
"""
from __future__ import annotations
import os, json, time
import numpy as np
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from figure_style import (
    COHORT_COLORS,
    DIVERGING_CMAP,
    FONT_SIZE,
    NEUTRAL_MID,
    SHARED_COLOR,
    TEXT_DARK,
    VIEW_COLORS,
    apply_figure_style,
    scale_figsize,
)

BASE = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data"))
COHORTS = ["BRCA", "COAD", "ESCA", "PRAD"]
VIEWS = ["rnaseq_bulk", "methy_bulk", "cnv_bulk", "mirna_bulk", "codex_protein"]
VIEW_LABEL = {"rnaseq_bulk": "RNA", "methy_bulk": "CpG-β",
              "cnv_bulk": "CNV", "mirna_bulk": "miRNA",
              "codex_protein": "CODEX"}
VOCAB_KEY = {"rnaseq_bulk": "rna_shared", "methy_bulk": "methy_shared",
             "cnv_bulk": "cnv_shared", "mirna_bulk": "mirna_shared",
             "codex_protein": "protein_shared"}
COHORT_ORDER = ["BRCA", "COAD", "ESCA", "PRAD"]
FDR_MAX = 0.05
EFFECT_MIN = 0.5
FP_TOP = 6
apply_figure_style()


def bh_fdr(p):
    K_, D_ = p.shape
    fdr = np.empty_like(p)
    for k in range(K_):
        pk = p[k]
        order = np.argsort(pk)
        ranked = pk[order]
        adj = ranked * D_ / (np.arange(D_) + 1)
        adj = np.minimum.accumulate(adj[::-1])[::-1].clip(max=1)
        out = np.empty_like(adj)
        out[order] = adj
        fdr[k] = out
    return fdr.astype(np.float32)


def main():
    print("[tt] loading niche labels + input ...", flush=True)
    with h5py.File(f"{BASE}/data/sword_niche_unfiltered_k24.h5", "r") as fn:
        K = int(fn.attrs["K"])
        labels = fn["niche_labels"][:]
    N = labels.shape[0]

    with h5py.File(f"{BASE}/data/sword_input.h5", "r") as fi:
        feat_idx = {v: fi[f"feature_idx/{v}"][:] for v in VIEWS}
    vocab = json.load(open(f"{BASE}/data/omics_names.json"))
    kept_names = {v: np.array(vocab[VOCAB_KEY[v]])[feat_idx[v]] for v in VIEWS}
    offsets = {}
    with h5py.File(f"{BASE}/data/sword_niche.h5", "r") as f0:
        for c in COHORTS:
            offsets[c] = (int(f0.attrs[f"offset_{c}"][0]),
                          int(f0.attrs[f"offset_{c}"][1]))

    n_in = np.bincount(labels, minlength=K).astype(np.int64)
    n_out = N - n_in
    print(f"  K={K}  N={N:,}  n_in={n_in.tolist()}", flush=True)

    import cupy as cp
    # Build one-hot (N, K) sparse-friendly via COO indexing; keep as float32.
    # Memory: N × K × 4 = 20.5M × 24 × 4 = 1.97 GB VRAM — acceptable.
    print("[tt] building one-hot (N, K) on GPU ...", flush=True)
    labels_gpu = cp.asarray(labels.astype(np.int32))
    onehot = cp.zeros((N, K), dtype=cp.float32)
    onehot[cp.arange(N), labels_gpu] = 1.0
    n_in_gpu = onehot.sum(axis=0)                  # (K,) same as n_in
    n_out_gpu = float(N) - n_in_gpu                # (K,)

    stats = {}   # view -> dict(log2fc, effect, t, p, fdr) each (K, D_v)
    for v in VIEWS:
        print(f"[tt] view {v} ...", flush=True)
        t0 = time.time()
        # Concat cohorts (row order matches labels)
        with h5py.File(f"{BASE}/data/sword_input.h5", "r") as fi:
            X_parts = []
            for c in COHORTS:
                X_parts.append(fi[f"{v}/{c}"][:])
            X = np.concatenate(X_parts, axis=0).astype(np.float32)
        D = X.shape[1]
        print(f"  loaded X={X.shape}  t={time.time()-t0:.1f}s", flush=True)

        # Chunk columns to keep peak VRAM low (~2 GB Xc + 2 GB onehot + accumulators)
        CHUNK_D = max(32, int(2.0e9 / (N * 4)))    # ~2 GB per chunk of Xc
        sum_in  = cp.zeros((K, D), dtype=cp.float64)
        sq_in   = cp.zeros((K, D), dtype=cp.float64)
        col_start = 0
        while col_start < D:
            col_end = min(col_start + CHUNK_D, D)
            Xc = cp.asarray(X[:, col_start:col_end])                    # (N, dc) fp32
            # per-niche sums via matmul (K, dc)
            sum_in[:, col_start:col_end] = (onehot.T @ Xc).astype(cp.float64)
            sq_in[:, col_start:col_end]  = (onehot.T @ (Xc * Xc)).astype(cp.float64)
            del Xc
            cp.get_default_memory_pool().free_all_blocks()
            col_start = col_end
        # global (across all patches) totals
        sum_all = sum_in.sum(axis=0)                                     # (D,)
        sq_all  = sq_in.sum(axis=0)
        # per-niche mean/var + rest mean/var
        n_in_col  = n_in_gpu.reshape(-1, 1)
        n_out_col = n_out_gpu.reshape(-1, 1)
        mean_in  = sum_in  / n_in_col                                    # (K, D)
        sq_out   = sq_all - sq_in
        sum_out  = sum_all - sum_in
        mean_out = sum_out / n_out_col
        var_in   = (sq_in  / n_in_col)  - mean_in ** 2
        var_out  = (sq_out / n_out_col) - mean_out ** 2
        var_in   = cp.clip(var_in,  1e-8, None)
        var_out  = cp.clip(var_out, 1e-8, None)

        # Welch's t + df
        se       = cp.sqrt(var_in / n_in_col + var_out / n_out_col)
        tstat    = (mean_in - mean_out) / se
        # For large N, use standard-normal p (df >> 30). Two-sided.
        # (avoids Student-t CDF on GPU)
        from scipy.stats import norm
        p = 2.0 * norm.sf(np.abs(cp.asnumpy(tstat)))
        fdr = bh_fdr(p)

        # log2FC (shift-log to allow negatives)
        gmean = cp.asnumpy(sum_all / N)
        gvar  = cp.asnumpy(sq_all  / N) - gmean ** 2
        shift = float(abs(gmean.min())) + 1.0
        log2fc = np.log2((cp.asnumpy(mean_in) + shift) /
                          (cp.asnumpy(mean_out) + shift))
        # Cohen's d (pooled sd)
        pooled_sd = np.sqrt(cp.asnumpy((var_in + var_out) / 2.0) + 1e-8)
        effect = (cp.asnumpy(mean_in) - cp.asnumpy(mean_out)) / pooled_sd

        stats[v] = {"log2fc": log2fc.astype(np.float32),
                    "effect": effect.astype(np.float32),
                    "t":      cp.asnumpy(tstat).astype(np.float32),
                    "p":      p.astype(np.float32),
                    "fdr":    fdr}
        # free per-view GPU
        del sum_in, sq_in, sum_all, sq_all, mean_in, mean_out, var_in, var_out
        cp.get_default_memory_pool().free_all_blocks()
        del X
        print(f"  view {v} DONE  t={time.time()-t0:.1f}s", flush=True)

    # -------------------------------------------------------------------
    # Save stats to h5
    # -------------------------------------------------------------------
    out_h5 = f"{BASE}/data/sword_k24_ttest_stats.h5"
    with h5py.File(out_h5, "w") as fo:
        for v in VIEWS:
            g = fo.create_group(v)
            for k, arr in stats[v].items():
                g.create_dataset(k, data=arr)
            g.create_dataset("feature_names", data=np.array(kept_names[v], dtype="S"))
        fo.attrs["K"] = K
        fo.attrs["N"] = N
        fo.attrs["fdr_max"] = FDR_MAX
        fo.attrs["effect_min"] = EFFECT_MIN
    print(f"[tt] wrote {out_h5}", flush=True)

    # -------------------------------------------------------------------
    # Filter significantly UPregulated features (FDR<0.05, effect>0.5)
    # then render the multi-modal signature heatmap
    # -------------------------------------------------------------------
    # ---- niche row ordering (BRCA→COAD→ESCA→PRAD→shared, tumor%-sorted)
    import pandas as pd
    summary = pd.read_csv(f"{BASE}/data/sword_niche_unfiltered_k24_summary_table.csv")
    fracs_meta = summary[[f"frac_{c}" for c in COHORT_ORDER]].values
    tumor_pct = summary[[f"tumor%_{c}" for c in COHORT_ORDER]].values / 100.0
    dom_idx = fracs_meta.argmax(axis=1)
    dom_frac = fracs_meta.max(axis=1)
    dom_tumor = np.array([tumor_pct[i, dom_idx[i]] for i in range(K)])
    shared = dom_frac < 0.60
    ord_key = np.where(shared, 4, dom_idx)
    row_order = np.lexsort((-dom_tumor, ord_key))

    ann_path = f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json"
    if os.path.exists(ann_path):
        ann = json.load(open(ann_path))["annotations"]
        niche_short = [f"N{k}: {ann[str(k)]['short']}" for k in range(K)]
    else:
        niche_short = [f"N{k}" for k in range(K)]

    # Per-niche per-view top-N features passing filter, aggregated to global heatmap
    per_view_cells = {}
    for v in VIEWS:
        fdr_v = stats[v]["fdr"]         # (K, D)
        eff_v = stats[v]["effect"]
        log2_v = stats[v]["log2fc"]
        names = kept_names[v]
        cells = {}
        for k in range(K):
            mask = (fdr_v[k] < FDR_MAX) & (eff_v[k] > EFFECT_MIN)
            if not mask.any():
                cells[k] = []; continue
            # score = effect * (-log10 p) rank top-N
            score = eff_v[k, mask] * -np.log10(np.maximum(stats[v]["p"][k, mask], 1e-300))
            order = np.argsort(-score)[:FP_TOP]
            cells[k] = [(names[np.where(mask)[0][i]], float(eff_v[k, np.where(mask)[0][i]]),
                          float(log2_v[k, np.where(mask)[0][i]]),
                          float(stats[v]["fdr"][k, np.where(mask)[0][i]])) for i in order]
        per_view_cells[v] = cells

    # Flatten to a matrix for heatmap: rows=niches (sorted), cols = concatenated top-N per view
    row_labels = [niche_short[k] for k in row_order]
    col_labels = []
    col_view = []
    col_effect = []
    heat = []
    for v in VIEWS:
        # union of top-N feature names across niches for this view (preserve niche order top-N)
        seen = {}
        for k in row_order:
            for name, eff, l2, f in per_view_cells[v].get(k, []):
                if name not in seen:
                    seen[name] = len(seen)
        # build effect matrix (K, |seen|)
        idx_v = np.array([np.where(kept_names[v] == n)[0][0] for n in seen.keys()])
        eff_mat = stats[v]["effect"][:, idx_v]
        # take rows in order
        eff_mat = eff_mat[row_order]
        # clip
        eff_mat = np.clip(eff_mat, -3, 3)
        heat.append(eff_mat)
        col_labels.extend(list(seen.keys()))
        col_view.extend([v] * len(seen))
    if not heat:
        print("[tt] no significant markers found — skipping heatmap")
        return
    heat_mat = np.concatenate(heat, axis=1)
    print(f"[tt] heatmap shape = {heat_mat.shape}  ({len(col_labels)} features)",
          flush=True)

    # -------------------------------------------------------------------
    # Plot heatmap (same style as ranksum figure)
    # -------------------------------------------------------------------
    ncol = heat_mat.shape[1]
    fig_w = min(24, max(10, ncol * 0.18))
    fig_h = max(6, K * 0.32 + 2.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(heat_mat, aspect="auto", cmap=DIVERGING_CMAP,
                    vmin=-3, vmax=3, interpolation="nearest")
    ax.set_yticks(range(K))
    ax.set_yticklabels(row_labels, fontsize=FONT_SIZE-1)
    ax.set_xticks(range(ncol))
    ax.set_xticklabels(col_labels, fontsize=FONT_SIZE-3, rotation=90)
    # view-band header
    x0 = 0
    for v in VIEWS:
        w = col_view.count(v)
        if w == 0: continue
        c = VIEW_COLORS.get(v, "#666")
        ax.axhspan(-1, -0.5, xmin=x0/ncol, xmax=(x0+w)/ncol,
                    color=c, alpha=0.7, clip_on=False)
        ax.text((x0 + w/2)/ncol, -0.55, VIEW_LABEL[v],
                ha="center", va="bottom", fontsize=FONT_SIZE, fontweight="bold",
                transform=ax.get_xaxis_transform())
        x0 += w
    ax.set_title(f"K=24 multi-modal signatures · Welch t-test · N={N:,} patches\n"
                 f"significantly UP: FDR<{FDR_MAX} & effect>{EFFECT_MIN} · top {FP_TOP}/niche/view",
                 fontweight="bold", pad=25)
    cbar = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.02)
    cbar.set_label("Cohen's d (in-vs-rest)", fontsize=FONT_SIZE)
    plt.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{BASE}/figures/sword_niche_k24_multimodal_signature_ttest.{ext}",
                    bbox_inches="tight", dpi=200 if ext == "png" else None)
    print(f"[tt] wrote sword_niche_k24_multimodal_signature_ttest.{{pdf,png,svg}}")


if __name__ == "__main__":
    main()
