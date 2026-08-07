"""Rank-sum (Wilcoxon) one-vs-rest per niche per feature on 1.81M patches.
FDR-BH within each niche + effect-size filter → keep only significantly
UPREGULATED features. Redraw the K=24 multi-modal signature heatmap with
named niches (sorted BRCA→COAD→ESCA→PRAD→shared) using only the filtered
features.

GPU rank-sum via cupy argsort per column (one view at a time).

Outputs:
  data/sword_k24_ranksum_stats.h5      (log2fc, z, p, fdr per niche per feature per view)
  figures/sword_niche_k24_multimodal_signature_ranksum.{pdf,png,svg}
"""
from __future__ import annotations
import os, json, time
import numpy as np
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib import cm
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
EFFECT_MIN = 0.5        # standardized mean diff (Cohen's-d-like)
FP_TOP = 6              # top-N per (niche, modality) after filter
apply_figure_style()


def bh_fdr(p):
    """Vectorised BH per row (K, D)."""
    p = np.asarray(p, dtype=np.float64)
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
    print("[rs] loading niche labels + input ...", flush=True)
    with h5py.File(f"{BASE}/data/sword_niche_unfiltered_k24.h5", "r") as fn:
        K = int(fn.attrs["K"])
        labels = fn["niche_labels"][:]
    N = labels.shape[0]
    sel = None   # no subsample — full 20.5M patches

    with h5py.File(f"{BASE}/data/sword_input.h5", "r") as fi:
        feat_idx = {v: fi[f"feature_idx/{v}"][:] for v in VIEWS}
    vocab = json.load(open(""+BASE+"/data/omics_names.json"))
    kept_names = {v: np.array(vocab[VOCAB_KEY[v]])[feat_idx[v]] for v in VIEWS}
    offsets = {}
    with h5py.File(f"{BASE}/data/sword_niche.h5", "r") as f0:
        for c in COHORTS:
            offsets[c] = (int(f0.attrs[f"offset_{c}"][0]), int(f0.attrs[f"offset_{c}"][1]))

    n_in = np.bincount(labels, minlength=K).astype(np.int64)
    n_out = N - n_in
    print(f"  K={K}  N={N:,}  n_in={n_in.tolist()}", flush=True)

    import cupy as cp
    labels_gpu = cp.asarray(labels.astype(np.int32))

    stats = {}   # view -> dict(log2fc, effect, z, p, fdr) each (K, D_v)
    for v in VIEWS:
        print(f"[rs] view {v} ...", flush=True)
        t0 = time.time()
        # Load view: full concat, then subsample rows (if sel provided)
        with h5py.File(f"{BASE}/data/sword_input.h5", "r") as fi:
            X_parts = []
            for c in COHORTS:
                a, b = offsets[c]
                X_parts.append(fi[f"{v}/{c}"][:])
            X = np.concatenate(X_parts, axis=0)
        if sel is not None:
            X = X[sel]
        D = X.shape[1]
        print(f"  loaded X={X.shape}  t={time.time()-t0:.1f}s", flush=True)

        X = X.astype(np.float32)      # keep in RAM (~14 GB max for RNA/methy/cnv)
        # per-column global rank (1..N, ties get average → use argsort^2 approx)
        # Chunked over feature columns to bound VRAM (~8 GB per chunk)
        CHUNK_D = max(1, int(2.5e9 / (N * 4)))     # ~2.5 GB per chunk of Xc
        print(f"  ranking in chunks of {CHUNK_D} features ...", flush=True)
        # buffers
        sum_rank_in = np.zeros((K, D), dtype=np.float64)
        mean_in = np.zeros((K, D), dtype=np.float64)
        m2_in = np.zeros((K, D), dtype=np.float64)     # sum of x^2 in-niche
        # global mean/var accumulators (from Welford-style pass over chunks)
        gmean_acc = np.zeros(D, dtype=np.float64)
        gsq_acc   = np.zeros(D, dtype=np.float64)
        col_start = 0
        while col_start < D:
            col_end = min(col_start + CHUNK_D, D)
            Xc = cp.asarray(X[:, col_start:col_end])               # (N, dc) transferred fresh
            # Global rank per column: argsort then argsort gives rank in [0, N-1]
            order = cp.argsort(Xc, axis=0)
            ranks = cp.empty_like(order, dtype=cp.float32)
            cols = cp.arange(Xc.shape[1])
            # scatter positional index into rank matrix
            rows = cp.arange(N).reshape(-1, 1)
            ranks[order, cols[None, :]] = rows.astype(cp.float32)
            ranks = ranks + 1.0    # 1..N
            # per-niche sum
            for k in range(K):
                mask = (labels_gpu == k)
                if not int(mask.sum()): continue
                sub = Xc[mask]
                sum_rank_in[k, col_start:col_end] = float_cpu(ranks[mask].sum(axis=0))
                mean_in[k, col_start:col_end]  = float_cpu(sub.mean(axis=0))
                m2_in[k, col_start:col_end]    = float_cpu((sub * sub).sum(axis=0))
            # global mean / mean-of-squares for pooled sd
            gmean_acc[col_start:col_end] = float_cpu(Xc.sum(axis=0))
            gsq_acc[col_start:col_end]   = float_cpu((Xc * Xc).sum(axis=0))
            del order, ranks, Xc
            cp.get_default_memory_pool().free_all_blocks()
            col_start = col_end
        # global mean/var per feature
        gmean = gmean_acc / N
        gvar  = gsq_acc / N - gmean ** 2
        del X
        cp.get_default_memory_pool().free_all_blocks()

        # U-statistic and z from rank sums
        # U = sum_rank_in - n_in*(n_in+1)/2
        n_in_col = n_in.reshape(-1, 1)
        n_out_col = n_out.reshape(-1, 1)
        U = sum_rank_in - n_in_col * (n_in_col + 1) / 2.0
        mu_U = n_in_col * n_out_col / 2.0
        sd_U = np.sqrt(n_in_col * n_out_col * (n_in_col + n_out_col + 1) / 12.0)
        # continuity correction: z = (U - 0.5 - mu_U) / sd_U for upregulated
        z = (U - mu_U) / sd_U
        # two-sided p-value via normal
        from scipy.stats import norm
        p = 2 * norm.sf(np.abs(z))
        fdr = bh_fdr(p)

        # log2 fold-change (guard negatives with shifted-log)
        shift = np.abs(gmean.min()) + 1.0
        mean_out = (gmean * N - mean_in * n_in_col) / n_out_col
        log2fc = np.log2((mean_in + shift) / (mean_out + shift))
        # standardized mean diff (Cohen's-d approx)
        pooled_sd = np.sqrt(gvar + 1e-8)
        effect = (mean_in - mean_out) / pooled_sd

        stats[v] = {"log2fc": log2fc.astype(np.float32),
                    "effect": effect.astype(np.float32),
                    "z":       z.astype(np.float32),
                    "p":       p.astype(np.float32),
                    "fdr":     fdr,
                    "mean_in": mean_in.astype(np.float32),
                    "gmean":   gmean.astype(np.float32),
                    "gvar":    gvar.astype(np.float32)}
        print(f"  view {v} done  t={time.time()-t0:.1f}s", flush=True)

    # save
    with h5py.File(f"{BASE}/data/sword_k24_ranksum_stats.h5", "w") as fo:
        fo.attrs["K"] = K
        for v in VIEWS:
            g = fo.create_group(v)
            for kk, vv in stats[v].items():
                g.create_dataset(kk, data=vv)
            g.create_dataset("feature_names",
                              data=np.array([s.encode() for s in kept_names[v]]))
    print(f"[rs] wrote data/sword_k24_ranksum_stats.h5", flush=True)

    # ==================== plot filtered signature ====================
    print("[rs] building filtered signature ...", flush=True)
    # sorted niche order (same as final_figures/05)
    summary = None
    from pandas import read_csv
    summary = read_csv(f"{BASE}/data/sword_niche_unfiltered_k24_summary_table.csv")
    fracs = summary[[f"frac_{c}" for c in COHORT_ORDER]].values / 100.0
    tumor_pct = summary[[f"tumor%_{c}" for c in COHORT_ORDER]].values / 100.0
    dom_idx = fracs.argmax(axis=1)
    dom_frac = fracs.max(axis=1)
    dom_tumor = np.array([tumor_pct[i, dom_idx[i]] for i in range(K)])
    shared = dom_frac < 0.60
    ord_key = np.where(shared, 4, dom_idx)
    row_order = np.lexsort((-dom_tumor, ord_key))
    ann = json.load(open(f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json",
                          encoding="utf-8"))["annotations"]
    short = {int(k): ann[k]["short"] for k in ann}

    all_cols = []
    for v in VIEWS:
        fdr = stats[v]["fdr"]
        eff = stats[v]["effect"]
        log2fc = stats[v]["log2fc"]
        z_val = stats[v]["z"]
        names = kept_names[v]
        for k in range(K):
            # filter: FDR < 0.05, effect > EFFECT_MIN, upregulated (mean_in > mean_out)
            passed = (fdr[k] < FDR_MAX) & (eff[k] > EFFECT_MIN) & (log2fc[k] > 0)
            if not passed.any(): continue
            cand = np.where(passed)[0]
            # rank by effect (largest first)
            order = cand[np.argsort(-eff[k, cand])]
            n_added = 0
            for j in order:
                all_cols.append({"view": v, "j": int(j), "owner": k,
                                 "name": str(names[int(j)]),
                                 "eff": float(eff[k, int(j)]),
                                 "log2fc": float(log2fc[k, int(j)]),
                                 "fdr": float(fdr[k, int(j)])})
                n_added += 1
                if n_added >= FP_TOP: break

    print(f"  total feature-columns kept: {len(all_cols)}", flush=True)
    if not all_cols:
        print("[rs] NO features passed filter — relax thresholds"); return

    # sort by (row_position, view, -effect)
    view_order = {v: i for i, v in enumerate(VIEWS)}
    row_pos = {int(row_order[i]): i for i in range(K)}
    all_cols.sort(key=lambda d: (row_pos[d["owner"]], view_order[d["view"]], -d["eff"]))

    # de-dup features per view: if same (view,j) picked by multiple niches, keep first occurrence
    seen = set()
    filtered = []
    for c in all_cols:
        k_ = (c["view"], c["j"])
        if k_ in seen: continue
        seen.add(k_)
        filtered.append(c)
    all_cols = filtered
    print(f"  after de-dup: {len(all_cols)}", flush=True)

    # display matrix: use standardized effect (mean_in - mean_out)/pooled_sd
    Z_disp = np.zeros((K, len(all_cols)), dtype=np.float32)
    for c, col in enumerate(all_cols):
        Z_disp[:, c] = stats[col["view"]]["effect"][:, col["j"]]
    Z_disp = Z_disp[row_order]
    row_labels = [f"N{k:>2}  {short[k]}" for k in row_order]
    ord_key_sorted = ord_key[row_order]

    fig_w = max(14, 0.15 * len(all_cols) + 3.0)
    fig, ax = plt.subplots(1, 1, figsize=scale_figsize(fig_w, 0.45 * K + 3.0))
    vmax = float(np.percentile(np.abs(Z_disp), 99))
    im = ax.imshow(Z_disp, aspect="auto", cmap=DIVERGING_CMAP, vmin=-vmax, vmax=vmax)
    ax.set_yticks(range(K)); ax.set_yticklabels(row_labels, fontsize=FONT_SIZE, fontweight="bold")
    for k in range(K):
        j = int(np.argmax(fracs[row_order[k]]))
        color = SHARED_COLOR if ord_key_sorted[k] == 4 else COHORT_COLORS[COHORT_ORDER[j]]
        ax.get_yticklabels()[k].set_color(color)
    # cohort-block dividers on rows
    for i in range(1, K):
        if ord_key_sorted[i] != ord_key_sorted[i - 1]:
            ax.axhline(i - 0.5, color=TEXT_DARK, linewidth=1.2)
    ax.set_xticks(range(len(all_cols)))
    ax.set_xticklabels([c["name"] for c in all_cols], rotation=90, fontsize=FONT_SIZE)
    for xi, lbl in enumerate(ax.get_xticklabels()):
        lbl.set_color(VIEW_COLORS[all_cols[xi]["view"]])
    # niche-owner / view block separators on columns
    prev_owner = all_cols[0]["owner"]; prev_view = all_cols[0]["view"]
    for xi in range(1, len(all_cols)):
        if all_cols[xi]["owner"] != prev_owner:
            ax.axvline(xi - 0.5, color=TEXT_DARK, lw=1.0)
            prev_owner = all_cols[xi]["owner"]; prev_view = all_cols[xi]["view"]
        elif all_cols[xi]["view"] != prev_view:
            ax.axvline(xi - 0.5, color=NEUTRAL_MID, lw=0.4, ls="--")
            prev_view = all_cols[xi]["view"]
    ax.set_title(f"Sword niches (K={K})  ·  multi-modal signature — significantly UPREGULATED features only\n"
                 f"per (niche, modality) top-{FP_TOP} with  Wilcoxon rank-sum  FDR<{FDR_MAX}  AND  effect(Cohen's d) > {EFFECT_MIN}  "
                 f"(kept {len(all_cols)} features)  ·  rows sorted BRCA→COAD→ESCA→PRAD→shared then by tumor%",
                 fontweight="bold", fontsize=FONT_SIZE)
    handles = [Patch(color=VIEW_COLORS[v], label=VIEW_LABEL[v]) for v in VIEWS]
    ax.legend(handles=handles, bbox_to_anchor=(1.005, 1), loc="upper left",
              frameon=True, fontsize=FONT_SIZE, title="Modality")
    plt.colorbar(im, ax=ax, label="standardized mean-diff (Cohen's d)",
                 shrink=0.55, pad=0.10)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{BASE}/figures/sword_niche_k24_multimodal_signature_ranksum.{ext}",
                    bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print("[rs] DONE", flush=True)


def float_cpu(x):
    try:
        return x.get()
    except AttributeError:
        return np.asarray(x)


if __name__ == "__main__":
    main()
