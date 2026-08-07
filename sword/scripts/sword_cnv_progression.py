"""CNV-burden ranked tumor progression (no DPT).

Per cohort, for tumor patches only:
  - CNV burden per patch = mean(|CNV z-score|) over 2000 CNV features
  - rank all tumor patches by burden → 10 quantile bins (early → late)
  - compute niche composition per bin (stacked bars)
  - for each OTHER modality (RNA, methy, mirna, codex):
       Spearman(feature, burden) across tumor patches
       → top-N positive & negative correlates
       → per-bin mean of those top features (heatmap)
  - CNV-burden distribution per niche  (violin/box)

Cross-cohort:
  - Find features whose Spearman with CNV burden is significant in ALL 4 cohorts
    (pan-cancer progression markers) vs specific to 1 cohort (cancer-specific)

Outputs:
  data/sword_cnv_progression.h5
  data/sword_cnv_progression_toptable.csv
  figures/sword_cnv_progression_niche_shift_{cohort}.pdf
  figures/sword_cnv_progression_markers_{cohort}.pdf
  figures/sword_cnv_progression_shared_specific.pdf
  figures/sword_cnv_progression_niche_burden_violin.pdf
"""
from __future__ import annotations
import os, argparse, json, time, csv
import numpy as np
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import Patch
from scipy.stats import spearmanr
from figure_style import (
    COHORT_COLORS,
    DIVERGING_CMAP,
    FONT_SIZE,
    NICHE_COLORS,
    SHARED_COLOR,
    TEXT_DARK,
    VIEW_COLORS,
    WHITE,
    apply_figure_style,
    scale_figsize,
)

BASE = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data"))
COHORTS = ["BRCA","COAD","ESCA","PRAD"]
VIEWS  = ["rnaseq_bulk","methy_bulk","mirna_bulk","codex_protein"]      # progression view: skip CNV (that's the anchor)
VIEW_LABEL = {"rnaseq_bulk":"RNA","methy_bulk":"CpG-β","mirna_bulk":"miRNA","codex_protein":"CODEX"}
VOCAB_KEY = {"rnaseq_bulk":"rna_shared","methy_bulk":"methy_shared",
             "mirna_bulk":"mirna_shared","codex_protein":"protein_shared"}
apply_figure_style()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=f"{BASE}/data/sword_input.h5")
    ap.add_argument("--niche", default=f"{BASE}/data/sword_niche.h5")
    ap.add_argument("--vocab", default=""+BASE+"/data/omics_names.json")
    ap.add_argument("--out_h5", default=f"{BASE}/data/sword_cnv_progression.h5")
    ap.add_argument("--out_csv", default=f"{BASE}/data/sword_cnv_progression_toptable.csv")
    ap.add_argument("--out_dir", default=f"{BASE}/figures")
    ap.add_argument("--per_cohort", type=int, default=30_000,
                    help="max tumor patches per cohort (subsample for speed)")
    ap.add_argument("--n_bins", type=int, default=10)
    ap.add_argument("--top_per_view", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print("[cnv-prog] loading niche + offsets ...", flush=True)
    with h5py.File(args.niche, "r") as fn:
        offsets = {c: (int(fn.attrs[f"offset_{c}"][0]),
                        int(fn.attrs[f"offset_{c}"][1])) for c in COHORTS}
        niche_all = fn["niche_labels"][:]
        tumor_all = fn["tumor_label"][:]
    vocab = json.load(open(args.vocab))
    with h5py.File(args.input, "r") as fi:
        feature_idx = {v: fi[f"feature_idx/{v}"][:] for v in VIEWS + ["cnv_bulk"]}

    # ---- per-cohort: subsample tumor patches, compute CNV burden, rank + bin
    per_cohort = {}
    with h5py.File(args.input, "r") as fi:
        for c in COHORTS:
            a, b = offsets[c]
            L = niche_all[a:b]
            T = tumor_all[a:b]
            tumor_idx = np.where(T == 1)[0]
            take = min(args.per_cohort, tumor_idx.size)
            sub = np.sort(rng.choice(tumor_idx, take, replace=False))
            print(f"\n[cnv-prog] === {c} ===  tumor N={tumor_idx.size:,}  "
                  f"sub={take:,}", flush=True)

            # burden
            cnv = fi[f"cnv_bulk/{c}"]
            burden = np.empty(take, dtype=np.float32)
            for i in range(0, take, 4096):
                j = min(i + 4096, take)
                burden[i:j] = np.abs(cnv[sub[i:j]]).mean(axis=1)
            print(f"  CNV burden  min={burden.min():.3f}  med={np.median(burden):.3f}  "
                  f"max={burden.max():.3f}", flush=True)

            # rank → bin
            qb = np.quantile(burden, np.linspace(0, 1, args.n_bins+1))
            qb[-1] += 1e-9
            bin_idx = np.clip(np.digitize(burden, qb) - 1, 0, args.n_bins-1)

            # niche composition per bin
            K = int(niche_all.max()) + 1
            L_sub = L[sub]
            comp = np.zeros((args.n_bins, K), dtype=np.float32)
            for bi in range(args.n_bins):
                m = bin_idx == bi
                if not m.any(): continue
                for k in range(K):
                    comp[bi, k] = (L_sub[m] == k).sum() / m.sum()

            # per-view features vs burden (Spearman) — need to load features
            print("  loading per-view features and computing Spearman ...", flush=True)
            view_data = {}
            for v in VIEWS:
                D = fi[f"{v}/{c}"].shape[1]
                arr = np.empty((take, D), dtype=np.float32)
                for i in range(0, take, 4096):
                    j = min(i + 4096, take)
                    arr[i:j] = fi[f"{v}/{c}"][sub[i:j]]
                # Spearman: rank-based; use vectorised
                # rank of burden
                b_rank = burden.argsort().argsort().astype(np.float32)
                # rank each column
                arr_rank = np.empty_like(arr)
                # np.argsort per column then invert
                for k in range(arr.shape[1]):
                    arr_rank[:, k] = arr[:, k].argsort().argsort().astype(np.float32)
                # pearson on ranks = spearman
                b_c = b_rank - b_rank.mean()
                a_c = arr_rank - arr_rank.mean(axis=0)
                r = (a_c.T @ b_c) / (np.sqrt((a_c**2).sum(0)) * np.sqrt((b_c**2).sum()) + 1e-8)
                view_data[v] = {"arr": arr, "rho": r.astype(np.float32)}
                names = np.array(vocab[VOCAB_KEY[v]])[feature_idx[v]]
                view_data[v]["names"] = names
                top_pos = np.argsort(-r)[:args.top_per_view]
                top_neg = np.argsort( r)[:args.top_per_view]
                print(f"    {v}: rho range=[{r.min():.3f},{r.max():.3f}]  "
                      f"top+='{names[top_pos[0]]}'({r[top_pos[0]]:.3f})  "
                      f"top-='{names[top_neg[0]]}'({r[top_neg[0]]:.3f})", flush=True)

            per_cohort[c] = {"sub": sub, "burden": burden,
                              "bin_idx": bin_idx, "comp": comp,
                              "K": K, "view": view_data, "qb": qb, "L_sub": L_sub}

            # -------- figure 1a: niche composition shift (single panel) --------
            # Per-cohort independent palette: rank niches by their mean fraction
            # across bins within THIS cohort, assign the max-contrast colors to
            # the top niches and mute the tiny long-tail niches to soft grey.
            print("  plotting niche shift ...", flush=True)
            from figure_style import load_niche_annotations, ADVERSE_COLOR
            niche_short = load_niche_annotations(BASE)

            # Global 24-color palette indexed by niche_id — same color for the
            # same niche across every cohort figure (cross-cohort comparability).
            colors = np.asarray(NICHE_COLORS)

            # Key niches to highlight per cohort (biologically meaningful shifts)
            HIGHLIGHT = {
                "BRCA": [20, 1],   # TLS ↓, CT-Antigen (basal) ↑
                "COAD": [5, 23],   # Goblet-Mucin ↓, WNT-Tumor ↑
                "ESCA": [3, 9],    # Squamous ↓, Neutrophil-Inflamed ↑
                "PRAD": [0, 18],   # AR-Tumor ↓, Immune-Stroma ↑
            }.get(c, [])

            # No per-figure legend — palette is defined once in Fig 3c
            # (13_sword_niche_palette_legend). Keep the figure compact.
            fig, ax = plt.subplots(1, 1, figsize=scale_figsize(6.5, 4.5))
            bottom = np.zeros(args.n_bins)
            bottoms_by_k = np.zeros((args.n_bins, K), dtype=float)
            for k in range(K):
                bottoms_by_k[:, k] = bottom.copy()
                ax.bar(np.arange(args.n_bins), comp[:, k], bottom=bottom, width=0.9,
                       color=colors[k], edgecolor="white", lw=0.4)
                bottom += comp[:, k]

            # Red outline + arrow label for highlighted key niches
            last_bi = args.n_bins - 1
            for k in HIGHLIGHT:
                for bi in range(args.n_bins):
                    h = comp[bi, k]
                    if h <= 0: continue
                    ax.bar(bi, h, bottom=bottoms_by_k[bi, k], width=0.9,
                           color="none", edgecolor=ADVERSE_COLOR, lw=1.8,
                           zorder=5)
                # arrow → niche name at the right edge, pointing to the last-bin segment
                h_last = comp[last_bi, k]
                y_mid = bottoms_by_k[last_bi, k] + h_last / 2 if h_last > 0 else \
                        bottoms_by_k[last_bi, k]
                ax.annotate(niche_short[k],
                            xy=(last_bi + 0.5, y_mid),
                            xytext=(last_bi + 1.2, y_mid),
                            fontsize=FONT_SIZE, color=ADVERSE_COLOR,
                            fontweight="bold",
                            va="center", ha="left",
                            arrowprops=dict(arrowstyle="-", color=ADVERSE_COLOR, lw=1.0))

            ax.set_xlabel("CNV-burden quantile bin  (early tumor → late tumor)")
            ax.set_ylabel("niche fraction")
            ax.set_title(f"{c}  ·  niche composition along CNV-progression",
                          fontweight="bold", color=COHORT_COLORS[c])
            ax.set_xticks(range(args.n_bins))
            for s in ("top","right"): ax.spines[s].set_visible(False)
            for ext in ("pdf", "png", "svg"):
                fig.savefig(f"{args.out_dir}/sword_cnv_progression_niche_shift_{c}.{ext}",
                            bbox_inches="tight", dpi=200 if ext=="png" else None)
            plt.close(fig)

            # -------- figure 1b: mean CNV burden vs bin (separate) --------
            fig, ax = plt.subplots(1, 1, figsize=scale_figsize(4.5, 4.0))
            mean_burden = np.array([burden[bin_idx == bi].mean() for bi in range(args.n_bins)])
            ax.plot(range(args.n_bins), mean_burden, marker="o", color=COHORT_COLORS[c],
                    lw=1.8, markersize=6)
            ax.set_xlabel("CNV-burden quantile bin")
            ax.set_ylabel("mean CNV burden")
            ax.set_title(f"{c}  ·  bin CNV burden",
                          fontweight="bold", color=COHORT_COLORS[c])
            ax.set_xticks(range(args.n_bins))
            ax.grid(ls=":", alpha=0.3)
            for s in ("top","right"): ax.spines[s].set_visible(False)
            for ext in ("pdf", "png", "svg"):
                fig.savefig(f"{args.out_dir}/sword_cnv_progression_burden_{c}.{ext}",
                            bbox_inches="tight", dpi=200 if ext=="png" else None)
            plt.close(fig)

            # -------- figure 2: top progression markers per view (heatmap)  --------
            print("  plotting top markers ...", flush=True)
            fig, axes = plt.subplots(1, len(VIEWS), figsize=scale_figsize(4*len(VIEWS), 5.5),
                                      gridspec_kw={"wspace":0.32})
            for vi, v in enumerate(VIEWS):
                arr = view_data[v]["arr"]
                rho = view_data[v]["rho"]; names = view_data[v]["names"]
                top_pos = np.argsort(-rho)[:args.top_per_view]
                top_neg = np.argsort( rho)[:args.top_per_view]
                idx = np.concatenate([top_pos, top_neg[::-1]])
                # per-bin mean of these features (z within-view across bins)
                per_bin = np.zeros((args.n_bins, idx.size), dtype=np.float32)
                for bi in range(args.n_bins):
                    m = bin_idx == bi
                    if not m.any(): continue
                    per_bin[bi] = arr[m][:, idx].mean(axis=0)
                # z-score each column across bins
                mu = per_bin.mean(0); sd = per_bin.std(0).clip(min=1e-8)
                per_bin_z = (per_bin - mu) / sd
                ax = axes[vi]
                vmax = float(np.abs(per_bin_z).max())
                im = ax.imshow(per_bin_z.T, aspect="auto", cmap=DIVERGING_CMAP,
                               vmin=-vmax, vmax=vmax)
                ax.set_xticks(range(args.n_bins))
                ax.set_yticks(range(idx.size))
                ax.set_yticklabels([f"{names[j]}  ρ={rho[j]:+.2f}" for j in idx],
                                    fontsize=FONT_SIZE)
                ax.set_xlabel("CNV-progression bin", fontsize=FONT_SIZE)
                ax.set_title(VIEW_LABEL[v], fontweight="bold", color=VIEW_COLORS[v])
                for s in ("top","right"): ax.spines[s].set_visible(False)
                # separator between pos and neg groups
                ax.axhline(args.top_per_view - 0.5, color=TEXT_DARK, lw=0.8)
                plt.colorbar(im, ax=ax, label="z", shrink=0.75)

            fig.suptitle(f"{c}  ·  top {args.top_per_view} +/- progression markers per modality "
                         "(rank by |Spearman with CNV burden|)",
                          fontweight="bold", color=COHORT_COLORS[c], y=1.02)
            for ext in ("pdf","png"):
                fig.savefig(f"{args.out_dir}/sword_cnv_progression_markers_{c}.{ext}",
                            bbox_inches="tight", dpi=200 if ext=="png" else None)
            plt.close(fig)

    # ---- niche × CNV burden distribution (violin per niche per cohort)
    # ---- combined burden trajectory (all 4 cohorts on one figure) ----
    print("\n[cnv-prog] plotting combined CNV-burden trajectory (all cohorts) ...", flush=True)
    fig, ax = plt.subplots(1, 1, figsize=scale_figsize(6.5, 4.5))
    for c in COHORTS:
        r = per_cohort[c]
        mb = np.array([r["burden"][r["bin_idx"] == bi].mean()
                       for bi in range(args.n_bins)])
        ax.plot(range(args.n_bins), mb, marker="o", lw=1.8, markersize=6,
                color=COHORT_COLORS[c], label=c)
    ax.set_xlabel("CNV-burden quantile bin (early → late)")
    ax.set_ylabel("mean CNV burden")
    ax.set_title("CNV-burden trajectory per cohort",
                  fontweight="bold")
    ax.set_xticks(range(args.n_bins))
    ax.grid(ls=":", alpha=0.3)
    ax.legend(loc="upper left", frameon=True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{args.out_dir}/sword_cnv_progression_burden_all.{ext}",
                    bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)

    print("\n[cnv-prog] plotting per-niche CNV burden violin ...", flush=True)
    K = int(niche_all.max()) + 1
    fig, axes = plt.subplots(1, len(COHORTS), figsize=scale_figsize(4.2*len(COHORTS), 5),
                              sharey=True)
    for ci, c in enumerate(COHORTS):
        r = per_cohort[c]
        ax = axes[ci]
        data = [r["burden"][r["L_sub"] == k] for k in range(K)]
        vp = ax.violinplot(data, positions=range(K), showmedians=True, widths=0.85)
        for pc, k in zip(vp["bodies"], range(K)):
            pc.set_facecolor(NICHE_COLORS[k])
            pc.set_alpha(0.85)
        ax.set_xticks(range(K)); ax.set_xticklabels([f"N{k}" for k in range(K)])
        ax.set_xlabel("niche"); ax.set_title(f"{c}", color=COHORT_COLORS[c], fontweight="bold")
        if ci == 0: ax.set_ylabel("CNV burden")
        for s in ("top","right"): ax.spines[s].set_visible(False)
    fig.suptitle("Per-niche CNV-burden distribution (tumor patches only)",
                  fontweight="bold", y=1.005)
    for ext in ("pdf","png","svg"):
        fig.savefig(f"{args.out_dir}/sword_cnv_progression_niche_burden_violin.{ext}",
                    bbox_inches="tight", dpi=200 if ext=="png" else None)
    plt.close(fig)

    # ---- pan-cancer shared vs cancer-specific progression markers
    print("\n[cnv-prog] identifying shared vs specific progression markers ...", flush=True)
    # per view: build (feat, cohort) rho matrix
    shared_specific = {}
    for v in VIEWS:
        names = per_cohort[COHORTS[0]]["view"][v]["names"]
        n_feat = len(names)
        rho_mat = np.zeros((n_feat, len(COHORTS)), dtype=np.float32)
        for ci, c in enumerate(COHORTS):
            rho_mat[:, ci] = per_cohort[c]["view"][v]["rho"]
        # shared: all 4 cohorts have |rho|>0.1 AND same sign
        sign_consistent = ((rho_mat > 0.1).all(axis=1)) | ((rho_mat < -0.1).all(axis=1))
        # specific: only one cohort has |rho|>0.2 while others <0.05
        specific = np.zeros(n_feat, dtype=bool)
        specific_which = np.full(n_feat, -1, dtype=int)
        for ci in range(len(COHORTS)):
            others = np.setdiff1d(np.arange(len(COHORTS)), ci)
            m = (np.abs(rho_mat[:, ci]) > 0.20) & (np.abs(rho_mat[:, others]).max(axis=1) < 0.05)
            specific |= m
            specific_which[m] = ci
        shared_specific[v] = {"names": names, "rho_mat": rho_mat,
                                "shared": sign_consistent, "specific": specific,
                                "specific_which": specific_which}
        print(f"  {v}: shared={int(sign_consistent.sum())}   specific={int(specific.sum())}",
              flush=True)

    # figure: shared vs specific  (per view stacked bars + top-of-list annotations)
    fig, axes = plt.subplots(1, len(VIEWS), figsize=scale_figsize(4.5*len(VIEWS), 6),
                              gridspec_kw={"wspace":0.42})
    for vi, v in enumerate(VIEWS):
        ss = shared_specific[v]
        ax = axes[vi]
        # bar: counts shared vs per-cohort-specific
        cats = ["Shared\n(all 4)"] + [f"{c}-\nspecific" for c in COHORTS]
        cnts = [int(ss["shared"].sum())] + [int((ss["specific_which"] == ci).sum())
                                              for ci in range(len(COHORTS))]
        colors = [SHARED_COLOR] + [COHORT_COLORS[c] for c in COHORTS]
        ax.bar(cats, cnts, color=colors, edgecolor="none")
        for xi, v_ in enumerate(cnts):
            ax.text(xi, v_ + 1, str(v_), ha="center", fontsize=FONT_SIZE, fontweight="bold")
        ax.set_ylabel("# features"); ax.set_title(VIEW_LABEL[v],
                       fontweight="bold", color=VIEW_COLORS[v])
        for s in ("top","right"): ax.spines[s].set_visible(False)
    fig.suptitle("Pan-cancer SHARED vs cancer-SPECIFIC progression markers  "
                 "(Spearman(feature, CNV burden) rules: shared=|ρ|>0.1 all cohorts + same sign; "
                 "specific=|ρ|>0.2 in only one cohort, |ρ|<0.05 elsewhere)",
                  fontweight="bold", y=1.02, fontsize=FONT_SIZE)
    for ext in ("pdf","png","svg"):
        fig.savefig(f"{args.out_dir}/sword_cnv_progression_shared_specific.{ext}",
                    bbox_inches="tight", dpi=200 if ext=="png" else None)
    plt.close(fig)

    # ---- CSV top table
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        header = ["view", "type", "cohort_or_all", "feature", "rho_BRCA","rho_COAD","rho_ESCA","rho_PRAD"]
        w.writerow(header)
        for v in VIEWS:
            ss = shared_specific[v]
            # shared: sort by mean |rho|
            shared_idx = np.where(ss["shared"])[0]
            means = np.mean(np.abs(ss["rho_mat"][shared_idx]), axis=1)
            for j in shared_idx[np.argsort(-means)][:30]:
                r = ss["rho_mat"][j]
                w.writerow([v, "shared", "ALL", ss["names"][j]] + [f"{r[ci]:+.3f}" for ci in range(len(COHORTS))])
            # specific
            for ci, c in enumerate(COHORTS):
                spec_idx = np.where(ss["specific_which"] == ci)[0]
                if spec_idx.size == 0: continue
                for j in spec_idx[np.argsort(-np.abs(ss["rho_mat"][spec_idx, ci]))][:15]:
                    r = ss["rho_mat"][j]
                    w.writerow([v, "specific", c, ss["names"][j]] + [f"{r[co]:+.3f}" for co in range(len(COHORTS))])
    print(f"[cnv-prog] wrote {args.out_csv}", flush=True)

    # ---- h5 raw for reuse
    with h5py.File(args.out_h5, "w") as fo:
        for c, r in per_cohort.items():
            g = fo.create_group(c)
            g.create_dataset("sub", data=r["sub"])
            g.create_dataset("burden", data=r["burden"])
            g.create_dataset("bin_idx", data=r["bin_idx"])
            g.create_dataset("niche_comp_per_bin", data=r["comp"])
            g.create_dataset("qbins", data=r["qb"])
            for v in VIEWS:
                gv = g.create_group(v)
                gv.create_dataset("rho",   data=r["view"][v]["rho"])
                gv.create_dataset("names", data=np.array([s.encode() for s in r["view"][v]["names"]]))
    print(f"[cnv-prog] wrote {args.out_h5}", flush=True)
    print("[cnv-prog] DONE", flush=True)


if __name__ == "__main__":
    main()
