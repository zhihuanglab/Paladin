"""Per-patient CNV-burden progression — SAME stacked-bar format as
sword_cnv_progression.py, but binning is per-patient (CNV_model.tsv
gene burden) instead of per-patch pooled CNV.

Layout: one figure per cohort, stacked bars over 10 CNV deciles, colors =
NICHE_COLORS (shared palette), highlighted niches boxed in red with
right-edge arrow labels.
"""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt

BASE = os.environ.get("SWORD_ROOT", "./sword_data")
CNV_TSV = os.environ.get("PALADIN_DATA", "./paladin_data") + "/CNV_model.tsv"
INPUT   = f"{BASE}/data/sword_input.h5"
NICHE   = f"{BASE}/data/sword_niche_unfiltered_k24.h5"
ANN     = f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json"
COHORTS = ["BRCA","COAD","ESCA","PRAD"]
N_BINS  = 10

import sys
sys.path.insert(0, f"{BASE}/scripts")
from figure_style import (
    COHORT_COLORS, NICHE_COLORS, FONT_SIZE, ADVERSE_COLOR, TEXT_DARK,
    apply_figure_style, scale_figsize, load_niche_annotations,
)
apply_figure_style()


# Highlighted niches per cohort — biology-key TUMOR movers, picked from ranked
# tumor-only Δ|frac|. Only |Δ| > 5% AND biologically meaningful directions
# (differentiation loss ↓, aggressive/dedifferentiated ↑, immune escape ↓).
HIGHLIGHT = {
    "BRCA": [4, 13, 22, 10],   # ↓luminal-secretory (−28.6%), ↑EMT+neural (+26%),
                                # ↓TLS/IFN-γ (−11%, immune escape), ↑proliferating (+12.6%)
    "COAD": [14, 1, 5],        # ↓goblet-tumor (−59%), ↑colonic-tumor (+34%),
                                # ↑mucinous-tumor (+24%)
    "ESCA": [10, 17, 7, 5],    # ↑proliferating (+10.3%), ↓Treg/myeloid (−7.1%),
                                # ↑COAD-colonic-invasion (+7.3%), ↓mucinous (−9.3%)
    "PRAD": [23, 19, 3],       # ↑KLK+ acinar (+59%), ↓acinar+basal (−54%),
                                # ↓generic acinar-tumor (−8%)
}


def load_per_patient():
    """Return {cohort: DataFrame with pid, n_patches, frac_N0..N23, cnv_burden}
    NICHE FRACTIONS ARE COMPUTED FROM TUMOR PATCHES ONLY (tumor_label == 1)."""
    print(f"[cnvpp] loading niche + slide_id + tumor_label ...", flush=True)
    with h5py.File(NICHE, "r") as fn:
        K = int(fn.attrs["K"])
        labels = fn["niche_labels"][:]
        offsets = {c: fn.attrs[f"offset_{c}"] for c in COHORTS}
    with h5py.File(INPUT, "r") as fi:
        sids = {c: fi[f"slide_id/{c}"][:].astype("U80") for c in COHORTS}
        tumor = {c: fi[f"tumor_label/{c}"][:] for c in COHORTS}
    print(f"[cnvpp] loading CNV_model.tsv ...", flush=True)
    df_cnv = pd.read_csv(CNV_TSV, sep="\t", index_col=0)
    burden = df_cnv.abs().mean(axis=0)
    burden.index = burden.index.str.upper()
    burden = burden.to_dict()

    per_c = {}
    for c in COHORTS:
        a, b = int(offsets[c][0]), int(offsets[c][1])
        lbl_c = labels[a:b]
        pid_full = pd.Series(sids[c]).str[:12].str.upper()
        t_c = tumor[c]
        keep = (t_c == 1)
        n_tumor = int(keep.sum())
        n_total = len(t_c)
        print(f"  {c}: {n_tumor:,}/{n_total:,} tumor patches ({n_tumor/n_total*100:.1f}%)",
              flush=True)
        df = pd.DataFrame({"pid": pid_full[keep].values, "niche": lbl_c[keep]})
        wide = (df.groupby(["pid","niche"]).size()
                  .unstack(fill_value=0)
                  .reindex(columns=range(K), fill_value=0))
        n = wide.sum(axis=1).astype(np.float64)
        frac = wide.div(n, axis=0).fillna(0.0)
        frac.columns = [f"frac_N{k}" for k in range(K)]
        frac.insert(0, "n_tumor_patches", n.astype(np.int64))
        frac = frac.reset_index()
        frac["cnv_burden"] = frac["pid"].map(burden)
        frac = frac.dropna(subset=["cnv_burden"])
        # drop patients with too few tumor patches (unreliable fractions)
        frac = frac[frac["n_tumor_patches"] >= 10]
        per_c[c] = frac
        print(f"  {c}: kept {len(frac):,} patients (>=10 tumor patches + CNV data)",
              flush=True)
    return per_c, K


def per_bin_composition(df, K):
    """Return (comp: (N_BINS, K), qb: bin edges, mean_burden: (N_BINS,))."""
    df = df.copy()
    df["bin"] = pd.qcut(df["cnv_burden"], q=N_BINS,
                         labels=range(N_BINS), duplicates="drop")
    comp = np.zeros((N_BINS, K), dtype=float)
    mean_b = np.zeros(N_BINS, dtype=float)
    for bi in range(N_BINS):
        sub = df[df["bin"] == bi]
        if len(sub) == 0: continue
        comp[bi] = sub[[f"frac_N{k}" for k in range(K)]].mean(axis=0).values
        mean_b[bi] = sub["cnv_burden"].median()
    return comp, mean_b


def plot_one_cohort(c, comp, mean_b, K, niche_short, out_dir):
    fig, ax = plt.subplots(1, 1, figsize=scale_figsize(6.5, 4.5))
    colors = np.asarray(NICHE_COLORS)
    bottom = np.zeros(N_BINS)
    bottoms_by_k = np.zeros((N_BINS, K), dtype=float)
    for k in range(K):
        bottoms_by_k[:, k] = bottom.copy()
        ax.bar(np.arange(N_BINS), comp[:, k], bottom=bottom, width=0.9,
                color=colors[k], edgecolor="white", lw=0.4)
        bottom += comp[:, k]

    # Red outline + right-edge annotation for HIGHLIGHT niches
    last_bi = N_BINS - 1
    for k in HIGHLIGHT.get(c, []):
        for bi in range(N_BINS):
            h = comp[bi, k]
            if h <= 0: continue
            ax.bar(bi, h, bottom=bottoms_by_k[bi, k], width=0.9,
                    color="none", edgecolor=ADVERSE_COLOR, lw=1.8, zorder=5)
        h_last = comp[last_bi, k]
        y_mid = bottoms_by_k[last_bi, k] + h_last / 2 if h_last > 0 \
                else bottoms_by_k[last_bi, k]
        ax.annotate(niche_short[k],
                     xy=(last_bi + 0.5, y_mid),
                     xytext=(last_bi + 1.2, y_mid),
                     fontsize=FONT_SIZE, color=ADVERSE_COLOR, fontweight="bold",
                     va="center", ha="left",
                     arrowprops=dict(arrowstyle="-",
                                     color=ADVERSE_COLOR, lw=1.0))

    ax.set_xlabel("CNV-burden decile   (early tumor → late tumor)")
    ax.set_ylabel("niche fraction")
    ax.set_title(f"{c}  ·  per-patient niche composition along CNV progression",
                  fontweight="bold", color=COHORT_COLORS.get(c, TEXT_DARK))
    ax.set_xticks(range(N_BINS))
    ax.set_xticklabels([f"B{i}" for i in range(N_BINS)])
    for s in ("top","right"): ax.spines[s].set_visible(False)
    ax.set_ylim(0, 1.0)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{out_dir}/sword_cnv_progression_per_patient_{c}.{ext}",
                    bbox_inches="tight", dpi=200 if ext=="png" else None)
    plt.close(fig)


def plot_combined_burden(per_cohort_mean, out_dir):
    fig, ax = plt.subplots(1, 1, figsize=scale_figsize(6.5, 4.5))
    for c in COHORTS:
        mb = per_cohort_mean[c]
        ax.plot(range(N_BINS), mb, marker="o", lw=1.8, markersize=6,
                 color=COHORT_COLORS.get(c, TEXT_DARK), label=c)
    ax.set_xlabel("CNV-burden decile")
    ax.set_ylabel("median CNV burden (mean|CNV|)")
    ax.set_xticks(range(N_BINS))
    ax.set_xticklabels([f"B{i}" for i in range(N_BINS)])
    ax.set_title("per-patient CNV-burden trajectory · all cohorts",
                  fontweight="bold")
    ax.legend(loc="best", fontsize=FONT_SIZE)
    for s in ("top","right"): ax.spines[s].set_visible(False)
    for ext in ("pdf","png","svg"):
        fig.savefig(f"{out_dir}/sword_cnv_progression_per_patient_burden_all.{ext}",
                    bbox_inches="tight", dpi=200 if ext=="png" else None)
    plt.close(fig)


def main():
    ann = json.load(open(ANN))["annotations"]
    niche_short = [ann[str(k)]["short"] for k in range(24)]
    per_c, K = load_per_patient()
    out_dir = f"{BASE}/figures"
    os.makedirs(out_dir, exist_ok=True)

    per_cohort_mean = {}
    for c in COHORTS:
        comp, mean_b = per_bin_composition(per_c[c], K)
        per_cohort_mean[c] = mean_b
        plot_one_cohort(c, comp, mean_b, K, niche_short, out_dir)
        print(f"[cnvpp] wrote sword_cnv_progression_per_patient_{c}.{{pdf,png,svg}}")

    plot_combined_burden(per_cohort_mean, out_dir)
    print(f"[cnvpp] wrote sword_cnv_progression_per_patient_burden_all.{{pdf,png,svg}}")

    # 2×2 combined panel (same as sword_cnv_shift_2x2.py style)
    fig, axes = plt.subplots(2, 2, figsize=scale_figsize(13, 9),
                              gridspec_kw={"wspace":0.30, "hspace":0.35})
    axes_flat = axes.flatten()
    for ci, c in enumerate(COHORTS):
        ax = axes_flat[ci]
        comp, mean_b = per_bin_composition(per_c[c], K)
        colors = np.asarray(NICHE_COLORS)
        bottom = np.zeros(N_BINS)
        bottoms_by_k = np.zeros((N_BINS, K), dtype=float)
        for k in range(K):
            bottoms_by_k[:, k] = bottom.copy()
            ax.bar(np.arange(N_BINS), comp[:, k], bottom=bottom, width=0.9,
                    color=colors[k], edgecolor="white", lw=0.3)
            bottom += comp[:, k]
        last_bi = N_BINS - 1
        for k in HIGHLIGHT.get(c, []):
            for bi in range(N_BINS):
                h = comp[bi, k]
                if h <= 0: continue
                ax.bar(bi, h, bottom=bottoms_by_k[bi, k], width=0.9,
                        color="none", edgecolor=ADVERSE_COLOR, lw=1.5, zorder=5)
            h_last = comp[last_bi, k]
            y_mid = bottoms_by_k[last_bi, k] + h_last / 2 if h_last > 0 \
                    else bottoms_by_k[last_bi, k]
            ax.annotate(niche_short[k],
                         xy=(last_bi + 0.5, y_mid),
                         xytext=(last_bi + 1.2, y_mid),
                         fontsize=FONT_SIZE-1, color=ADVERSE_COLOR,
                         fontweight="bold", va="center", ha="left",
                         arrowprops=dict(arrowstyle="-",
                                         color=ADVERSE_COLOR, lw=0.9))
        ax.set_xlabel("CNV-burden decile" if ci >= 2 else "")
        ax.set_ylabel("niche fraction" if ci % 2 == 0 else "")
        ax.set_title(f"{c}   (N={len(per_c[c])} patients)",
                      fontweight="bold", color=COHORT_COLORS.get(c, TEXT_DARK))
        ax.set_xticks(range(N_BINS))
        ax.set_xticklabels([f"B{i}" for i in range(N_BINS)])
        ax.set_ylim(0, 1.0)
        for s in ("top","right"): ax.spines[s].set_visible(False)
    fig.suptitle("Per-patient CNV progression · stacked niche composition",
                  fontweight="bold", y=1.005)
    plt.tight_layout()
    for ext in ("pdf","png","svg"):
        fig.savefig(f"{out_dir}/sword_cnv_progression_per_patient_2x2.{ext}",
                    bbox_inches="tight", dpi=200 if ext=="png" else None)
    plt.close(fig)
    print(f"[cnvpp] wrote sword_cnv_progression_per_patient_2x2.{{pdf,png,svg}}")


if __name__ == "__main__":
    main()
