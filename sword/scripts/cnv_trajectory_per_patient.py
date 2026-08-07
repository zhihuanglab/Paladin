"""Per-patient CNV-burden trajectory of niche proportions.

For each patient:
  1. CNV burden = mean(|CNV log-ratio|) across all genes from CNV_model.tsv
  2. Niche fractions = fraction of that patient's patches in each of K=24 niches
For each cohort:
  3. Bin patients by CNV burden (decile / quantile)
  4. Per bin: mean niche fraction across patients
  5. Plot line trajectory (niche fraction vs CNV bin) — one panel per cohort

Also emits a combined 4-cohort panel + per-cohort CSV of trajectory.
"""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt

BASE = os.environ.get("SWORD_ROOT", "./sword_data")
CNV  = os.environ.get("PALADIN_DATA", "./paladin_data") + "/CNV_model.tsv"
INPUT = f"{BASE}/data/sword_input.h5"
NICHE = f"{BASE}/data/sword_niche_unfiltered_k24.h5"
ANN   = f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json"
COHORTS = ["BRCA","COAD","ESCA","PRAD"]
N_BINS  = 10

import sys
sys.path.insert(0, f"{BASE}/scripts")
from figure_style import (
    COHORT_COLORS, NICHE_COLORS, TEXT_DARK,
    apply_figure_style, scale_figsize,
)
apply_figure_style()


def load_patient_cnv_burden():
    """Return {patient_id (upper, TCGA-XX-YYYY): CNV burden}."""
    print(f"[cnv-traj] loading {CNV} ...", flush=True)
    df = pd.read_csv(CNV, sep="\t", index_col=0)
    # patients are columns
    burden = df.abs().mean(axis=0)   # mean(|CNV|) per column
    burden.index = burden.index.str.upper()
    print(f"  {len(burden):,} patients   burden median={burden.median():.3f}",
          flush=True)
    return burden.to_dict()


def load_niche_by_patient():
    """Aggregate patches per patient across cohorts → dict{cohort: DataFrame}
    with columns [patient_id, n_patches, frac_N0 .. frac_N23]."""
    print(f"[cnv-traj] loading niche labels + slide_id ...", flush=True)
    with h5py.File(NICHE, "r") as fn:
        K = int(fn.attrs["K"])
        labels = fn["niche_labels"][:]
        offsets = {c: fn.attrs[f"offset_{c}"] for c in COHORTS}
    with h5py.File(INPUT, "r") as fi:
        sids = {c: fi[f"slide_id/{c}"][:].astype("U80") for c in COHORTS}

    out = {}
    for c in COHORTS:
        a, b = int(offsets[c][0]), int(offsets[c][1])
        lbl_c = labels[a:b]
        sids_c = sids[c]
        # patient ID = first 12 chars of slide_id ('TCGA-XX-YYYY')
        pid = pd.Series(sids_c).str[:12].str.upper()
        df = pd.DataFrame({"pid": pid.values, "niche": lbl_c})
        # count per (patient, niche) then normalize
        wide = (df.groupby(["pid","niche"]).size()
                  .unstack(fill_value=0)
                  .reindex(columns=range(K), fill_value=0))
        n = wide.sum(axis=1).astype(np.float64)
        frac = wide.div(n, axis=0).fillna(0.0)
        frac.columns = [f"frac_N{k}" for k in range(K)]
        frac.insert(0, "n_patches", n.astype(np.int64))
        frac = frac.reset_index()
        out[c] = frac
        print(f"  {c}: {len(frac):,} patients  ({frac['n_patches'].sum():,} patches)",
              flush=True)
    return out, K


def main():
    ann = json.load(open(ANN))["annotations"]
    niche_short = [ann[str(k)]["short"] for k in range(24)]

    burden = load_patient_cnv_burden()
    per_c_frac, K = load_niche_by_patient()
    NICHE = [f"frac_N{k}" for k in range(K)]

    # ---------- per cohort: merge + bin ----------
    traj_all = {}     # {cohort: DataFrame (bin × niche)}
    fig, axes = plt.subplots(2, 2, figsize=scale_figsize(14, 10),
                              gridspec_kw={"wspace":0.25, "hspace":0.30})
    axes_flat = axes.flatten()
    for ci, c in enumerate(COHORTS):
        ax = axes_flat[ci]
        df = per_c_frac[c].copy()
        df["cnv_burden"] = df["pid"].map(burden)
        n_before = len(df)
        df = df.dropna(subset=["cnv_burden"])
        print(f"[cnv-traj] {c}: {len(df):,}/{n_before:,} patients w/ CNV data",
              flush=True)
        if len(df) < 20:
            ax.text(0.5, 0.5, f"{c}: too few patients", transform=ax.transAxes,
                    ha="center", va="center")
            ax.set_axis_off(); continue
        # bin by quantile (equal-N per bin)
        df["bin"] = pd.qcut(df["cnv_burden"], q=N_BINS,
                             labels=range(N_BINS), duplicates="drop")
        # mean niche fraction per bin
        traj = df.groupby("bin", observed=True)[NICHE].mean()
        traj.index = [f"B{int(b)}" for b in traj.index]
        # burden midpoint per bin
        bin_burden = df.groupby("bin", observed=True)["cnv_burden"].median()
        traj_all[c] = traj

        # plot: stack lines (all K niches) colored by NICHE_COLORS
        for k in range(K):
            ax.plot(range(len(traj)), traj[f"frac_N{k}"],
                     "-o", markersize=4, linewidth=1.5,
                     color=NICHE_COLORS[k], alpha=0.85,
                     label=f"N{k}: {niche_short[k][:18]}" if ci == 3 else None)
        ax.set_xticks(range(len(traj)))
        ax.set_xticklabels([f"{b:.2f}" for b in bin_burden.values],
                            rotation=45, fontsize=8)
        ax.set_xlabel("CNV burden (per-patient, binned by decile)")
        ax.set_ylabel("mean niche fraction")
        ax.set_title(f"{c}   (N={len(df):,} patients)",
                      fontweight="bold", color=COHORT_COLORS.get(c, TEXT_DARK))
        ax.grid(True, alpha=0.15, linestyle="--")
        for s in ("top","right"): ax.spines[s].set_visible(False)

    # legend outside (rightmost panel)
    lg = axes_flat[3].legend(loc="center left", bbox_to_anchor=(1.05, 0.5),
                              fontsize=6, ncol=2, frameon=True)

    fig.suptitle("Per-patient CNV-burden trajectory of niche proportions   "
                 f"·  K={K} niches  ·  {N_BINS} deciles per cohort",
                 fontweight="bold", y=1.00)
    plt.tight_layout()
    out_dir = f"{BASE}/figures"
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{out_dir}/sword_cnv_trajectory_per_patient.{ext}",
                    bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print(f"[cnv-traj] wrote sword_cnv_trajectory_per_patient.{{pdf,png,svg}}")

    # save trajectory CSVs
    for c, tr in traj_all.items():
        tr.to_csv(f"{BASE}/data/sword_cnv_trajectory_{c}.csv")
    print(f"[cnv-traj] wrote per-cohort trajectory CSVs to {BASE}/data/")


if __name__ == "__main__":
    main()
