"""Spatial scatter prototypes across CNV-progression stages.

For each cohort (BRCA + PRAD):
  1. Split patients into early / mid / late CNV bins (bottom-20%, mid-20%, top-20%
     by CNV burden).
  2. Compute centroid niche-fraction vector per bin.
  3. Pick the PATIENT whose niche-fraction vector is closest to the centroid
     (Euclidean distance) as the "prototype" for that bin.
  4. From that patient's slides, pick the one with the most tumor patches.
  5. Render 3 spatial scatters per cohort in one 2×3 panel (rows = cohort,
     cols = early / mid / late).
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

COHORTS = ["BRCA", "PRAD"]
BIN_LABEL = ["early (low CNV)", "mid (median CNV)", "late (high CNV)"]
K = 24

# Key niches highlighted in sword_cnv_progression_per_patient — used to score
# prototype representativeness across CNV stages. Same as the red-boxed niches.
KEY_NICHES = {
    "BRCA": [4, 13, 22, 10],   # ↓luminal-secretory ↑EMT+neural ↓TLS/IFN-γ ↑proliferating
    "COAD": [14, 1, 5],        # ↓goblet-tumor ↑colonic-tumor ↑mucinous
    "ESCA": [10, 17, 7, 5],    # ↑proliferating ↓Treg/myeloid ↑COAD-invasion ↓mucinous
    "PRAD": [23, 19, 3],       # ↑KLK+ acinar ↓acinar+basal ↓generic acinar-tumor
}

import sys
sys.path.insert(0, f"{BASE}/scripts")
from figure_style import (
    COHORT_COLORS, NICHE_COLORS, TEXT_DARK, FONT_SIZE,
    apply_figure_style, scale_figsize,
)
apply_figure_style()


def load_patient_niche_fracs(c):
    """Return (df with pid, cnv_burden, n_tumor, frac_N0..N23)."""
    with h5py.File(NICHE, "r") as fn:
        labels = fn["niche_labels"][:]
        off = fn.attrs[f"offset_{c}"]
    with h5py.File(INPUT, "r") as fi:
        sids = fi[f"slide_id/{c}"][:].astype("U80")
        tumor = fi[f"tumor_label/{c}"][:]
    lbl = labels[int(off[0]):int(off[1])]
    keep = (tumor == 1)
    pid_full = pd.Series(sids).str[:12].str.upper()
    df = pd.DataFrame({"pid": pid_full[keep].values, "niche": lbl[keep]})
    wide = (df.groupby(["pid","niche"]).size()
              .unstack(fill_value=0)
              .reindex(columns=range(K), fill_value=0))
    n = wide.sum(axis=1).astype(np.float64)
    frac = wide.div(n, axis=0).fillna(0.0)
    frac.columns = [f"frac_N{k}" for k in range(K)]
    frac["n_tumor"] = n.astype(int)
    frac = frac.reset_index()
    df_cnv = pd.read_csv(CNV, sep="\t", index_col=0)
    burden = df_cnv.abs().mean(axis=0)
    burden.index = burden.index.str.upper()
    burden = burden.to_dict()
    frac["cnv_burden"] = frac["pid"].map(burden)
    frac = frac.dropna(subset=["cnv_burden"])
    frac = frac[frac["n_tumor"] >= 300]     # need enough tumor patches for viz
    return frac


def pick_prototype_slide(df_c, cohort):
    """Prototype selection based on KEY niches highlighted in the CNV figure.

    For each bin (early / mid / late by CNV decile), pick the patient whose
    KEY-NICHE fraction vector is closest to that bin's KEY-niche centroid.
    This forces the visualization to reflect the direction of the progression
    signal (highlighted niches in the stacked-bar figure), not incidental
    background niches.
    """
    key_ids = KEY_NICHES.get(cohort, list(range(K)))
    key_cols = [f"frac_N{k}" for k in key_ids]
    lo_hi = df_c["cnv_burden"].quantile([0.20, 0.40, 0.60, 0.80]).values
    bins = {
        "early (low CNV)": df_c[df_c["cnv_burden"] <= lo_hi[0]],
        "mid (median CNV)": df_c[(df_c["cnv_burden"] >= lo_hi[1]) &
                                    (df_c["cnv_burden"] <= lo_hi[2])],
        "late (high CNV)":  df_c[df_c["cnv_burden"] >= lo_hi[3]],
    }
    picks = []
    for label, sub in bins.items():
        if len(sub) == 0:
            picks.append((None, None, label, None)); continue
        centroid = sub[key_cols].mean(axis=0).values
        dist = np.linalg.norm(sub[key_cols].values - centroid, axis=1)
        best_i = int(np.argmin(dist))
        best_row = sub.iloc[best_i]
        picks.append((best_row["pid"], None, label,
                       float(sub["cnv_burden"].mean())))
    return picks


def resolve_slide_id(cohort, pid):
    """Return the slide_id with the most patches for a given patient."""
    with h5py.File(INPUT, "r") as fi:
        sids = fi[f"slide_id/{cohort}"][:].astype("U80")
    mask = pd.Series(sids).str[:12].str.upper() == pid
    if not mask.any(): return None
    counts = pd.Series(sids[mask]).value_counts()
    return counts.index[0]


def plot_slide(ax, cohort, slide_id, label, cnv_burden, niche_short,
                 key_ids=None):
    with h5py.File(INPUT, "r") as fi:
        sids = fi[f"slide_id/{cohort}"][:].astype("U80")
        coords_all = fi[f"coords/{cohort}"][:]
        tumor_all = fi[f"tumor_label/{cohort}"][:]
    with h5py.File(NICHE, "r") as fn:
        off = fn.attrs[f"offset_{cohort}"]
        labels_all = fn["niche_labels"][int(off[0]):int(off[1])]
    mask = (sids == slide_id)
    coords = coords_all[mask]; niches = labels_all[mask]
    tumor  = tumor_all[mask]
    if len(coords) == 0:
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes,
                 ha="center", va="center"); ax.set_axis_off(); return
    for k in np.unique(niches):
        m = niches == k
        ax.scatter(coords[m, 0], coords[m, 1], s=6,
                    c=[NICHE_COLORS[k]], edgecolors="none",
                    alpha=0.90, rasterized=True)
    ax.set_aspect("equal"); ax.invert_yaxis()
    tum_pct = 100 * (tumor == 1).mean()
    pid = "-".join(slide_id.split("-")[:3])
    # Compact base title (cohort · stage · patient info)
    ax.set_title(f"{cohort} · {label}\n{pid}  N={len(niches):,}  "
                 f"CNV≈{cnv_burden:.3f}  tumor%={tum_pct:.0f}",
                 fontweight="bold", fontsize=FONT_SIZE, color=TEXT_DARK)

    # Key-niche fractions as SEPARATE COLORED LINES above the plot,
    # one line per niche, colored by NICHE_COLORS
    if key_ids is not None:
        u, cnt = np.unique(niches, return_counts=True)
        cnt_map = dict(zip(u.tolist(), cnt.tolist()))
        total = len(niches)
        # start slightly above the top spine, walk down each line
        y0 = 1.02
        dy = 0.055
        for i, k in enumerate(key_ids):
            frac = cnt_map.get(k, 0) / total * 100
            name = niche_short[k] if 0 <= k < len(niche_short) else f"N{k}"
            ax.text(1.02, y0 - i * dy, f"■ {name}: {frac:.0f}%",
                     transform=ax.transAxes,
                     fontsize=FONT_SIZE - 1, fontweight="bold",
                     color=NICHE_COLORS[k], va="top", ha="left",
                     family="Arial")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ("top","right","bottom","left"): ax.spines[s].set_visible(False)


def main():
    ann = json.load(open(ANN))["annotations"]
    niche_short = [ann[str(k)]["short"] for k in range(K)]

    # per-cohort prototype picks
    all_picks = {}
    for c in COHORTS:
        df_c = load_patient_niche_fracs(c)
        print(f"\n[proto {c}] {len(df_c)} patients w/ >=300 tumor patches + CNV",
              flush=True)
        picks = pick_prototype_slide(df_c, c)
        for pid, _, label, mean_b in picks:
            sid = resolve_slide_id(c, pid) if pid else None
            print(f"  {label:<25} pid={pid}  slide={sid[:36] if sid else 'NA'}  "
                  f"mean bin burden={mean_b}", flush=True)
            all_picks.setdefault(c, []).append((pid, sid, label, mean_b))

    # ------------------------------------------------------------
    # 2×3 panel: rows = BRCA, PRAD  ·  cols = early / mid / late
    # ------------------------------------------------------------
    # Larger figure + more horizontal spacing so key-niche legend on right
    # (colored lines) has room without overlapping the neighbor panel.
    fig, axes = plt.subplots(2, 3, figsize=scale_figsize(19, 11),
                              gridspec_kw={"wspace":0.45, "hspace":0.35})
    for ri, c in enumerate(COHORTS):
        for ci, (pid, sid, label, mean_b) in enumerate(all_picks[c]):
            ax = axes[ri, ci]
            if sid is None:
                ax.text(0.5, 0.5, f"no data\n{label}", transform=ax.transAxes,
                        ha="center", va="center"); ax.set_axis_off(); continue
            plot_slide(ax, c, sid, label, mean_b, niche_short,
                        key_ids=KEY_NICHES.get(c))

    fig.suptitle("Spatial niche prototype  ·  CNV-progression stages  "
                 "(BRCA + PRAD)",
                  fontweight="bold", y=1.005)
    plt.tight_layout()
    out = f"{BASE}/figures/sword_spatial_prototypes_by_cnv_2x3"
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight",
                    dpi=200 if ext == "png" else None)
    plt.close(fig)
    print(f"\n[proto] wrote {out}.{{pdf,png,svg}}")


if __name__ == "__main__":
    main()
