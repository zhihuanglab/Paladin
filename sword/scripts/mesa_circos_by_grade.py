"""Niche-niche spatial interaction circos per BRCA Nottingham grade.

Pipeline (following https://mesa-py.readthedocs.io ecospatial tutorial):
  1. Build per-patch DataFrame: [x, y, niche_id, slide_id] for BRCA
  2. Merge with TCGA-BRCA_tumor_grade.csv → keep Grade 1/2/3 slides
  3. For each grade group:
     - mesa.ecospatial.spot_cellfreq() → cell_abundance + co-occurrence
     - mesa.ecospatial.create_circos_plot() → circos of niche interactions
     - Save to figures/mesa_circos_grade{n}.{pdf,png,svg}
"""
from __future__ import annotations
import os, json, warnings
import numpy as np
import pandas as pd
import h5py
warnings.filterwarnings("ignore")

BASE = os.environ.get("SWORD_ROOT", "./sword_data")
INPUT = f"{BASE}/data/sword_input.h5"
NICHE = f"{BASE}/data/sword_niche_unfiltered_k24.h5"
ANN   = f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json"
GRADE = f"{BASE}/data/TCGA-BRCA_tumor_grade.csv"

import sys
sys.path.insert(0, f"{BASE}/scripts")
from figure_style import NICHE_COLORS, apply_figure_style
apply_figure_style()

from mesa.ecospatial import spot_cellfreq, create_circos_plot
import matplotlib as mpl
import matplotlib.pyplot as plt

# ---------- 1. Load BRCA patch data ----------
print("[circos] loading BRCA patches ...", flush=True)
with h5py.File(NICHE, "r") as fn:
    labels = fn["niche_labels"][:]
    off_b = fn.attrs["offset_BRCA"]
with h5py.File(INPUT, "r") as fi:
    sids = fi["slide_id/BRCA"][:].astype("U80")
    coords = fi["coords/BRCA"][:]
    tumor = fi["tumor_label/BRCA"][:]
labels = labels[int(off_b[0]):int(off_b[1])]
print(f"  {len(labels):,} BRCA patches", flush=True)

df_all = pd.DataFrame({
    "x": coords[:, 0].astype(np.float64),
    "y": coords[:, 1].astype(np.float64),
    "niche_id": labels.astype(int),
    "slide_id": sids,
    "patient_id": pd.Series(sids).str[:12].str.upper().values,
    "tumor_label": tumor,
})

# ---------- 2. Merge grade ----------
print("[circos] merging tumor grade ...", flush=True)
grade = pd.read_csv(GRADE)
grade["patient_id"] = grade["case_id"].str.upper()
grade = grade[grade["tumor_grade"].isin(["Grade 1", "Grade 2", "Grade 3"])]
grade = grade[["patient_id", "tumor_grade"]]
df_all = df_all.merge(grade, on="patient_id", how="inner")
print(f"  after grade filter: {len(df_all):,} patches from "
      f"{df_all['slide_id'].nunique()} slides / {df_all['patient_id'].nunique()} patients",
      flush=True)
print(df_all.groupby("tumor_grade")[["slide_id","patient_id"]].nunique().rename(
    columns={"slide_id":"n_slides","patient_id":"n_patients"}))

# Optional: annotation for niche name mapping (used as node labels)
ann = json.load(open(ANN))["annotations"]
niche_name = {int(k): f"N{int(k)}:{v['short'][:14]}" for k, v in ann.items()}
df_all["niche_name"] = df_all["niche_id"].map(niche_name)
# hex color per niche name for consistent circos node colors
import matplotlib.colors as mcolors
color_hex = {niche_name[k]: mcolors.to_hex(NICHE_COLORS[k]) for k in range(24)}


def run_circos_for_grade(grade_str, out_prefix):
    sub = df_all[df_all["tumor_grade"] == grade_str].copy()
    lib_ids = sub["slide_id"].unique().tolist()
    print(f"\n[circos] === {grade_str}  N={len(lib_ids)} slides  ({len(sub):,} patches) ===",
          flush=True)
    if len(lib_ids) < 5:
        print("  too few slides — skip"); return

    # Drop slides with too few patches (unstable grid → empty spatial weights)
    n_per = sub.groupby("slide_id").size()
    keep_slides = n_per[n_per >= 300].index.tolist()
    sub = sub[sub["slide_id"].isin(keep_slides)]
    lib_ids = keep_slides
    print(f"  kept {len(lib_ids)} slides with >=300 patches "
          f"({len(sub):,} patches)", flush=True)
    if len(lib_ids) < 5:
        print("  too few slides after filter — skip"); return

    # spot_cellfreq expects spatial_key as list of column names for x, y
    # scale=0.05 → 20×20 grid per slide (per tutorial defaults)
    freq, cooc = spot_cellfreq(
        spatial_data=sub,
        scale=20,   # 20×20 grid per slide (scale = # cells per axis)
        library_key="slide_id",
        library_id=lib_ids,
        spatial_key=["x","y"],
        cluster_key="niche_name",
        spots="hot",
        p_value=0.05,
        combination=2,
        top=15,
        mode="MoranI",
    )
    print(f"  cell_abundance shape={freq.shape}  co-occurrence shape={cooc.shape}", flush=True)

    # create_circos_plot creates a fig then closes it after save; call 3x
    save_path = f"{BASE}/figures/{out_prefix}"
    for ext in ("pdf", "png", "svg"):
        create_circos_plot(
            df=cooc,
            cell_type_colors_hex=color_hex,
            cell_abundance=freq,
            threshold=0.05,
            edge_weights_scaler=42,
            node_weights_scaler=10000,
            figure_size=(9, 9),
            save_path=f"{save_path}.{ext}",
        )
    # save co-occurrence table for the record
    cooc.to_csv(f"{BASE}/data/{out_prefix}_cooc.csv")
    freq.to_csv(f"{BASE}/data/{out_prefix}_freq.csv")
    print(f"  wrote {out_prefix}.{{pdf,png,svg}} + _cooc.csv + _freq.csv", flush=True)


for g_i, g in enumerate(["Grade 1", "Grade 2", "Grade 3"], 1):
    run_circos_for_grade(g, f"mesa_circos_BRCA_grade{g_i}")

print("\n[circos] all grades done.")
