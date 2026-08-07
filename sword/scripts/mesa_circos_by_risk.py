"""MESA circos for BRCA patients split by Cox risk-score (LOW vs HIGH),
matching the maximally-selected cutoff used by sword_brca_km_survival.

Produces per-patch DataFrame → spot_cellfreq → cooc/freq CSVs saved to
data/mesa_circos_BRCA_riskLOW_{cooc,freq}.csv (and same for HIGH).
"""
from __future__ import annotations
import os, json, warnings
import numpy as np, pandas as pd, h5py
warnings.filterwarnings("ignore")

BASE = os.environ.get("SWORD_ROOT", "./sword_data")
INPUT = f"{BASE}/data/sword_input.h5"
NICHE = f"{BASE}/data/sword_niche_unfiltered_k24.h5"
ANN   = f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json"
K = 24
COHORT = "BRCA"

import sys
sys.path.insert(0, f"{BASE}/scripts")
from figure_style import NICHE_COLORS
from mesa.ecospatial import spot_cellfreq


# ---------- 1. Load per-patient niche fractions (all patches — mirrors KM script) ----------
print("[risk-circos] loading BRCA niche fracs + Cox risk score ...", flush=True)
with h5py.File(NICHE, "r") as fn:
    labels = fn["niche_labels"][:]
    off = fn.attrs[f"offset_{COHORT}"]
with h5py.File(INPUT, "r") as fi:
    sids = fi[f"slide_id/{COHORT}"][:].astype("U80")
    coords = fi[f"coords/{COHORT}"][:]
    tumor = fi[f"tumor_label/{COHORT}"][:]
lbl = labels[int(off[0]):int(off[1])]

df_all = pd.DataFrame({
    "x": coords[:, 0].astype(np.float64),
    "y": coords[:, 1].astype(np.float64),
    "niche_id": lbl.astype(int),
    "slide_id": sids,
    "patient_id": pd.Series(sids).str[:12].str.upper().values,
})

# per-patient niche fractions (ALL patches — same basis as KM)
pat_frac = (df_all.groupby(["patient_id","niche_id"]).size()
             .unstack(fill_value=0)
             .reindex(columns=range(K), fill_value=0))
pat_n = pat_frac.sum(axis=1).astype(float)
pat_frac = pat_frac.div(pat_n, axis=0).fillna(0.0)

# Cox coefs
cox = pd.read_csv(f"{BASE}/data/sword_cox_lasso_brca_coefs.csv").sort_values("niche")
brca_ids = cox["niche"].astype(int).tolist()
coefs = cox["coef"].values.astype(np.float64)
X = pat_frac[brca_ids].values
Xz = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
risk = Xz @ coefs
risk_df = pd.DataFrame({"patient_id": pat_frac.index, "risk": risk})

# ---------- 2. Load KM cutoff (recompute best cutoff, same logic as sword_brca_km_survival) ----------
from lifelines.statistics import logrank_test
surv = pd.read_csv(f"{BASE}/data/tcga_brca_survival.csv")
surv["patient_id"] = surv["patient_id"].str.upper()
surv["event"] = surv["OS_STATUS"].apply(lambda s: 1 if "DECEASED" in str(s).upper() else 0)
m = risk_df.merge(surv[["patient_id","OS_MONTHS","event"]], on="patient_id").dropna()
print(f"[risk-circos] {len(m)} patients with survival + risk", flush=True)

cuts = np.quantile(m["risk"], np.linspace(0.10, 0.90, 81))
def _chi(rk, c):
    hi = rk >= c; lo = rk < c
    if hi.sum() < 20 or lo.sum() < 20: return -np.inf
    r = logrank_test(m["OS_MONTHS"][hi], m["OS_MONTHS"][lo],
                     event_observed_A=m["event"][hi], event_observed_B=m["event"][lo])
    return float(r.test_statistic)
chis = np.array([_chi(m["risk"].values, c) for c in cuts])
best_cut = float(cuts[int(np.nanargmax(chis))])
print(f"[risk-circos] best cutoff = {best_cut:.4f}", flush=True)

# ---------- 3. Assign LOW/HIGH risk to each BRCA slide ----------
m["risk_group"] = np.where(m["risk"] >= best_cut, "HIGH", "LOW")
pid_to_grp = dict(zip(m["patient_id"], m["risk_group"]))
df_all["risk_group"] = df_all["patient_id"].map(pid_to_grp)
df_all = df_all.dropna(subset=["risk_group"])
print(df_all.groupby("risk_group")[["slide_id","patient_id"]].nunique())

# ---------- 4. Prepare MESA input format ----------
ann = json.load(open(ANN))["annotations"]
label_by_niche = {int(k): f"N{int(k)}:{v['short'][:14]}" for k, v in ann.items()}
df_all["niche_name"] = df_all["niche_id"].map(label_by_niche)


def run_circos(grp_str, out_prefix):
    sub = df_all[df_all["risk_group"] == grp_str].copy()
    # drop tiny slides
    n_per = sub.groupby("slide_id").size()
    keep = n_per[n_per >= 300].index.tolist()
    sub = sub[sub["slide_id"].isin(keep)]
    lib_ids = keep
    print(f"\n[risk-circos] === {grp_str}  {len(lib_ids)} slides ({len(sub):,} patches)",
          flush=True)
    freq, cooc = spot_cellfreq(
        spatial_data=sub, scale=20,
        library_key="slide_id", library_id=lib_ids,
        spatial_key=["x","y"], cluster_key="niche_name",
        spots="hot", p_value=0.05, combination=2, top=15, mode="MoranI",
    )
    freq.to_csv(f"{BASE}/data/{out_prefix}_freq.csv")
    cooc.to_csv(f"{BASE}/data/{out_prefix}_cooc.csv")
    print(f"[risk-circos] wrote {out_prefix}_{{cooc,freq}}.csv (freq {freq.shape}, cooc {cooc.shape})",
          flush=True)


for g in ("LOW", "HIGH"):
    run_circos(g, f"mesa_circos_BRCA_risk{g}")
print("\n[risk-circos] all done.")
