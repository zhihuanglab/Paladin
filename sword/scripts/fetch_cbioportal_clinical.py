"""Fetch TCGA clinical metadata from cBioPortal for BRCA and COAD.

Writes wide per-patient tables:
  data/tcga_clinical_brca.csv  columns: patient_id, PAM50, ER, PR, HER2
  data/tcga_clinical_coad.csv  columns: patient_id, STAGE, CMS, MSI

No auth needed. Reference: https://www.cbioportal.org/api/swagger-ui/
"""
from __future__ import annotations
import os, sys, argparse, time
import requests
import pandas as pd
import numpy as np

BASE = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data"))
API  = "https://www.cbioportal.org/api"

# Multiple studies per cohort — pan_can_atlas has the good SUBTYPE/PAM50 field,
# but hormone-receptor IHC lives only in the firehose-legacy 'brca_tcga' study.
# We pull from all studies and merge (pan_can_atlas takes priority for shared fields).
STUDIES = {
    "BRCA": [
        "brca_tcga_pan_can_atlas_2018",   # has SUBTYPE = PAM50
        "brca_tcga",                       # has ER_STATUS_BY_IHC, PR_STATUS_BY_IHC, IHC_HER2
    ],
    "COAD": [
        "coadread_tcga_pan_can_atlas_2018",  # has SUBTYPE (CIN/MSI/GS/POLE) — also serves as MSI proxy
    ],
}

# attributes we want out per cohort (canonical name -> possible cBioPortal ids to search for)
WANTED = {
    "BRCA": {
        "PAM50": ["SUBTYPE"],  # values like 'BRCA_LumA' — strip 'BRCA_'
        "ER":    ["ER_STATUS_BY_IHC"],
        "PR":    ["PR_STATUS_BY_IHC"],
        "HER2":  ["IHC_HER2"],
    },
    "COAD": {
        "STAGE":   ["AJCC_PATHOLOGIC_TUMOR_STAGE"],
        "SUBTYPE": ["SUBTYPE"],  # CIN / MSI / GS / POLE — a molecular subtype label
        # MSI comes from the SUBTYPE label ('MSI' vs anything else)
        "MSI":     ["SUBTYPE"],
    },
}


def fetch_clinical(study_id: str) -> pd.DataFrame:
    """Fetch all PATIENT-level clinical data from a study, return long-form DF
    with columns [patientId, clinicalAttributeId, value].
    """
    url = f"{API}/studies/{study_id}/clinical-data"
    all_rows = []
    page_size = 10000
    page = 0
    while True:
        r = requests.get(url,
                         params={"clinicalDataType": "PATIENT",
                                 "pageNumber": page,
                                 "pageSize":   page_size},
                         headers={"Accept": "application/json"},
                         timeout=60)
        r.raise_for_status()
        chunk = r.json()
        all_rows.extend(chunk)
        if len(chunk) < page_size:
            break
        page += 1
    df = pd.DataFrame(all_rows)
    print(f"  [{study_id}] fetched {len(df)} clinical-data rows"
          f" over {df['patientId'].nunique() if len(df) else 0} patients", flush=True)
    return df


def pivot_wide(long_df: pd.DataFrame) -> pd.DataFrame:
    """Long -> wide: index=patientId, columns=clinicalAttributeId."""
    wide = long_df.pivot_table(index="patientId", columns="clinicalAttributeId",
                               values="value", aggfunc="first")
    wide.index.name = "patient_id"
    return wide.reset_index()


def normalize_pam50(v):
    if pd.isna(v): return np.nan
    s = str(v).strip()
    if s.startswith("BRCA_"):
        s = s[len("BRCA_"):]
    return s if s and s.lower() not in ("na","nan","none","") else np.nan


def normalize_hormone(v):
    if pd.isna(v): return np.nan
    s = str(v).strip().lower()
    if s in ("positive","pos","+"):        return "Positive"
    if s in ("negative","neg","-"):        return "Negative"
    if s in ("equivocal","indeterminate"): return np.nan
    return np.nan


def normalize_stage(v):
    if pd.isna(v): return np.nan
    s = str(v).strip().upper().replace("STAGE ", "")
    # collapse substages: IA, IB → I; IIA/B/C → II; IIIA/B/C → III; IVA/B → IV
    for base in ("IV","III","II","I"):
        if s.startswith(base):
            return f"Stage {base}"
    return np.nan


def normalize_msi_from_subtype(v):
    """The pan_can_atlas COAD SUBTYPE ('CIN','MSI','GS','POLE') is our MSI proxy."""
    if pd.isna(v): return np.nan
    s = str(v).strip().upper()
    for pref in ("COAD_","READ_","CRC_"):
        if s.startswith(pref):
            s = s[len(pref):]
    if s == "MSI":
        return "MSI-H"
    if s in ("CIN","GS","POLE"):
        return "MSS"
    return np.nan


def normalize_cms(v):
    if pd.isna(v): return np.nan
    s = str(v).strip().upper()
    # cBioPortal PanCanAtlas colorectal SUBTYPE = 'COAD_CIN', 'COAD_MSI',
    # 'COAD_POLE', 'COAD_GS', etc. Not CMS1-4 — keep as is, drop prefix.
    for pref in ("COAD_","READ_","CRC_"):
        if s.startswith(pref):
            s = s[len(pref):]
    if not s or s in ("NA","NAN","NONE",""):
        return np.nan
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=f"{BASE}/data")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for cohort, studies in STUDIES.items():
        print(f"[fetch] {cohort} <- {studies}", flush=True)

        # Merge one wide table per study, outer-joining on patient_id.
        # Field-level priority = order of the studies list (first study wins).
        wide = None
        for study_id in studies:
            long_df = fetch_clinical(study_id)
            if len(long_df) == 0:
                continue
            w_i = pivot_wide(long_df)
            if wide is None:
                wide = w_i
            else:
                # add columns not already in `wide` — outer-join on patient_id
                new_cols = [c for c in w_i.columns if c not in wide.columns or c == "patient_id"]
                w_i = w_i[new_cols]
                wide = wide.merge(w_i, on="patient_id", how="outer")
        if wide is None:
            print(f"  WARN: nothing came back for {cohort}, skipping", flush=True)
            continue

        avail = set(wide.columns) - {"patient_id"}
        wanted = WANTED[cohort]
        print(f"  merged wide table: {wide.shape[0]} patients × {wide.shape[1]-1} attributes")
        print(f"  looking for: {list(wanted.keys())}")

        out = pd.DataFrame({"patient_id": wide["patient_id"]})
        for canon, cands in wanted.items():
            picked = None
            for c in cands:
                if c in avail:
                    picked = c; break
            if picked is None:
                print(f"  WARN: attribute for '{canon}' not found (tried {cands}). "
                      f"Skipping this label for {cohort}.", flush=True)
                out[canon] = np.nan
                continue
            vals = wide[picked]
            if canon == "PAM50":
                vals = vals.apply(normalize_pam50)
            elif canon == "SUBTYPE":
                vals = vals.apply(normalize_cms)
            elif canon in ("ER", "PR", "HER2"):
                vals = vals.apply(normalize_hormone)
            elif canon == "STAGE":
                vals = vals.apply(normalize_stage)
            elif canon == "MSI":
                vals = vals.apply(normalize_msi_from_subtype)
            out[canon] = vals
            n_valid = out[canon].notna().sum()
            print(f"  {canon} <- {picked}: {n_valid} patients with a value")
            print(f"    counts: {dict(out[canon].value_counts(dropna=False))}")

        # drop all-missing rows (across the label columns)
        label_cols = [c for c in out.columns if c != "patient_id"]
        keep = out[label_cols].notna().any(axis=1)
        out = out[keep].reset_index(drop=True)
        print(f"  keep {len(out)} / {len(wide)} patients with >=1 label", flush=True)

        out_path = f"{args.out_dir}/tcga_clinical_{cohort.lower()}.csv"
        out.to_csv(out_path, index=False)
        print(f"  wrote {out_path}", flush=True)

    print("[fetch] DONE", flush=True)


if __name__ == "__main__":
    main()
