"""Programmatically build sword_niche_unfiltered_k24_annotation.json from
the summary table + marker sets, so downstream figures show meaningful names.

Rule:
  short name = {dominant cohort or 'shared'}-{cell class from top CODEX/RNA}-{modality hint}
Length: kept to <= 22 chars.
"""
import os, json
import pandas as pd

BASE = os.environ.get("SWORD_ROOT", "./sword_data")
CSV  = f"{BASE}/data/sword_niche_unfiltered_k24_summary_table.csv"
OUT  = f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json"


def dom_cohort(row):
    fr = {c: row[f"frac_{c}"] for c in ["BRCA", "COAD", "ESCA", "PRAD"]}
    top, tf = max(fr.items(), key=lambda kv: kv[1])
    if tf >= 80: return top
    if tf >= 55: return f"{top}+"
    return "pan"


def dom_class(top_codex, top_rna):
    codex = [t.strip() for t in top_codex.split(";")[:3]]
    rna   = [t.split("|")[0].strip() for t in top_rna.split(";")[:3]]
    epithelial = {"ECad", "EpCAM", "PanCK", "Keratin8/18", "CK", "CD66"}
    immune_t   = {"CD8", "CD4", "CD3", "CD45RO", "CD45RA", "GranzymeB", "TIGIT", "ICOS"}
    immune_b   = {"CD19", "CD20", "CD79a", "CD21"}
    myeloid    = {"CD68", "CD163", "CD16", "MPO"}
    dendritic  = {"CD208", "CD197", "HLA-DR"}
    stromal    = {"aSMA", "Vimentin", "CD34", "CollagenIV", "Caveolin1", "Podoplanin", "CD31"}
    neural     = {"SOX10", "CD56"}
    codex_set  = set(codex)
    if codex_set & epithelial: return "tumor"
    if codex_set & immune_t: return "T-cell"
    if codex_set & immune_b: return "B-cell"
    if codex_set & myeloid: return "macro"
    if codex_set & dendritic: return "DC/APC"
    if codex_set & stromal: return "stroma"
    if codex_set & neural: return "neural"
    if any(g in ("MUC2", "SPINK4", "FCGBP", "L1TD1") for g in rna): return "mucinous"
    if any(g in ("KRTDAP", "SPRR2E", "KRT6C", "IL1F9") for g in rna): return "squam"
    if any(g in ("CIDEC", "ADH1B", "AQP7", "LPL") for g in rna): return "adipose"
    if any(g in ("CXCL9", "CXCL10", "CXCL11") for g in rna): return "IFN/TLS"
    return "mixed"


def main():
    df = pd.read_csv(CSV)
    ann = {"annotations": {}}
    for _, r in df.iterrows():
        k = int(r["niche"])
        c = dom_cohort(r)
        cls = dom_class(r["top_codex_protein"] or "", r["top_rnaseq_bulk"] or "")
        # optional tumor% hint
        # dominant cohort's tumor % if available
        base = c.split("+")[0]
        try:
            tp = float(r[f"tumor%_{base}"])
        except Exception:
            tp = float("nan")
        if not pd.isna(tp):
            tag = "T+" if tp >= 60 else ("T-" if tp <= 15 else "T~")
        else:
            tag = ""
        short = f"{c}-{cls}" + (f"-{tag}" if tag else "")
        short = short[:22]
        ann["annotations"][str(k)] = {
            "short": short,
            "long": f"{c} · {cls} · tumor%={tp:.0f} · top-RNA {r['top_rnaseq_bulk'].split(';')[0]}",
            "cohort": c,
            "cell_class": cls,
            "tumor_pct": None if pd.isna(tp) else round(tp, 1),
        }
    with open(OUT, "w") as f:
        json.dump(ann, f, indent=2)
    print(f"[ann] wrote {OUT}")
    for k, v in ann["annotations"].items():
        print(f"  N{k}: {v['short']}   ({v['long']})")


if __name__ == "__main__":
    main()
