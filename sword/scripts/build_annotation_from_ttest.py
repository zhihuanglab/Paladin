"""Rebuild niche annotation JSON from t-test significant markers.

Consumes:
  data/sword_k24_ttest_stats.h5             (per-niche per-view t-test stats)
  data/sword_niche_unfiltered_k24_summary_table.csv (cohort composition + tumor%)

Produces:
  data/sword_niche_unfiltered_k24_annotation.json
    - annotations: {niche_id: {short, long, cohort, cell_class, tumor_pct,
                                sig_markers}}
    - notes.brca_niches: list of niches to use for BRCA LASSO/Cox

Naming rule per niche:
  {dominant cohort or 'shared'} - {cell class from top significant CODEX/RNA
                                     signature} - {tumor tag}
Cell class heuristic uses the significantly-UP marker set from CODEX (protein)
first, then RNA. Common panels:
  epithelial : ECad, EpCAM, PanCK, Keratin8/18, CD66
  T-cell     : CD8, CD4, CD3, CD45RO, CD45RA, GranzymeB, TIGIT, ICOS
  B-cell     : CD19, CD20, CD79a, CD21
  macrophage : CD68, CD163, CD16, MPO
  DC/APC     : CD208, CD197, HLA-DR
  stroma     : aSMA, Vimentin, CD34, CollagenIV, Caveolin1, Podoplanin, CD31
  neural     : SOX10, CD56

RNA hints (fallback when CODEX is uninformative):
  mucinous   : MUC2, SPINK4, FCGBP, L1TD1
  squamous   : KRTDAP, SPRR2E, KRT6C, IL1F9
  adipose    : CIDEC, ADH1B, AQP7, LPL
  IFN/TLS    : CXCL9, CXCL10, CXCL11
  proliferat : MKI67, TOP2A, CCNB1
"""
import os, json
import numpy as np
import h5py
import pandas as pd

BASE = os.environ.get("SWORD_ROOT", "./sword_data")
STATS = f"{BASE}/data/sword_k24_ttest_stats.h5"
CSV   = f"{BASE}/data/sword_niche_unfiltered_k24_summary_table.csv"
OUT   = f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json"

FDR_MAX    = 0.05
EFFECT_MIN = 0.5
TOP_N_MARK = 10           # keep top-N per (niche, view) for annotation lookup

VIEWS = ["rnaseq_bulk", "methy_bulk", "cnv_bulk", "mirna_bulk", "codex_protein"]

EPI    = {"ECad","EpCAM","PanCK","Keratin8/18","CK","CD66"}
IMMU_T = {"CD8","CD4","CD3","CD45RO","CD45RA","GranzymeB","TIGIT","ICOS"}
IMMU_B = {"CD19","CD20","CD79a","CD21"}
MYELO  = {"CD68","CD163","CD16","MPO"}
DCAPC  = {"CD208","CD197","HLA-DR"}
STROMA = {"aSMA","Vimentin","CD34","CollagenIV","Caveolin1","Podoplanin","CD31"}
NEURAL = {"SOX10","CD56"}

RNA_MUC   = {"MUC2","SPINK4","FCGBP","L1TD1"}
RNA_SQUAM = {"KRTDAP","SPRR2E","KRT6C","IL1F9"}
RNA_ADIPO = {"CIDEC","ADH1B","AQP7","LPL","SCARA5"}
RNA_TLS   = {"CXCL9","CXCL10","CXCL11"}
RNA_PROLIF = {"MKI67","TOP2A","CCNB1"}


def dom_cohort(row):
    fr = {c: row[f"frac_{c}"] for c in ["BRCA","COAD","ESCA","PRAD"]}
    top, tf = max(fr.items(), key=lambda kv: kv[1])
    if tf >= 80: return top
    if tf >= 55: return f"{top}+"
    return "pan"


def classify(codex_names, rna_names):
    codex = set(codex_names[:6])
    rna   = set(g.split("|")[0] for g in rna_names[:8])
    if codex & EPI: return "tumor"
    if codex & IMMU_T: return "T-cell"
    if codex & IMMU_B: return "B-cell"
    if codex & MYELO: return "macro"
    if codex & DCAPC: return "DC/APC"
    if codex & STROMA: return "stroma"
    if codex & NEURAL: return "neural"
    if rna & RNA_MUC: return "mucinous"
    if rna & RNA_SQUAM: return "squam"
    if rna & RNA_ADIPO: return "adipose"
    if rna & RNA_TLS: return "IFN/TLS"
    if rna & RNA_PROLIF: return "prolif"
    return "mixed"


def main():
    print(f"[ann] loading {STATS}", flush=True)
    per_niche = {}   # niche_id -> {view: [(name, effect, log2fc, fdr), ...]}
    with h5py.File(STATS, "r") as f:
        K = int(f.attrs["K"])
        for v in VIEWS:
            g = f[v]
            eff = g["effect"][:]
            l2  = g["log2fc"][:]
            p   = g["p"][:]
            fdr = g["fdr"][:]
            names = g["feature_names"][:].astype("U")
            for k in range(K):
                mask = (fdr[k] < FDR_MAX) & (eff[k] > EFFECT_MIN)
                if not mask.any():
                    continue
                idx = np.where(mask)[0]
                # rank by Cohen's d ONLY — with N=20.5M, all significant p
                # values saturate to ~0 so -log10(p) ties and breaks ranking
                order = np.argsort(-eff[k, idx])[:TOP_N_MARK]
                sel = idx[order]
                per_niche.setdefault(k, {})[v] = [
                    (str(names[i]), float(eff[k, i]),
                     float(l2[k, i]), float(fdr[k, i])) for i in sel
                ]
    print(f"[ann] loaded significant markers for {len(per_niche)} niches", flush=True)

    df = pd.read_csv(CSV)
    ann = {"annotations": {}, "notes": {}}
    for _, r in df.iterrows():
        k = int(r["niche"])
        c = dom_cohort(r)
        markers = per_niche.get(k, {})
        codex_names = [t[0] for t in markers.get("codex_protein", [])]
        rna_names   = [t[0] for t in markers.get("rnaseq_bulk", [])]
        cls = classify(codex_names, rna_names)
        base = c.split("+")[0]
        try:
            tp = float(r[f"tumor%_{base}"])
        except Exception:
            tp = float("nan")
        tag = ""
        if not pd.isna(tp):
            tag = "T+" if tp >= 60 else ("T-" if tp <= 15 else "T~")
        short = f"{c}-{cls}" + (f"-{tag}" if tag else "")
        short = short[:22]
        # compact marker summary: top-3 sig per view
        sig_summary = {}
        for v in VIEWS:
            if v in markers:
                sig_summary[v] = [t[0] for t in markers[v][:3]]
        long = f"{c} · {cls}"
        if not pd.isna(tp): long += f" · tumor%={tp:.0f}"
        if sig_summary.get("codex_protein"):
            long += f" · CODEX: {', '.join(sig_summary['codex_protein'][:3])}"
        if sig_summary.get("rnaseq_bulk"):
            long += f" · RNA: {', '.join(sig_summary['rnaseq_bulk'][:3])}"
        ann["annotations"][str(k)] = {
            "short": short,
            "long": long,
            "cohort": c,
            "cell_class": cls,
            "tumor_pct": None if pd.isna(tp) else round(tp, 1),
            "sig_markers": sig_summary,
        }

    # BRCA + shared niches for LASSO/Cox
    brca_niches = sorted(int(k) for k, v in ann["annotations"].items()
                          if v["cohort"] in ("BRCA","BRCA+","pan"))
    ann["notes"]["brca_niches"] = brca_niches
    with open(OUT, "w") as f:
        json.dump(ann, f, indent=2)
    print(f"[ann] wrote {OUT}", flush=True)
    print(f"[ann] BRCA+shared niches: {brca_niches}  ({len(brca_niches)}/24)")
    for k in range(24):
        v = ann["annotations"][str(k)]
        print(f"  N{k:2d}: {v['short']:<22}  ({v['long'][:80]})")


if __name__ == "__main__":
    main()
