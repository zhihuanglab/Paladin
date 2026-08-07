"""BRCA extension:
  (a) LASSO-CV on niche_frac_24 → tumor_grade (3-class Grade 1/2/3)
  (b) Cox proportional hazards + L1 (scikit-survival CoxnetSurvivalAnalysis) on OS
      → find prognostic niches; report C-index (5-fold CV)

Fetches OS_MONTHS + OS_STATUS from cBioPortal brca_tcga_pan_can_atlas_2018.

Outputs:
  data/tcga_brca_survival.csv
  data/sword_lasso_brca_grade_coefs.csv
  data/sword_lasso_brca_grade_auroc.csv
  data/sword_cox_lasso_brca_coefs.csv     (niche coef + hazard ratio)
  data/sword_cox_lasso_brca_cindex.csv    (CV C-index)
  figures/sword_lasso_brca_grade.{pdf,png,svg}
  figures/sword_cox_lasso_brca.{pdf,png,svg}
"""
from __future__ import annotations
import os, json, warnings
import numpy as np
import pandas as pd
import h5py
import requests
import matplotlib as mpl
import matplotlib.pyplot as plt
from figure_style import (
    ADVERSE_COLOR,
    COHORT_COLORS,
    DIVERGING_CMAP,
    FAVOURABLE_COLOR,
    FONT_SIZE,
    NEUTRAL_LIGHT,
    SHARED_COLOR,
    TEXT_DARK,
    WHITE,
    apply_figure_style,
    scale_figsize,
)

from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

warnings.filterwarnings("ignore")

BASE = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data"))
COHORTS_FEAT = ["BRCA", "COAD", "ESCA", "PRAD"]
COHORT_ORDER = ["BRCA", "COAD", "ESCA", "PRAD"]
SEED = 42
CS = np.logspace(-3, 2, 25)
apply_figure_style()


def slide_to_patient(sid):
    p = sid.replace(".h5", "").split(".")[0]
    return "-".join(p.split("-")[:3]).lower()


def load_brca_niche_frac_24():
    with h5py.File(f"{BASE}/data/sword_niche_unfiltered_k24.h5", "r") as fn:
        K = int(fn.attrs["K"])
        labels = fn["niche_labels"][:]
    with h5py.File(f"{BASE}/data/sword_niche.h5", "r") as f0:
        offs = (int(f0.attrs["offset_BRCA"][0]), int(f0.attrs["offset_BRCA"][1]))
    with h5py.File(f"{BASE}/data/sword_input.h5", "r") as fi:
        slide = fi["slide_id/BRCA"][:].astype("U")
    pats = np.array([slide_to_patient(s) for s in slide])
    L = labels[offs[0]:offs[1]]
    uniq = np.array(sorted(np.unique(pats)))
    X = np.zeros((len(uniq), K), dtype=np.float32)
    for i, p in enumerate(uniq):
        m = (pats == p); c = np.bincount(L[m], minlength=K).astype(np.float32)
        X[i] = c / c.sum()
    return uniq, X, K


def fetch_survival_cbioportal():
    """Pull OS_STATUS + OS_MONTHS for TCGA-BRCA."""
    url = ("https://www.cbioportal.org/api/studies/brca_tcga_pan_can_atlas_2018/"
           "clinical-data?clinicalDataType=PATIENT&projection=DETAILED&pageSize=10000000")
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    df = df.pivot_table(index="patientId", columns="clinicalAttributeId",
                        values="value", aggfunc="first").reset_index()
    df = df.rename(columns={"patientId": "patient_id"})
    df["patient_id"] = df["patient_id"].str.lower()
    keep = ["patient_id"]
    for c in ["OS_STATUS", "OS_MONTHS", "DSS_STATUS", "DSS_MONTHS",
              "PFS_STATUS", "PFS_MONTHS"]:
        if c in df.columns: keep.append(c)
    return df[keep]


def main():
    pat_brca, X, K = load_brca_niche_frac_24()
    print(f"[bs] niche_frac_24  N={len(pat_brca)}  K={K}", flush=True)

    ann = json.load(open(f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json",
                          encoding="utf-8"))["annotations"]
    niche_short = [f"N{k}: {ann[str(k)]['short']}" for k in range(K)]

    # Row ordering (same as final_figures/05)
    summary = pd.read_csv(f"{BASE}/data/sword_niche_unfiltered_k24_summary_table.csv")
    fracs_meta = summary[[f"frac_{c}" for c in COHORT_ORDER]].values / 100.0
    tumor_pct = summary[[f"tumor%_{c}" for c in COHORT_ORDER]].values / 100.0
    dom_idx = fracs_meta.argmax(axis=1)
    dom_frac = fracs_meta.max(axis=1)
    dom_tumor = np.array([tumor_pct[i, dom_idx[i]] for i in range(K)])
    shared = dom_frac < 0.60
    ord_key = np.where(shared, 4, dom_idx)
    row_order = np.lexsort((-dom_tumor, ord_key))
    row_labels_sorted = [niche_short[k] for k in row_order]

    # ---- filter to BRCA-only niches (dominant cohort = BRCA) ----
    brca_niches = json.load(open(
        f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json"
    )).get("notes", {}).get("brca_niches", list(range(K)))
    K_brca = len(brca_niches)
    print(f"[bs] filtering to BRCA-only niches: {K_brca}/{K}   ids={brca_niches}", flush=True)
    X = X[:, brca_niches]                             # (P, K_brca)
    # keep original niche IDs for display
    original_ids = list(brca_niches)
    niche_short = [f"N{k}: {ann[str(k)]['short']}" for k in original_ids]
    K = K_brca

    scaler = StandardScaler(); X_std = scaler.fit_transform(X)

    # -------------------- (a) TUMOR GRADE LASSO --------------------
    g = pd.read_csv(BASE + "/data/TCGA-BRCA_tumor_grade.csv")
    g["patient_id"] = g["case_id"].str.lower()
    g = g[["patient_id", "tumor_grade"]].dropna()
    g = g[g.tumor_grade.isin(["Grade 1", "Grade 2", "Grade 3"])]
    merged = pd.DataFrame({"patient_id": pat_brca}).merge(g, on="patient_id", how="left")
    y_raw = merged.tumor_grade.values
    keep = ~pd.isna(y_raw)
    y = y_raw[keep]; Xk = X_std[keep]
    classes = ["Grade 1", "Grade 2", "Grade 3"]
    y_num = np.array([classes.index(v) for v in y])
    print(f"[bs] grade  N={len(y)}   dist={pd.Series(y).value_counts().to_dict()}", flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    aucs = []
    y_true_oof = np.zeros(len(y_num), dtype=int)
    p_oof = np.zeros((len(y_num), len(classes)), dtype=float)
    for tr, te in skf.split(Xk, y_num):
        m = LogisticRegressionCV(Cs=CS, cv=3, penalty="l1", solver="saga",
                                 max_iter=4000, class_weight="balanced",
                                 scoring="roc_auc_ovr", random_state=SEED, n_jobs=-1)
        m.fit(Xk[tr], y_num[tr])
        p = m.predict_proba(Xk[te])
        p_oof[te] = p
        y_true_oof[te] = y_num[te]
        aucs.append(roc_auc_score(y_num[te], p, multi_class="ovr", average="macro"))
    auc_mu, auc_sd = np.mean(aucs), np.std(aucs)
    print(f"    grade AUROC = {auc_mu:.3f} ± {auc_sd:.3f}", flush=True)

    # Per-class ROC curves (One-vs-Rest, out-of-fold)
    from sklearn.metrics import roc_curve
    roc_rows = []
    for ci, cls in enumerate(classes):
        y_bin = (y_true_oof == ci).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, p_oof[:, ci])
        auc_c = roc_auc_score(y_bin, p_oof[:, ci])
        for f, t in zip(fpr, tpr):
            roc_rows.append({"class": cls, "fpr": f, "tpr": t, "auc": auc_c})
    pd.DataFrame(roc_rows).to_csv(f"{BASE}/data/sword_lasso_brca_grade_roc.csv", index=False)
    print(f"    per-class OvR ROC saved to sword_lasso_brca_grade_roc.csv", flush=True)

    m_full = LogisticRegressionCV(Cs=CS, cv=5, penalty="l1", solver="saga",
                                   max_iter=4000, class_weight="balanced",
                                   scoring="roc_auc_ovr", random_state=SEED, n_jobs=-1)
    m_full.fit(Xk, y_num)
    coef_g = m_full.coef_       # (3, K)
    n_sel = int((np.abs(coef_g).max(axis=0) > 1e-8).sum())
    print(f"    n_niches selected = {n_sel}/{K}", flush=True)

    pd.DataFrame({"label": "tumor_grade", "n": len(y),
                  "auroc_mean": auc_mu, "auroc_std": auc_sd,
                  "best_C": float(np.median(m_full.C_)),
                  "n_niches_selected": n_sel}, index=[0]) \
      .to_csv(f"{BASE}/data/sword_lasso_brca_grade_auroc.csv", index=False)

    rows = []
    for ci, cls in enumerate(classes):
        for k in range(K):
            rows.append({"class": cls, "niche": original_ids[k],
                         "niche_name": niche_short[k],
                         "coef": float(coef_g[ci, k])})
    pd.DataFrame(rows).to_csv(f"{BASE}/data/sword_lasso_brca_grade_coefs.csv", index=False)
    print("[bs] wrote grade CSVs", flush=True)

    # ---- Grade CV curve: mean CV AUROC vs C across the grid ----
    print("[bs] Grade CV curve (mean AUROC vs C) ...", flush=True)
    from sklearn.linear_model import LogisticRegression
    skf_c = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    grade_cv_curve = np.zeros((len(CS), 5), dtype=float)
    for c_idx, C_val in enumerate(CS):
        for f_idx, (tr, te) in enumerate(skf_c.split(Xk, y_num)):
            m = LogisticRegression(C=C_val, penalty="l1", solver="saga",
                                   multi_class="multinomial",
                                   class_weight="balanced",
                                   max_iter=4000, random_state=SEED, n_jobs=-1)
            m.fit(Xk[tr], y_num[tr])
            p = m.predict_proba(Xk[te])
            grade_cv_curve[c_idx, f_idx] = roc_auc_score(
                y_num[te], p, multi_class="ovr", average="macro")
    grade_cv_mean = grade_cv_curve.mean(axis=1)
    grade_cv_std = grade_cv_curve.std(axis=1)
    best_C = float(CS[int(np.argmax(grade_cv_mean))])
    print(f"    best C = {best_C:.4g}   CV AUROC = {grade_cv_mean.max():.3f}", flush=True)
    pd.DataFrame({"C": CS, "mean_auroc": grade_cv_mean,
                   "std_auroc": grade_cv_std, "best": (CS == best_C).astype(int)}
                  ).to_csv(f"{BASE}/data/sword_lasso_brca_grade_cv_curve.csv", index=False)

    # ------------- (b) SURVIVAL: Cox + LASSO (Coxnet) -------------
    surv_csv = f"{BASE}/data/tcga_brca_survival.csv"
    if not os.path.exists(surv_csv):
        print("[bs] fetching cBioPortal survival ...", flush=True)
        surv = fetch_survival_cbioportal()
        surv.to_csv(surv_csv, index=False)
    surv = pd.read_csv(surv_csv)
    print(f"    cBioPortal survival rows={len(surv)}   cols={list(surv.columns)}", flush=True)

    def parse_event(s):
        if pd.isna(s): return np.nan
        s = str(s).upper()
        if "1:" in s or "DECEASED" in s or "PROGRESS" in s or "EVENT" in s: return 1
        if "0:" in s or "LIVING" in s or "CENSORED" in s: return 0
        return np.nan

    merged = pd.DataFrame({"patient_id": pat_brca}).merge(surv, on="patient_id", how="left")
    merged["event"] = merged["OS_STATUS"].apply(parse_event)
    merged["time"]  = pd.to_numeric(merged["OS_MONTHS"], errors="coerce")
    m = merged.dropna(subset=["event", "time"])
    m = m[(m.time > 0) & (m.event.isin([0, 1]))]
    print(f"[bs] survival: N={len(m)}  events={int(m.event.sum())}", flush=True)

    idx_full = merged.index[merged.patient_id.isin(m.patient_id)].tolist()
    Xk = X_std[idx_full]
    y_surv = Surv.from_arrays(event=m.event.astype(bool).values,
                              time=m.time.values.astype(np.float64))

    # 5-fold CV C-index across a fixed alpha grid → pick argmax mean CV C-index
    print("[bs] Cox CV curve (mean C-index vs alpha) ...", flush=True)
    # Fit once on full data to get a stable alpha path
    cn_path = CoxnetSurvivalAnalysis(l1_ratio=0.01, alpha_min_ratio=0.01,
                                     n_alphas=50, tol=1e-6, max_iter=4000)
    cn_path.fit(Xk, y_surv)
    ALPHAS = np.asarray(cn_path.alphas_)                # (50,) sorted descending
    print(f"    alpha grid: n={len(ALPHAS)}   range=[{ALPHAS.min():.4g}, {ALPHAS.max():.4g}]",
          flush=True)

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    cindex_matrix = np.full((len(ALPHAS), 5), np.nan, dtype=float)
    for f_idx, (tr, te) in enumerate(kf.split(Xk)):
        try:
            cn = CoxnetSurvivalAnalysis(l1_ratio=0.01, alphas=list(ALPHAS),
                                        tol=1e-6, max_iter=4000)
            cn.fit(Xk[tr], y_surv[tr])
            for a_idx, a in enumerate(ALPHAS):
                try:
                    pred = cn.predict(Xk[te], alpha=a)
                    c = concordance_index_censored(y_surv[te]["event"],
                                                    y_surv[te]["time"], pred)[0]
                    cindex_matrix[a_idx, f_idx] = c
                except Exception:
                    pass
        except Exception as e:
            print(f"    fold {f_idx} err: {e}", flush=True)
    cindex_mean = np.nanmean(cindex_matrix, axis=1)
    cindex_std  = np.nanstd(cindex_matrix, axis=1)
    best_a_idx  = int(np.nanargmax(cindex_mean))
    a_pick      = float(ALPHAS[best_a_idx])
    cidx_mu, cidx_sd = float(cindex_mean[best_a_idx]), float(cindex_std[best_a_idx])
    print(f"    best alpha = {a_pick:.4g}   CV C-index = {cidx_mu:.3f} ± {cidx_sd:.3f}",
          flush=True)
    pd.DataFrame({"alpha": ALPHAS, "mean_cindex": cindex_mean,
                   "std_cindex": cindex_std,
                   "best": (np.arange(len(ALPHAS)) == best_a_idx).astype(int)}
                  ).to_csv(f"{BASE}/data/sword_cox_lasso_brca_cv_curve.csv", index=False)

    # Final fit at best alpha (all data)
    cn_full = CoxnetSurvivalAnalysis(l1_ratio=0.01, alphas=[a_pick],
                                      tol=1e-6, max_iter=4000)
    cn_full.fit(Xk, y_surv)
    coef_full = cn_full.coef_.flatten()          # (K,)
    hr = np.exp(coef_full)
    n_sel_c = int((np.abs(coef_full) > 1e-6).sum())

    pd.DataFrame([{"label": "OS", "n": len(m), "events": int(m.event.sum()),
                    "cindex_mean": cidx_mu, "cindex_std": cidx_sd,
                    "alpha_median": a_pick, "n_niches_selected": n_sel_c}]) \
      .to_csv(f"{BASE}/data/sword_cox_lasso_brca_cindex.csv", index=False)
    pd.DataFrame([{"niche": original_ids[k], "niche_name": niche_short[k],
                    "coef": float(coef_full[k]),
                    "HR": float(hr[k])}
                   for k in range(K)]) \
      .to_csv(f"{BASE}/data/sword_cox_lasso_brca_coefs.csv", index=False)
    print("[bs] wrote Cox CSVs", flush=True)
    print("[bs] DONE (figure generation is delegated to sword_brca_grade_cox_bars.py "
          "and sword_brca_cv_curves.py)", flush=True)
    return

    # -------------------- FIGURE: grade + Cox side-by-side (LEGACY, unused) --
    fig = plt.figure(figsize=scale_figsize(11, 0.55 * K + 3.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 1.2], wspace=0.20)

    # grade heatmap (3 columns)
    ax0 = fig.add_subplot(gs[0, 0])
    C_g_sorted = coef_g.T[row_order]         # (K, 3)
    vmax = float(np.percentile(np.abs(C_g_sorted), 99))
    im = ax0.imshow(C_g_sorted, cmap=DIVERGING_CMAP, vmin=-vmax, vmax=vmax, aspect="auto")
    ax0.set_xticks(range(3)); ax0.set_xticklabels(classes, rotation=0,
                                                    fontsize=FONT_SIZE, fontweight="bold")
    ax0.set_yticks(range(K)); ax0.set_yticklabels(row_labels_sorted, fontsize=FONT_SIZE)
    for i in range(K):
        for j in range(3):
            v = C_g_sorted[i, j]
            if abs(v) > 0.05:
                ax0.text(j, i, f"{v:+.2f}", ha="center", va="center",
                          color=WHITE if abs(v) > 0.6 * vmax else TEXT_DARK,
                          fontsize=FONT_SIZE, fontweight="bold" if abs(v) > 0.3 * vmax else "normal")
    ord_key_sorted = ord_key[row_order]
    for i in range(K):
        j = int(np.argmax(fracs_meta[row_order[i]]))
        color = SHARED_COLOR if ord_key_sorted[i] == 4 else COHORT_COLORS[COHORT_ORDER[j]]
        ax0.get_yticklabels()[i].set_color(color)
        ax0.get_yticklabels()[i].set_fontweight("bold")
    for i in range(1, K):
        if ord_key_sorted[i] != ord_key_sorted[i - 1]:
            ax0.axhline(i - 0.5, color=TEXT_DARK, linewidth=1.2)
    ax0.set_title(f"(a) BRCA tumor grade — LASSO logistic\nAUROC={auc_mu:.3f}±{auc_sd:.3f}  ·  "
                  f"{n_sel}/{K} niches selected  ·  N={len(y)}",
                  fontweight="bold", fontsize=FONT_SIZE)
    plt.colorbar(im, ax=ax0, label="LASSO coefficient", shrink=0.55, pad=0.02)

    # Cox HR bar
    ax1 = fig.add_subplot(gs[0, 1])
    hr_sorted = hr[row_order]; coef_sorted = coef_full[row_order]
    colors = [ADVERSE_COLOR if c > 0 else FAVOURABLE_COLOR if c < 0 else NEUTRAL_LIGHT
              for c in coef_sorted]
    y_pos = np.arange(K)
    ax1.barh(y_pos, coef_sorted, color=colors, edgecolor="none")
    ax1.set_yticks(y_pos); ax1.set_yticklabels([f"HR={hr_sorted[i]:.2f}"
                                                  for i in range(K)], fontsize=FONT_SIZE)
    ax1.axvline(0, color=TEXT_DARK, lw=0.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Cox+L1 coefficient  (log HR)", fontsize=FONT_SIZE)
    ax1.set_title(f"(b) OS Cox+LASSO\nC-index={cidx_mu:.3f}±{cidx_sd:.3f}  ·  "
                  f"{n_sel_c}/{K} niches selected  ·  N={len(m)} ({int(m.event.sum())} events)",
                  fontweight="bold", fontsize=FONT_SIZE)
    for s in ("top", "right"): ax1.spines[s].set_visible(False)
    for i in range(1, K):
        if ord_key_sorted[i] != ord_key_sorted[i - 1]:
            ax1.axhline(i - 0.5, color=TEXT_DARK, linewidth=1.0, ls=":")

    fig.suptitle("Sword niches → BRCA tumor grade + Overall-Survival  ·  "
                 "5-fold CV  ·  LASSO (L1)",
                  fontweight="bold", y=1.005)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{BASE}/figures/sword_lasso_brca_grade_and_cox.{ext}",
                    bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print("[bs] DONE", flush=True)


if __name__ == "__main__":
    main()
