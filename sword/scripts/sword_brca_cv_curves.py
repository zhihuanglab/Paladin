"""Independent CV-selection + ROC panel for the BRCA LASSO models.

Panels:
  (a)  Grade LASSO 5-fold CV: mean AUROC vs C (log10 x-axis), best C highlighted.
  (b)  Cox+LASSO 5-fold CV: mean C-index vs alpha (log10 x-axis), best alpha highlighted.
  (c)  Per-class OvR ROC curve for the grade model at the best-C fit (out-of-fold).

Reads:
  data/sword_lasso_brca_grade_cv_curve.csv    (C, mean_auroc, std_auroc, best)
  data/sword_cox_lasso_brca_cv_curve.csv      (alpha, mean_cindex, std_cindex, best)
  data/sword_lasso_brca_grade_roc.csv         (class, fpr, tpr, auc)
  data/sword_lasso_brca_grade_auroc.csv       (headline macro AUROC)
  data/sword_cox_lasso_brca_cindex.csv        (headline C-index + n_selected)

Writes:
  figures/sword_brca_lasso_cv_roc.{pdf,png,svg}
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from figure_style import (
    ADVERSE_COLOR,
    FAVOURABLE_COLOR,
    FONT_SIZE,
    HERO_COLOR,
    NEUTRAL_LIGHT,
    NEUTRAL_MID,
    SWORD_COLOR,
    TEXT_DARK,
    apply_figure_style,
    scale_figsize,
)

BASE = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data"))
apply_figure_style()


def main():
    # ---- load CSVs ----
    grade_cv = pd.read_csv(f"{BASE}/data/sword_lasso_brca_grade_cv_curve.csv")
    cox_cv = pd.read_csv(f"{BASE}/data/sword_cox_lasso_brca_cv_curve.csv")
    roc = pd.read_csv(f"{BASE}/data/sword_lasso_brca_grade_roc.csv")
    g_auroc = pd.read_csv(f"{BASE}/data/sword_lasso_brca_grade_auroc.csv").iloc[0]
    cindex = pd.read_csv(f"{BASE}/data/sword_cox_lasso_brca_cindex.csv").iloc[0]

    fig, axes = plt.subplots(1, 3, figsize=scale_figsize(15.5, 4.5),
                              gridspec_kw={"wspace": 0.32})

    # ---- Panel (a) Grade CV AUROC vs C ----
    ax = axes[0]
    C = grade_cv["C"].values
    mean = grade_cv["mean_auroc"].values
    std = grade_cv["std_auroc"].values
    best_idx = int(grade_cv["best"].values.argmax())
    ax.plot(np.log10(C), mean, color=SWORD_COLOR, lw=1.8)
    ax.fill_between(np.log10(C), mean - std, mean + std,
                    color=SWORD_COLOR, alpha=0.20, linewidth=0)
    ax.axvline(np.log10(C[best_idx]), color=ADVERSE_COLOR, ls="--", lw=1.2,
                label=f"best C = {C[best_idx]:.3g}")
    ax.scatter([np.log10(C[best_idx])], [mean[best_idx]], color=ADVERSE_COLOR,
                zorder=5, s=45, edgecolor="white", linewidth=0.8)
    ax.set_xlabel("log10(C)  ·  larger C = weaker L1 penalty")
    ax.set_ylabel("CV macro-AUROC")
    ax.set_title(f"(a) Grade LASSO — 5-fold CV\nbest macro AUROC = {mean[best_idx]:.3f} ± {std[best_idx]:.3f}",
                  fontweight="bold")
    ax.grid(ls=":", alpha=0.3)
    ax.legend(loc="lower right")
    for s in ("top", "right"): ax.spines[s].set_visible(False)

    # ---- Panel (b) Cox CV C-index vs alpha ----
    ax = axes[1]
    A = cox_cv["alpha"].values
    mean = cox_cv["mean_cindex"].values
    std = cox_cv["std_cindex"].values
    best_idx = int(cox_cv["best"].values.argmax())
    ax.plot(np.log10(A), mean, color=HERO_COLOR, lw=1.8)
    ax.fill_between(np.log10(A), mean - std, mean + std,
                    color=HERO_COLOR, alpha=0.20, linewidth=0)
    ax.axvline(np.log10(A[best_idx]), color=ADVERSE_COLOR, ls="--", lw=1.2,
                label=f"best α = {A[best_idx]:.3g}")
    ax.scatter([np.log10(A[best_idx])], [mean[best_idx]], color=ADVERSE_COLOR,
                zorder=5, s=45, edgecolor="white", linewidth=0.8)
    ax.set_xlabel("log10(α)  ·  smaller α = weaker L1 penalty")
    ax.set_ylabel("CV C-index")
    ax.set_title(f"(b) Cox+LASSO — 5-fold CV\nbest C-index = {mean[best_idx]:.3f} ± {std[best_idx]:.3f}  ·  "
                 f"{int(cindex['n_niches_selected'])} niches selected",
                 fontweight="bold")
    ax.grid(ls=":", alpha=0.3)
    ax.legend(loc="lower left")
    for s in ("top", "right"): ax.spines[s].set_visible(False)

    # ---- Panel (c) OvR ROC ----
    ax = axes[2]
    roc_colors = {"Grade 1": FAVOURABLE_COLOR,
                   "Grade 2": NEUTRAL_MID,
                   "Grade 3": ADVERSE_COLOR}
    for cls in ["Grade 1", "Grade 2", "Grade 3"]:
        sub = roc[roc["class"] == cls]
        if len(sub) == 0: continue
        auc_c = float(sub["auc"].iloc[0])
        ax.plot(sub["fpr"].values, sub["tpr"].values,
                color=roc_colors[cls], lw=1.8,
                label=f"{cls}  AUC = {auc_c:.3f}")
    ax.plot([0, 1], [0, 1], ls=":", color=NEUTRAL_MID, lw=0.8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"(c) Grade OvR ROC (out-of-fold)\nmacro AUC = {g_auroc['auroc_mean']:.3f} ± {g_auroc['auroc_std']:.3f}",
                  fontweight="bold")
    ax.legend(loc="lower right")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(ls=":", alpha=0.3)

    fig.suptitle("BRCA LASSO — CV selection curves + Grade ROC  ·  "
                 "13 BRCA-dominant niches",
                 fontweight="bold", y=1.03)
    plt.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{BASE}/figures/sword_brca_lasso_cv_roc.{ext}",
                    bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print("wrote sword_brca_lasso_cv_roc")


if __name__ == "__main__":
    main()
