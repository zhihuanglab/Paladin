"""Redraw fig 07 with SAME bar-format for both panels.
Panel (a): grade LASSO multiclass → per-niche signed importance
   = coef_Grade3 - coef_Grade1
   (positive = pushes prediction toward Grade 3;
    negative = pushes prediction toward Grade 1;
    magnitude ~ Grade 2 contribution)
Panel (b): Cox+LASSO log HR per niche (unchanged content, same axis format).
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from figure_style import (
    ADVERSE_COLOR,
    COHORT_COLORS,
    FAVOURABLE_COLOR,
    FONT_SIZE,
    NEUTRAL_LIGHT,
    NICHE_COLORS,
    SHARED_COLOR,
    TEXT_DARK,
    apply_figure_style,
    scale_figsize,
)

import os
BASE = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data"))
COHORT_ORDER = ["BRCA", "COAD", "ESCA", "PRAD"]
apply_figure_style()


def main():
    # ---- load BRCA-filtered coefs (grade + Cox share the same 13 BRCA niche IDs) ----
    g_df = pd.read_csv(f"{BASE}/data/sword_lasso_brca_grade_coefs.csv")
    cox_df = pd.read_csv(f"{BASE}/data/sword_cox_lasso_brca_coefs.csv").sort_values("niche")
    ann = json.load(open(f"{BASE}/data/sword_niche_unfiltered_k24_annotation.json",
                          encoding="utf-8"))["annotations"]
    niche_ids = list(cox_df["niche"].astype(int).values)         # BRCA niche IDs (original 0-23)
    K = len(niche_ids)
    niche_short = [f"N{i}: {ann[str(i)]['short']}" for i in niche_ids]

    # pivot to (niche, class) — same row order as Cox by design
    pivot = g_df.pivot(index="niche", columns="class", values="coef").fillna(0)
    pivot = pivot.reindex(niche_ids)
    coef_g1 = pivot["Grade 1"].values
    coef_g2 = pivot["Grade 2"].values
    coef_g3 = pivot["Grade 3"].values
    grade_imp = coef_g3 - coef_g1

    g_auroc = pd.read_csv(f"{BASE}/data/sword_lasso_brca_grade_auroc.csv").iloc[0]
    n_sel_g = int((np.abs(np.stack([coef_g1, coef_g2, coef_g3])).max(axis=0) > 1e-8).sum())

    cox_coef = cox_df["coef"].values.astype(float)
    cox_hr = cox_df["HR"].values.astype(float)
    cindex = pd.read_csv(f"{BASE}/data/sword_cox_lasso_brca_cindex.csv").iloc[0]

    # ---- sort BRCA niches by tumor% descending using the summary table ----
    summary = pd.read_csv(f"{BASE}/data/sword_niche_unfiltered_k24_summary_table.csv")
    dom_tumor_all = summary["tumor%_BRCA"].values / 100.0
    dom_tumor = np.array([dom_tumor_all[i] for i in niche_ids])
    row_order = np.argsort(-dom_tumor)                 # sort by BRCA tumor% descending
    row_labels_sorted = [niche_short[i] for i in row_order]

    grade_imp_s = grade_imp[row_order]
    cox_coef_s = cox_coef[row_order]
    cox_hr_s = cox_hr[row_order]

    # colors
    def col(v): return ADVERSE_COLOR if v > 0 else FAVOURABLE_COLOR if v < 0 else NEUTRAL_LIGHT
    grade_colors = [col(v) for v in grade_imp_s]
    cox_colors = [col(v) for v in cox_coef_s]

    # 2-column bar layout — ROC is now in its own standalone figure (sword_brca_cv_curves.py)
    fig, axes = plt.subplots(1, 2, figsize=scale_figsize(11.5, 0.55 * K + 2.5),
                              sharey=False, gridspec_kw={"wspace": 0.35})
    y_pos = np.arange(K)

    # ---- Panel (a): grade importance ----
    ax = axes[0]
    ax.barh(y_pos, grade_imp_s, color=grade_colors, edgecolor="none")
    ax.axvline(0, color=TEXT_DARK, lw=0.6)
    ax.set_yticks(y_pos); ax.set_yticklabels(row_labels_sorted, fontsize=FONT_SIZE)
    # Color each row label with the per-niche color from the shared palette
    niche_ids_sorted = [niche_ids[i] for i in row_order]
    for i, nid in enumerate(niche_ids_sorted):
        ax.get_yticklabels()[i].set_color(NICHE_COLORS[nid])
        ax.get_yticklabels()[i].set_fontweight("bold")
    ax.invert_yaxis()
    # value labels
    xmax = float(max(abs(grade_imp_s).max(), 1e-6))
    for i, v in enumerate(grade_imp_s):
        if abs(v) > 1e-6:                            # ANY non-zero coefficient
            ax.text(v + (0.02 * xmax if v > 0 else -0.02 * xmax), i,
                    f"{v:+.3f}", ha="left" if v > 0 else "right",
                    va="center", fontsize=FONT_SIZE,
                    fontweight="bold" if abs(v) > 0.15 else "normal")
    ax.set_xlabel(r"grade importance  =  coef$_{Grade\ 3}$ − coef$_{Grade\ 1}$",
                   fontsize=FONT_SIZE)
    ax.set_title(f"(a) BRCA tumor grade — LASSO multinomial\n"
                  f"AUROC={g_auroc['auroc_mean']:.3f} ± {g_auroc['auroc_std']:.3f}  ·  "
                  f"{n_sel_g}/{K} niches selected  ·  N={int(g_auroc['n'])}",
                  fontweight="bold", fontsize=FONT_SIZE)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.text(0.02, 0.02, "↓ predicts Grade 1", transform=ax.transAxes,
             color=FAVOURABLE_COLOR, fontsize=FONT_SIZE, fontweight="bold")
    ax.text(0.98, 0.02, "↑ predicts Grade 3", transform=ax.transAxes,
             color=ADVERSE_COLOR, fontsize=FONT_SIZE, fontweight="bold", ha="right")

    # ---- Panel (b): Cox log HR (no yticks — row order matches panel (a)) ----
    ax = axes[1]
    ax.barh(y_pos, cox_coef_s, color=cox_colors, edgecolor="none")
    ax.axvline(0, color=TEXT_DARK, lw=0.6)
    ax.set_yticks([])                        # remove HR yticks; row order matches (a)
    ax.invert_yaxis()
    xmax = float(max(abs(cox_coef_s).max(), 1e-6))
    for i, v in enumerate(cox_coef_s):
        if abs(v) > 1e-6:                            # ANY non-zero coefficient
            # 3-decimal format because Cox coefs are typically ~0.001–0.05
            ax.text(v + (0.02 * xmax if v > 0 else -0.02 * xmax), i,
                    f"{v:+.3f}", ha="left" if v > 0 else "right",
                    va="center", fontsize=FONT_SIZE,
                    fontweight="bold" if abs(v) > 0.01 else "normal")
    ax.set_xlabel("Cox+L1 coefficient  (log HR)", fontsize=FONT_SIZE)
    ax.set_title(f"(b) Overall Survival — Cox + LASSO\n"
                  f"C-index={cindex['cindex_mean']:.3f} ± {cindex['cindex_std']:.3f}  ·  "
                  f"{int(cindex['n_niches_selected'])}/{K} niches selected  ·  "
                  f"N={int(cindex['n'])} ({int(cindex['events'])} events)",
                  fontweight="bold", fontsize=FONT_SIZE)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.text(0.02, 0.02, "↓ better OS", transform=ax.transAxes,
             color=FAVOURABLE_COLOR, fontsize=FONT_SIZE, fontweight="bold")
    ax.text(0.98, 0.02, "↑ worse OS", transform=ax.transAxes,
             color=ADVERSE_COLOR, fontsize=FONT_SIZE, fontweight="bold", ha="right")

    fig.suptitle("Sword BRCA-niches → tumor grade + Overall Survival  ·  "
                 "5-fold CV  ·  LASSO (L1)  ·  one signed importance per niche",
                  fontweight="bold", y=1.005)
    plt.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{BASE}/figures/sword_lasso_brca_grade_and_cox_v2.{ext}",
                    bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print("wrote sword_lasso_brca_grade_and_cox_v2")


if __name__ == "__main__":
    main()
