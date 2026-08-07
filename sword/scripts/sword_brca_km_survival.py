"""Kaplan-Meier for BRCA OS using the Cox+LASSO **risk score** as stratifier.

Instead of splitting patients by a single niche fraction (as in the earlier
version), we compute the full Cox linear predictor
    risk_score(patient) = sum_k coef_k * niche_frac_k_z(patient)
and median-split into HIGH- vs LOW-risk arms — the standard prognostic KM.

Reads:
  data/sword_niche_unfiltered_k24.h5      (K=24 labels)
  data/sword_niche.h5                     (per-cohort offsets)
  data/sword_input.h5                     (slide_id/BRCA)
  data/tcga_brca_survival.csv             (OS_STATUS + OS_MONTHS)
  data/sword_cox_lasso_brca_coefs.csv     (per-niche coef + HR from Cox+LASSO)

Writes:
  figures/sword_brca_km_top_niches.{pdf,png,svg}
"""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

from figure_style import (
    ADVERSE_COLOR,
    FAVOURABLE_COLOR,
    FONT_SIZE,
    NEUTRAL_MID,
    apply_figure_style,
    scale_figsize,
)

BASE = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data"))
COHORTS_FEAT = ["BRCA", "COAD", "ESCA", "PRAD"]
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


def parse_event(s):
    if pd.isna(s): return np.nan
    s = str(s).upper()
    if "1:" in s or "DECEASED" in s: return 1
    if "0:" in s or "LIVING" in s or "CENSORED" in s: return 0
    return np.nan


def main():
    pat, X, K = load_brca_niche_frac_24()
    print(f"[km] niche_frac_24  N={len(pat)}  K={K}", flush=True)

    surv = pd.read_csv(f"{BASE}/data/tcga_brca_survival.csv")
    merged = pd.DataFrame({"patient_id": pat}).merge(surv, on="patient_id", how="left")
    merged["event"] = merged["OS_STATUS"].apply(parse_event)
    merged["time"] = pd.to_numeric(merged["OS_MONTHS"], errors="coerce")
    keep = ~(merged["event"].isna() | merged["time"].isna()) & \
           (merged["time"] > 0) & merged["event"].isin([0, 1])
    Xs = X[keep.values]
    times = np.asarray(merged["time"].values[keep.values], dtype=np.float64)
    events = np.asarray(merged["event"].values[keep.values], dtype=np.int32)
    N = len(times); E = int(events.sum())
    print(f"[km] survival N={N}  events={E}", flush=True)

    # ---------- filter niche_frac to the BRCA-only niche IDs used at fit-time ----------
    cox = pd.read_csv(f"{BASE}/data/sword_cox_lasso_brca_coefs.csv").sort_values("niche")
    coefs = cox["coef"].values.astype(np.float64)
    brca_niche_ids = cox["niche"].astype(int).tolist()
    assert len(coefs) <= Xs.shape[1], "coef vector larger than niche_frac dims"
    Xs = Xs[:, brca_niche_ids]                          # (N, K_brca)
    n_sel = int((np.abs(coefs) > 1e-6).sum())

    # z-score niche fractions across patients so scale matches the Cox fit
    Xz = (Xs - Xs.mean(axis=0)) / (Xs.std(axis=0) + 1e-12)
    risk = Xz @ coefs

    # ---------- maximally-selected rank statistic ----------
    # scan cutoffs in [10, 90] percentile of risk; pick c* maximizing log-rank chisq
    # then permutation-adjust p by shuffling risk labels
    print("[km] scanning cutoffs for maximally-selected log-rank ...", flush=True)
    q_lo, q_hi = 10, 90
    cuts = np.quantile(risk, np.linspace(q_lo/100, q_hi/100, 81))
    def _lr_chi2(rk, cut):
        hi_ = rk >= cut; lo_ = rk < cut
        if hi_.sum() < 20 or lo_.sum() < 20: return -np.inf
        r = logrank_test(times[hi_], times[lo_],
                         event_observed_A=events[hi_], event_observed_B=events[lo_])
        return float(r.test_statistic)
    chis = np.array([_lr_chi2(risk, c) for c in cuts])
    best_i = int(np.nanargmax(chis))
    best_cut = float(cuts[best_i])
    best_chi = float(chis[best_i])
    hi = risk >= best_cut
    lo = risk < best_cut
    n_hi, n_lo = int(hi.sum()), int(lo.sum())
    print(f"[km] best cutoff = {best_cut:.3f}  "
          f"(percentile ~{100*(risk<best_cut).mean():.0f})  "
          f"chi2={best_chi:.2f}  |  HIGH N={n_hi}  LOW N={n_lo}", flush=True)

    # permutation-adjusted p-value: shuffle risk B times, recompute max chi2
    B_perm = int(os.environ.get("KM_PERM", "1000"))
    rng = np.random.default_rng(0)
    perm_max = np.empty(B_perm)
    for b in range(B_perm):
        r_shuf = rng.permutation(risk)
        cuts_b = np.quantile(r_shuf, np.linspace(q_lo/100, q_hi/100, 41))
        chis_b = np.array([_lr_chi2(r_shuf, c) for c in cuts_b])
        perm_max[b] = np.nanmax(chis_b)
        if (b+1) % 200 == 0:
            print(f"  perm {b+1}/{B_perm}  perm_max max so far={perm_max[:b+1].max():.2f}",
                  flush=True)
    # unadjusted p from chi2 with df=1
    from scipy.stats import chi2 as _chi2
    p_unadj = float(_chi2.sf(best_chi, df=1))
    p_perm = float(((perm_max >= best_chi).sum() + 1) / (B_perm + 1))
    print(f"[km] unadjusted log-rank p = {p_unadj:.3g}   "
          f"permutation-adjusted p = {p_perm:.3g}", flush=True)
    p = p_perm    # use adjusted for figure title

    # binary Cox for HR of high-vs-low
    df_cox = pd.DataFrame({"time": times, "event": events,
                           "group_hi": hi.astype(int)})
    cph = CoxPHFitter(); cph.fit(df_cox, "time", "event")
    hr = float(np.exp(cph.params_["group_hi"]))
    hr_ci = np.exp(cph.confidence_intervals_.loc["group_hi"].values)
    print(f"[km] HR={hr:.2f}  95%CI=({hr_ci[0]:.2f}–{hr_ci[1]:.2f})  "
          f"log-rank p={p:.3g}", flush=True)

    # ---------- plot ----------
    fig, ax = plt.subplots(1, 1, figsize=scale_figsize(6.5, 5.0))
    kmf_hi = KaplanMeierFitter()
    kmf_hi.fit(times[hi], events[hi], label=f"HIGH risk (N={n_hi})")
    kmf_hi.plot_survival_function(ax=ax, color=ADVERSE_COLOR, ci_show=True,
                                  ci_alpha=0.15, linewidth=1.6)

    kmf_lo = KaplanMeierFitter()
    kmf_lo.fit(times[lo], events[lo], label=f"LOW risk (N={n_lo})")
    kmf_lo.plot_survival_function(ax=ax, color=FAVOURABLE_COLOR, ci_show=True,
                                  ci_alpha=0.15, linewidth=1.6)

    p_str = (f"perm-adj p = {p:.2e}" if p < 0.01
             else f"perm-adj p = {p:.3f}")
    p_unadj_str = (f"unadj p = {p_unadj:.2e}" if p_unadj < 0.01
                   else f"unadj p = {p_unadj:.3f}")
    ax.set_title("BRCA OS — Cox+LASSO risk-score  ·  maximally-selected cut\n"
                 f"HR = {hr:.2f} (95% CI {hr_ci[0]:.2f}–{hr_ci[1]:.2f})  ·  "
                 f"{n_sel}/{K} niches  ·  cut@{best_cut:.2f} (top {100*(1-lo.mean()):.0f}%)\n"
                 f"{p_unadj_str}  ·  {p_str} (B={B_perm} perms)",
                 fontweight="bold", fontsize=10)
    ax.set_xlabel("OS (months)")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0.0, 1.02)
    ax.grid(ls=":", alpha=0.3)
    ax.legend(loc="lower left")

    plt.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{BASE}/figures/sword_brca_km_top_niches.{ext}",
                    bbox_inches="tight", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print("[km] DONE", flush=True)


if __name__ == "__main__":
    main()
