"""Patch-level classification benchmark: Sword-Z vs MOFAFLEX-Z.

Two tasks (both patch-level, LR, LBFGS):
  A. Tumor vs non-tumor  — within-cohort + LOCO transfer
  B. Cancer type (4-way OvR) — global stratified patient-hold-out

Sample: stratified 50K patches per cohort (tumor + non-tumor balanced).
Same indices used for both features so comparison is head-to-head.

Outputs:
  data/sword_vs_mofaflex_classification.csv
  figures/sword_vs_mofaflex_classification_bar.pdf/png
"""
from __future__ import annotations
import os, csv, argparse, time
import numpy as np
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
from figure_style import FONT_SIZE, GRID_COLOR, MODEL_COLORS, apply_figure_style, scale_figsize

BASE = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data"))
COHORTS = ["BRCA","COAD","ESCA","PRAD"]
apply_figure_style()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sword",   default=f"{BASE}/data/sword_model.hdf5")
    ap.add_argument("--mofaflex",default=f"{BASE}/data/mofaflex_model_k15_100ep_sword_baseline.hdf5")
    ap.add_argument("--input",   default=f"{BASE}/data/sword_input.h5")
    ap.add_argument("--per_cohort", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_csv", default=f"{BASE}/data/sword_vs_mofaflex_classification.csv")
    ap.add_argument("--out_dir", default=f"{BASE}/figures")
    return ap.parse_args()


def strat(t, cap, rng):
    """Stratified sample of cap patches (tumor-balanced). When cap >= total,
    returns all indices in random order."""
    pos = np.where(t == 1)[0]; neg = np.where(t == 0)[0]
    half = cap // 2
    n_pos = min(half, pos.size); n_neg = min(cap - n_pos, neg.size)
    if n_pos + n_neg < cap and pos.size > n_pos:
        n_pos = min(pos.size, cap - n_neg)
    return np.sort(np.concatenate([rng.choice(pos, n_pos, replace=False),
                                    rng.choice(neg, n_neg, replace=False)]))


def train_test_split_stratified(t, cap, seed, train_frac=0.8):
    """Disjoint stratified train/test split of a cohort's patches.

    - `cap` caps the TOTAL used (train + test). Pass cap >= total to use all.
    - Positive/negative fractions are matched to the natural class balance
      within each split; splits are disjoint (indices never overlap).
    """
    rng = np.random.default_rng(seed)
    pos = np.where(t == 1)[0]; neg = np.where(t == 0)[0]
    total = min(cap, pos.size + neg.size)
    # keep original tumor:non-tumor ratio in the sample
    total_pos_target = int(round(total * pos.size / (pos.size + neg.size)))
    total_neg_target = total - total_pos_target
    n_pos = min(total_pos_target, pos.size)
    n_neg = min(total_neg_target, neg.size)
    # shuffle then split
    pos_shuf = rng.permutation(pos)[:n_pos]
    neg_shuf = rng.permutation(neg)[:n_neg]
    tr_pos = pos_shuf[:int(round(n_pos * train_frac))]
    te_pos = pos_shuf[int(round(n_pos * train_frac)):]
    tr_neg = neg_shuf[:int(round(n_neg * train_frac))]
    te_neg = neg_shuf[int(round(n_neg * train_frac)):]
    idx_tr = np.sort(np.concatenate([tr_pos, tr_neg]))
    idx_te = np.sort(np.concatenate([te_pos, te_neg]))
    return idx_tr, idx_te


def load_Z(path):
    with h5py.File(path, "r") as f:
        return {c: f[f"expectations/Z/{c.lower()}"][:].T.astype(np.float32) for c in COHORTS}


def main():
    args = parse_args()

    print("[bench] loading Sword + MOFAFLEX Z ...", flush=True)
    Zs = load_Z(args.sword)
    Zm = load_Z(args.mofaflex)
    for c in COHORTS:
        assert Zs[c].shape[0] == Zm[c].shape[0]
    print("  Sword K =", next(iter(Zs.values())).shape[1],
          " MOFAFLEX K =", next(iter(Zm.values())).shape[1], flush=True)

    print("[bench] loading tumor labels + disjoint stratified train/test split ...",
          flush=True)
    T = {}
    idx_tr = {}
    idx_te = {}
    with h5py.File(args.input, "r") as fi:
        for c in COHORTS:
            T[c] = fi[f"tumor_label/{c}"][:]
            idx_tr[c], idx_te[c] = train_test_split_stratified(
                T[c], args.per_cohort, seed=args.seed, train_frac=0.8)
            print(f"  {c}: train={idx_tr[c].size:,}  test={idx_te[c].size:,}   "
                  f"(80/20 split of {min(args.per_cohort, T[c].size):,} patches; "
                  f"cohort total = {T[c].size:,})", flush=True)

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score

    def fit_binary(Xtr, ytr, Xev, yev, return_scores=False):
        sc_ = StandardScaler(with_mean=False)
        Xtr = sc_.fit_transform(Xtr); Xev = sc_.transform(Xev)
        m = LogisticRegression(penalty="l2", C=1.0, max_iter=500,
                                solver="lbfgs", tol=1e-3, n_jobs=-1)
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xev)[:, 1]
        au = roc_auc_score(yev, p)
        if return_scores:
            return au, p
        return au

    def fit_multi(Xtr, ytr, Xev, yev, classes):
        sc_ = StandardScaler(with_mean=False)
        Xtr = sc_.fit_transform(Xtr); Xev = sc_.transform(Xev)
        m = LogisticRegression(penalty="l2", C=1.0, max_iter=500,
                                solver="lbfgs", tol=1e-3, n_jobs=-1)
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xev)
        aus = []
        for i, cls in enumerate(m.classes_):
            y_bin = (yev == cls).astype(int)
            if len(set(y_bin)) < 2: continue
            aus.append(roc_auc_score(y_bin, p[:, i]))
        return float(np.mean(aus))

    # Assemble per-cohort feature matrices
    feats = {"Sword_Z_256": Zs, "MOFAFLEX_Z_15": Zm}
    results = {"within":{f:{} for f in feats}, "loco":{f:{} for f in feats}, "ctype": {}}
    # keep test-set scores for bootstrap CI + paired significance
    scores = {"within":{f:{} for f in feats}, "loco":{f:{} for f in feats}}
    y_true = {"within":{}, "loco":{}}

    # ---- 5-fold CV + paired t-test helpers ----
    from sklearn.metrics import roc_auc_score as _rauc
    from sklearn.model_selection import StratifiedKFold
    from scipy.stats import ttest_rel
    N_FOLDS = 5

    def _stars(p):
        if p < 1e-4: return "****"
        if p < 1e-3: return "***"
        if p < 1e-2: return "**"
        if p < 5e-2: return "*"
        return "ns"

    def _paired_summary(a1, a2):
        """Return dict with per-model mean/std + paired-t-test p + stars."""
        a1 = np.asarray(a1); a2 = np.asarray(a2)
        # paired t-test on fold AUROCs
        if len(a1) < 2 or np.std(a1 - a2) < 1e-12:
            p = 1.0 if np.mean(a1) <= np.mean(a2) else 1e-6
        else:
            _, p = ttest_rel(a1, a2)
        return {"sword_mean": float(a1.mean()), "sword_std": float(a1.std(ddof=1)),
                "mofa_mean":  float(a2.mean()), "mofa_std":  float(a2.std(ddof=1)),
                "p": float(p), "stars": _stars(float(p)),
                "sword_folds": a1.tolist(), "mofa_folds": a2.tolist()}

    # ---- within-cohort tumor: 5-fold stratified CV per cohort ----
    print(f"\n[bench] within-cohort tumor classification ({N_FOLDS}-fold CV) ...", flush=True)
    fold_scores = {"within": {f: {c: [] for c in COHORTS} for f in feats},
                    "loco":   {f: {c: [] for c in COHORTS} for f in feats}}
    for c in COHORTS:
        yv = T[c]
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=args.seed)
        splits = list(skf.split(np.zeros(len(yv)), yv))
        for k, (tr, te) in enumerate(splits):
            for feat_name, Zdict in feats.items():
                au = fit_binary(Zdict[c][tr], yv[tr], Zdict[c][te], yv[te])
                fold_scores["within"][feat_name][c].append(au)
        for feat_name in feats:
            fs = fold_scores["within"][feat_name][c]
            print(f"  within {c:5} {feat_name:15}  fold-AUROC="
                  f"[{', '.join(f'{a:.3f}' for a in fs)}]  "
                  f"mean={np.mean(fs):.3f}±{np.std(fs, ddof=1):.3f}", flush=True)
    for feat_name in feats:
        for c in COHORTS:
            results["within"][feat_name][c] = float(np.mean(fold_scores["within"][feat_name][c]))
        results["within"][feat_name]["MACRO"] = float(
            np.mean([results["within"][feat_name][c] for c in COHORTS]))

    # ---- LOCO tumor transfer: leave-one-training-cohort-out (3 folds) ----
    # For each held cohort D, 3 non-held cohorts are (A, B, C).
    # Fold 1: train(A, B), test(D)
    # Fold 2: train(A, C), test(D)
    # Fold 3: train(B, C), test(D)
    # Variance across folds reflects train-side domain-shift sensitivity.
    from itertools import combinations
    from sklearn.linear_model import LogisticRegression
    print(f"\n[bench] LOCO tumor transfer "
          f"(leave-one-training-cohort-out, 3 folds) ...", flush=True)
    for held in COHORTS:
        train_pool = [c for c in COHORTS if c != held]
        train_pairs = list(combinations(train_pool, 2))    # 3 pairs
        yh = T[held]
        for pair_i, pair in enumerate(train_pairs):
            for feat_name, Zdict in feats.items():
                Xtr = np.concatenate([Zdict[c] for c in pair], axis=0)
                ytr = np.concatenate([T[c] for c in pair])
                sc_ = StandardScaler(with_mean=False)
                Xtr_std = sc_.fit_transform(Xtr)
                m = LogisticRegression(penalty="l2", C=1.0, max_iter=500,
                                        solver="lbfgs", tol=1e-3, n_jobs=-1)
                m.fit(Xtr_std, ytr)
                Xh_std = sc_.transform(Zdict[held])
                p = m.predict_proba(Xh_std)[:, 1]
                au = _rauc(yh, p)
                fold_scores["loco"][feat_name][held].append(au)
        for feat_name in feats:
            fs = fold_scores["loco"][feat_name][held]
            pair_names = [f"train({','.join(p)})" for p in train_pairs]
            print(f"  loco   {held:5} {feat_name:15}  "
                  + " ".join(f"{n}={a:.3f}" for n, a in zip(pair_names, fs))
                  + f"   mean={np.mean(fs):.3f}±{np.std(fs, ddof=1):.3f}", flush=True)
    for feat_name in feats:
        for c in COHORTS:
            results["loco"][feat_name][c] = float(np.mean(fold_scores["loco"][feat_name][c]))
        results["loco"][feat_name]["MACRO"] = float(
            np.mean([results["loco"][feat_name][c] for c in COHORTS]))

    # ---- cancer type 4-way
    print("\n[bench] cancer-type 4-way OvR classification ...", flush=True)
    for feat_name, Zdict in feats.items():
        Xtr = np.concatenate([Zdict[c][idx_tr[c]] for c in COHORTS], axis=0)
        ytr = np.concatenate([np.array([c]*idx_tr[c].size) for c in COHORTS])
        Xev = np.concatenate([Zdict[c][idx_te[c]] for c in COHORTS], axis=0)
        yev = np.concatenate([np.array([c]*idx_te[c].size) for c in COHORTS])
        au = fit_multi(Xtr, ytr, Xev, yev, COHORTS)
        results["ctype"][feat_name] = au
        print(f"  ctype   {feat_name:15}  macro AUROC = {au:.4f}", flush=True)

    # ---- CSV
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "feature_set"] + COHORTS + ["MACRO"])
        for mode in ["within", "loco"]:
            for feat, r in results[mode].items():
                w.writerow([mode+"_tumor", feat] + [f"{r[c]:.4f}" for c in COHORTS] + [f"{r['MACRO']:.4f}"])
        for feat, au in results["ctype"].items():
            w.writerow(["cancer_type_4way", feat] + ["-", "-", "-", "-", f"{au:.4f}"])
    print(f"\n[bench] wrote {args.out_csv}", flush=True)

    # ---- Per-fold summary (mean/std/paired-t/stars) per cohort + MACRO ----
    print(f"\n[bench] per-fold mean±std + paired t-test (Sword vs MOFA) ...",
          flush=True)
    cis_all = {"within": {}, "loco": {}}
    for mode in ("within", "loco"):
        for c in COHORTS:
            a1 = np.asarray(fold_scores[mode]["Sword_Z_256"][c])
            a2 = np.asarray(fold_scores[mode]["MOFAFLEX_Z_15"][c])
            info = _paired_summary(a1, a2)
            cis_all[mode][c] = info
            print(f"  {mode:6} {c:5}  Sword {info['sword_mean']:.3f}±{info['sword_std']:.3f}  "
                  f"MOFA {info['mofa_mean']:.3f}±{info['mofa_std']:.3f}  "
                  f"paired-t p={info['p']:.3g} {info['stars']}", flush=True)
        # MACRO: paired across folds (per-fold macro = mean of 4 cohorts at that fold)
        a1_M = np.mean([fold_scores[mode]["Sword_Z_256"][c] for c in COHORTS], axis=0)
        a2_M = np.mean([fold_scores[mode]["MOFAFLEX_Z_15"][c] for c in COHORTS], axis=0)
        info_M = _paired_summary(a1_M, a2_M)
        cis_all[mode]["MACRO"] = info_M
        print(f"  {mode:6} MACRO  Sword {info_M['sword_mean']:.3f}±{info_M['sword_std']:.3f}  "
              f"MOFA {info_M['mofa_mean']:.3f}±{info_M['mofa_std']:.3f}  "
              f"paired-t p={info_M['p']:.3g} {info_M['stars']}", flush=True)

    # ---- bar plot (2 panels: within, loco) — height halved, cancer-type panel dropped
    fig, axes = plt.subplots(1, 2, figsize=scale_figsize(14, 2.75),
                              gridspec_kw={"width_ratios":[1.0, 1.0]})
    colors = MODEL_COLORS
    for ax, mode, title in [(axes[0], "within", "WITHIN-cohort tumor prediction"),
                             (axes[1], "loco",   "LEAVE-ONE-CANCER-OUT tumor transfer")]:
        x = np.arange(len(COHORTS)+1); labels = COHORTS + ["MACRO"]
        w = 0.4
        for i, feat in enumerate(feats):
            vals = [results[mode][feat][k] for k in labels]
            # error bars = per-fold std (symmetric)
            key_std = "sword_std" if "Sword" in feat else "mofa_std"
            key_mu  = "sword_mean" if "Sword" in feat else "mofa_mean"
            stds = [cis_all[mode][k][key_std] for k in labels]
            ax.bar(x + (i-0.5)*w, vals, w, color=colors[feat], edgecolor="none",
                    label=feat, yerr=stds,
                    error_kw={"elinewidth": 1.0, "capsize": 3, "ecolor": "black"})
            for xi, v in enumerate(vals):
                ax.text(x[xi] + (i-0.5)*w, v+0.012, f"{v:.2f}",
                         ha="center", fontsize=FONT_SIZE)
        # significance annotations (per cohort + MACRO)
        for xi, c in enumerate(labels):
            info = cis_all[mode][c]
            top = max(info["sword_mean"]+info["sword_std"],
                       info["mofa_mean"]+info["mofa_std"]) + 0.03
            x1 = xi - 0.5*w; x2 = xi + 0.5*w
            ax.plot([x1, x1, x2, x2], [top, top+0.008, top+0.008, top],
                     color="black", lw=1.0)
            ax.text(xi, top + 0.010, info["stars"], ha="center", va="bottom",
                     fontsize=FONT_SIZE+1, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(labels, fontweight="bold")
        ax.set_ylim(0.3, 1.10); ax.set_ylabel("AUROC")
        ax.axhline(0.5, color=GRID_COLOR, ls="--", linewidth=0.8)
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower right", fontsize=FONT_SIZE, frameon=True)
        for s in ("top","right"): ax.spines[s].set_visible(False)

    # (3rd cancer-type panel removed — kept in CSV only)

    fig.suptitle("Sword-Z (256d, non-linear) vs MOFAFLEX-Z (15d, linear) "
                 "· patch-level LR · same subsample",
                  fontweight="bold", y=1.02)
    for ext in ("pdf","png","svg"):
        fig.savefig(f"{args.out_dir}/sword_vs_mofaflex_classification_bar.{ext}",
                    bbox_inches="tight", dpi=200 if ext=="png" else None)
    plt.close(fig)
    print(f"[bench] wrote {args.out_dir}/sword_vs_mofaflex_classification_bar", flush=True)


if __name__ == "__main__":
    main()
