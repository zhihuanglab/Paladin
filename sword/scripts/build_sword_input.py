"""One-shot Sword input builder from the global_z_fm predictions.

Reads per-slide h5 directly from
    <PALADIN_PRED_ROOT>/TCGA-{c}/bulk/*.h5

Applies the SAME stratified subsample per slide (seed=1, 1000/slide balanced
by tumor_label) that build_views_cohort.py uses, so the sample composition is
directly comparable to the hoptimus0-derived joint_input_whole.h5.

Writes ONE self-contained hdf5 at
    <REPO_ROOT>/sword/data/sword_input.h5
with per-cohort per-view matrices, coords, slide_id, tumor_label, and per-slide
neighbor indices (k=15).
"""
from __future__ import annotations
import os, glob, json, time, argparse
import numpy as np
import h5py
from scipy.spatial import cKDTree

ROOT = os.environ.get("PALADIN_PRED_ROOT", "./paladin_predictions")
OUT_DIR = os.environ.get("PAL_SWORD", os.environ.get("SWORD_ROOT", "./sword_data")) + "/data"

COHORTS = ["BRCA", "COAD", "ESCA", "PRAD"]
VIEWS   = ["cnv_bulk", "codex_protein", "methy_bulk", "mirna_bulk", "rnaseq_bulk"]
DIMS    = {"cnv_bulk": 4033, "codex_protein": 73, "methy_bulk": 7387,
           "mirna_bulk": 743, "rnaseq_bulk": 4048}


def stratified_subsample(t: np.ndarray, per_slide: int, rng: np.random.Generator):
    """Same as build_views_cohort.py — seed=1 reproduces exactly."""
    good = np.where(t != -1)[0]
    if good.size == 0:
        return good
    t_good = t[good]
    if good.size <= per_slide:
        return good
    half = per_slide // 2
    n_tum = int((t_good == 1).sum()); n_non = int((t_good == 0).sum())
    take_tum = min(n_tum, half); take_non = min(n_non, per_slide - take_tum)
    if take_tum < half and n_non > take_non:
        take_non = min(n_non, per_slide - take_tum)
    elif take_non < (per_slide - take_tum) and n_tum > take_tum:
        take_tum = min(n_tum, per_slide - take_non)
    idx_tum = rng.choice(good[t_good == 1], size=take_tum, replace=False)
    idx_non = rng.choice(good[t_good == 0], size=take_non, replace=False)
    return np.sort(np.concatenate([idx_tum, idx_non]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{OUT_DIR}/sword_input.h5")
    ap.add_argument("--top_rna",   type=int, default=2000)
    ap.add_argument("--top_methy", type=int, default=2000)
    ap.add_argument("--top_cnv",   type=int, default=2000)
    ap.add_argument("--top_mirna", type=int, default=0, help="0 = keep all")
    ap.add_argument("--top_codex", type=int, default=0, help="0 = keep all")
    ap.add_argument("--per_slide", type=int, default=1000)
    ap.add_argument("--seed",  type=int, default=1)
    ap.add_argument("--k",     type=int, default=15, help="neighbors per patch")
    args = ap.parse_args()

    K = args.k
    TOPN = {"cnv_bulk": args.top_cnv, "codex_protein": args.top_codex,
            "methy_bulk": args.top_methy, "mirna_bulk": args.top_mirna,
            "rnaseq_bulk": args.top_rna}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # ============================================================
    # Pass 1: iterate all cohorts × slides, extract subsampled rows into
    # numpy arrays in memory. Also compute running Σx, Σx² per view (pooled)
    # for the top-K feature selection.
    # ============================================================
    per_cohort_data = {c: None for c in COHORTS}   # each: dict of arrays
    sums   = {v: None for v in VIEWS}
    sqs    = {v: None for v in VIEWS}
    counts = {v: 0    for v in VIEWS}

    t0 = time.time()
    for ci, ct in enumerate(COHORTS):
        all_files = sorted(glob.glob(f"{ROOT}/TCGA-{ct}/bulk/*.h5"))
        print(f"[{ct}] all slides: {len(all_files)}", flush=True)

        # 1a: enumerate slides with tumor_label
        files = []
        for fp in all_files:
            try:
                with h5py.File(fp, "r") as f:
                    if "tumor_label" in f:
                        files.append(fp)
            except Exception:
                pass
        print(f"[{ct}] slides with tumor_label: {len(files)}", flush=True)

        # 1b: replay stratified subsample (seed=1) — same order as build_views_cohort.py
        rng = np.random.default_rng(args.seed)
        keep_per_slide = []
        total = 0
        for i, fp in enumerate(files):
            with h5py.File(fp, "r") as f:
                t = f["tumor_label"][:]
            keep = stratified_subsample(t, args.per_slide, rng)
            keep_per_slide.append((fp, keep))
            total += keep.size

        print(f"[{ct}] total patches after subsample = {total:,}", flush=True)

        # 1c: pre-allocate + fill for this cohort
        arrs = {v: np.empty((total, DIMS[v]), dtype=np.float32) for v in VIEWS}
        coords_arr = np.empty((total, 2), dtype=np.int32)
        labels = np.empty(total, dtype=np.int8)
        sids   = np.empty(total, dtype="S80")
        idx = 0
        for j, (fp, keep) in enumerate(keep_per_slide):
            if keep.size == 0: continue
            sid = os.path.basename(fp).replace(".h5", "")
            try:
                with h5py.File(fp, "r") as f:
                    t = f["tumor_label"][:]
                    coords = f["coords"][:]
                    for v in VIEWS:
                        a = f[f"tasks/{v}/central_order_patch_prediction"][:]
                        arrs[v][idx:idx+keep.size] = a[keep].astype(np.float32)
                    coords_arr[idx:idx+keep.size] = coords[keep].astype(np.int32)
                    labels[idx:idx+keep.size] = t[keep]
                    sids[idx:idx+keep.size]   = sid.encode()
            except Exception as e:
                print(f"[{ct}] fill err {sid[:24]}: {e}", flush=True)
                continue
            idx += keep.size
            if (j + 1) % 100 == 0:
                print(f"[{ct}] pass1 [{j+1}/{len(keep_per_slide)}] filled={idx}  "
                      f"t={time.time()-t0:.1f}s", flush=True)

        # trim tail
        for v in VIEWS: arrs[v] = arrs[v][:idx]
        coords_arr = coords_arr[:idx]; labels = labels[:idx]; sids = sids[:idx]

        per_cohort_data[ct] = {"arrs": arrs, "coords": coords_arr,
                                "labels": labels, "sids": sids}

        # accumulate per-view stats
        for v in VIEWS:
            a = arrs[v]
            s = a.sum(axis=0); sq = (a**2).sum(axis=0)
            sums[v]   = s  if sums[v]  is None else sums[v]  + s
            sqs[v]    = sq if sqs[v]   is None else sqs[v]   + sq
            counts[v] += a.shape[0]

        print(f"[{ct}] DONE  N={idx:,}  t={time.time()-t0:.1f}s", flush=True)

    # ============================================================
    # Pass 2: pick top-K features per view by pooled variance
    # ============================================================
    feature_idx = {}
    for v in VIEWS:
        n = counts[v]
        mean = sums[v] / n
        var  = np.maximum(sqs[v] / n - mean**2, 0.0)
        D = var.shape[0]
        top = TOPN[v] if TOPN[v] > 0 else D
        top = min(top, D)
        idx = np.argsort(-var)[:top]
        feature_idx[v] = np.sort(idx)
        print(f"[feat] {v}: D={D} -> {top}  var_range=[{var[idx].min():.3f},{var[idx].max():.3f}]",
              flush=True)

    # ============================================================
    # Pass 3: write joint h5 with feature-subset + kNN per slide
    # ============================================================
    per_cohort_N = {}
    print(f"[write] -> {args.out}", flush=True)
    with h5py.File(args.out, "w") as fout:
        for v in VIEWS:
            fout.create_dataset(f"feature_idx/{v}", data=feature_idx[v].astype(np.int32))

        for ct in COHORTS:
            d = per_cohort_data[ct]
            N = d["labels"].shape[0]
            per_cohort_N[ct] = int(N)
            for v in VIEWS:
                a = d["arrs"][v][:, feature_idx[v]]
                fout.create_dataset(f"{v}/{ct}", data=a, compression=None)
            fout.create_dataset(f"coords/{ct}", data=d["coords"])
            fout.create_dataset(f"tumor_label/{ct}", data=d["labels"])
            fout.create_dataset(f"slide_id/{ct}", data=d["sids"])

            # kNN per slide (cohort-local rows)
            nbr = np.full((N, K), -1, dtype=np.int32)
            valid = np.zeros((N, K), dtype=np.int8)
            # slide ranges (contiguous per slide from build order)
            sids_str = d["sids"].astype("U80")
            prev, start = None, 0
            slide_ranges = []
            for i, s in enumerate(sids_str):
                if s != prev:
                    if prev is not None: slide_ranges.append((start, i))
                    prev, start = s, i
            slide_ranges.append((start, N))
            for s0, s1 in slide_ranges:
                sc = d["coords"][s0:s1].astype(np.float64)
                n_s = s1 - s0
                if n_s < 2: continue
                k_q = min(K + 1, n_s)
                tree = cKDTree(sc)
                _, local = tree.query(sc, k=k_q)
                ak = k_q - 1
                nbr[s0:s0 + n_s, :ak]   = local[:, 1:1+ak].astype(np.int32) + s0
                valid[s0:s0 + n_s, :ak] = 1
            fout.create_dataset(f"neighbor_idx/{ct}",   data=nbr)
            fout.create_dataset(f"neighbor_valid/{ct}", data=valid)
            print(f"[write] {ct}  N={N:,}  slides={len(slide_ranges)}  wrote", flush=True)

        fout.create_dataset("groups_names", data=np.array([c.encode() for c in COHORTS]))
        fout.create_dataset("views_names",  data=np.array([v.encode() for v in VIEWS]))
        fout.create_dataset("cohort_sizes",
                            data=np.array([per_cohort_N[c] for c in COHORTS], dtype=np.int64))

    info = {"cohorts": COHORTS, "views": VIEWS,
            "per_cohort_N": per_cohort_N,
            "features_kept": {v: int(feature_idx[v].shape[0]) for v in VIEWS},
            "top_per_view": {v: TOPN[v] for v in VIEWS},
            "seed": args.seed, "per_slide": args.per_slide, "k": K,
            "source_root": ROOT}
    with open(args.out.replace(".h5", ".json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"[DONE] joint N = {sum(per_cohort_N.values()):,}   "
          f"total features kept = {sum(info['features_kept'].values()):,}", flush=True)


if __name__ == "__main__":
    main()
