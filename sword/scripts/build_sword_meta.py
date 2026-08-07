"""Metadata-only builder — no 600 GB intermediate h5.

Pass A: enumerate slides, do stratified-subsample per slide (default = all
patches), scan raw features for per-view variance → pick top-N feature indices.

Pass B: write ONE small metadata h5 (`sword_meta.h5`) containing:
  feature_idx/{view}       int32 (D_topN,)
  slide_paths/{cohort}     S256 (n_slides,)
  slide_offsets/{cohort}   int64 (n_slides + 1,)   cumulative patch offset
  keep_indices/{cohort}    int32 (N_c,)            raw-slide row kept for each cohort-local patch
  coords/{cohort}          int32 (N_c, 2)
  tumor_label/{cohort}     int8  (N_c,)
  slide_id/{cohort}        S80   (N_c,)
  neighbor_idx/{cohort}    int32 (N_c, K)          cohort-local kNN in coord space
  neighbor_valid/{cohort}  int8  (N_c, K)

Total size: ~500 MB (vs ~600 GB for the full-feature h5 build).

The training data loader reads features on-the-fly from the predicted patch h5s
using the stored (slide_path, keep_index, feature_idx) triple → no giant
duplicated dataset.
"""
from __future__ import annotations
import os, glob, time, argparse
import numpy as np
import h5py
from scipy.spatial import cKDTree
from multiprocessing import Pool

ROOT = os.environ.get("PALADIN_PRED_ROOT", "./paladin_predictions")
BASE = os.environ.get("PAL_SWORD",
                      os.environ.get("SWORD_ROOT", "./sword_data"))

COHORTS = ["BRCA", "COAD", "ESCA", "PRAD"]
VIEWS   = ["cnv_bulk", "codex_protein", "methy_bulk", "mirna_bulk", "rnaseq_bulk"]
DIMS    = {"cnv_bulk": 4033, "codex_protein": 73, "methy_bulk": 7387,
           "mirna_bulk": 743, "rnaseq_bulk": 4048}


def stratified_subsample(t, per_slide, rng):
    good = np.where(t != -1)[0]
    if good.size == 0: return good
    t_good = t[good]
    if good.size <= per_slide: return good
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


def scan_slides(ct):
    return sorted(glob.glob(f"{ROOT}/TCGA-{ct}/bulk/*.h5"))


def scan_slide_stats(args):
    """Worker: return per-view (sum, sq, count, keep_idx, coords, tumor_label)."""
    fp, per_slide, seed = args
    try:
        with h5py.File(fp, "r") as f:
            if "tumor_label" not in f: return None
            t = f["tumor_label"][:]
            rng = np.random.default_rng(seed)      # deterministic per-slide
            keep = stratified_subsample(t, per_slide, rng)
            if keep.size == 0: return None
            coords = f["coords"][keep].astype(np.int32)
            t_keep = t[keep].astype(np.int8)
            sums = {}; sqs = {}
            for v in VIEWS:
                a = f[f"tasks/{v}/central_order_patch_prediction"][keep].astype(np.float32)
                sums[v] = a.sum(axis=0, dtype=np.float64)
                sqs[v]  = (a.astype(np.float64) ** 2).sum(axis=0)
            return {
                "path": fp, "keep": keep.astype(np.int32), "coords": coords,
                "tumor": t_keep, "n": int(keep.size),
                "sums": sums, "sqs": sqs,
            }
    except Exception as e:
        return {"err": str(e), "path": fp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{BASE}/data/sword_meta.h5")
    ap.add_argument("--top_rna",   type=int, default=2000)
    ap.add_argument("--top_methy", type=int, default=2000)
    ap.add_argument("--top_cnv",   type=int, default=2000)
    ap.add_argument("--top_mirna", type=int, default=0)
    ap.add_argument("--top_codex", type=int, default=0)
    ap.add_argument("--per_slide", type=int, default=10_000_000)
    ap.add_argument("--seed",  type=int, default=1)
    ap.add_argument("--k",     type=int, default=15)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    K = args.k
    TOPN = {"cnv_bulk": args.top_cnv, "codex_protein": args.top_codex,
            "methy_bulk": args.top_methy, "mirna_bulk": args.top_mirna,
            "rnaseq_bulk": args.top_rna}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    print(f"[cfg] out={args.out}  per_slide={args.per_slide}  workers={args.workers}", flush=True)

    # -----------------------------------------------------------
    # Parallel per-slide scan (each worker returns stats + keep + coords)
    # -----------------------------------------------------------
    all_meta = {}                       # cohort -> list of dict per slide
    sums = {v: np.zeros(DIMS[v], dtype=np.float64) for v in VIEWS}
    sqs  = {v: np.zeros(DIMS[v], dtype=np.float64) for v in VIEWS}
    counts = {v: 0 for v in VIEWS}
    t0 = time.time()

    for ct in COHORTS:
        files = scan_slides(ct)
        print(f"[scan {ct}] {len(files)} raw slides", flush=True)
        jobs = [(fp, args.per_slide, args.seed + i) for i, fp in enumerate(files)]
        with Pool(args.workers) as pool:
            results = []
            for j, r in enumerate(pool.imap_unordered(scan_slide_stats, jobs, chunksize=4)):
                if r is None: continue
                if "err" in r:
                    print(f"[scan {ct}] err {r['path'][-32:]}: {r['err']}", flush=True)
                    continue
                results.append(r)
                for v in VIEWS:
                    sums[v] += r["sums"][v]; sqs[v]  += r["sqs"][v]
                    counts[v] += r["n"]
                if (j + 1) % 100 == 0:
                    print(f"[scan {ct}] {j+1}/{len(files)}  patches so far={counts[VIEWS[0]]:,}  "
                          f"t={time.time()-t0:.0f}s", flush=True)
        # sort results by path so ordering is stable across cohorts
        results.sort(key=lambda r: r["path"])
        all_meta[ct] = results
        print(f"[scan {ct}] DONE  slides_used={len(results)}  "
              f"patches={sum(r['n'] for r in results):,}  t={time.time()-t0:.0f}s",
              flush=True)

    # top-N feature selection
    feature_idx = {}
    for v in VIEWS:
        n = counts[v]
        if n == 0:
            print(f"[feat] {v}: n=0 — abort"); return
        mean = sums[v] / n
        var  = np.maximum(sqs[v] / n - mean ** 2, 0.0)
        D = var.shape[0]
        top = TOPN[v] if TOPN[v] > 0 else D
        top = min(top, D)
        idx = np.argsort(-var)[:top]
        feature_idx[v] = np.sort(idx).astype(np.int32)
        print(f"[feat] {v}: D={D} -> {top}", flush=True)

    # -----------------------------------------------------------
    # Write metadata h5
    # -----------------------------------------------------------
    print(f"[write] -> {args.out}", flush=True)
    with h5py.File(args.out, "w") as fo:
        for v in VIEWS:
            fo.create_dataset(f"feature_idx/{v}", data=feature_idx[v])

        for ct in COHORTS:
            results = all_meta[ct]
            n_slides = len(results)
            # slide offsets (cumulative)
            offs = np.zeros(n_slides + 1, dtype=np.int64)
            for i, r in enumerate(results):
                offs[i + 1] = offs[i] + r["n"]
            N = int(offs[-1])

            # cohort-wide flat arrays
            keep_arr   = np.empty(N, dtype=np.int32)
            coords_arr = np.empty((N, 2), dtype=np.int32)
            tumor_arr  = np.empty(N, dtype=np.int8)
            sid_arr    = np.empty(N, dtype="S80")
            path_arr   = np.empty(n_slides, dtype="S256")
            for i, r in enumerate(results):
                s, e = offs[i], offs[i + 1]
                keep_arr[s:e]   = r["keep"]
                coords_arr[s:e] = r["coords"]
                tumor_arr[s:e]  = r["tumor"]
                sid = os.path.basename(r["path"]).replace(".h5", "")
                sid_arr[s:e]    = sid.encode()
                path_arr[i]     = r["path"].encode()

            # kNN in coord space per slide
            nbr   = np.full((N, K), -1, dtype=np.int32)
            valid = np.zeros((N, K), dtype=np.int8)
            for i, r in enumerate(results):
                s, e = offs[i], offs[i + 1]
                if e - s < 2:
                    nbr[s:e] = np.arange(s, e).reshape(-1, 1)
                    valid[s:e, 0] = 1
                    continue
                tree = cKDTree(r["coords"])
                k_query = min(K + 1, e - s)
                _, ii = tree.query(r["coords"], k=k_query)
                ii = ii[:, 1:]     # drop self
                pad = K - ii.shape[1]
                if pad > 0:
                    ii = np.concatenate([ii, np.full((ii.shape[0], pad), -1, dtype=int)], axis=1)
                nbr[s:e]   = np.where(ii >= 0, ii + s, -1).astype(np.int32)
                valid[s:e] = (ii >= 0).astype(np.int8)

            fo.create_dataset(f"slide_paths/{ct}",     data=path_arr)
            fo.create_dataset(f"slide_offsets/{ct}",   data=offs)
            fo.create_dataset(f"keep_indices/{ct}",    data=keep_arr)
            fo.create_dataset(f"coords/{ct}",          data=coords_arr)
            fo.create_dataset(f"tumor_label/{ct}",     data=tumor_arr)
            fo.create_dataset(f"slide_id/{ct}",        data=sid_arr)
            fo.create_dataset(f"neighbor_idx/{ct}",    data=nbr)
            fo.create_dataset(f"neighbor_valid/{ct}",  data=valid)
            print(f"[write {ct}] N={N:,}  n_slides={n_slides}", flush=True)

    print(f"[all-done] t={time.time()-t0:.0f}s   meta={args.out}", flush=True)


if __name__ == "__main__":
    main()
