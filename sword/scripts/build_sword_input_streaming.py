"""Streaming Sword input builder — no per-slide cap, no full-cohort RAM peak.

Two passes over the source pipeline raw upstream:
  Pass A: quick scan → per-view Σx, Σx² per feature (bounded by raw feature dim)
    → pick top-N features per view by pooled variance.
  Pass B: iterate cohorts + slides again → subset to top-N features per view →
    write directly to h5 slide-by-slide with chunked datasets. Peak RAM never
    exceeds one slide × top-N features (~10K × 6.8K × 4 = 260 MB), totally
    independent of full corpus size.

Also emits per-slide cohort-local k-NN in coord space (k=15) like the original
builder.

Writes to sword_input.h5 at $PAL_SWORD/data/sword_input.h5.
"""
from __future__ import annotations
import os, glob, time, argparse
import numpy as np
import h5py
from scipy.spatial import cKDTree

ROOT = os.environ.get("PALADIN_PRED_ROOT", "./paladin_predictions")
BASE = os.environ.get("PAL_SWORD",
                      os.environ.get("SWORD_ROOT", "./sword_data"))
OUT_DIR = f"{BASE}/data"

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
    all_files = sorted(glob.glob(f"{ROOT}/TCGA-{ct}/bulk/*.h5"))
    keep = []
    for fp in all_files:
        try:
            with h5py.File(fp, "r") as f:
                if "tumor_label" in f: keep.append(fp)
        except Exception: pass
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{OUT_DIR}/sword_input.h5")
    ap.add_argument("--top_rna",   type=int, default=2000)
    ap.add_argument("--top_methy", type=int, default=2000)
    ap.add_argument("--top_cnv",   type=int, default=2000)
    ap.add_argument("--top_mirna", type=int, default=0)
    ap.add_argument("--top_codex", type=int, default=0)
    ap.add_argument("--per_slide", type=int, default=10_000_000,
                    help="patches per slide (default=all)")
    ap.add_argument("--seed",  type=int, default=1)
    ap.add_argument("--k",     type=int, default=15, help="kNN per patch")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    K = args.k
    TOPN = {"cnv_bulk": args.top_cnv, "codex_protein": args.top_codex,
            "methy_bulk": args.top_methy, "mirna_bulk": args.top_mirna,
            "rnaseq_bulk": args.top_rna}

    print(f"[cfg] per_slide={args.per_slide}, seed={args.seed}", flush=True)
    print(f"[cfg] out={args.out}", flush=True)

    # -----------------------------------------------------------
    # Enumerate valid slides per cohort ONCE
    # -----------------------------------------------------------
    slides_by_ct = {}
    for ct in COHORTS:
        s = scan_slides(ct)
        slides_by_ct[ct] = s
        print(f"[enum] {ct}: {len(s)} slides", flush=True)

    # -----------------------------------------------------------
    # PASS A — per-view running Σx / Σx² for top-N feature selection
    # Streams one slide at a time. Never holds full-corpus features.
    # -----------------------------------------------------------
    sums = {v: np.zeros(DIMS[v], dtype=np.float64) for v in VIEWS}
    sqs  = {v: np.zeros(DIMS[v], dtype=np.float64) for v in VIEWS}
    counts = {v: 0 for v in VIEWS}
    total_kept = {}

    t0 = time.time()
    for ct in COHORTS:
        rng = np.random.default_rng(args.seed)
        n_ct = 0
        for j, fp in enumerate(slides_by_ct[ct]):
            try:
                with h5py.File(fp, "r") as f:
                    t = f["tumor_label"][:]
                    keep = stratified_subsample(t, args.per_slide, rng)
                    if keep.size == 0: continue
                    n_ct += keep.size
                    for v in VIEWS:
                        a = f[f"tasks/{v}/central_order_patch_prediction"][keep].astype(np.float32)
                        sums[v] += a.sum(axis=0, dtype=np.float64)
                        sqs[v]  += (a.astype(np.float64) ** 2).sum(axis=0)
                        counts[v] += a.shape[0]
            except Exception as e:
                print(f"[passA] err {fp}: {e}", flush=True)
            if (j + 1) % 100 == 0:
                print(f"[passA {ct}] {j+1}/{len(slides_by_ct[ct])} patches so far={n_ct:,}  "
                      f"t={time.time()-t0:.0f}s", flush=True)
        total_kept[ct] = n_ct
        print(f"[passA {ct}] DONE  N={n_ct:,}  t={time.time()-t0:.0f}s", flush=True)

    # top-N feature selection per view (pooled variance)
    feature_idx = {}
    for v in VIEWS:
        n = counts[v]
        mean = sums[v] / n
        var  = np.maximum(sqs[v] / n - mean ** 2, 0.0)
        D = var.shape[0]
        top = TOPN[v] if TOPN[v] > 0 else D
        top = min(top, D)
        idx = np.argsort(-var)[:top]
        feature_idx[v] = np.sort(idx).astype(np.int32)
        print(f"[feat] {v}: D={D} -> {top}", flush=True)

    # -----------------------------------------------------------
    # PASS B — write directly to h5 slide-by-slide, chunked
    # -----------------------------------------------------------
    print(f"[write] -> {args.out}   totals={total_kept}", flush=True)
    with h5py.File(args.out, "w") as fout:
        for v in VIEWS:
            fout.create_dataset(f"feature_idx/{v}", data=feature_idx[v])

        for ct in COHORTS:
            N = total_kept[ct]
            print(f"[write {ct}] pre-allocating N={N:,}", flush=True)
            # Pre-create datasets (chunked for streaming writes)
            for v in VIEWS:
                D = len(feature_idx[v])
                fout.create_dataset(f"{v}/{ct}", shape=(N, D), dtype=np.float32,
                                    chunks=(min(1024, N), D), compression=None)
            fout.create_dataset(f"coords/{ct}",       shape=(N, 2), dtype=np.int32)
            fout.create_dataset(f"tumor_label/{ct}",  shape=(N,),   dtype=np.int8)
            fout.create_dataset(f"slide_id/{ct}",     shape=(N,),   dtype="S80")

            rng = np.random.default_rng(args.seed)
            idx = 0
            slide_ranges = []
            for j, fp in enumerate(slides_by_ct[ct]):
                sid = os.path.basename(fp).replace(".h5", "")
                try:
                    with h5py.File(fp, "r") as f:
                        t = f["tumor_label"][:]
                        keep = stratified_subsample(t, args.per_slide, rng)
                        if keep.size == 0: continue
                        coords = f["coords"][keep].astype(np.int32)
                        # write feature-subset per view
                        for v in VIEWS:
                            a = f[f"tasks/{v}/central_order_patch_prediction"][keep]
                            a = a[:, feature_idx[v]].astype(np.float32)
                            fout[f"{v}/{ct}"][idx:idx+keep.size] = a
                        fout[f"coords/{ct}"][idx:idx+keep.size]      = coords
                        fout[f"tumor_label/{ct}"][idx:idx+keep.size] = t[keep]
                        fout[f"slide_id/{ct}"][idx:idx+keep.size]    = sid.encode()
                        slide_ranges.append((idx, idx + keep.size, coords))
                        idx += keep.size
                except Exception as e:
                    print(f"[passB {ct}] err {sid[:24]}: {e}", flush=True)
                if (j + 1) % 100 == 0:
                    print(f"[passB {ct}] {j+1}/{len(slides_by_ct[ct])} idx={idx:,}  "
                          f"t={time.time()-t0:.0f}s", flush=True)

            # kNN per slide (cohort-local rows)
            print(f"[knn {ct}] building k-NN for {len(slide_ranges)} slides", flush=True)
            nbr   = np.full((N, K), -1, dtype=np.int32)
            valid = np.zeros((N, K), dtype=np.int8)
            for s, e, coords in slide_ranges:
                if e - s < 2:
                    nbr[s:e] = np.arange(s, e).reshape(-1, 1)
                    valid[s:e, 0] = 1
                    continue
                tree = cKDTree(coords)
                k_query = min(K + 1, e - s)
                _, ii = tree.query(coords, k=k_query)
                # drop self (col 0) → shift left
                ii = ii[:, 1:]
                pad = K - ii.shape[1]
                if pad > 0:
                    ii = np.concatenate([ii, np.full((ii.shape[0], pad), -1, dtype=int)], axis=1)
                # cohort-local absolute indices
                nbr[s:e]   = np.where(ii >= 0, ii + s, -1).astype(np.int32)
                valid[s:e] = (ii >= 0).astype(np.int8)
            fout.create_dataset(f"neighbor_idx/{ct}",   data=nbr,   dtype=np.int32)
            fout.create_dataset(f"neighbor_valid/{ct}", data=valid, dtype=np.int8)

            print(f"[write {ct}] DONE N={idx:,}  t={time.time()-t0:.0f}s", flush=True)

    print(f"[all-done] t={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
