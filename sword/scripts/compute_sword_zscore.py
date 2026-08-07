"""One-off: compute pooled mu/sd per view on top-N features → sword_meta.zscore.npz.

Streams a bounded random sample of slides per cohort to keep memory tiny.
~5 min single-threaded, ~90 s with 24 workers.
"""
from __future__ import annotations
import os, time, argparse
import numpy as np
import h5py
from multiprocessing import Pool

BASE = os.environ.get("PAL_SWORD",
                      os.environ.get("SWORD_ROOT", "./sword_data"))
META = f"{BASE}/data/sword_meta.h5"
OUT  = f"{BASE}/data/sword_meta.zscore.npz"

COHORTS = ["BRCA", "COAD", "ESCA", "PRAD"]
VIEWS = ["cnv_bulk", "codex_protein", "methy_bulk", "mirna_bulk", "rnaseq_bulk"]


def _load_meta():
    """Read tiny bits of meta needed for the scan."""
    with h5py.File(META, "r") as f:
        feat = {v: f[f"feature_idx/{v}"][:].astype(np.int64) for v in VIEWS}
        paths = {c: f[f"slide_paths/{c}"][:].astype("U256") for c in COHORTS}
        offs  = {c: f[f"slide_offsets/{c}"][:].astype(np.int64) for c in COHORTS}
        keep  = {c: f[f"keep_indices/{c}"][:].astype(np.int64) for c in COHORTS}
    return feat, paths, offs, keep


_META = None
def _init_worker(feat, paths, offs, keep):
    global _META
    _META = (feat, paths, offs, keep)


def _scan_slide(args):
    """Return per-view (sum, sqsum, n) for the top-N features of one slide."""
    ci, s = args
    feat, paths, offs, keep = _META
    c = COHORTS[ci]
    fp = str(paths[c][s])
    lo, hi = int(offs[c][s]), int(offs[c][s + 1])
    if hi <= lo:
        return None
    raw_rows = keep[c][lo:hi].tolist()
    try:
        with h5py.File(fp, "r") as f:
            out = {}
            for v in VIEWS:
                a = f[f"tasks/{v}/central_order_patch_prediction"][raw_rows]
                a = a[:, feat[v]].astype(np.float64, copy=False)
                out[v] = (a.sum(axis=0), (a ** 2).sum(axis=0), a.shape[0])
        return out
    except Exception as e:
        print(f"[zscore] err {fp[-40:]}: {e}", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--per_cohort_slides", type=int, default=200,
                    help="random slides per cohort to sample (0 = all)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    print(f"[zscore] meta = {META}", flush=True)
    feat, paths, offs, keep = _load_meta()
    print(f"[zscore] feature dims = { {v: len(feat[v]) for v in VIEWS} }", flush=True)

    rng = np.random.default_rng(args.seed)
    jobs = []
    for ci, c in enumerate(COHORTS):
        n_s = int(paths[c].shape[0])
        pick = np.arange(n_s) if args.per_cohort_slides <= 0 else \
                rng.choice(n_s, size=min(args.per_cohort_slides, n_s), replace=False)
        for s in sorted(pick.tolist()):
            jobs.append((ci, int(s)))
        print(f"[zscore] {c}: {len(pick)}/{n_s} slides", flush=True)
    print(f"[zscore] total slide scans = {len(jobs)}   workers={args.workers}", flush=True)

    sums = {v: np.zeros(len(feat[v]), dtype=np.float64) for v in VIEWS}
    sqs  = {v: np.zeros(len(feat[v]), dtype=np.float64) for v in VIEWS}
    counts = {v: 0 for v in VIEWS}

    t0 = time.time()
    with Pool(args.workers, initializer=_init_worker,
              initargs=(feat, paths, offs, keep)) as pool:
        for i, r in enumerate(pool.imap_unordered(_scan_slide, jobs, chunksize=2)):
            if r is None: continue
            for v in VIEWS:
                s, sq, n = r[v]
                sums[v] += s; sqs[v] += sq; counts[v] += n
            if (i + 1) % 50 == 0:
                print(f"[zscore] {i+1}/{len(jobs)}   n={counts[VIEWS[0]]:,}   "
                      f"t={time.time()-t0:.0f}s", flush=True)

    mu = {v: (sums[v] / counts[v]).astype(np.float32) for v in VIEWS}
    sd = {v: np.sqrt(np.maximum(sqs[v] / counts[v] - (sums[v] / counts[v]) ** 2, 1e-8)
                     ).astype(np.float32) for v in VIEWS}
    for v in VIEWS:
        print(f"[zscore] {v}: mu range [{mu[v].min():+.3f}, {mu[v].max():+.3f}]   "
              f"sd range [{sd[v].min():.3f}, {sd[v].max():.3f}]", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out,
             **{f"mu_{v}": mu[v] for v in VIEWS},
             **{f"sd_{v}": sd[v] for v in VIEWS})
    print(f"[zscore] wrote {args.out}   t={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
