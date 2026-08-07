"""One-shot materializer: use metadata h5 + per-slide h5s to write a single
LOCAL-DISK sword_input h5 with per-cohort per-view top-N feature matrices.

Reuses feature_idx / keep_indices / coords / tumor / slide info from
sword_meta.h5 (no PASS A rescan). Writes to a local ext4 target (default
<PATH_TO_DATA>) so training reads happen on local disk  # TODO: configure via environment variable
instead of throttled NFS.

Parallelized with multiprocessing.Pool — 24 workers reading slides in parallel.
Output h5 layout matches build_sword_input.py so PatchCellSetDataset works
unchanged.
"""
from __future__ import annotations
import os, time, argparse
import numpy as np
import h5py
from multiprocessing import Pool

BASE = os.environ.get("PAL_SWORD",
                      os.environ.get("SWORD_ROOT", "./sword_data"))
META = f"{BASE}/data/sword_meta.h5"
COHORTS = ["BRCA", "COAD", "ESCA", "PRAD"]
VIEWS = ["cnv_bulk", "codex_protein", "methy_bulk", "mirna_bulk", "rnaseq_bulk"]


_META = None
def _init_worker(feat, paths, offs, keep):
    global _META
    _META = (feat, paths, offs, keep)


def _fetch_slide(args):
    """Read all top-N features for one slide, sequential scan → fast on NFS."""
    ci, s = args
    feat, paths, offs, keep = _META
    c = COHORTS[ci]
    fp = str(paths[c][s])
    lo, hi = int(offs[c][s]), int(offs[c][s + 1])
    if hi <= lo:
        return None
    raw_rows = keep[c][lo:hi].astype(np.int64)
    try:
        with h5py.File(fp, "r") as f:
            out = {}
            for v in VIEWS:
                # sequential full-slide read (avoids NFS random-access penalty)
                a = f[f"tasks/{v}/central_order_patch_prediction"][:]
                out[v] = a[raw_rows][:, feat[v]].astype(np.float32, copy=False)
        return (ci, s, lo, hi, out)
    except Exception as e:
        return (ci, s, lo, hi, {"err": str(e)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="<PATH_TO_DATA>")  # TODO: configure via environment variable
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    print(f"[matz] meta = {META}", flush=True)
    print(f"[matz] out  = {args.out}", flush=True)
    print(f"[matz] workers = {args.workers}", flush=True)

    with h5py.File(META, "r") as f:
        feat  = {v: f[f"feature_idx/{v}"][:].astype(np.int64) for v in VIEWS}
        paths = {c: f[f"slide_paths/{c}"][:].astype("U256")   for c in COHORTS}
        offs  = {c: f[f"slide_offsets/{c}"][:].astype(np.int64) for c in COHORTS}
        keep  = {c: f[f"keep_indices/{c}"][:].astype(np.int64) for c in COHORTS}
        coords_meta = {c: f[f"coords/{c}"][:].astype(np.int32) for c in COHORTS}
        tumor_meta  = {c: f[f"tumor_label/{c}"][:].astype(np.int8) for c in COHORTS}
        sid_meta    = {c: f[f"slide_id/{c}"][:].astype("S80") for c in COHORTS}
        nbr_meta    = {c: f[f"neighbor_idx/{c}"][:].astype(np.int32) for c in COHORTS}
        val_meta    = {c: f[f"neighbor_valid/{c}"][:].astype(np.int8) for c in COHORTS}
    print(f"[matz] view_dims (top-N) = { {v: len(feat[v]) for v in VIEWS} }",
          flush=True)
    print(f"[matz] cohort sizes = { {c: int(offs[c][-1]) for c in COHORTS} }",
          flush=True)

    # Pre-create output h5 with all target datasets, chunked for streaming writes
    print(f"[matz] pre-allocating output h5 ...", flush=True)
    t0 = time.time()
    with h5py.File(args.out, "w") as fo:
        for v in VIEWS:
            fo.create_dataset(f"feature_idx/{v}", data=feat[v].astype(np.int32))
        for c in COHORTS:
            N = int(offs[c][-1])
            for v in VIEWS:
                D = len(feat[v])
                fo.create_dataset(f"{v}/{c}", shape=(N, D), dtype=np.float32,
                                   chunks=(min(1024, N), D), compression=None)
            fo.create_dataset(f"coords/{c}",       data=coords_meta[c])
            fo.create_dataset(f"tumor_label/{c}",  data=tumor_meta[c])
            fo.create_dataset(f"slide_id/{c}",     data=sid_meta[c])
            fo.create_dataset(f"neighbor_idx/{c}",  data=nbr_meta[c])
            fo.create_dataset(f"neighbor_valid/{c}", data=val_meta[c])
        fo.create_dataset("groups_names", data=np.array([c.encode() for c in COHORTS]))
        fo.create_dataset("views_names",  data=np.array([v.encode() for v in VIEWS]))
        fo.create_dataset("cohort_sizes",
                          data=np.array([int(offs[c][-1]) for c in COHORTS], dtype=np.int64))
        # slide_offsets for potential downstream indexing
        for c in COHORTS:
            fo.create_dataset(f"slide_offsets/{c}", data=offs[c].astype(np.int64))
    print(f"[matz] pre-alloc: {time.time()-t0:.0f}s", flush=True)

    # Build parallel job list (cohort_idx, slide_idx)
    jobs = []
    for ci, c in enumerate(COHORTS):
        n_s = int(paths[c].shape[0])
        for s in range(n_s):
            jobs.append((ci, s))
    print(f"[matz] total slide jobs = {len(jobs)}", flush=True)

    # Parallel read + serial write (only one h5py writer per file allowed).
    # Workers return raw arrays; main process writes.
    t0 = time.time()
    n_done = 0
    n_err = 0
    with h5py.File(args.out, "a") as fo, \
         Pool(args.workers, initializer=_init_worker,
              initargs=(feat, paths, offs, keep)) as pool:
        for res in pool.imap_unordered(_fetch_slide, jobs, chunksize=2):
            if res is None:
                continue
            ci, s, lo, hi, out = res
            c = COHORTS[ci]
            if "err" in out:
                n_err += 1
                print(f"[matz] err {c}/{s}: {out['err']}", flush=True)
                continue
            for v in VIEWS:
                fo[f"{v}/{c}"][lo:hi] = out[v]
            n_done += 1
            if n_done % 25 == 0:
                pct = n_done / len(jobs) * 100
                eta = (time.time() - t0) * (len(jobs) - n_done) / max(1, n_done)
                print(f"[matz] {n_done}/{len(jobs)} ({pct:.1f}%)  "
                      f"t={time.time()-t0:.0f}s  ETA={eta/60:.0f}min  err={n_err}",
                      flush=True)
    print(f"[matz] DONE  wrote {n_done} slides  errors={n_err}  "
          f"t={time.time()-t0:.0f}s", flush=True)
    print(f"[matz] output size = {os.path.getsize(args.out)/1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
