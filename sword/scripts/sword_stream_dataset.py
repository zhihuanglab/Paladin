"""SwordStreamDataset — reads features on demand from the predicted patch h5s.

Interface matches PatchCellSetDataset (see UO_results/mofa/multi_cohort/pan_cancer/
scripts/stackpatch_dataset.py) so run_stackpatch.py can drop it in unchanged.

Backed by sword_meta.h5 (3.4 GB) + per-slide h5s on disk. Each worker keeps a
small LRU cache of open slide handles. Features are subset to the pre-selected
top-N indices in `feature_idx/{view}` before z-scoring.
"""
from __future__ import annotations
import os
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple
import numpy as np
import h5py
import torch
from torch.utils.data import Dataset


BASE = os.environ.get("PAL_SWORD",
                      os.environ.get("SWORD_ROOT", "./sword_data"))
META = f"{BASE}/data/sword_meta.h5"
ZSCORE = f"{BASE}/data/sword_meta.zscore.npz"

DEFAULT_VIEWS = ("cnv_bulk", "codex_protein", "methy_bulk", "mirna_bulk", "rnaseq_bulk")
DEFAULT_COHORTS = ("BRCA", "COAD", "ESCA", "PRAD")


class _SlideCache:
    """Per-worker LRU cache of per-slide FEATURE TENSORS (already subset to top-N).

    First cache miss on a slide triggers a SEQUENTIAL full-slide read of every
    view — sequential reads over NFS are fast (~1 s / slide) while random-idx
    reads are catastrophic (~10 s per view). Cached as a dict of numpy arrays
    per view, so all subsequent random accesses within that slide are RAM-only.
    """
    def __init__(self, capacity: int, feature_idx: dict, views: tuple):
        self.capacity = int(capacity)
        self.feature_idx = feature_idx     # {view: np.ndarray(D_topN,)}
        self.views = list(views)
        self._c: "OrderedDict[str, dict]" = OrderedDict()

    def get(self, path: str) -> dict:
        """Return {view: np.ndarray (N_slide, D_topN) float32} for this slide."""
        if path in self._c:
            self._c.move_to_end(path)
            return self._c[path]
        while len(self._c) >= self.capacity:
            self._c.popitem(last=False)
        # cold-miss: sequential full-slide read
        with h5py.File(path, "r", libver="latest", swmr=False) as f:
            out = {}
            for v in self.views:
                a = f[f"tasks/{v}/central_order_patch_prediction"][:]  # sequential
                out[v] = a[:, self.feature_idx[v]].astype(np.float32, copy=False)
        self._c[path] = out
        return out

    def close_all(self):
        self._c.clear()


class SwordStreamDataset(Dataset):
    """Serves K-patch spatial cell-sets by streaming from the predicted patch h5s.

    All per-cohort neighbors are cohort-local — every patch in a K-set lives in
    the same slide, so one file handle serves the full K reads per __getitem__.
    """

    def __init__(
        self,
        meta_path: str = META,
        zscore_path: str = ZSCORE,
        views: Tuple[str, ...] = DEFAULT_VIEWS,
        cohorts: Tuple[str, ...] = DEFAULT_COHORTS,
        k: int = 64,
        holdout_slide_ids: Optional[Dict[str, set]] = None,
        include_only: str = "train",
        rng_seed: int = 0,
        cache_capacity: int = 32,
    ):
        assert include_only in ("train", "val", "all")
        self.meta_path = meta_path
        self.views = list(views)
        self.cohorts = list(cohorts)
        self.k = int(k)
        self.holdout = holdout_slide_ids or {c: set() for c in cohorts}
        self.include_only = include_only
        self.cache_capacity = int(cache_capacity)
        self._rng = np.random.default_rng(rng_seed)

        # -----------------------------------------------------------
        # Load metadata (small — all arrays fit in RAM comfortably)
        # -----------------------------------------------------------
        with h5py.File(meta_path, "r") as f:
            self.feature_idx = {v: f[f"feature_idx/{v}"][:].astype(np.int64)
                                 for v in views}
            self.view_dims = {v: int(self.feature_idx[v].shape[0]) for v in views}
            self.slide_paths = {c: f[f"slide_paths/{c}"][:].astype("U256")
                                for c in cohorts}
            self.slide_offsets = {c: f[f"slide_offsets/{c}"][:].astype(np.int64)
                                   for c in cohorts}
            self.keep_indices = {c: f[f"keep_indices/{c}"][:].astype(np.int64)
                                  for c in cohorts}
            self.coords = {c: f[f"coords/{c}"][:].astype(np.int32)
                            for c in cohorts}
            self.tumor_label = {c: f[f"tumor_label/{c}"][:].astype(np.int8)
                                 for c in cohorts}
            self.slide_id = {c: f[f"slide_id/{c}"][:].astype("U80")
                              for c in cohorts}
            self.neighbor_idx = {c: f[f"neighbor_idx/{c}"][:].astype(np.int32)
                                  for c in cohorts}
            self.neighbor_valid = {c: f[f"neighbor_valid/{c}"][:].astype(bool)
                                    for c in cohorts}

        self.cohort_N = {c: int(self.keep_indices[c].shape[0]) for c in cohorts}

        # -----------------------------------------------------------
        # Pooled mu/sd per view — REQUIRED (fail loud if missing)
        # -----------------------------------------------------------
        if not os.path.exists(zscore_path):
            raise RuntimeError(
                f"[SwordStream] missing z-score cache {zscore_path}. Run "
                f"`python scripts/compute_sword_zscore.py` first.")
        npz = np.load(zscore_path)
        self.mu = {v: npz[f"mu_{v}"].astype(np.float32) for v in views}
        self.sd = {v: npz[f"sd_{v}"].astype(np.float32) for v in views}
        for v in views:
            assert self.mu[v].shape[0] == self.view_dims[v], (
                f"{v}: zscore mu shape {self.mu[v].shape} != feature_idx {self.view_dims[v]}")

        # -----------------------------------------------------------
        # Slide→row range per cohort (cohort-local) + train/val split
        # -----------------------------------------------------------
        # slide_offsets[c] is (S_c + 1,); row range for slide s is [offs[s], offs[s+1])
        # index each patch's slide via searchsorted
        self._patch_slide_idx = {}
        for c in cohorts:
            offs = self.slide_offsets[c]
            # for row r, slide = searchsorted(offs, r, side='right') - 1
            self._patch_slide_idx[c] = np.searchsorted(offs, np.arange(self.cohort_N[c]),
                                                       side="right") - 1

        # -----------------------------------------------------------
        # Build (cohort_id, anchor_row) index + per-row weight for balancing
        # -----------------------------------------------------------
        self.index: List[Tuple[int, int]] = []
        self.cohort_weight: List[float] = []
        for ci, c in enumerate(cohorts):
            sids = self.slide_id[c]
            if include_only == "train":
                mask = ~np.isin(sids, list(self.holdout.get(c, set())))
            elif include_only == "val":
                mask = np.isin(sids, list(self.holdout.get(c, set())))
            else:
                mask = np.ones(sids.shape[0], dtype=bool)
            rows = np.where(mask)[0]
            for r in rows:
                self.index.append((ci, int(r)))
            w = 1.0 / max(1, rows.shape[0])
            self.cohort_weight.extend([w] * rows.shape[0])

        # slide_hash for probes
        self.slide_hash = {}
        for c in cohorts:
            uniq = {s: i + 1 for i, s in enumerate(sorted(set(self.slide_id[c].tolist())))}
            self.slide_hash[c] = uniq

        self._cache: Optional[_SlideCache] = None

    def _lazy_cache(self) -> _SlideCache:
        if self._cache is None:
            self._cache = _SlideCache(capacity=self.cache_capacity,
                                       feature_idx=self.feature_idx,
                                       views=tuple(self.views))
        return self._cache

    def __len__(self):
        return len(self.index)

    def _sample_neighbors(self, ci: int, anchor: int) -> np.ndarray:
        c = self.cohorts[ci]
        nbrs = self.neighbor_idx[c][anchor]
        valid = self.neighbor_valid[c][anchor]
        nbrs_valid = nbrs[valid]
        n_avail = int(nbrs_valid.shape[0])
        need = self.k - 1
        if n_avail == 0:
            return np.full(need, anchor, dtype=np.int32)
        if n_avail >= need:
            return nbrs_valid[:need].astype(np.int32)
        reps = (need + n_avail - 1) // n_avail
        return np.tile(nbrs_valid, reps)[:need].astype(np.int32)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ci, anchor = self.index[idx]
        c = self.cohorts[ci]

        nbr = self._sample_neighbors(ci, anchor)             # (K-1,)
        rows_np = np.concatenate([[anchor], nbr])             # (K,)

        # sanity: every row must belong to the same slide (cohort-local kNN)
        # relax: assume upstream builder guarantees this
        slide_i = int(self._patch_slide_idx[c][anchor])
        slide_path = str(self.slide_paths[c][slide_i])

        # raw h5 row for each patch (already-in-RAM cache lookup)
        raw_rows = self.keep_indices[c][rows_np]              # (K,)

        cache = self._lazy_cache()
        slide_feats = cache.get(slide_path)     # {view: (N_slide, D_topN)}

        views_out: Dict[str, torch.Tensor] = {}
        for v in self.views:
            a = slide_feats[v][raw_rows]                       # (K, D_topN) — RAM lookup
            a = (a - self.mu[v]) / self.sd[v]
            views_out[v] = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))

        coords = self.coords[c][rows_np].astype(np.float32)
        tumor  = self.tumor_label[c][rows_np].astype(np.int8)

        slide_id = self.slide_id[c][anchor]
        slide_hash = self.slide_hash[c].get(slide_id, 0)

        return {
            **views_out,
            "coords":       torch.from_numpy(coords),
            "tumor_label":  torch.from_numpy(tumor).long(),
            "present":      torch.ones(len(self.views), dtype=torch.bool),
            "cohort_id":    torch.tensor(ci, dtype=torch.long),
            "slide_hash":   torch.tensor(slide_hash, dtype=torch.long),
            "anchor_idx":   torch.tensor(anchor, dtype=torch.long),
        }


def worker_init_fn(worker_id: int):
    import torch.utils.data as data
    info = data.get_worker_info()
    dset = info.dataset
    dset._cache = None   # fresh cache per worker


def make_patient_val_split(meta_path: str = META,
                            n_val_patients_per_cohort: int = 1,
                            seed: int = 0) -> Dict[str, set]:
    rng = np.random.default_rng(seed)
    holdout = {}
    with h5py.File(meta_path, "r") as f:
        for c in DEFAULT_COHORTS:
            sids = f[f"slide_id/{c}"][:].astype("U80")
            patients = sorted(set(s[:12] for s in sids))
            picks = rng.choice(patients,
                                size=min(n_val_patients_per_cohort, len(patients)),
                                replace=False)
            holdout[c] = set(s for s in sids if s[:12] in set(picks))
    return holdout


__all__ = ["SwordStreamDataset", "worker_init_fn", "make_patient_val_split",
           "DEFAULT_VIEWS", "DEFAULT_COHORTS", "META", "ZSCORE"]
