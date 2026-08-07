"""Streaming MOFA-lite over the predicted patch h5s — matches mofaflex output layout.

Model: joint linear factor analysis
    X_v_batch ≈ Z_batch @ W_v      per view
    W_v ∈ R^{K × D_v} — shared across cohorts (matches joint mofaflex)
    Z_batch ∈ R^{B × K} — computed CLOSED-FORM per minibatch:
        Z = (Σ_v W_vᵀ W_v + λ I)⁻¹ Σ_v W_vᵀ X_v
    (Gaussian likelihood, per-view balanced by 1/D_v)

Training: AdamW on W only (Z is deterministic given W + batch). Sparsity on W
via soft-thresholding (proximal L1) approximates the spike-slab prior mofaflex
uses. Data z-scored via sword_meta.zscore.npz.

Streaming: SwordStreamDataset(k=1) — one patch per "set". Minibatch of B mixed
across cohorts via CohortBalancedSampler. No 570 GB RAM peak — same streaming
budget as Sword (~1 GB / worker).

After training: full-pass over each cohort → save Z (K, N_c) per cohort + W
(K, D_v) per view in mofapy2-compatible hdf5 layout, so all downstream scripts
consume it identically.
"""
from __future__ import annotations
import os, sys, argparse, time, json
import numpy as np
import h5py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler


BASE = os.environ.get("PAL_SWORD",
                      os.environ.get("SWORD_ROOT", "./sword_data"))
# Reuse the LOCAL-h5 dataset from the pan_cancer scripts (fast random reads on ext4)
# `mm_stack` lives at `<REPO_ROOT>/sword/model/mm_stack.py`; scripts sit
# at `<REPO_ROOT>/sword/scripts/`.  Add the sword root so `from model...`
# imports resolve.
PAN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{PAN}/scripts")
sys.path.insert(0, f"{BASE}/scripts")

# Default: point at the local /data materialized full-patch h5
LOCAL_JOINT = f"{PAN}/data/sword_input_full.h5"


class CohortBalancedSampler(Sampler):
    """Two-level: uniform over cohorts, then uniform within-cohort row."""
    def __init__(self, cohort_ranges, num_samples: int, seed: int = 0):
        self.cohort_ranges = [(int(a), int(b)) for a, b in cohort_ranges]
        self.n_cohorts = len(self.cohort_ranges)
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.epoch = 0

    def __iter__(self):
        g = torch.Generator(); g.manual_seed(self.seed + self.epoch)
        ci = torch.randint(low=0, high=self.n_cohorts,
                           size=(self.num_samples,), generator=g).tolist()
        out = []
        for c in ci:
            a, b = self.cohort_ranges[c]
            out.append(int(torch.randint(low=a, high=b, size=(1,),
                                          generator=g).item()))
        return iter(out)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)


class SequentialCohortSampler(Sampler):
    """For extraction: walk through one cohort's rows in order."""
    def __init__(self, start: int, end: int):
        self.start, self.end = int(start), int(end)
    def __iter__(self):
        return iter(range(self.start, self.end))
    def __len__(self):
        return self.end - self.start


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--tag", default="mofa_stream_allpatch")
    ap.add_argument("--joint_path", default=LOCAL_JOINT,
                     help="path to monolithic sword_input h5 on LOCAL disk")
    ap.add_argument("--n_factors", type=int, default=15)
    ap.add_argument("--epochs",         type=int, default=100)
    ap.add_argument("--steps_per_epoch", type=int, default=2000)
    ap.add_argument("--batch",          type=int, default=512,
                     help="patches per minibatch")
    ap.add_argument("--lr",             type=float, default=1e-2)
    ap.add_argument("--wd",             type=float, default=0.0)
    ap.add_argument("--l1_w",           type=float, default=1e-3,
                     help="L1 penalty on W (SnS proxy)")
    ap.add_argument("--z_ridge",        type=float, default=1e-3,
                     help="ridge on Z closed-form solve")
    ap.add_argument("--n_workers",      type=int, default=8)
    ap.add_argument("--seed",           type=int, default=1)
    ap.add_argument("--log_every",      type=int, default=100)
    ap.add_argument("--ckpt_every",     type=int, default=2000)
    ap.add_argument("--extract_batch",  type=int, default=2048,
                     help="patches per batch for post-training Z extraction")
    ap.add_argument("--resume",         default="")
    ap.add_argument("--dry",            action="store_true")
    return ap.parse_args()


class StreamMOFA(nn.Module):
    """Shared per-view W ∈ R^{K × D_v}. Z computed closed-form per batch."""
    def __init__(self, view_dims: dict, n_factors: int = 15,
                  z_ridge: float = 1e-3, init_scale: float = 0.1):
        super().__init__()
        self.K = int(n_factors)
        self.views = list(view_dims.keys())
        self.view_dims = dict(view_dims)
        self.z_ridge = float(z_ridge)
        # W_v ∈ R^{K × D_v} — one per view
        self.W = nn.ParameterDict({
            v: nn.Parameter(torch.randn(self.K, view_dims[v]) * init_scale)
            for v in self.views
        })

    def solve_Z(self, x: dict) -> torch.Tensor:
        """Closed-form Z per batch given current W."""
        # A = Σ_v W_v W_vᵀ + λI ∈ R^{K × K}
        # B = Σ_v W_v X_vᵀ ∈ R^{K × Bsz}
        # Z = A⁻¹ B ∈ R^{K × Bsz} → transpose to (Bsz, K)
        A = torch.eye(self.K, device=self.W[self.views[0]].device,
                      dtype=self.W[self.views[0]].dtype) * self.z_ridge
        B = None
        for v in self.views:
            Wv = self.W[v]                      # (K, D_v)
            A = A + Wv @ Wv.T                    # (K, K)
            b = Wv @ x[v].T                      # (K, Bsz)
            B = b if B is None else B + b
        # solve (K x K) system, K=15 → cheap
        Z = torch.linalg.solve(A, B)             # (K, Bsz)
        return Z.T                               # (Bsz, K)

    def forward(self, x: dict) -> dict:
        Z = self.solve_Z(x)                      # (Bsz, K)
        losses = {}
        recon_total = 0.0
        for v in self.views:
            pred = Z @ self.W[v]                 # (Bsz, D_v)
            diff = pred - x[v]
            # per-view balanced MSE
            l_v = (diff ** 2).mean()
            losses[v] = l_v
            recon_total = recon_total + l_v
        # L1 on W (soft SnS proxy)
        l1 = sum(self.W[v].abs().mean() for v in self.views)
        return {"Z": Z, "loss_recon": recon_total, "loss_l1": l1,
                "per_view_loss": losses}


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    from stackpatch_dataset import (
        PatchCellSetDataset, worker_init_fn, DEFAULT_COHORTS,
    )

    ckpt_dir  = f"{BASE}/data/{args.tag}_ckpt"
    log_path  = f"{ckpt_dir}/log.jsonl"
    out_model = f"{BASE}/data/{args.tag}_model.hdf5"
    os.makedirs(ckpt_dir, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype  = torch.float32   # linear model — keep fp32 for numerical stability

    print(f"[mofa-s] args = {vars(args)}", flush=True)
    print(f"[mofa-s] joint_path = {args.joint_path}", flush=True)

    t0 = time.time()
    # k=1 — MOFA is per-patch, no spatial neighborhood needed. PatchCellSetDataset
    # reads from a monolithic ext4 h5 → fast random access (~30 ms / batch).
    ds = PatchCellSetDataset(joint_path=args.joint_path, k=1,
                              holdout_slide_ids={c: set() for c in DEFAULT_COHORTS},
                              include_only="all", rng_seed=args.seed)
    print(f"[mofa-s] full N = {len(ds):,}  init={time.time()-t0:.1f}s", flush=True)
    view_dims = ds.view_dims
    views     = ds.views
    print(f"[mofa-s] view_dims = {view_dims}", flush=True)

    # cohort_ranges into ds.index
    cohort_ranges = []
    cur = 0
    for ci in range(len(ds.cohorts)):
        n_ci = sum(1 for (c, _) in ds.index if c == ci)
        cohort_ranges.append((cur, cur + n_ci))
        cur += n_ci
    print(f"[mofa-s] cohort_ranges = {cohort_ranges}", flush=True)

    total_samples = args.steps_per_epoch * args.batch
    sampler = CohortBalancedSampler(cohort_ranges=cohort_ranges,
                                     num_samples=total_samples, seed=args.seed)
    train_loader = DataLoader(
        ds, batch_size=args.batch, sampler=sampler,
        num_workers=(0 if args.dry else args.n_workers),
        worker_init_fn=(None if args.dry else worker_init_fn),
        pin_memory=True, persistent_workers=(False if args.dry else True),
        prefetch_factor=(None if args.dry else 4),
    )

    model = StreamMOFA(view_dims=view_dims, n_factors=args.n_factors,
                        z_ridge=args.z_ridge).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[mofa-s] params = {n_params/1e6:.2f} M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.steps_per_epoch * args.epochs, eta_min=args.lr * 0.01)

    step0 = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        step0 = int(state.get("step", 0))
        print(f"[mofa-s] resumed from {args.resume} @ step {step0}", flush=True)

    step = step0
    t_start = time.time()
    log_f = open(log_path, "a", buffering=1)

    def to_device(batch):
        return {v: batch[v][:, 0, :].to(device, non_blocking=True) for v in views}
        # ds returns (Bsz, K=1, D_v) since k=1 — squeeze to (Bsz, D_v)

    if args.dry:
        print("[mofa-s] DRY smoke test — 3 steps only", flush=True)

    model.train()
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        for i, batch in enumerate(train_loader):
            x = to_device(batch)
            out = model(x)
            loss = out["loss_recon"] + args.l1_w * out["loss_l1"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            sched.step()
            step += 1

            if step % args.log_every == 0 or (args.dry and step <= 3):
                pvl = {v: float(out["per_view_loss"][v].item()) for v in views}
                rec = {"step": step, "epoch": epoch,
                       "t": round(time.time() - t_start, 1),
                       "lr": sched.get_last_lr()[0],
                       "loss": float(loss.item()),
                       "recon": float(out["loss_recon"].item()),
                       "l1":    float(out["loss_l1"].item()),
                       "per_view": {v: round(l, 4) for v, l in pvl.items()}}
                print(f"[mofa-s] step={step} t={rec['t']} loss={rec['loss']:.4f} "
                      f"recon={rec['recon']:.4f} l1={rec['l1']:.4f} "
                      f"lr={rec['lr']:.2e}", flush=True)
                log_f.write(json.dumps(rec) + "\n")

            if args.dry and step >= 3: break
            if step % args.ckpt_every == 0:
                torch.save({"model": model.state_dict(),
                            "opt": opt.state_dict(),
                            "sched": sched.state_dict(),
                            "step": step, "epoch": epoch, "args": vars(args)},
                            f"{ckpt_dir}/step_{step:07d}.pt")
                print(f"[mofa-s] wrote ckpt step={step}", flush=True)

        if args.dry: break

    log_f.close()
    torch.save({"model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "step": step, "epoch": args.epochs - 1, "args": vars(args)},
                f"{ckpt_dir}/final.pt")
    print(f"[mofa-s] TRAINING DONE step={step} t={time.time()-t_start:.1f}s",
          flush=True)

    # =========================================================
    # Post-training: extract Z per cohort (full-pass streaming)
    # =========================================================
    print(f"[mofa-s] extracting Z per cohort ...", flush=True)
    model.eval()
    Z_by_cohort = {}
    with torch.no_grad():
        for ci, c in enumerate(ds.cohorts):
            a, b = cohort_ranges[ci]
            N_c = b - a
            Zc = np.empty((N_c, args.n_factors), dtype=np.float32)
            seq = SequentialCohortSampler(a, b)
            ext_loader = DataLoader(
                ds, batch_size=args.extract_batch, sampler=seq,
                num_workers=max(4, args.n_workers), worker_init_fn=worker_init_fn,
                pin_memory=True,
            )
            t_ext = time.time(); pos = 0
            for j, batch in enumerate(ext_loader):
                x = to_device(batch)
                z = model.solve_Z(x).cpu().numpy().astype(np.float32)
                Bsz = z.shape[0]
                Zc[pos:pos + Bsz] = z; pos += Bsz
                if (j + 1) % 500 == 0:
                    print(f"[mofa-s]   {c} extract {pos}/{N_c}  "
                          f"t={time.time() - t_ext:.0f}s", flush=True)
            print(f"[mofa-s]   {c} DONE  Z shape={Zc.shape}  "
                  f"t={time.time()-t_ext:.0f}s", flush=True)
            Z_by_cohort[c] = Zc

    # save mofapy2-compat hdf5
    print(f"[mofa-s] writing {out_model}", flush=True)
    with h5py.File(out_model, "w") as f:
        for c in ds.cohorts:
            # store as (K, N_c) — mofapy2 layout
            f.create_dataset(f"expectations/Z/{c.lower()}",
                              data=Z_by_cohort[c].T.astype(np.float32))
        for v in views:
            f.create_dataset(f"expectations/W/{v}",
                              data=model.W[v].detach().cpu().numpy().astype(np.float32))
        f.attrs["backend"]    = "mofa_stream"
        f.attrs["n_factors"]  = args.n_factors
        f.attrs["epochs"]     = args.epochs
        f.attrs["steps_per_epoch"] = args.steps_per_epoch
        f.attrs["batch_size"] = args.batch
        f.attrs["lr"]         = args.lr
        f.attrs["l1_w"]       = args.l1_w
    print(f"[mofa-s] DONE", flush=True)


if __name__ == "__main__":
    main()
