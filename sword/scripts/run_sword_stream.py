"""DDP training entry point for the streaming Sword pipeline.

Adapted from <REPO_ROOT>/sword/scripts/
run_stackpatch.py — swaps PatchCellSetDataset for SwordStreamDataset so features
stream from the predicted patch h5s on demand (no 600 GB intermediate).
"""
from __future__ import annotations
import os, sys, argparse, time, json, random
import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Sampler


class CohortBalancedSampler(Sampler):
    """Two-level sampler: uniform over cohorts, then uniform within-cohort row.

    Avoids torch.multinomial's 2^24 category cap by picking one of 4 cohorts
    first, then a random anchor within that cohort. Statistically identical
    to per-row weights = 1 / N_cohort.
    """
    def __init__(self, cohort_ranges, num_samples: int,
                  world_size: int = 1, rank: int = 0, seed: int = 0):
        # cohort_ranges: list of (start, end) into dataset.index, one per cohort
        self.cohort_ranges = [(int(a), int(b)) for a, b in cohort_ranges]
        self.n_cohorts = len(self.cohort_ranges)
        self.total_size = int(num_samples)
        self.num_samples_per_rank = self.total_size // world_size
        self.world_size = world_size
        self.rank = rank
        self.seed = int(seed)
        self.epoch = 0

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch * self.world_size + self.rank)
        # pick cohort per sample (uniform 4-way)
        ci = torch.randint(low=0, high=self.n_cohorts,
                            size=(self.num_samples_per_rank,), generator=g).tolist()
        out = []
        for c in ci:
            a, b = self.cohort_ranges[c]
            # single random int in [a, b)
            j = int(torch.randint(low=a, high=b, size=(1,), generator=g).item())
            out.append(j)
        return iter(out)

    def __len__(self):
        return self.num_samples_per_rank

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)


# `mm_stack` lives at `<REPO_ROOT>/sword/model/mm_stack.py`; the scripts
# dir sits at `<REPO_ROOT>/sword/scripts/`, so add the sword root to path.
_SWORD_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _SWORD_ROOT)     # model.mm_stack
BASE = os.environ.get("PAL_SWORD",
                      os.environ.get("SWORD_ROOT", "./sword_data"))
sys.path.insert(0, f"{BASE}/scripts")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu",      default="0")
    ap.add_argument("--tag",      default="sword_stream")
    ap.add_argument("--k",              type=int,   default=64)
    ap.add_argument("--batch",          type=int,   default=16)
    ap.add_argument("--epochs",         type=int,   default=30)
    ap.add_argument("--steps_per_epoch", type=int,   default=3000)
    ap.add_argument("--lr",             type=float, default=1e-3)
    ap.add_argument("--wd",             type=float, default=0.01)
    ap.add_argument("--warmup_pct",     type=float, default=0.05)
    ap.add_argument("--n_factors",      type=int,   default=15)
    ap.add_argument("--token_dim",      type=int,   default=16)
    ap.add_argument("--n_layers",       type=int,   default=4)
    ap.add_argument("--sw_weight",      type=float, default=0.1)
    ap.add_argument("--dropout",        type=float, default=0.10)
    ap.add_argument("--n_workers",      type=int,   default=8)
    ap.add_argument("--cache_capacity", type=int,   default=32,
                     help="LRU cache of open slide h5 handles per DataLoader worker")
    ap.add_argument("--seed",           type=int,   default=1)
    ap.add_argument("--val_patients",   type=int,   default=1)
    ap.add_argument("--log_every",      type=int,   default=100)
    ap.add_argument("--ckpt_every",     type=int,   default=2000)
    ap.add_argument("--resume",         default="")
    ap.add_argument("--dry",            action="store_true")
    ap.add_argument("--wandb",          action="store_true")
    ap.add_argument("--wandb_entity",   default="zhihuanglab")
    ap.add_argument("--wandb_project",  default="sword-pancancer-stream")
    ap.add_argument("--wandb_name",     default="")
    return ap.parse_args()


def main():
    args = parse_args()

    is_ddp     = "LOCAL_RANK" in os.environ
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    global_rank = int(os.environ.get("RANK", 0))
    is_main    = (global_rank == 0)

    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        print(f"[sword] DDP rank={global_rank}/{world_size} local_rank={local_rank}",
              flush=True)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    torch.manual_seed(args.seed + global_rank)
    np.random.seed(args.seed + global_rank)
    random.seed(args.seed + global_rank)

    from model.mm_stack import MMPatchSTACK
    from sword_stream_dataset import (
        SwordStreamDataset, worker_init_fn, make_patient_val_split,
        DEFAULT_VIEWS, META, ZSCORE,
    )

    ckpt_dir  = f"{BASE}/data/{args.tag}_ckpt"
    log_path  = f"{ckpt_dir}/log.jsonl"
    out_model = f"{BASE}/data/{args.tag}_model.hdf5"
    os.makedirs(ckpt_dir, exist_ok=True)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    dtype  = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    if is_main:
        print(f"[sword] args = {vars(args)}", flush=True)
        print(f"[sword] meta = {META}", flush=True)
        print(f"[sword] zscore = {ZSCORE}", flush=True)
        print(f"[sword] world_size={world_size}  device={device}  dtype={dtype}",
              flush=True)

    wb = None
    if args.wandb and is_main:
        import wandb as _wb
        run_name = args.wandb_name or f"{args.tag}_ws{world_size}_b{args.batch}_k{args.k}"
        wb = _wb.init(project=args.wandb_project, entity=args.wandb_entity,
                       name=run_name, config=vars(args),
                       settings=_wb.Settings(start_method="thread"))
        print(f"[sword] wandb → {args.wandb_entity}/{args.wandb_project}/{run_name}",
              flush=True)

    holdout = make_patient_val_split(META, n_val_patients_per_cohort=args.val_patients,
                                      seed=args.seed)
    for c, s in holdout.items():
        print(f"[sword] holdout {c}: {len(s)} slides", flush=True)

    t0 = time.time()
    train_ds = SwordStreamDataset(meta_path=META, k=args.k,
                                    holdout_slide_ids=holdout,
                                    include_only="train", rng_seed=args.seed,
                                    cache_capacity=args.cache_capacity)
    val_ds   = SwordStreamDataset(meta_path=META, k=args.k,
                                    holdout_slide_ids=holdout,
                                    include_only="val", rng_seed=args.seed + 1,
                                    cache_capacity=args.cache_capacity)
    print(f"[sword] train N={len(train_ds):,}  val N={len(val_ds):,}  "
          f"init={time.time()-t0:.1f}s", flush=True)
    view_dims = train_ds.view_dims
    views     = train_ds.views
    print(f"[sword] view_dims = {view_dims}", flush=True)

    n_hidden_per = {
        "rnaseq_bulk":   20,
        "methy_bulk":    20,
        "cnv_bulk":      20,
        "mirna_bulk":     8,
        "codex_protein":  4,
    }
    n_hidden_per = {v: n_hidden_per[v] for v in views if v in n_hidden_per}

    # Build (start, end) row ranges per cohort into train_ds.index for the
    # two-level sampler. train_ds.index is a flat list of (ci, anchor_row)
    # appended cohort-by-cohort, so cohorts are contiguous blocks.
    cohort_ranges = []
    cur = 0
    for ci in range(len(train_ds.cohorts)):
        n_ci = sum(1 for (c, _) in train_ds.index if c == ci)
        cohort_ranges.append((cur, cur + n_ci))
        cur += n_ci
    if is_main:
        print(f"[sword] cohort_ranges = {cohort_ranges}", flush=True)

    epoch_size_global = args.steps_per_epoch * args.batch * world_size
    sampler = CohortBalancedSampler(
        cohort_ranges=cohort_ranges,
        num_samples=epoch_size_global,
        world_size=world_size, rank=global_rank, seed=args.seed,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch, sampler=sampler,
        num_workers=(0 if args.dry else args.n_workers),
        worker_init_fn=(None if args.dry else worker_init_fn),
        pin_memory=True, persistent_workers=(False if args.dry else True),
        prefetch_factor=(None if args.dry else 4),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=(0 if args.dry else max(2, args.n_workers // 2)),
        worker_init_fn=(None if args.dry else worker_init_fn),
        pin_memory=True,
    )

    model = MMPatchSTACK(
        view_dims=view_dims, n_hidden_per=n_hidden_per,
        token_dim=args.token_dim, n_layers=args.n_layers,
        n_factors=args.n_factors, sw_weight=args.sw_weight,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if is_main:
        print(f"[sword] model params = {n_params/1e6:.2f} M  embed_dim={model.embed_dim}  "
              f"N_mod={model.n_mod}", flush=True)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False,
                     broadcast_buffers=False)

    steps_per_epoch = args.steps_per_epoch
    total_steps     = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total_steps,
        pct_start=args.warmup_pct, anneal_strategy="cos",
        div_factor=25.0, final_div_factor=100.0,
    )

    step0 = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        step0 = int(state.get("step", 0))
        print(f"[sword] resumed from {args.resume} @ step {step0}", flush=True)

    step = step0
    t_start = time.time()
    log_f = open(log_path, "a", buffering=1) if is_main else None

    def to_device(batch):
        return {k: (v.to(device, non_blocking=True) if hasattr(v, "to") else v)
                for k, v in batch.items()}

    core = model.module if is_ddp else model

    def run_step(batch, train: bool = True):
        x = {v: batch[v] for v in views}
        coords = batch["coords"]
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=(device.type == "cuda")):
            out = model(x, coords, do_mask=train, return_recon=True)
        return out

    if args.dry:
        print("[sword] DRY smoke test — 3 steps only", flush=True)
    else:
        print(f"[sword] training: steps_per_epoch={steps_per_epoch}  "
              f"total_steps={total_steps}", flush=True)

    model.train()
    for epoch in range(args.epochs):
        if is_ddp and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        for i, batch in enumerate(train_loader):
            batch = to_device(batch)
            out = run_step(batch, train=True)
            loss = out["loss"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            sched.step()
            step += 1

            if is_main and (step % args.log_every == 0 or (args.dry and step <= 3)):
                mae_per_view = {v: float(out["per_view_mae"][v].item()) for v in views}
                loss_per_view = {v: float(out["per_view_loss"][v].item()) for v in views}
                mask_modes = out.get("mask_modes", {})
                rec = {"step": step, "epoch": epoch, "t": round(time.time() - t_start, 1),
                       "lr": sched.get_last_lr()[0],
                       "loss": float(loss.item()),
                       "recon": float(out["loss_recon"].item()),
                       "sw": float(out["loss_sw"].item()),
                       "mae": {v: round(m, 4) for v, m in mae_per_view.items()},
                       "modes": mask_modes}
                print(f"[sword] step={step} t={rec['t']} loss={rec['loss']:.4f} "
                      f"recon={rec['recon']:.4f} sw={rec['sw']:.4f} "
                      f"lr={rec['lr']:.2e}", flush=True)
                log_f.write(json.dumps(rec) + "\n")
                if wb is not None:
                    wblog = {"train/loss": rec["loss"], "train/recon": rec["recon"],
                             "train/sw": rec["sw"], "train/lr": rec["lr"],
                             "epoch": epoch}
                    for v in views:
                        wblog[f"train/mae_{v}"]  = mae_per_view[v]
                        wblog[f"train/loss_{v}"] = loss_per_view[v]
                    wb.log(wblog, step=step)

            if args.dry and step >= 3: break
            if is_main and step % args.ckpt_every == 0:
                cp = f"{ckpt_dir}/step_{step:07d}.pt"
                torch.save({"model": core.state_dict(),
                            "opt": opt.state_dict(),
                            "sched": sched.state_dict(),
                            "step": step, "epoch": epoch,
                            "args": vars(args)}, cp)
                print(f"[sword] wrote ckpt {cp}", flush=True)

        if args.dry: break

        if not is_main:
            continue
        model.eval()
        val_loss, val_recon, val_sw = 0.0, 0.0, 0.0
        val_mae_sum = {v: 0.0 for v in views}
        val_mae_n   = {v: 0   for v in views}
        with torch.no_grad():
            for j, batch in enumerate(val_loader):
                batch = to_device(batch)
                out = run_step(batch, train=True)
                val_loss += float(out["loss"].item())
                val_recon += float(out["loss_recon"].item())
                val_sw    += float(out["loss_sw"].item())
                for v in views:
                    m = out["masks"][v]
                    if m.sum() == 0: continue
                    diff = (out["preds"][v] - batch[v]).abs()
                    val_mae_sum[v] += float((diff * m.float()).sum())
                    val_mae_n[v]   += float(m.sum())
                if j >= 200: break
        n_val = j + 1
        val_mae = {v: (val_mae_sum[v] / max(1.0, val_mae_n[v])) for v in views}
        vrec = {"step": step, "epoch": epoch, "val_loss": val_loss/n_val,
                "val_recon": val_recon/n_val, "val_sw": val_sw/n_val,
                "val_mae": {v: round(m, 4) for v, m in val_mae.items()}}
        print(f"[sword] VAL epoch={epoch} loss={vrec['val_loss']:.4f} "
              f"recon={vrec['val_recon']:.4f}  mae={vrec['val_mae']}", flush=True)
        log_f.write(json.dumps(vrec) + "\n")
        if wb is not None:
            wb.log({"val/loss": vrec["val_loss"], "val/recon": vrec["val_recon"],
                    "val/sw": vrec["val_sw"],
                    **{f"val/mae_{v}": m for v, m in vrec["val_mae"].items()},
                    "epoch": epoch}, step=step)
        cp = f"{ckpt_dir}/last.pt"
        torch.save({"model": core.state_dict(),
                    "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "epoch": epoch, "args": vars(args)}, cp)
        model.train()

    if is_main:
        log_f.close()
        torch.save({"model": core.state_dict(),
                    "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "epoch": args.epochs - 1, "args": vars(args)},
                    f"{ckpt_dir}/final.pt")
        print(f"[sword] TRAINING DONE step={step} t={time.time()-t_start:.1f}s",
              flush=True)

    if wb is not None: wb.finish()
    if is_ddp:
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
