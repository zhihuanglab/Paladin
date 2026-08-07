#!/usr/bin/env python3
"""One-command Paladin inference from a raw whole-slide image."""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Optional

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paladin.features import extract_center_nn8, load_hoptimus
from paladin.model import load_paladin
from paladin.tiling import tile_wsi

DEFAULT_CONFIG = ROOT / "weights" / "Paladin" / "Paladin.json"
DEFAULT_CHECKPOINT = ROOT / "weights" / "Paladin" / "Paladin.pth"
DEFAULT_ENCODER = ROOT / "weights" / "H-optimus-0" / "pytorch_model.bin"
DEFAULT_NAMES = ROOT / "weights" / "Paladin" / "omics_names.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Paladin: raw WSI -> H-optimus-0 center+8NN features -> "
            "Paladin omics predictions"
        )
    )
    parser.add_argument("wsi", help="raw WSI path readable by OpenSlide")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="output H5 (default: Paladin_infer/outputs/<WSI stem>.Paladin.h5)",
    )
    parser.add_argument("--device", default="cuda", help="cuda, cuda:N, or cpu")
    parser.add_argument("--patch-um", type=float, default=128.0)
    parser.add_argument("--default-mpp", type=float, default=0.5)
    parser.add_argument("--min-tissue-ratio", type=float, default=0.6)
    parser.add_argument("--thumbnail-max", type=int, default=4096)
    parser.add_argument("--feature-batch-size", type=int, default=32)
    parser.add_argument("--feature-workers", type=int, default=8)
    parser.add_argument("--infer-chunk-size", type=int, default=512)
    parser.add_argument(
        "--precision", choices=("fp16", "bf16", "fp32"), default="fp16"
    )
    parser.add_argument(
        "--compression",
        choices=("lzf", "gzip", "none"),
        default="lzf",
        help="H5 patch prediction compression",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help=argparse.SUPPRESS)
    parser.add_argument(
        "--checkpoint", default=str(DEFAULT_CHECKPOINT), help=argparse.SUPPRESS
    )
    parser.add_argument("--encoder", default=str(DEFAULT_ENCODER), help=argparse.SUPPRESS)
    parser.add_argument("--names", default=str(DEFAULT_NAMES), help=argparse.SUPPRESS)
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable. Paladin supports --device cpu, "
            "but raw-WSI H-optimus-0 inference is substantially slower on CPU."
        )
    return requested


def output_path_for(wsi: Path, requested: Optional[str]) -> Path:
    if requested:
        return Path(requested).expanduser().resolve()
    return (ROOT / "outputs" / f"{wsi.stem}.Paladin.h5").resolve()


def apply_eval_activation(array: np.ndarray, activation: Optional[str]) -> np.ndarray:
    name = "" if activation is None else str(activation).lower()
    if name in ("", "none", "null"):
        return array
    if name == "relu":
        return np.maximum(array, 0.0)
    if name == "softplus":
        return np.maximum(array, 0.0) + np.log1p(np.exp(-np.abs(array)))
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-array))
    raise ValueError(f"unsupported eval_output_activation: {activation}")


def dataset_options(
    rows: int, columns: int, compression: str
) -> Dict[str, Any]:
    chunk_rows = max(1, min(rows, max(1, 1024 * 1024 // max(2 * columns, 1))))
    return {
        "shape": (rows, columns),
        "dtype": np.float16,
        "chunks": (chunk_rows, columns),
        "compression": None if compression == "none" else compression,
    }


def write_predictions(
    temporary_output: Path,
    wsi: Path,
    coords: np.ndarray,
    patch_px: int,
    mpp: float,
    used_mpp_fallback: bool,
    features: np.ndarray,
    config: Dict[str, Any],
    checkpoint: Path,
    names_path: Path,
    device: str,
    precision: str,
    chunk_size: int,
    compression: str,
) -> None:
    with names_path.open("r", encoding="utf-8") as handle:
        omics_names = json.load(handle)
    model, tasks = load_paladin(config, checkpoint, device)
    task_by_name = {task["name"]: task for task in tasks}
    n_patches = len(coords)
    amp_dtype = torch.float16 if precision == "fp16" else (
        torch.bfloat16 if precision == "bf16" else None
    )
    accumulated = {
        task["name"]: np.zeros(int(task["out_dim"]), dtype=np.float64)
        for task in tasks
    }

    with h5py.File(temporary_output, "w") as handle:
        handle.attrs["model"] = "Paladin"
        handle.attrs["feature_encoder"] = "H-optimus-0"
        handle.attrs["source_wsi"] = str(wsi)
        handle.attrs["num_patches"] = int(n_patches)
        handle.attrs["patch_px_level0"] = int(patch_px)
        handle.attrs["patch_um"] = float(patch_px * mpp)
        handle.attrs["mpp"] = float(mpp)
        handle.attrs["mpp_fallback_used"] = bool(used_mpp_fallback)
        handle.attrs["spatial_relu_default"] = True
        handle.attrs["st_head"] = "rnaseq_st"
        handle.attrs["mif_head"] = "codex_protein"
        handle.create_dataset("coords", data=coords, compression="gzip")
        tasks_group = handle.create_group("tasks")
        patch_datasets: Dict[str, h5py.Dataset] = {}
        for task in tasks:
            name = task["name"]
            group = tasks_group.create_group(name)
            group.attrs["json_modality"] = str(task.get("json_modality", "bulk"))
            group.attrs["head_group"] = str(task["head_group"])
            group.attrs["eval_output_activation"] = str(
                task.get("eval_output_activation") or "none"
            )
            columns = int(task["out_dim"])
            patch_datasets[name] = group.create_dataset(
                "central_order_patch_prediction",
                **dataset_options(n_patches, columns, compression),
            )
            feature_names = omics_names[task["head_group"]]
            if len(feature_names) != columns:
                raise ValueError(
                    f"name count mismatch for {name}: {len(feature_names)} != {columns}"
                )
            string_dtype = h5py.string_dtype(encoding="utf-8")
            group.create_dataset(
                "feature_names",
                data=np.asarray(feature_names, dtype=object),
                dtype=string_dtype,
            )

        for start in range(0, n_patches, chunk_size):
            end = min(start + chunk_size, n_patches)
            tensor = (
                torch.from_numpy(features[start:end])
                .unsqueeze(0)
                .to(device=device, dtype=torch.float32, non_blocking=device.startswith("cuda"))
            )
            context = (
                torch.autocast("cuda", dtype=amp_dtype)
                if amp_dtype is not None and device.startswith("cuda")
                else nullcontext()
            )
            with torch.inference_mode(), context:
                result = model({"patch_feature_paths": tensor}, output_patch=True)
            for name, prediction in result["patch"].items():
                array = prediction[0].detach().float().cpu().numpy()
                array = apply_eval_activation(
                    array, task_by_name[name].get("eval_output_activation")
                ).astype(np.float32, copy=False)
                patch_datasets[name][start:end] = array.astype(np.float16)
                accumulated[name] += array.sum(axis=0, dtype=np.float64)
            print(f"[Paladin] omics inference: {end}/{n_patches}", flush=True)

        for task in tasks:
            name = task["name"]
            slide_prediction = (accumulated[name] / n_patches).astype(np.float32)
            tasks_group[name].create_dataset("slide_prediction", data=slide_prediction)

        # Convenience layout. HDF5 hard links avoid duplicating the prediction arrays.
        omics_group = handle.create_group("omics")
        st_group = omics_group.create_group("st")
        mif_group = omics_group.create_group("mif")
        bulk_group = omics_group.create_group("bulk")
        st_group["rnaseq_st"] = patch_datasets["rnaseq_st"]
        mif_group["codex_protein"] = patch_datasets["codex_protein"]
        for task in tasks:
            if task.get("json_modality") == "bulk":
                bulk_group[task["name"]] = tasks_group[task["name"]]["slide_prediction"]

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    wsi = Path(args.wsi).expanduser().resolve()
    if not wsi.is_file():
        raise FileNotFoundError(f"WSI does not exist: {wsi}")
    output = output_path_for(wsi, args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"output already exists (use --overwrite): {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_suffix(output.suffix + f".tmp.{os.getpid()}")
    device = resolve_device(args.device)

    config_path = Path(args.config).expanduser().resolve()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    encoder_path = Path(args.encoder).expanduser().resolve()
    names_path = Path(args.names).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    print(f"[Paladin] WSI: {wsi}", flush=True)
    coords, patch_px, mpp, used_fallback = tile_wsi(
        wsi,
        patch_um=args.patch_um,
        min_tissue_ratio=args.min_tissue_ratio,
        thumbnail_max=args.thumbnail_max,
        default_mpp=args.default_mpp,
    )
    if len(coords) == 0:
        raise RuntimeError(
            "no tissue patches found; try lowering --min-tissue-ratio "
            "or check the WSI/mpp metadata"
        )
    print(
        f"[Paladin] tissue patches={len(coords)}, patch_px={patch_px}, "
        f"mpp={mpp:.4f}{' (fallback)' if used_fallback else ''}",
        flush=True,
    )

    encoder = load_hoptimus(encoder_path, device)
    features = extract_center_nn8(
        wsi,
        coords,
        patch_px,
        encoder,
        device,
        batch_size=max(1, args.feature_batch_size),
        num_workers=max(0, args.feature_workers),
        precision=args.precision,
    )
    del encoder
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    if features.shape != (len(coords), 3072):
        raise RuntimeError(f"unexpected center+8NN feature shape: {features.shape}")

    try:
        write_predictions(
            temporary_output=temporary_output,
            wsi=wsi,
            coords=coords,
            patch_px=patch_px,
            mpp=mpp,
            used_mpp_fallback=used_fallback,
            features=features,
            config=config,
            checkpoint=checkpoint,
            names_path=names_path,
            device=device,
            precision=args.precision,
            chunk_size=max(1, args.infer_chunk_size),
            compression=args.compression,
        )
        os.replace(temporary_output, output)
    finally:
        if temporary_output.exists():
            temporary_output.unlink()
    print(f"[Paladin] done: {output}", flush=True)


if __name__ == "__main__":
    main()
