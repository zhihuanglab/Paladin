"""H-optimus-0 patch feature extraction and center+8NN composition."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import List

import numpy as np
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HOPTIMUS_MEAN = (0.707223, 0.578729, 0.703617)
HOPTIMUS_STD = (0.211883, 0.230117, 0.177517)


class SlidePatchDataset(Dataset):
    def __init__(self, slide_path: str | Path, coords: np.ndarray, patch_px: int):
        self.slide_path = str(slide_path)
        self.coords = np.asarray(coords, dtype=np.int64)
        self.patch_px = int(patch_px)
        self.slide = None

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, index: int) -> torch.Tensor:
        if self.slide is None:
            import openslide

            self.slide = openslide.OpenSlide(self.slide_path)
        x, y = (int(v) for v in self.coords[index])
        patch = self.slide.read_region(
            (x, y), 0, (self.patch_px, self.patch_px)
        ).convert("RGB")
        if self.patch_px != 224:
            patch = patch.resize((224, 224), Image.Resampling.BICUBIC)
        return torch.from_numpy(np.asarray(patch).copy()).permute(2, 0, 1)


def load_hoptimus(checkpoint: str | Path, device: str) -> torch.nn.Module:
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"H-optimus-0 checkpoint does not exist: {checkpoint}")
    model = timm.create_model(
        "vit_giant_patch14_reg4_dinov2",
        pretrained=False,
        img_size=224,
        num_classes=0,
        init_values=1e-5,
        dynamic_img_size=False,
        checkpoint_path=str(checkpoint),
    )
    model.eval()
    return model.to(device)


def _nearest_neighbors(coords: np.ndarray, k: int = 8) -> np.ndarray:
    count = len(coords)
    effective = min(k, max(0, count - 1))
    if effective == 0:
        return np.empty((count, 0), dtype=np.int64)
    try:
        from scipy.spatial import cKDTree

        indices = cKDTree(coords.astype(np.float64)).query(
            coords.astype(np.float64), k=effective + 1, workers=-1
        )[1]
        if indices.ndim == 1:
            indices = indices[:, None]
        return np.asarray(indices[:, 1:], dtype=np.int64)
    except ImportError:
        coords_tensor = torch.as_tensor(coords, dtype=torch.float32)
        parts = []
        for start in range(0, count, 2048):
            end = min(start + 2048, count)
            distances = torch.cdist(coords_tensor[start:end], coords_tensor)
            row = torch.arange(end - start)
            distances[row, torch.arange(start, end)] = float("inf")
            parts.append(torch.topk(distances, effective, largest=False).indices)
        return torch.cat(parts).numpy().astype(np.int64)


@torch.inference_mode()
def extract_center_nn8(
    slide_path: str | Path,
    coords: np.ndarray,
    patch_px: int,
    model: torch.nn.Module,
    device: str,
    batch_size: int = 64,
    num_workers: int = 8,
    precision: str = "fp16",
) -> np.ndarray:
    """Extract [center CLS || mean of 8 nearest CLS] as float32 [N, 3072]."""
    dataset = SlidePatchDataset(slide_path, coords, patch_px)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=device.startswith("cuda"),
        persistent_workers=num_workers > 0,
    )
    mean = torch.tensor(HOPTIMUS_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(HOPTIMUS_STD, device=device).view(1, 3, 1, 1)
    dtype = torch.float16 if precision == "fp16" else (
        torch.bfloat16 if precision == "bf16" else None
    )
    batches: List[np.ndarray] = []
    total = len(dataset)
    completed = 0
    for images in loader:
        images = images.to(device, non_blocking=True).float().div_(255.0)
        context = (
            torch.autocast("cuda", dtype=dtype)
            if dtype is not None and device.startswith("cuda")
            else nullcontext()
        )
        with context:
            center = model((images - mean) / std)
        if center.ndim != 2 or center.shape[1] != 1536:
            raise RuntimeError(f"unexpected H-optimus-0 output: {tuple(center.shape)}")
        batches.append(center.detach().float().cpu().numpy())
        completed += len(images)
        print(f"[Paladin] H-optimus-0 features: {completed}/{total}", flush=True)
    centers = np.concatenate(batches, axis=0).astype(np.float32, copy=False)
    neighbors = _nearest_neighbors(np.asarray(coords, dtype=np.float64), k=8)
    neighbor_mean = (
        np.zeros_like(centers)
        if neighbors.shape[1] == 0
        else centers[neighbors].mean(axis=1, dtype=np.float32)
    )
    return np.concatenate([centers, neighbor_mean], axis=1).astype(np.float32, copy=False)
