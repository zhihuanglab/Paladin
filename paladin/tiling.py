"""Memory-safe tissue tiling for level-0 WSI coordinates."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import openslide
from PIL import Image
from skimage.filters import threshold_otsu
from skimage.morphology import binary_closing, remove_small_objects


def _tissue_mask(image: Image.Image) -> np.ndarray:
    rgb = image.convert("RGB")
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    saturation = np.asarray(rgb.convert("HSV"), dtype=np.float32)[..., 1] / 255.0
    try:
        saturation_threshold = max(float(threshold_otsu(saturation)), 0.05)
    except ValueError:
        saturation_threshold = 0.1
    try:
        gray_threshold = float(threshold_otsu(gray))
    except ValueError:
        gray_threshold = float(np.percentile(gray, 90))
    mask = (saturation > saturation_threshold) | (gray < gray_threshold)
    mask = remove_small_objects(mask, min_size=64)
    return binary_closing(mask).astype(np.uint8)


def _box_sum(integral: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> int:
    return int(
        integral[y1, x1]
        - integral[y0, x1]
        - integral[y1, x0]
        + integral[y0, x0]
    )


def tile_wsi(
    slide_path: str | Path,
    patch_um: float = 128.0,
    min_tissue_ratio: float = 0.6,
    thumbnail_max: int = 4096,
    default_mpp: float = 0.5,
) -> Tuple[np.ndarray, int, float, bool]:
    """Return level-0 patch top-left coordinates without expanding a full WSI mask."""
    slide_path = Path(slide_path).expanduser().resolve()
    if not slide_path.is_file():
        raise FileNotFoundError(f"WSI does not exist: {slide_path}")
    slide = openslide.OpenSlide(str(slide_path))
    try:
        width, height = slide.dimensions
        raw_mpp = (
            slide.properties.get(openslide.PROPERTY_NAME_MPP_X)
            or slide.properties.get("aperio.MPP")
        )
        try:
            mpp = float(raw_mpp)
        except (TypeError, ValueError):
            mpp = float(default_mpp)
            used_fallback = True
        else:
            used_fallback = not np.isfinite(mpp) or mpp <= 0
            if used_fallback:
                mpp = float(default_mpp)
        scale = max(width, height) / thumbnail_max
        scale = max(scale, 1.0)
        thumb_size = (
            max(1, int(round(width / scale))),
            max(1, int(round(height / scale))),
        )
        thumbnail = slide.get_thumbnail(thumb_size)
    finally:
        slide.close()

    patch_px = max(1, int(round(float(patch_um) / mpp)))
    mask = _tissue_mask(thumbnail)
    thumb_h, thumb_w = mask.shape
    integral = np.pad(mask.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    coords = []
    for y0 in range(0, max(1, height - patch_px + 1), patch_px):
        if y0 + patch_px > height:
            continue
        ty0 = min(thumb_h - 1, int(np.floor(y0 * thumb_h / height)))
        ty1 = min(thumb_h, max(ty0 + 1, int(np.ceil((y0 + patch_px) * thumb_h / height))))
        for x0 in range(0, max(1, width - patch_px + 1), patch_px):
            if x0 + patch_px > width:
                continue
            tx0 = min(thumb_w - 1, int(np.floor(x0 * thumb_w / width)))
            tx1 = min(
                thumb_w,
                max(tx0 + 1, int(np.ceil((x0 + patch_px) * thumb_w / width))),
            )
            area = (tx1 - tx0) * (ty1 - ty0)
            foreground = _box_sum(integral, tx0, ty0, tx1, ty1)
            if foreground / area >= min_tissue_ratio:
                coords.append((x0, y0))
    return np.asarray(coords, dtype=np.int64).reshape(-1, 2), patch_px, mpp, used_fallback
