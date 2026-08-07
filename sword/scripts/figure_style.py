"""Shared publication typography for all Sword Matplotlib figures.

The project requires the genuine Arial font.  Failing fast is intentional:
silently falling back to DejaVu Sans would make exported figures look
different across machines.
"""
from __future__ import annotations

import os

from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_hex, to_rgb
import matplotlib as mpl
import numpy as np


# Env-var override: set PAL_SWORD_FONT_SIZE to any pt value (default 12)
FONT_SIZE = float(os.environ.get("PAL_SWORD_FONT_SIZE", "12"))
TITLE_SIZE = FONT_SIZE + 1

# Env-var override: set PAL_SWORD_FIG_SCALE to a multiplier (default 1.4)
FIG_SCALE = float(os.environ.get("PAL_SWORD_FIG_SCALE", "1.4"))


def scale_figsize(w: float, h: float) -> tuple:
    """Multiply the (w, h) figsize by the global FIG_SCALE so figures grow with
    font_size. Scripts can wrap plt.subplots(figsize=scale_figsize(w, h))."""
    return (w * FIG_SCALE, h * FIG_SCALE)

# Main-text colour system shared with the TCGA and fusion figures.
HERO_COLOR = "#192d68"
SWORD_COLOR = "#253c97"
FAVOURABLE_COLOR = "#2166ac"
ADVERSE_COLOR = "#b2182b"
TEXT_DARK = "#222222"
NEUTRAL_DARK = "#7f7f7f"
NEUTRAL_MID = "#9a9a9a"
NEUTRAL_LIGHT = "#c2c2c2"
PANEL_BG = "#f5f6f8"
GRID_COLOR = "#dddddd"
WHITE = "#ffffff"

MODEL_COLORS = {
    "Sword_Z_256": SWORD_COLOR,
    "MOFAFLEX_Z_15": NEUTRAL_LIGHT,
}

VIEW_COLORS = {
    "rnaseq_bulk": "#8d87c1",
    "methy_bulk": "#004789",
    "cnv_bulk": "#4c5fab",
    "mirna_bulk": "#6f74b7",
    "codex_protein": "#af9fcd",
}

COHORT_COLORS = {
    "BRCA": SWORD_COLOR,
    "COAD": "#4c5fab",
    "ESCA": "#7a8e60",
    "PRAD": "#af9fcd",
}
SHARED_COLOR = NEUTRAL_DARK

TUMOR_COLORS = {
    1: ADVERSE_COLOR,
    0: FAVOURABLE_COLOR,
    -1: NEUTRAL_LIGHT,
}

DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "main_text_blue_red", [FAVOURABLE_COLOR, PANEL_BG, ADVERSE_COLOR]
)
COMPOSITION_CMAP = LinearSegmentedColormap.from_list(
    "main_text_composition", [PANEL_BG, "#869ec0", SWORD_COLOR]
)
TUMOR_CMAP = LinearSegmentedColormap.from_list(
    "main_text_tumor", [PANEL_BG, "#d8a0a7", ADVERSE_COLOR]
)


def _colour_ramp(start: str, end: str, n: int) -> list[str]:
    a = np.asarray(to_rgb(start), dtype=float)
    b = np.asarray(to_rgb(end), dtype=float)
    return [to_hex((1.0 - t) * a + t * b) for t in np.linspace(0.0, 1.0, n)]


# ---- 24-color palette designed for maximum categorical distinguishability ----
# Base hues from ColorBrewer Set1 + Set2 + Paired, then desaturated in HSV
# space (saturation × NICHE_SAT_SCALE, value × NICHE_VAL_SCALE) so that
# side-by-side niche bars read as a muted publication palette rather than
# a poster-bright rainbow.  Override via env vars if needed.
_NICHE_BASE_24 = (
    "#e41a1c",  # 0  PRAD-AR-Tumor
    "#377eb8",  # 1  BRCA-CT-Antigen-Tumor
    "#4daf4a",  # 2  BRCA-MDM4-Tumor
    "#984ea3",  # 3  ESCA-Squamous-Keratinized
    "#ff7f00",  # 4  BRCA-Luminal-Normal-Adj
    "#a65628",  # 5  COAD-Goblet-Mucin
    "#f781bf",  # 6  PanGI-Fibromuscular-Stroma
    "#66c2a5",  # 7  BRCA-DHRS2-Prolif-Tumor
    "#fc8d62",  # 8  BRCA-HAS1-Endothelial
    "#8da0cb",  # 9  GI-Neutrophil-Inflamed
    "#e78ac3",  # 10 COAD-Mucin-Epithelial
    "#a6d854",  # 11 PanCancer-Diffuse-Stroma
    "#ffd92f",  # 12 BRCA-Chromatin-Tumor
    "#e5c494",  # 13 COAD-Epithelial-CIMP
    "#666666",  # 14 BRCA-ESCA-Chromatin-Adj
    "#1f78b4",  # 15 BRCA-CAF-Lymphoid
    "#33a02c",  # 16 BRCA-Estrogen-Metabolic
    "#b15928",  # 17 BRCA-WWP1-Adj
    "#6a3d9a",  # 18 PRAD-Immune-Stroma
    "#00cccc",  # 19 BRCA-Notch-CAF-Metastatic
    "#fdbf6f",  # 20 BRCA-Tertiary-Lymphoid
    "#cab2d6",  # 21 PRAD-Muscle-Normal
    "#fb9a99",  # 22 BRCA-ER-CDK12-Tumor
    "#b2df8a",  # 23 COAD-WNT-Tumor
)

NICHE_SAT_SCALE = float(os.environ.get("PAL_NICHE_SAT_SCALE", "0.55"))
NICHE_VAL_SCALE = float(os.environ.get("PAL_NICHE_VAL_SCALE", "0.92"))


def _desaturate(hex_color: str, sat_scale: float, val_scale: float) -> str:
    from colorsys import rgb_to_hsv, hsv_to_rgb
    r, g, b = to_rgb(hex_color)
    h, s, v = rgb_to_hsv(r, g, b)
    s *= sat_scale
    v = min(1.0, v * val_scale)
    return to_hex(hsv_to_rgb(h, s, v))


NICHE_COLORS = tuple(_desaturate(c, NICHE_SAT_SCALE, NICHE_VAL_SCALE)
                      for c in _NICHE_BASE_24)
NICHE_CMAP = ListedColormap(NICHE_COLORS, name="main_text_niches_distinct24_muted")


def load_niche_annotations(base_dir: str) -> list[str]:
    """Return length-24 list of short annotation names in niche-ID order.

    Falls back to N{k} if the JSON is missing.
    """
    import json as _json
    p = f"{base_dir}/data/sword_niche_unfiltered_k24_annotation.json"
    try:
        ann = _json.load(open(p))["annotations"]
        return [ann[str(k)]["short"] for k in range(len(ann))]
    except Exception:
        return [f"N{k}" for k in range(24)]


def _require_arial() -> str:
    """Return the installed Arial font path or raise instead of falling back."""
    try:
        path = font_manager.findfont("Arial", fallback_to_default=False)
    except ValueError as exc:
        raise RuntimeError(
            "Arial is required to render Sword figures. Install the Microsoft "
            "Arial TrueType family before running this script."
        ) from exc

    family = font_manager.FontProperties(fname=path).get_name()
    if family != "Arial":
        raise RuntimeError(
            f"Expected genuine Arial, but Matplotlib resolved {family!r} at {path!r}."
        )
    return path


def apply_figure_style(font_size: float = FONT_SIZE) -> str:
    """Apply one Arial size to every text role and return the font file path."""
    arial_path = _require_arial()
    font_manager.fontManager.addfont(arial_path)
    mpl.rcParams.update({
        "font.family": "Arial",
        "font.sans-serif": ["Arial"],
        "font.size": font_size,
        "text.color": TEXT_DARK,
        "axes.edgecolor": TEXT_DARK,
        "axes.labelcolor": TEXT_DARK,
        "xtick.color": TEXT_DARK,
        "ytick.color": TEXT_DARK,
        "axes.titlesize": TITLE_SIZE,
        "axes.labelsize": font_size,
        "axes.linewidth": 0.8,
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.6,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.fontsize": font_size,
        "legend.title_fontsize": font_size,
        "legend.frameon": False,
        "figure.titlesize": TITLE_SIZE + 1,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "pdf.use14corefonts": False,
        "text.usetex": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.bfit": "Arial:bold:italic",
        "mathtext.cal": "Arial",
        "mathtext.sf": "Arial",
        "mathtext.tt": "Arial",
    })
    return arial_path
