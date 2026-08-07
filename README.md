<p align="center">
  <img src="Paladin_icon.png" alt="Paladin project icon" width="160">
</p>

<h1 align="center">Paladin: A foundation model for pathomics</h1>

Paladin is an end-to-end pipeline that predicts spatial and slide-level omics
directly from a raw whole-slide image (WSI).

## 🎬 Overview

![Paladin inference workflow](Paladin_overview.svg)

The workflow detects tissue, extracts H-optimus-0 patch embeddings, incorporates
local spatial context from each patch's eight nearest neighbors, and predicts
multiple omics modalities at patch and slide level.

The pipeline:

1. Detects tissue from a WSI thumbnail and generates level-0 patch coordinates.
2. Extracts a 1536-dimensional CLS embedding with the H-optimus-0 encoder.
3. Concatenates each patch embedding with the mean embedding of its eight nearest
   spatial neighbors, producing a 3072-dimensional input.
4. Runs the bundled Paladin model to predict seven omics heads.
5. Applies ReLU to `rnaseq_st` and `codex_protein` (mIF) by default.

## 🚀 Quick Start

```bash
GPU=3 bash run_paladin_infer.sh /path/to/slide.svs
```

The default output is:

```text
outputs/<slide>.Paladin.h5
```

Specify an output path when needed:

```bash
GPU=3 bash run_paladin_infer.sh \
  /path/to/slide.svs /path/to/result.h5
```

Additional options can be appended to the command:

```bash
GPU=3 bash run_paladin_infer.sh slide.svs result.h5 \
  --feature-batch-size 32 \
  --feature-workers 8 \
  --infer-chunk-size 512 \
  --overwrite
```

The default patch edge is 128 micrometers, matching the reference CPTAC
`20x_256px` workflow. If MPP metadata is unavailable, the fallback is
0.5 micrometers per pixel. Override it with `--default-mpp`.

## 📦 Output H5 Layout

```text
/coords                                             [N, 2] int64
/tasks/<task>/patch_values                          [N, D] float16
/tasks/<task>/slide_values                          [D] float32
/tasks/<task>/feature_names                         [D] string
/omics/st/rnaseq_st                                 [N, 4048] hard link
/omics/mif/codex_protein                            [N, 73] hard link
/omics/bulk/<task>                                  [D] hard link
```

All seven heads retain patch-level predictions. The bulk group also exposes
the patch mean as a slide-level prediction. The spatial ST and mIF predictions
are nonnegative by default.

## 🧬 Predicted Omics and Feature Names

Paladin has seven prediction tasks. The five `*_bulk` tasks are trained against
slide-level bulk-omics targets; their primary output is `slide_values`. The
`rnaseq_st` and `codex_protein` tasks are spatial outputs; their primary output
is `patch_values`, with row `i` corresponding to `/coords[i]`.

| Task | Primary level | Features | Predicted target | `feature_names` format and examples |
| --- | --- | ---: | --- | --- |
| `vaf_bulk` | Slide | 3,525 | Gene-level variant allele fraction (VAF) | Gene symbols: `TP53`, `PIK3CA`, `LRP1B` |
| `rnaseq_bulk` | Slide | 4,048 | Bulk RNA expression | `<gene symbol>\|<Entrez ID>`: `A1BG\|1`, `A1CF\|29974` |
| `cnv_bulk` | Slide | 4,033 | Gene-level copy-number variation (CNV) | Gene symbols: `GNB1`, `NADK`, `PRDM16` |
| `methy_bulk` | Slide | 7,387 | DNA methylation | CpG probe IDs: `cg12374721`, `cg20916523` |
| `mirna_bulk` | Slide | 743 | miRNA expression | Human miRNA IDs: `hsa-let-7a-5p`, `hsa-miR-21-5p` |
| `rnaseq_st` | Patch | 4,048 | Spatial RNA expression | Same features and column order as `rnaseq_bulk` |
| `codex_protein` | Patch | 73 | CODEX/mIF protein-marker abundance | Marker labels: `BCL2`, `CD20`, `CD31`, `TIGIT` |

The complete ordered names are embedded in every output at
`/tasks/<task>/feature_names`. The same lists are also available in
[weights/Paladin/omics_names.json](weights/Paladin/omics_names.json). RNA labels
with an unknown gene symbol use
`?` before the separator, for example `?|340602`; the Entrez ID still identifies
the feature. Treat every label as an exact string rather than silently changing
capitalization or aliases.

For every task:

- `patch_values[i, j]` is the prediction for patch `/coords[i]` and feature
  `feature_names[j]`.
- `slide_values[j]` is the mean of `patch_values[:, j]` across all retained
  tissue patches.
- For the five bulk tasks, use `slide_values` as the main prediction. Their
  `patch_values` are per-patch model outputs, not measured spatial bulk assays.
- For `rnaseq_st` and `codex_protein`, use `patch_values` with `/coords` to make
  spatial maps. Their `slide_values` are optional whole-slide summaries.

The VAF head is bounded to `[0, 1]`. ReLU is applied to `rnaseq_st` and
`codex_protein`, so these two outputs are nonnegative. No inverse normalization
or conversion to assay-native units is performed for RNA, CNV, methylation,
miRNA, or protein outputs; do not interpret them automatically as raw counts,
log2 copy number, methylation beta values, or fluorescence intensity.

Read a prediction by its feature name instead of assuming a column index:

```python
import h5py

with h5py.File("outputs/slide.Paladin.h5", "r") as h5:
    task = h5["tasks/rnaseq_st"]
    names = task["feature_names"].asstr()[:]
    column = {name: i for i, name in enumerate(names)}["A1BG|1"]

    spatial_a1bg = task["patch_values"][:, column]
    slide_mean_a1bg = task["slide_values"][column]
    coords = h5["coords"][:]
```

## ⚙️ Installation and Dependencies

```bash
pip install -r requirements.txt
```

The system OpenSlide library is also required. The Paladin weights are bundled.

H-optimus-0 is not stored in this repository. Before the first run, request
access to the gated
[Bioptimus H-optimus-0 model](https://huggingface.co/bioptimus/H-optimus-0),
authenticate with Hugging Face, and download its files into the expected path:

```bash
python -m pip install -U "huggingface_hub[cli]"
hf auth login
hf download bioptimus/H-optimus-0 config.json pytorch_model.bin \
  --local-dir weights/H-optimus-0
```

Verify the bundled Paladin weight:

```bash
sha256sum -c WEIGHTS.sha256
```

## 🗡️ Sword: pan-cancer spatial-multi-omics foundation model

> *"A knight is only as sharp as the sword he wields."*

If Paladin is the knight who reads each whole-slide image, Sword is the blade
it draws to cut through 20 million patches of pan-cancer molecular structure
in a single sweep.

The [`sword/`](sword/README.md) directory contains the training, inference and
downstream-analysis code for **Sword**, the tabular-attention transformer
trained by masked-feature reconstruction that integrates Paladin patch-level
predictions across the four TCGA cancer types (BRCA, COAD, ESCA, PRAD) into a
pan-cancer spatial-multi-omics landscape. Sword powers Figures 5 and 6 of the
Paladin manuscript: pan-cancer niche discovery, tumour-state classification vs
MOFA (within-cohort and leave-one-cancer-out), BRCA grade + overall-survival
modelling, MESA niche co-occurrence networks, and per-patient
CNV-progression trajectories.

Layout at a glance:

```
sword/
├── model/mm_stack.py    # MMPatchSTACK: dual-attention transformer
└── scripts/             # training, extraction, niche discovery,
                         # classification, grade / survival, MESA, CNV
```

Set the three environment variables (`SWORD_ROOT`, `PALADIN_DATA`,
`PALADIN_PRED_ROOT`) as documented in [`sword/README.md`](sword/README.md)
before running any script. Training uses four H200 GPUs (`torchrun`,
bfloat16, DDP) for roughly three hours on the 20.5 M-patch corpus; every
downstream figure runs on a single CPU/GPU.

## 🙏 Acknowledgments

Paladin uses
[H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0), developed by
[Bioptimus](https://github.com/bioptimus/releases/tree/main/models/h-optimus/v0),
as its histopathology image encoder. We gratefully acknowledge the H-optimus-0
authors and contributors for releasing the pretrained model and supporting the
computational pathology community. Users should also follow the upstream model's
access conditions, license, and citation guidance.

Sword adapts the tabular-attention transformer and masked-reconstruction
training recipe of **STACK**, developed by
[Arc Institute](https://github.com/ArcInstitute/stack). The dual-attention
`TabularAttentionLayer`, the sliced-Wasserstein latent regulariser, and the
per-view rectangular masking pattern are inherited from that codebase; Sword
extends them with per-modality module tokenisers, 2-D spatial positional
encoding over patch coordinates, and a joint `L=15` bottleneck that aligns
with the MOFA baseline. We thank the Arc Institute team for open-sourcing
STACK and enabling this pan-cancer spatial extension.
