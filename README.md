<h1 align="center">Paladin: A foundation model for pathomics</h1>

<p align="center">
  <a href="https://github.com/zhihuanglab/Paladin"><img src="https://img.shields.io/badge/GitHub-Code-181717?logo=github&logoColor=white" alt="GitHub code"></a>
  <a href="https://huggingface.co/zhihuanglab/Paladin"><img src="https://img.shields.io/badge/Hugging_Face-Model_Request_Access-FFD21E?logo=huggingface&logoColor=black" alt="Request access to Hugging Face model weights"></a>
  <a href="https://huggingface.co/datasets/zhihuanglab/Paladin_TCGA_CPTAC_omics"><img src="https://img.shields.io/badge/Hugging_Face-TCGA_%26_CPTAC_Maps-FF9D00?logo=huggingface&logoColor=black" alt="Hugging Face TCGA and CPTAC spatial omics maps"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-PENN_Academic-8A1538" alt="PENN Academic Software License"></a>
</p>

<p align="center">
  <strong>Source code · Model weights · Ready-to-use spatial omics maps</strong>
</p>

> *“The Paladin, also known as the Knight of Light, is an incarnation of a
> warrior of light that has been blessed by the spirits.”*

Paladin is an end-to-end pipeline that predicts spatial and slide-level omics
directly from a raw whole-slide image (WSI).

## 🌐 Code, Model Weights & Spatial Omics Maps

- **[GitHub · Paladin](https://github.com/zhihuanglab/Paladin)** is the
  private canonical repository for code, documentation, and executable
  examples. Model weights are not stored in Git.
- **[Hugging Face · Paladin model](https://huggingface.co/zhihuanglab/Paladin)**
  mirrors the Paladin checkpoint and stores versioned large example assets.
  Hugging Face downloads require an approved access request and authentication.
  Large WSI and H5 files are not duplicated in Git.
- **[Hugging Face · TCGA/CPTAC spatial omics maps](https://huggingface.co/datasets/zhihuanglab/Paladin_TCGA_CPTAC_omics)**
  distributes released patch-level Paladin inference results as ready-to-use
  `.Paladin.h5` files.

## 🎬 Overview

![Paladin inference workflow](Paladin_overview.svg)

The workflow detects tissue, extracts
[H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) patch embeddings,
incorporates local spatial context from each patch's eight nearest neighbors,
and predicts multiple omics modalities at patch and slide level.

The pipeline:

1. Detects tissue from a WSI thumbnail and generates level-0 patch coordinates.
2. Extracts a 1536-dimensional CLS embedding with the H-optimus-0 encoder.
3. Concatenates each patch embedding with the mean embedding of its eight nearest
   spatial neighbors, producing a 3072-dimensional input.
4. Runs the bundled Paladin model to predict seven omics heads.
5. Applies ReLU to `rnaseq_st` and `codex_protein` (mIF) by default.

## 🚀 Quick Start

```bash
pip install -r requirements.txt

# Request access at https://huggingface.co/zhihuanglab/Paladin first.
# After manual approval, authenticate and download the Paladin assets.
hf auth login
hf download zhihuanglab/Paladin \
  weights/Paladin/Paladin.pth \
  weights/Paladin/Paladin.json \
  weights/Paladin/omics_names.json \
  --local-dir .

# Download the gated H-optimus-0 encoder after accepting its access terms.
hf download bioptimus/H-optimus-0 config.json pytorch_model.bin \
  --local-dir weights/H-optimus-0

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

## 📓 End-to-end TCGA-COAD example

The executed
[`TCGA_COAD_CNV_demo.ipynb`](examples/TCGA_COAD_CNV_demo.ipynb) notebook uses
the same representative COAD slide as the reference CNV analysis. It shows the
inference command, validates the H5 schema, and presents the H&E WSI alongside
an external reference tumor mask and representative maps for CNV, DNA
methylation, spatial RNA, miRNA, and CODEX protein. The displayed features are
`TP53` CNV, `CDX2` spatial RNA, `hsa-miR-21-5p`, and `PanCK`, together with
mean absolute CNV and methylation burdens. The tumor mask is included for
spatial context and is not a Paladin prediction or part of the default output
H5.

![TCGA-COAD Paladin spatial multi-omics example](examples/figures/tcga_coad_multiomics_example.png)

CNV, methylation, and miRNA are bulk-trained heads, so their patch maps are
model-derived spatial predictions and `slide_values` remains their primary
output. Spatial RNA and CODEX protein are patch-level spatial heads. All maps
show model-space values rather than assay-native units.

The 2.76 GB SVS, validated Paladin H5, and tumor-annotation provenance files
are versioned under
[`examples/tcga_coad/`](https://huggingface.co/zhihuanglab/Paladin/tree/main/examples/tcga_coad)
on Hugging Face. See [`examples/README.md`](examples/README.md) for usage and
data-handling details.

## 🗺️ Download TCGA & CPTAC Spatial Omics Maps

> **Ready-to-use predictions:** Paladin-inferred TCGA and CPTAC spatial omics
> maps are distributed through the
> **[Paladin_TCGA_CPTAC_omics dataset](https://huggingface.co/datasets/zhihuanglab/Paladin_TCGA_CPTAC_omics)**.
> You can analyze the released `.Paladin.h5` files directly without rerunning
> WSI inference.

Download the complete released collection with the Hugging Face CLI:

```bash
hf download zhihuanglab/Paladin_TCGA_CPTAC_omics \
  --repo-type dataset \
  --local-dir Paladin_TCGA_CPTAC_omics
```

For a smaller download, select a cohort or individual file. For example:

```bash
hf download zhihuanglab/Paladin_TCGA_CPTAC_omics \
  --repo-type dataset \
  --include "CPTAC/cptac_coad/*.Paladin.h5" \
  --local-dir Paladin_TCGA_CPTAC_omics
```

Every prediction follows the H5 layout below, so the same analysis code works
for newly inferred slides and downloaded TCGA/CPTAC maps.

## 📦 Output H5 Layout

```text
/coords                                             [N, 2] int64
/tasks/<task>/patch_values                          [N, D] float16
/tasks/<task>/slide_values                          [D] float32
/tasks/<task>/feature_names                         [D] string
```

All seven heads retain patch-level predictions and their patch mean as a
slide-level prediction. The spatial ST and mIF predictions are nonnegative by
default.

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

The system OpenSlide library is also required. The Paladin checkpoint is not
stored in Git. Request access to the gated
[Hugging Face model repository](https://huggingface.co/zhihuanglab/Paladin),
wait for manual approval, and then use the download command in Quick Start.

H-optimus-0 is not stored in this repository. Before the first run, request
access to the gated
[Bioptimus H-optimus-0 model](https://huggingface.co/bioptimus/H-optimus-0),
authenticate with Hugging Face, and download its files into the expected path:

```bash
hf auth login
hf download bioptimus/H-optimus-0 config.json pytorch_model.bin \
  --local-dir weights/H-optimus-0
```

Verify the downloaded Paladin weight:

```bash
sha256sum -c WEIGHTS.sha256
```

## 🗡️ Sword: turn Paladin predictions into spatial-multi-omic structure

> *“A hero is only as good as his weapon.”
— Hercules (1997)*

If Paladin is the knight who reads each whole-slide image, Sword is the blade
it draws to cut a folder of `.Paladin.h5` predictions into a joint spatial
representation you can cluster, visualise, and probe for clinical signal.

The [`sword/`](sword/README.md) directory ships a full workflow for consuming
Paladin's five molecular layers (RNA, DNA methylation, CNV, microRNA, CODEX
protein) across any set of newly-inferred slides:

- **Train** a tabular-attention transformer with masked-feature reconstruction
  and 2-D spatial positional encoding on your Paladin prediction corpus
  (single-GPU or DDP), and
- **Extract** a per-patch factor matrix `Z ∈ ℝ^{N × 15}` (plus per-view
  loadings `W_v`) into a MOFA-compatible HDF5.

The bundled downstream scripts run niche discovery, tumour-state
classification, grade / survival modelling, spatial co-occurrence and
progression-trajectory analysis directly on top of `Z`. Nothing is
hardcoded to a specific cohort — point three environment variables
(`SWORD_ROOT`, `PALADIN_DATA`, `PALADIN_PRED_ROOT`) at your own Paladin
inference outputs and everything runs.

Layout at a glance:

```
sword/
├── environment.yml       # conda env (recommended: cuML + torch cu121)
├── requirements.txt      # pip fallback
├── model/mm_stack.py     # MMPatchSTACK — dual-attention transformer
└── scripts/              # training, extraction, niche discovery,
                          # classification, survival, MESA, trajectory
```

See [`sword/README.md`](sword/README.md) for the full install and
train → extract → analyse recipe. Training scales linearly with corpus size;
a 20 M-patch multi-cohort run finishes in about three hours on four H200
GPUs, and every downstream analysis runs on a single CPU/GPU.

## 📜 License

Paladin is provided under the
[PENN Academic Software License Agreement for Paladin](LICENSE). The license
permits internal research and non-commercial use subject to its complete terms;
the license text is controlling. Third-party models and source datasets,
including H-optimus-0, TCGA, CPTAC, and HEST, remain subject to their respective
upstream terms.

## 🙏 Acknowledgments

- **H-optimus-0.** Paladin uses
  [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0), developed by
  [Bioptimus](https://github.com/bioptimus/releases/tree/main/models/h-optimus/v0),
  as its histopathology image encoder. We gratefully acknowledge its authors and
  contributors for releasing the pretrained model. Users should follow the
  upstream model's access conditions, license, and citation guidance.

- **HEST.** We thank the Mahmood Lab for developing and releasing
  [HEST-1k and the HEST-Library](https://github.com/mahmoodlab/hest), including
  paired H&E histology and spatial transcriptomics data, data-processing tools,
  and benchmarking resources for the computational pathology community.

- **The Cancer Genome Atlas.** We acknowledge
  [The Cancer Genome Atlas (TCGA)](https://www.cancer.gov/ccg/research/genome-sequencing/tcga)
  Research Network, the National Cancer Institute, the National Human Genome
  Research Institute, and all contributing participants and institutions for
  the multi-omic and histopathology resources that enabled this work.

- **STACK.** Sword adapts the tabular-attention transformer and
  masked-reconstruction training recipe of
  [STACK](https://github.com/ArcInstitute/stack), developed by Arc Institute. We
  thank the Arc Institute team for open-sourcing STACK and enabling this
  pan-cancer spatial extension.
