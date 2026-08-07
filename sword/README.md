# Sword: consume and understand Paladin predictions

Sword turns a folder of Paladin patch-level predictions into a joint
spatial-multi-omic representation that you can cluster, visualise, and probe
for clinical structure. Given the five Paladin molecular layers (RNA, DNA
methylation, CNV, microRNA, CODEX protein) on any set of new whole-slide
images, Sword produces:

- a per-patch factor matrix `Z ∈ ℝ^{N × 15}` — a fixed-length representation
  of every patch that condenses cross-modality and spatial context;
- per-view loading matrices `W_v` for interpretability;
- niche assignments from `k`-means on `Z`, ready for downstream analyses
  (composition, co-occurrence, survival, trajectory).

**Nothing here is bound to the manuscript cohorts.** Point the environment
variables at your own Paladin predictions and Sword will train on them.

## 📦 Install

We recommend a fresh conda env. From this directory:

```bash
conda env create -f environment.yml
conda activate sword

# or, if you prefer pure pip on top of an existing conda env with cuML:
pip install -r requirements.txt
```

The GPU stack expects **CUDA 12.1+**. Training is validated on 1–4× NVIDIA
H100/H200; inference-only workflows run on a single 24 GB GPU.

## ⚙️ Environment variables

Every hardcoded absolute path in the source tree has been replaced with an
environment-variable lookup. Set these before running any script:

| variable | purpose | default |
| --- | --- | --- |
| `SWORD_ROOT` | output root for Sword artefacts (input H5, model checkpoints, factor matrices, downstream CSVs, figures). Also accepts the legacy `PAL_SWORD` name. | `./sword_data` |
| `PALADIN_DATA` | root for shared Paladin cache files (per-cohort input HDFs, gene-level ground-truth CNV / methylation tables if you have them). | `./paladin_data` |
| `PALADIN_PRED_ROOT` | root of Paladin per-slide predicted-omics H5s (`<cohort>/bulk/<slide>.h5`, one file per WSI). | `./paladin_predictions` |

Example:

```bash
export SWORD_ROOT=/path/to/sword_workspace
export PALADIN_DATA=/path/to/paladin_data
export PALADIN_PRED_ROOT=/path/to/paladin_predictions_hoptimus0
```

## 🚀 Workflow on a fresh Paladin prediction set

Sword operates on the **existing output of Paladin inference** — the same
`<slide>.Paladin.h5` (or its bulk equivalent) that
[`../infer.py`](../infer.py) writes. The workflow has three stages:
**build → train → extract**. Every downstream analysis then consumes `Z`.

### 0. Prepare Paladin predictions

Run Paladin inference on your WSIs first (see the top-level
[README](../README.md)):

```bash
GPU=0 bash ../run_paladin_infer.sh /path/to/slide1.svs   \
                                   /path/to/preds/slide1.Paladin.h5
GPU=0 bash ../run_paladin_infer.sh /path/to/slide2.svs   \
                                   /path/to/preds/slide2.Paladin.h5
# … one file per slide
```

Group the resulting H5s into cohort folders under `PALADIN_PRED_ROOT`:

```
${PALADIN_PRED_ROOT}/
    COHORT_A/bulk/slide1.Paladin.h5
    COHORT_A/bulk/slide2.Paladin.h5
    COHORT_B/bulk/slide7.Paladin.h5
    …
```

A cohort can be a cancer type, a batch, a project — Sword only needs the
per-cohort grouping so its cohort-balanced sampler can weight training
equally across sources.

### 1. Build the Sword training corpus

```bash
python scripts/build_sword_meta.py                 # per-slide coords + k-NN neighbour indices
python scripts/build_sword_input_streaming.py      # pooled μ/σ + top-N feature panels
python scripts/compute_sword_zscore.py             # finalise per-feature z-score stats
```

This produces `${SWORD_ROOT}/sword_input.h5` plus a per-cohort validation
patient hold-out (`_splits/patient_split.json`) that keeps a leak-safe test
set. Runtime scales linearly with total patches; ~45 min on 1 M patches, a
few hours on tens of millions.

### 2. Train Sword

```bash
# single-GPU
python scripts/run_sword_stream.py \
  --tag sword_run --k 64 --batch 16 --epochs 30

# multi-GPU DDP (4× H200 example)
torchrun --nproc_per_node=4 scripts/run_sword_stream.py \
  --tag sword_run --k 64 --batch 16 --epochs 30
```

Checkpoints land at `${SWORD_ROOT}/ckpt/sword_run/`. Key knobs:

| flag | default | meaning |
| --- | --- | --- |
| `--k` | 64 | number of spatial neighbours in each cell-set |
| `--batch` | 16 | cell-sets per rank per step |
| `--epochs` | 30 | passes over the corpus (early-stop patience 8) |
| `--lr` | 1e-3 | AdamW learning rate |
| `--L` | 15 | number of joint factors (bottleneck width) |
| `--n_hidden_per_view` | `20,20,20,8,4` | module tokens per view (RNA, methy, CNV, miRNA, CODEX) |
| `--mask_ratio` | 0.5 | fraction of features masked per step |
| `--sw_weight` | 0.1 | sliced-Wasserstein regulariser weight |

A held-out patient per cohort is used for validation; `log.jsonl` inside the
checkpoint directory records per-view masked-recon MAE + R² and tumour-label
AUROC at every 2 K steps.

### 3. Extract `Z` + `W` (inference)

After training, run a single frozen forward pass over the full corpus:

```bash
python scripts/run_sword_stream.py \
  --tag sword_run --extract --ckpt-step best
```

This writes `${SWORD_ROOT}/sword_model.hdf5` with the MOFA-compatible layout:

```
expectations/Z/{cohort}    (L=15, N_cohort)   # per-patch factor scores
expectations/W/{view}      (L=15, D_view)     # per-view loadings
feature_idx/{view}         (D_view,)          # feature index in the top-N panel
groups_names               (n_cohorts,)       # cohort labels
```

Every downstream script below reads this HDF5 by default. Because the layout
matches MOFA's, you can also drop the file straight into any existing
MOFA-style analysis pipeline.

### 4. Run downstream analyses

Everything is optional — pick what you need for *your* project:

```bash
# UMAP embeddings coloured by cohort / tumour label (and by niche)
python scripts/plot_umap_cohort_tumor.py
python scripts/plot_umap_niche_standalone.py

# k-means niche discovery (k tunable via KMEANS_K env var; default 24)
python scripts/sword_kmeans_k24_unfiltered.py

# per-niche one-vs-rest Welch t-test signatures (RNA + methy + CNV + miRNA + CODEX)
python scripts/sword_k24_multimodal_signature_ttest.py

# canonical marker → niche name (writes an editable JSON annotation file)
python scripts/build_annotation_from_ttest.py

# tumour-state classification vs a linear factor model (MOFA baseline supplied
# via run_mofa_stream.py); 5-fold within + 3-fold LOCO
python scripts/run_mofa_stream.py --tag mofa_baseline --L 15 --epochs 100
python scripts/sword_vs_mofaflex_classification.py

# BRCA-style grade + survival modelling on niche fractions (also usable for
# any external clinical label attached to your slides)
python scripts/sword_brca_grade_and_survival.py
python scripts/sword_brca_km_survival.py

# niche co-occurrence (MESA hotspots + circos rendering)
python scripts/mesa_circos_grade_risk_combined.py

# progression trajectory bins along an external scalar axis (CNV burden,
# genomic instability, treatment response, …)
python scripts/cnv_progression_per_patient_stacked.py
python scripts/spatial_scatter_prototypes_by_cnv.py
```

## 📐 Model summary

`model/mm_stack.py::MMPatchSTACK`:

- **72 module tokens per patch**: RNA 20, methylation 20, CNV 20, miRNA 8,
  CODEX 4. Each view has its own `Linear(D_v → n_hidden_v · token_dim)`
  tokeniser plus a learnable modality-identity embedding and per-view
  module-position embedding.
- **Dual attention** stack of `L=4` layers, `token_dim=16`, 8 heads:
  intra-patch across modules → cross-modality integration, then inter-patch
  across the `K` spatial neighbours.
- **2-D spatial positional encoding**: absolute Fourier over patch `(x, y)`
  added to layer-0 tokens, plus a relative-position MLP bias
  `Linear(2 → n_heads)` on `(Δx, Δy)` added to inter-patch attention logits.
- **Reconstruction heads**: per view `MLP(embed → 2·embed → 2·D_v)`, Gaussian
  NLL on the z-scored features. Half of every batch masks whole modalities to
  force cross-modality reconstruction.
- **SlicedWassersteinDistance** regulariser (`n_proj=64`, weight 0.1) on the
  per-patch code.
- **Joint bottleneck**: `Linear(embed → L=15, bias=False)` upstream of the
  reconstruction heads so `Z` *is* the useful representation. `W_v` is
  recovered post-hoc by streaming ridge regression of the z-scored predictions
  onto `Z`.

## 📁 Layout

```
sword/
├── README.md
├── environment.yml               # conda env (recommended)
├── requirements.txt              # pip fallback
├── model/mm_stack.py             # MMPatchSTACK — dual-attention transformer
└── scripts/
    ├── run_sword_stream.py       # DDP training + --extract inference
    ├── run_mofa_stream.py        # matched-scale linear-factor baseline
    ├── sword_stream_dataset.py   # cell-set dataset (K anchor + neighbours)
    ├── build_sword_*.py          # corpus assembly + per-slide kNN
    ├── compute_sword_zscore.py
    ├── figure_style.py           # shared matplotlib style + niche palette
    ├── sword_kmeans_k24_unfiltered.py            # niche discovery
    ├── sword_k24_multimodal_signature_ttest.py   # per-niche Welch t
    ├── build_annotation_from_ttest.py            # canonical marker → niche name
    ├── plot_umap_*.py                            # embedding visualisations
    ├── sword_vs_mofaflex_classification.py       # 5-fold within + 3-fold LOCO
    ├── sword_brca_grade_and_survival.py          # LASSO grade + Cox+EN OS
    ├── sword_brca_{km_survival,cv_curves,grade_cox_bars}.py
    ├── mesa_circos_*.py                          # co-occurrence circos
    ├── cnv_progression_per_patient_stacked.py    # progression trajectory
    └── spatial_scatter_prototypes_by_cnv.py      # representative slides
```

## 🙏 Acknowledgment

Sword's model architecture builds on the tabular-attention transformer and
masked-reconstruction training recipe of **STACK**, released by
[Arc Institute](https://github.com/ArcInstitute/stack). The
`TabularAttentionLayer` used inside `mm_stack.py`, the sliced-Wasserstein
latent regulariser, and the per-view rectangular masking pattern come from
STACK; Sword extends them with per-modality module tokenisers, a 2-D spatial
positional encoding over patch coordinates, and a joint `L=15` bottleneck.

## 📚 Citation

See the top-level [Paladin README](../README.md) for the full citation.
