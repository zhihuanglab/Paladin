# Sword: pan-cancer spatial-multi-omics foundation model

Sword is a tabular-attention transformer trained by masked-feature
reconstruction over Paladin-predicted patch tensors. It integrates the five
Paladin molecular layers (RNA, DNA methylation, CNV, microRNA and CODEX
protein) across `K=64` spatial neighbours into `L=15` joint factors that
support niche clustering, tumour-state classification, grade / survival
regression and CNV-progression trajectory analysis.

This directory contains the training code, factor extraction (inference) code
and every downstream analysis script that produced Figures 5 and 6 of the
Paladin manuscript.

## 📁 Layout

```
sword/
├── README.md
├── model/
│   └── mm_stack.py              # MMPatchSTACK: tokenizer, dual attention,
│                                # positional encoding, masked recon + SW head
└── scripts/
    ├── run_sword_stream.py      # DDP training entrypoint
    ├── run_mofa_stream.py       # MOFAFLEX linear-factor baseline
    ├── sword_stream_dataset.py  # cell-set dataset (K neighbours per anchor)
    ├── build_sword_meta.py      # per-slide coords + kNN neighbour indices
    ├── build_sword_input.py     # streaming H5 assembly of the 20.5 M-patch corpus
    ├── build_sword_input_streaming.py
    ├── build_sword_from_meta.py
    ├── compute_sword_zscore.py  # per-feature z-score stats
    ├── figure_style.py          # shared matplotlib style + niche palette
    │
    ├── # ---- inference / factor extraction ----
    │
    │   # (extract_sword_ZW pattern is inlined into run_sword_stream.py
    │   #  — pass --extract to run the frozen-forward pass over the corpus)
    │
    ├── # ---- niche discovery ----
    │
    ├── sword_kmeans_k24_unfiltered.py           # k-means k=24 on Z
    ├── sword_k24_multimodal_signature_ttest.py  # per-niche one-vs-rest Welch t
    ├── sword_k24_multimodal_signature_ranksum.py
    ├── sword_k24_annotate_heatmaps.py
    ├── build_annotation_from_ttest.py           # canonical marker → niche name
    ├── build_annotation_from_summary.py
    ├── sword_unfiltered_k24_niche_analysis.py
    ├── plot_niche_summary_only.py
    │
    ├── # ---- classification benchmark (Fig 5c) ----
    │
    ├── sword_vs_mofaflex_classification.py      # 5-fold within + 3-fold LOCO
    │                                            # + paired-t between Sword & MOFA
    ├── plot_umap_cohort_tumor.py                # Fig 5b (cohort + tumour panels)
    ├── plot_umap_niche_standalone.py            # UMAP coloured by niche
    ├── sword_umap_ultrasmooth.py
    ├── sword_vs_mofa_smoothA_umap.py
    ├── umap_kmeans_full.py
    ├── sword_niche_palette_legend.py
    │
    ├── # ---- BRCA grade + survival (Fig 5e,f) ----
    │
    ├── sword_brca_grade_and_survival.py         # LASSO grade + Cox+EN OS
    ├── sword_brca_grade_cox_bars.py             # per-niche coefficient bars
    ├── sword_brca_cv_curves.py                  # CV selection curves + ROC
    ├── sword_brca_km_survival.py                # maximally-selected KM + perm
    ├── fetch_cbioportal_clinical.py             # OS labels from cBioPortal
    │
    ├── # ---- MESA co-occurrence (Fig 5g) ----
    │
    ├── mesa_circos_by_grade.py
    ├── mesa_circos_by_risk.py
    ├── mesa_circos_combined_panel.py
    ├── mesa_circos_grade_risk_combined.py
    ├── mesa_circos_shared_aligned.py
    │
    └── # ---- CNV progression (Fig 6) ----
        cnv_progression_per_patient_stacked.py   # Fig 6a stacked bars
        spatial_scatter_prototypes_by_cnv.py     # Fig 6b representative slides
        cnv_trajectory_per_patient.py
        cnv_trajectory_highlight.py
        sword_cnv_progression.py
        sword_cnv_shift_2x2.py
        sword_brca_spatial_scatter.py
        sword_spatial_scatter_all_cohorts.py
```

## ⚙️ Environment variables

Every hardcoded absolute path in the source tree has been replaced with a
placeholder or an environment-variable lookup. Set these before running any
script:

| variable | purpose | default |
| --- | --- | --- |
| `SWORD_ROOT` | output root for Sword artefacts (input H5, model checkpoints, downstream CSVs, figures). Also accepts the legacy `PAL_SWORD` name. | `./sword_data` |
| `PALADIN_DATA` | root for shared Paladin cache files (`CNV_model.tsv`, joint-input h5, MOFA baseline hdf5). | `./paladin_data` |
| `PALADIN_PRED_ROOT` | root of Paladin per-slide predicted-omics h5s (`TCGA-{cohort}/bulk/*.h5`). | `./paladin_predictions` |

Example:

```bash
export SWORD_ROOT=/path/to/sword_workspace
export PALADIN_DATA=/path/to/paladin_data
export PALADIN_PRED_ROOT=/path/to/paladin_predictions_hoptimus0
```

## 🚀 Reproducing the manuscript pipeline

### 1. Build the training corpus (one-time; ~45 min → ~90 min)

```bash
python scripts/build_sword_meta.py                 # per-slide coords + kNN
python scripts/build_sword_input.py                # z-scored, top-N features per view
python scripts/compute_sword_zscore.py             # pooled per-feature μ, σ
```

Produces `${SWORD_ROOT}/sword_input.h5` (~524 GB with 20.5 M patches and five
modalities kept in local scratch for random-access reads; the streaming loader
avoids materialising this for smaller corpora — use
`build_sword_input_streaming.py`).

### 2. Train Sword (4× H200; ~3–4 h)

```bash
torchrun --nproc_per_node=4 scripts/run_sword_stream.py \
  --tag sword_stream --k 64 --batch 16 --epochs 30
```

Checkpoints land at `${SWORD_ROOT}/ckpt/sword_stream/`. Extract Z + W after
training with `--extract` (single-forward inference over the whole corpus).

### 3. Baseline (matched-scale linear MOFA)

```bash
python scripts/run_mofa_stream.py --tag mofa_baseline --L 15 --epochs 100
```

### 4. Niche discovery + annotation

```bash
python scripts/sword_kmeans_k24_unfiltered.py                  # k-means k=24
python scripts/sword_k24_multimodal_signature_ttest.py         # Welch t-tests
python scripts/build_annotation_from_ttest.py                  # niche naming
```

### 5. Downstream (produces Fig 5c–g and Fig 6a–b)

```bash
python scripts/sword_vs_mofaflex_classification.py             # Fig 5c
python scripts/plot_umap_cohort_tumor.py                       # Fig 5b
python scripts/sword_brca_grade_and_survival.py                # Fig 5e (fit)
python scripts/sword_brca_grade_cox_bars.py                    # Fig 5e (bars)
python scripts/sword_brca_cv_curves.py                         # Fig 5f (ROC + CV)
python scripts/sword_brca_km_survival.py                       # Fig 5f (KM)
python scripts/mesa_circos_grade_risk_combined.py              # Fig 5g
python scripts/cnv_progression_per_patient_stacked.py          # Fig 6a
python scripts/spatial_scatter_prototypes_by_cnv.py            # Fig 6b
```

## 📐 Model summary

`model/mm_stack.py::MMPatchSTACK`:

- **72 module tokens per patch**: RNA 20, methylation 20, CNV 20, miRNA 8,
  CODEX 4. Each view has its own `Linear(D_v → n_hidden_v · token_dim)`
  tokenizer plus a learnable modality-identity embedding and per-view
  module-position embedding.
- **Dual attention** stack of `L=4` layers, `token_dim=16`, 8 heads:
  intra-patch across modules → cross-modality integration, then inter-patch
  across the `K=64` spatial neighbours.
- **2-D spatial positional encoding**: absolute Fourier over patch (x, y) added
  to layer-0 tokens, plus a relative-position MLP bias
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

## ⚠️ Data availability

The Paladin per-slide predictions and TCGA ground-truth CNV / methylation / OS
tables that feed these scripts are not distributed in this repository; see the
manuscript's Data Availability section for TCGA / CPTAC / cBioPortal / GDC
access instructions. Point `PALADIN_PRED_ROOT`, `PALADIN_DATA` and
`SWORD_ROOT` at your local copies before running.
