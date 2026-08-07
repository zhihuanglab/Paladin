<p align="center">
  <img src="Paladin_icon.png" alt="Paladin project icon" width="160">
</p>

<h1 align="center">Paladin Inference</h1>

Paladin is an end-to-end pipeline that predicts spatial and slide-level omics
directly from a raw whole-slide image (WSI).

## Overview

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

## Quick start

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

## Output H5 layout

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

## Dependencies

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
