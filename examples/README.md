# Paladin examples

`TCGA_COAD_CNV_demo.ipynb` is an executable end-to-end example using the same
TCGA-COAD slide selected by the reference CNV analysis:

```text
TCGA-5M-AATE-01Z-00-DX1.483FFD2F-61A1-477E-8F94-157383803FC7
```

The notebook downloads the WSI, its precomputed Paladin H5, and a coordinate-
aligned reference tumor annotation from the
[`zhihuanglab/Paladin`](https://huggingface.co/zhihuanglab/Paladin) Hugging Face
repository, shows the exact inference command, and visualizes:

1. the H&E WSI and reference tumor mask;
2. mean absolute CNV across all 4,033 CNV features for every tissue patch; and
3. signed patch-level CNV for a selected gene (`TP53` by default).

The tumor mask is an external reference annotation, not a Paladin prediction
and not part of the default output H5. Its original 224 px tile labels are
mapped to the 507 px Paladin patch grid by majority vote over source-tile
centers. Both the source JSON and aligned NPZ are versioned on Hugging Face for
provenance and reproducibility.

Install the example dependencies and open the notebook from the repository
root:

```bash
pip install -r examples/requirements.txt
jupyter lab examples/TCGA_COAD_CNV_demo.ipynb
```

The large `.svs`, `.Paladin.h5`, and annotation data files are intentionally
excluded from Git. For a private Hugging Face repository, authenticate first
with `hf auth login`.

These predictions are model outputs for research visualization. They are not
measured spatial CNV assays and should not be interpreted as clinical results.
