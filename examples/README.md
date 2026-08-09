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
2. mean absolute CNV and signed `TP53` CNV;
3. mean absolute DNA methylation across 7,387 CpG features;
4. `CDX2` spatial RNA and `hsa-miR-21-5p` miRNA; and
5. `PanCK` CODEX protein-marker abundance.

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

CNV, methylation, and miRNA are bulk-trained heads; their patch maps are
model-derived spatial predictions, whereas spatial RNA and CODEX protein are
patch-level spatial heads. These predictions are model outputs for research
visualization, not measured spatial assays or clinical results.
