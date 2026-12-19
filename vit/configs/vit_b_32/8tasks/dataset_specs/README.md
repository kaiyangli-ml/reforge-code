---
license: apache-2.0
pretty_name: REFORGE ViT Dataset Specs
tags:
  - computer-vision
  - reproducibility
---

# REFORGE ViT Dataset Specs

This directory contains small metadata files only. It does not contain raw
dataset images.

- `eurosat_split.csv` records the EuroSAT 80/10/10 ImageFolder split expected by
  the ViT-B/32 8-task scripts.
- `dataset_specs_manifest.json` records checksums and row counts.

The same files are mirrored in the Hugging Face dataset repository:

```text
https://huggingface.co/datasets/bmmv-9x2q7/bmm-vit-datasets
```

The setup script downloads raw images from public dataset sources, applies these
specs when a fixed split is needed, and materializes the local layout under
`REFORGE_DATA_ROOT`.
