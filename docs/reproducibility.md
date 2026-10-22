# Reproducibility notes


The shared workflow follows the existing experiment. These are the settings to keep in mind when reproducing it:

- **Normal-only** applies to downstream memory-bank construction and threshold calibration. The pretrained encoders were not restricted to normal images.
- Normal labels require the image-level union of reader labels to equal `{"No finding"}`. Normal images are split 90/10 with seed 42. Abnormal images are sampled up to 100 per class and deduplicated for evaluation.
- **Rarity follows the notebook's image–finding-pair fraction**, below 5%, rather than the percentage of abnormal images stated in the draft. `class_frequencies.csv` reports both denominators. The six historical rare classes are Infiltration, Calcification, ILD, Consolidation, Atelectasis, and Pneumothorax. Revising this definition will require a separate analysis and manuscript update.
- Scores are the mean distance to the five nearest normal global embeddings, with Euclidean distance as default. Each class is evaluated against test normals, retaining co-occurring labels.
- DICOM pixels are min-max scaled per image to uint8 RGB. The pipeline intentionally retains the historical lack of photometric inversion, VOI LUT, and rescale corrections.
- RAD-DINO uses its checkpoint's image processor, including its configured resolution (518-pixel resize/crop for the pinned checkpoint). ResNet uses the original direct 224×224 resize and ImageNet normalization. Their preprocessing is different.
- New RAD-DINO runs pin a public checkpoint revision and record the resolved processor/model configuration and dependency versions. The original extraction did not record an exact revision or Transformers backend/version. Fresh extraction is therefore **not guaranteed to reproduce the archived numbers exactly**, even with the same seed; use the original embeddings for that comparison. Hardware and batching may also cause small numerical differences.
- Calibration uses half the held-out normals for a percentile threshold and the other half for specificity, repeated 200 times. Sensitivity intervals measure calibration-split variation only. Bootstrap intervals assume independent test images and condition on the fixed memory bank; no causal rarity effect or clinical validity is established.

## Run artifacts


```text
runs/default/
├── splits/                  # Image-ID CSVs, class frequencies, split manifest
├── embeddings/              # Six NPY arrays and per-array provenance JSON
├── cache/                   # Score arrays and paired bootstrap samples
├── tables/
│   ├── final_summary.json
│   ├── per_class_table.csv
│   ├── per_class_rows.tex
│   ├── ablation_both_encoders.csv
│   └── operating_point.csv
├── figures/                 # ROC/per-class PNG + PDF; optional DICOM examples
└── analysis_manifest.json   # Config snapshot, versions, fingerprints, completed stages
```

Existing splits/embeddings are reused only when provenance checks match. `--force` explicitly rebuilds the relevant stage; prefer a separate `run_dir` when changing an experiment. Score and bootstrap caches are keyed by embedding contents, image IDs/labels, rarity groups, scoring settings, and seed. Changing the number of bootstrap resamples also invalidates the bootstrap cache. Preserve manifests alongside arrays when sharing a run.
