# Historical experiment outputs

These files are retained as supplied. New CLI runs write to `runs/<name>/` and never target this directory by default.

| File | Origin / interpretation |
| --- | --- |
| `final_summary.json` | Later paired-encoder analysis, after deduplicating test image IDs; main manuscript results |
| `per_class_table.csv`, `per_class_rows.tex` | Per-class estimates and intervals from that later analysis |
| `ablation_both_encoders.csv` | Later k/metric grid for both encoders on deduplicated test images |
| `operating_point.csv` | Later repeated half-normal calibration results for both encoders and metrics |
| `results_ssl_anomaly_raddino_knn_vindr_seed42.json` | Earlier notebook results, with duplicate test rows (2,457 rows) |
| `ablation_k_metric.csv` | Earlier RAD-DINO-only grid using those notebook rows |
| `qualitative_examples.png` | Original extreme-score figure, with its single all-normal calibration threshold |

The later analysis describes 2,206 unique test images: 1,061 normal and 1,145 abnormal. The older notebook's duplicated rows weight some multilabel images more than once; its scores and counts should not be mixed with the later tables.

`paired_overall_diff` is **RAD-DINO minus ResNet-50**; the manuscript sometimes expresses the opposite direction. Sensitivity interval endpoints in `operating_point.csv` describe calibration-split variability, not full test-sampling uncertainty.

Use `anomaly-cxr report --results-dir result` to inspect the main saved summary. Original split CSVs, embedding arrays, raw labels, and bootstrap samples are not included, so the numbers cannot be independently recomputed from these summary files alone.
