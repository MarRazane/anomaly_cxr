# Workflow reference

The normal setup is `pip install -r requirements.txt`, followed by `anomaly-cxr run` or `jupyter lab notebooks`. Everything below is optional.

## Individual stages

| Command | Purpose |
| --- | --- |
| `anomaly-cxr status` | Check data and artifact paths |
| `anomaly-cxr prepare` | Create deterministic image-level splits |
| `anomaly-cxr extract` | Extract embeddings from both encoders |
| `anomaly-cxr bootstrap` | Run the paired image bootstrap |
| `anomaly-cxr summary` | Save summary JSON, per-class CSV, and LaTeX rows |
| `anomaly-cxr ablation` | Compare k and distance metrics |
| `anomaly-cxr operating-point` | Evaluate repeated threshold calibration |
| `anomaly-cxr figures` | Save ROC and per-class plots |
| `anomaly-cxr report` | Show the latest saved summary, falling back to historical results |

`anomaly-cxr --help` and `anomaly-cxr <command> --help` list the options. The CLI finds the default configuration from the repository root or any subdirectory. `python -m anomaly_cxr` also works.

Useful options:

```bash
anomaly-cxr extract --encoder rad-dino
anomaly-cxr extract --encoder resnet50 --split val_normal
anomaly-cxr status --check
anomaly-cxr figures --qualitative
anomaly-cxr report --results-dir result
```

`--qualitative` additionally loads original DICOM images. `--force` rebuilds the relevant stage. Prefer a new run directory when changing an experiment.

For a quick workflow check, use `anomaly-cxr run --resamples 50`. The default is 2,000 bootstrap resamples; reduced runs are for debugging.

## Import existing embeddings

Place the original Kaggle exports in a single directory:

```text
notebook_output/
├── train_normal.csv
├── val_normal.csv
├── test_eval.csv
├── train_normal_embeddings.npy
├── val_normal_embeddings.npy
├── test_eval_embeddings.npy
├── train_normal_embeddings_resnet.npy
├── val_normal_embeddings_resnet.npy
└── test_eval_embeddings_resnet.npy
```

Provide the raw `train.csv` at the configured label path, then run:

```bash
anomaly-cxr import-artifacts --source notebook_output
anomaly-cxr run --skip-extraction
```

The original RAD-DINO exports can be retrieved with the Kaggle CLI if available:

```bash
pip install kaggle
kaggle kernels output razanemarref07/notebook89c6ee59f7 -p notebook_output
```

ResNet arrays may need to be recovered separately. Summary JSON/CSV files alone are insufficient to rerun the analyses.

Import preserves the supplied row order, validates counts and split overlap, and records provenance. Evaluation removes duplicate test images from both encoders consistently. Original exports lack metadata to independently prove that array rows match their supplied split CSVs.

## Custom experiments

Copy `configs/default.toml`, change `run_dir`, and add only the settings you want to override:

```toml
[paths]
labels_csv = "../data/vinbigdata/train.csv"
image_dir = "../data/vinbigdata/train"
run_dir = "../runs/my_experiment"

[data]
seed = 123

[scoring]
k = 10
metric = "cosine"

[extraction]
batch_size = 8
```

Run with `anomaly-cxr --config configs/my_experiment.toml run`. Put `--config` before the command. Paths are relative to the config file. Unsupported keys are rejected to catch typos.

Defaults preserve the current experiment: seed 42, a 90/10 normal split, up to 100 abnormal images per class, rarity below 5% of image–finding pairs, k=5, Euclidean distance, 2,000 bootstrap resamples, and 200 calibration splits. Extraction uses batches of 16, automatic CPU/CUDA selection, the pinned RAD-DINO checkpoint, and ResNet-50 ImageNet V2 weights. All available settings are listed in `DEFAULTS` in [config.py](../src/anomaly_cxr/config.py).

New runs contain `splits/`, `embeddings/`, `cache/`, `tables/`, `figures/`, and `analysis_manifest.json`. The manifest records the effective settings, package versions, and completed stages. See the [reproducibility notes](reproducibility.md) for details.

## Original scripts

The original `src/common.py`, `src/bootstrap.py`, `src/summary.py`, `src/ablation.py`, `src/operating_point.py`, and `kaggle.py` remain unchanged. They document the initial workflow, including the original machine-specific paths. `kaggle.py` contains shell instructions rather than an executable Python program.

The shared package in `src/anomaly_cxr/` builds on that work and provides the portable CLI used by the numbered notebooks. Use the CLI for new runs; the original files remain available to read and compare.
