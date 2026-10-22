# Chest X-ray anomaly detection

We are studying whether a detector built from normal chest X-rays can also flag uncommon findings. We compare RAD-DINO and ResNet-50 using the same nearest-neighbor scoring method.

The original [Kaggle notebook](notebooks/Anomaly_cxr.ipynb), scripts in `src/`, and saved results in `result/` remain in their original locations. The shared CLI is added alongside that work.

## Install

Use Python **3.11 or 3.12**. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, use `.\.venv\Scripts\Activate.ps1` to activate the environment. The installation includes the CLI, encoders, and Jupyter.

## Data

Download the [VinBigData competition training data](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/data) and extract it to:

```text
data/vinbigdata/train.csv
data/vinbigdata/train/<image_id>.dicom
```

If the data is elsewhere, change the three paths in [configs/default.toml](configs/default.toml). Experiment settings already have defaults. See the [data guide](data/README.md).

## Run

```bash
anomaly-cxr report  # View saved results without the dataset
anomaly-cxr status  # Check data paths
anomaly-cxr run     # Run the experiment once data is available
```

The full run prepares splits, extracts embeddings, computes the results, and saves tables and figures in `runs/default/`. Matching splits, embeddings, and caches are reused on reruns. Model weights download on first extraction. The code uses a GPU when available and otherwise runs on CPU.

The original scripts are kept unchanged, including their original machine-specific paths. The new CLI uses the shared configuration for new runs.
