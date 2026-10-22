# Chest X-ray anomaly detection

We want to know whether a system built from normal chest X-rays can flag images with uncommon findings as well as images with common findings. This could be useful when there are few labeled examples of a particular abnormality.

For now, we compare two existing image encoders: **RAD-DINO**, pretrained on chest X-rays, and **ResNet-50**, pretrained on natural images. An encoder turns an image into a list of numbers that describes its visual features.

The original [Kaggle notebook](notebooks/Anomaly_cxr.ipynb), scripts in `src/`, and saved results in `result/` remain in their original locations. The shared CLI is added alongside that work.

## How the algorithm works

1. **Build a normal reference set.** Keep part of the normal X-rays as examples of what normal images look like. Keep other normal images aside for evaluation and threshold calibration.
2. **Describe each image with numbers.** Pass every image through an encoder. We keep the encoder fixed; we do not train a new model.
3. **Find similar normal images.** For a new X-ray, find the five closest descriptions in the normal reference set. This is called **k-nearest neighbors**, or **k-NN**, with `k = 5`.
4. **Calculate an anomaly score.** Average the distances to those five neighbors. A larger distance means the image looks more unusual compared with the normal examples.
5. **Evaluate the scores.** Check how well they separate normal and abnormal images, then compare the results across common and rare findings.

```text
New X-ray → image encoder → 5 closest normal examples → average distance → anomaly score
```

The detector produces an image-level score; it does not name or locate the finding. Only normal images are used to build the reference set and choose a threshold. The encoders' earlier pretraining was not restricted to normal images.

## Current results

The saved main analysis uses the VinBigData competition training release: **15,000 images**, including **10,606 normal** and **4,394 abnormal** images. The reference set contains **9,545 normal images**. Evaluation uses **2,206 unique images**: 1,061 normal and 1,145 abnormal.

With `k = 5` and Euclidean distance:

| Metric | RAD-DINO | ResNet-50 |
| --- | --- | --- |
| Overall AUROC, with 95% confidence interval | 0.646 [0.620, 0.671] | 0.706 [0.684, 0.728] |
| Average AUROC for rare findings | 0.665 | 0.722 |
| Average AUROC for common findings | 0.651 | 0.715 |
| Abnormal images detected at approximately 95% specificity | 45.5% | 32.6% |

**AUROC** measures how well the scores rank abnormal images above normal images. A value of 0.5 is chance-level ranking; 1.0 is perfect ranking. **95% specificity** means roughly 95 out of 100 normal images are correctly left unflagged.

ResNet-50 ranks images better overall in this comparison. RAD-DINO detects more abnormal images at the chosen high-specificity operating point. The rare/common differences are small, and their confidence intervals include zero: we have not found clear evidence that rare findings are detected worse in this setup. This does not establish that the two groups are equivalent.

Here, “rare” follows the original notebook's grouping based on the share of image–finding pairs, below 5%. It describes this dataset's labels rather than clinical disease rarity. This definition and co-occurring findings need further examination as we improve the methodology.

These are the existing saved results from [final_summary.json](result/final_summary.json) and [operating_point.csv](result/operating_point.csv). See the [result guide](result/README.md) for the distinction between the earlier notebook outputs and the later analysis with duplicate test images removed.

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

## Notebooks

```bash
jupyter lab notebooks
```

The original [Anomaly_cxr.ipynb](notebooks/Anomaly_cxr.ipynb) stays as it is. The numbered notebooks make it easier to run individual stages using the shared code:

| Notebook | Purpose |
| --- | --- |
| [00_overview](notebooks/00_overview.ipynb) | View saved results |
| [01_prepare_data](notebooks/01_prepare_data.ipynb) | Prepare splits and inspect class frequencies |
| [02_extract_embeddings](notebooks/02_extract_embeddings.ipynb) | Extract both encoders |
| [03_evaluate](notebooks/03_evaluate.ipynb) | Calculate estimates and save tables |
| [04_ablation_and_figures](notebooks/04_ablation_and_figures.ipynb) | Compare scoring settings and create figures |

Use the Python kernel from `.venv`. See the [notebook guide](notebooks/README.md) for details.

## Reuse existing embeddings

If you already have the original split CSVs and both encoders' NPY files, place them in `notebook_output/`, provide the raw `train.csv`, and run:

```bash
anomaly-cxr import-artifacts --source notebook_output
anomaly-cxr run --skip-extraction
```

The [workflow guide](docs/workflow.md) lists the required filenames and commands for each stage. Reproducing the saved numbers requires the original embeddings; a fresh extraction can differ because the original environment was not fully recorded.

## Where things are

| Location | Contents |
| --- | --- |
| `notebooks/Anomaly_cxr.ipynb` | Original notebook, unchanged |
| `src/*.py` and `kaggle.py` | Original scripts and download instructions, unchanged |
| `src/anomaly_cxr/` | Shared code for the CLI and numbered notebooks |
| `configs/default.toml` | Data and output paths |
| `result/` | Original saved results |
| `runs/default/` | Outputs from new runs |
| `draft/` | Local manuscript, left unchanged |

For the exact settings and current limitations, see the [reproducibility notes](docs/reproducibility.md). Our next work is to recover the original artifacts, clarify the rarity definition, and strengthen the experimental comparisons.
