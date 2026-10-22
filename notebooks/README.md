# Notebooks

After the main installation, activate `.venv` and run:

```bash
jupyter lab notebooks
```

Use the Python kernel from `.venv`; no extra installation or kernel registration is required.

1. **00_overview** — read saved results, without the dataset.
2. **01_prepare_data** — build splits and inspect class frequencies.
3. **02_extract_embeddings** — extract RAD-DINO and ResNet-50 embeddings.
4. **03_evaluate** — bootstrap and generate the main tables.
5. **04_ablation_and_figures** — run scoring comparisons and create plots.

Each notebook uses `configs/default.toml`. Edit its `CONFIG` cell only when using another config. The CLI and notebooks share the same code and outputs. If you imported existing embeddings, skip notebook 02.

For Kaggle, install the repository with `pip install -e .`, set the data paths to your attached competition data, and set `run_dir` to a writable location under `/kaggle/working/`. Select a GPU if available and enable Internet for the first model download. Point the notebook's `CONFIG` cell to your edited file.

The original notebook is preserved unchanged at [Anomaly_cxr.ipynb](Anomaly_cxr.ipynb). It contains the initial Kaggle workflow and its saved outputs. The numbered notebooks provide a guided way to run the shared code alongside it.
