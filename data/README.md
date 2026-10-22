# Data

Download the **VinBigData Chest X-ray Abnormalities Detection** training data from [Kaggle](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/data). Sign in and accept the competition's data-access conditions first.

Extract the files to:

```text
data/vinbigdata/train.csv
data/vinbigdata/train/<image_id>.dicom
```

Or point `labels_csv` and `image_dir` in [configs/default.toml](../configs/default.toml) to your existing files.

Run `anomaly-cxr status` to check the paths, then `anomaly-cxr run`.

If you already have embeddings, only `train.csv` is needed for numerical analysis. DICOM images are also needed for extraction and qualitative examples. See the [import instructions](../docs/workflow.md#import-existing-embeddings).

Data and generated runs are ignored by Git. Use the competition training release with 14 finding classes plus `No finding`; other VinDr-CXR label releases may differ.
