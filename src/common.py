"""Shared setup for the anomaly-detection analysis. Imported by the numbered scripts."""
import os
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score

# ------------------------------------------------------------------ edit these two paths
RESULTS_DIR = Path(os.environ.get(
    "ANOMALY_RESULTS_DIR", r"C:/Users/razan/OneDrive/Desktop/anomaly_cxr/src/result"))
LABELS_CSV = Path(os.environ.get(
    "ANOMALY_LABELS_CSV", r"C:/Users/razan/OneDrive/Desktop/anomaly_cxr/src/isbi_project/data/train.csv"))
# -------------------------------------------------------------------------------------
CACHE_DIR = RESULTS_DIR / "cache"

NORMAL = "No finding"
RARE = ["Infiltration", "Calcification", "ILD", "Consolidation", "Atelectasis", "Pneumothorax"]
K, SEED = 5, 42
ENCODERS = {"RAD-DINO": "", "ResNet-50": "_resnet"}   # name -> embedding-file suffix


@dataclass
class Data:
    test: pd.DataFrame        # deduplicated test set
    y: np.ndarray             # 0 = normal, 1 = abnormal
    classes: list             # sorted finding classes present in the test set
    M: np.ndarray             # (n_images, n_classes) boolean membership
    is_rare: np.ndarray       # (n_classes,) boolean
    n_pos: np.ndarray         # positives per class
    emb: dict                 # encoder -> {"train","val","test"} embedding arrays
    fingerprint: str          # identifies this exact test set (detects stale caches)


def load_data(verbose=False):
    train_normal = pd.read_csv(RESULTS_DIR / "train_normal.csv")
    val_normal = pd.read_csv(RESULTS_DIR / "val_normal.csv")
    test_eval = pd.read_csv(RESULTS_DIR / "test_eval.csv")

    emb = {}
    for enc, suf in ENCODERS.items():
        emb[enc] = {sp: np.load(RESULTS_DIR / f"{name}_embeddings{suf}.npy")
                    for sp, name in [("train", "train_normal"), ("val", "val_normal"), ("test", "test_eval")]}

    raw = pd.read_csv(LABELS_CSV)
    label_sets = raw.groupby("image_id")["class_name"].apply(set).to_dict()
    test_eval["class_set"] = test_eval["image_id"].map(label_sets)

    if verbose:
        is_norm = test_eval["class_set"].apply(lambda s: s == {NORMAL})
        print("test_eval rows:", len(test_eval), "| unique images:", test_eval["image_id"].nunique())
        print("normal rows:", int(is_norm.sum()), "| abnormal rows:", int((~is_norm).sum()))
        print("test normals also in val_normal (calibration set):",
              int(test_eval.loc[is_norm, "image_id"].isin(val_normal["image_id"]).sum()))
        print("test images also in train_normal (memory bank):",
              int(test_eval["image_id"].isin(train_normal["image_id"]).sum()))

    keep = ~test_eval["image_id"].duplicated().values          # embeddings are row-aligned
    test = test_eval[keep].reset_index(drop=True)
    for enc in emb:
        emb[enc]["test"] = emb[enc]["test"][keep]

    y = test["class_set"].apply(lambda s: 0 if s == {NORMAL} else 1).values
    classes = sorted(set().union(*test["class_set"]) - {NORMAL})
    M = np.array([[c in s for c in classes] for s in test["class_set"]])
    is_rare = np.array([c in RARE for c in classes])
    fp = hashlib.md5(("|".join(test["image_id"]) + f"|{len(classes)}").encode()).hexdigest()
    if verbose:
        print(f"\nAFTER DEDUP: {len(test)} unique images | {int((y == 0).sum())} normal, {int((y == 1).sum())} abnormal")
    return Data(test, y, classes, M, is_rare, M.sum(0), emb, fp)


def knn_scores(train, query, k=K, metric="euclidean"):
    nn = NearestNeighbors(n_neighbors=k, metric=metric).fit(train)
    return nn.kneighbors(query, n_neighbors=k)[0].mean(axis=1)


def class_aurocs(s, y, M, idx=None):
    """AUROC of each class's positives vs. all normal images. NaN if a class is absent."""
    if idx is not None:
        s, y, M = s[idx], y[idx], M[idx]
    out = np.full(M.shape[1], np.nan)
    for j in range(M.shape[1]):
        m = M[:, j] | (y == 0)
        yy = y[m]
        if 0 < yy.sum() < len(yy):
            out[j] = roc_auc_score(yy, s[m])
    return out


def group_diff(arr, is_rare):
    """Common-group mean minus rare-group mean; works on shape (C,) or (B, C)."""
    return np.nanmean(arr[..., ~is_rare], axis=-1) - np.nanmean(arr[..., is_rare], axis=-1)


def operating_point(val_scores, abn_test_scores, n_rep=200, seed=SEED + 1):
    """Threshold = 95th pct of a random half of val normals; specificity on the other half,
    sensitivity on abnormal test images. Returns means and 2.5/97.5 percentile intervals."""
    rng = np.random.default_rng(seed)
    sens, spec = [], []
    for _ in range(n_rep):
        perm = rng.permutation(len(val_scores)); h = len(val_scores) // 2
        thr = np.percentile(val_scores[perm[:h]], 95)
        spec.append((val_scores[perm[h:]] <= thr).mean())
        sens.append((abn_test_scores > thr).mean())
    return (np.mean(sens), np.percentile(sens, [2.5, 97.5]),
            np.mean(spec), np.percentile(spec, [2.5, 97.5]))


def tag(enc):
    return enc.replace("-", "_")
