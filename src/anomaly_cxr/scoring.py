"""The original global k-NN score and evaluation conventions."""

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from .artifacts import atomic_write, digest_values


def knn_scores(train, query, k=5, metric="euclidean"):
    if k < 1 or k > len(train):
        raise ValueError(f"k={k} requires at least {k} memory-bank images; found {len(train)}")
    neighbors = NearestNeighbors(n_neighbors=k, metric=metric).fit(train)
    return neighbors.kneighbors(query, n_neighbors=k)[0].mean(axis=1)


def scores(cfg, data, encoder, k=None, metric=None, force=False):
    k = cfg.scoring["k"] if k is None else k
    metric = cfg.scoring["metric"] if metric is None else metric
    path = cfg.directory("cache") / f"scores_{encoder}_{k}_{metric}.npz"
    signature = digest_values({"data": data.fingerprint, "k": k, "metric": metric})
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as cache:
            if str(cache["fingerprint"]) == signature:
                return cache["test"], cache["val"]
    embeddings = data.emb[encoder]
    test = knn_scores(embeddings["train_normal"], embeddings["test_eval"], k, metric)
    val = knn_scores(embeddings["train_normal"], embeddings["val_normal"], k, metric)
    atomic_write(
        path, lambda handle: np.savez_compressed(handle, fingerprint=signature, test=test, val=val)
    )
    return test, val


def class_aurocs(score, y, matrix, idx=None):
    if idx is not None:
        score, y, matrix = score[idx], y[idx], matrix[idx]
    result = np.full(matrix.shape[1], np.nan)
    for j in range(matrix.shape[1]):
        mask = matrix[:, j] | (y == 0)
        target = y[mask]
        if 0 < target.sum() < len(target):
            result[j] = roc_auc_score(target, score[mask])
    return result


def group_diff(values, is_rare):
    return np.nanmean(values[..., ~is_rare], axis=-1) - np.nanmean(values[..., is_rare], axis=-1)


def operating_point(val_scores, abnormal_scores, repeats=200, seed=43, percentile=95):
    rng = np.random.default_rng(seed)
    sensitivity, specificity = [], []
    if len(val_scores) < 2:
        raise ValueError("Need at least two calibration normals")
    for _ in range(repeats):
        permutation = rng.permutation(len(val_scores))
        half = len(val_scores) // 2
        threshold = np.percentile(val_scores[permutation[:half]], percentile)
        specificity.append((val_scores[permutation[half:]] <= threshold).mean())
        sensitivity.append((abnormal_scores > threshold).mean())
    return (
        np.mean(sensitivity),
        np.percentile(sensitivity, [2.5, 97.5]),
        np.mean(specificity),
        np.percentile(specificity, [2.5, 97.5]),
    )
