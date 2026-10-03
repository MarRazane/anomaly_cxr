"""MEDIUM (cached): k x distance-metric grid for both encoders. Skips if the CSV exists; use --force to redo."""
import argparse
import itertools
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = RESULTS_DIR / "ablation_both_encoders.csv"
    if out.exists() and not a.force:
        print(pd.read_csv(out).round(3).to_string(index=False))
        print(f"\n(cached: {out}; use --force to recompute)")
        return
    d = load_data()
    rows = []
    print("encoder    k  metric    overall / rare / common")
    for enc, e in d.emb.items():
        for k, metric in itertools.product([1, 3, 5, 10, 20], ["euclidean", "cosine"]):
            s = knn_scores(e["train"], e["test"], k=k, metric=metric)
            pc = class_aurocs(s, d.y, d.M)
            r = {"encoder": enc, "k": k, "metric": metric, "overall": roc_auc_score(d.y, s),
                 "rare": np.nanmean(pc[d.is_rare]), "common": np.nanmean(pc[~d.is_rare])}
            rows.append(r)
            print(f"{enc:10s} {k:2d} {metric:9s} {r['overall']:.3f} / {r['rare']:.3f} / {r['common']:.3f}")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("Saved", out)


if __name__ == "__main__":
    main()
