"""SLOW STEP (run once): bootstrap over test images for both encoders, cached to disk.
Uses the same resamples for both encoders so encoder differences are paired.
Re-run only if the splits/embeddings change:  python 01_bootstrap.py --force"""
import argparse
import numpy as np
from sklearn.metrics import roc_auc_score
from common import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    out = CACHE_DIR / "bootstrap.npz"
    if out.exists() and not a.force:
        print(f"{out} already exists - skipping (use --force to recompute).")
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    d = load_data(verbose=True)
    scores = {enc: knn_scores(e["train"], e["test"]) for enc, e in d.emb.items()}

    rng = np.random.default_rng(SEED)
    n = len(d.y)
    ov = {enc: np.zeros(a.B) for enc in scores}
    cl = {enc: np.zeros((a.B, len(d.classes))) for enc in scores}
    for b in range(a.B):
        idx = rng.integers(0, n, n)
        for enc, s in scores.items():
            ov[enc][b] = roc_auc_score(d.y[idx], s[idx])
            cl[enc][b] = class_aurocs(s, d.y, d.M, idx)
        if (b + 1) % 200 == 0:
            print(f"bootstrap {b + 1}/{a.B}")

    arrays = {"fingerprint": d.fingerprint, "B": a.B, "seed": SEED}
    for enc in scores:
        arrays[f"overall_{tag(enc)}"] = ov[enc]
        arrays[f"cls_{tag(enc)}"] = cl[enc]
    np.savez_compressed(out, **arrays)
    print("Saved", out)


if __name__ == "__main__":
    main()
