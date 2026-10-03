"""FAST: main tables (uses the cached bootstrap). Prints everything the paper's Tables I-II need
and writes final_summary.json, per_class_table.csv and per_class_rows.tex."""
import json
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score, average_precision_score
from common import *


def main():
    cache = CACHE_DIR / "bootstrap.npz"
    if not cache.exists():
        raise SystemExit("No bootstrap cache. Run 01_bootstrap.py first.")
    z = np.load(cache)
    d = load_data()
    if str(z["fingerprint"]) != d.fingerprint:
        raise SystemExit("Cache does not match the current test set. Re-run: python 01_bootstrap.py --force")

    scores = {enc: knn_scores(e["train"], e["test"]) for enc, e in d.emb.items()}
    pt = {enc: class_aurocs(scores[enc], d.y, d.M) for enc in scores}
    boot_cls = {enc: z[f"cls_{tag(enc)}"] for enc in scores}
    boot_ov = {enc: z[f"overall_{tag(enc)}"] for enc in scores}

    summary = {}
    for enc in scores:
        s = scores[enc]
        ov, ap = roc_auc_score(d.y, s), average_precision_score(d.y, s)
        ov_ci = np.percentile(boot_ov[enc], [2.5, 97.5])
        dist = group_diff(boot_cls[enc], d.is_rare)
        lo, hi = np.percentile(dist, [2.5, 97.5])
        u, p = mannwhitneyu(pt[enc][d.is_rare], pt[enc][~d.is_rare], alternative="two-sided")
        print(f"\n=== {enc} ===")
        print(f"overall AUROC {ov:.3f} [{ov_ci[0]:.3f}, {ov_ci[1]:.3f}] | AUPRC {ap:.3f} (prevalence-dependent)")
        print(f"rare mean {np.nanmean(pt[enc][d.is_rare]):.3f} | common mean {np.nanmean(pt[enc][~d.is_rare]):.3f}")
        print(f"common - rare: {group_diff(pt[enc], d.is_rare):.3f}, 95% CI [{lo:.3f}, {hi:.3f}], "
              f"fraction of resamples with common > rare: {(dist > 0).mean():.3f}")
        print(f"Mann-Whitney U (rare n={d.is_rare.sum()} vs common n={(~d.is_rare).sum()}): U={u:.1f}, p={p:.3f}")
        summary[enc] = {"overall_auroc": ov, "overall_ci": ov_ci.tolist(), "auprc": ap,
                        "rare_mean": float(np.nanmean(pt[enc][d.is_rare])),
                        "common_mean": float(np.nanmean(pt[enc][~d.is_rare])),
                        "group_diff": float(group_diff(pt[enc], d.is_rare)),
                        "group_diff_ci": [float(lo), float(hi)], "mannwhitney_p": float(p)}

    a, b = "RAD-DINO", "ResNet-50"
    diff = roc_auc_score(d.y, scores[a]) - roc_auc_score(d.y, scores[b])
    dd = boot_ov[a] - boot_ov[b]
    print(f"\nPaired bootstrap overall AUROC, {a} minus {b}: {diff:.3f}, "
          f"95% CI [{np.percentile(dd, 2.5):.3f}, {np.percentile(dd, 97.5):.3f}]")
    summary["paired_overall_diff"] = {"diff": float(diff), "ci": np.percentile(dd, [2.5, 97.5]).tolist()}

    rows, tex = [], []
    print("\nPer-class AUROC [95% CI]:")
    for j in np.argsort(-pt[a]):
        r = boot_cls[a][:, j]; q = boot_cls[b][:, j]
        ra = f"{pt[a][j]:.3f} [{np.nanpercentile(r, 2.5):.3f}, {np.nanpercentile(r, 97.5):.3f}]"
        rb = f"{pt[b][j]:.3f} [{np.nanpercentile(q, 2.5):.3f}, {np.nanpercentile(q, 97.5):.3f}]"
        grp = "rare" if d.is_rare[j] else "common"
        print(f"{d.classes[j]:20s} {grp:6s} n={d.n_pos[j]:4d} | {a} {ra} | {b} {rb}")
        rows.append({"class": d.classes[j], "group": grp, "n": int(d.n_pos[j]), a: ra, b: rb})
        tex.append(f"{d.classes[j]} & {d.n_pos[j]} & {ra} & {rb}\\\\")
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "per_class_table.csv", index=False)
    (RESULTS_DIR / "per_class_rows.tex").write_text("\n".join(tex))
    json.dump(summary, open(RESULTS_DIR / "final_summary.json", "w"), indent=2)
    print("\nSaved final_summary.json, per_class_table.csv, per_class_rows.tex")


if __name__ == "__main__":
    main()