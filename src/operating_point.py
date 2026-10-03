"""FAST: sensitivity/specificity at the 95th-percentile threshold, for both encoders and both metrics.
Threshold comes from one random half of the held-out normals; specificity is measured on the other half."""
import pandas as pd
from common import *


def main():
    d = load_data()
    rows = []
    for enc, e in d.emb.items():
        for metric in ["euclidean", "cosine"]:
            v = knn_scores(e["train"], e["val"], metric=metric)
            t = knn_scores(e["train"], e["test"][d.y == 1], metric=metric)
            sens, sci, spec, spci = operating_point(v, t)
            rows.append({"encoder": enc, "metric": metric, "sens": sens, "sens_lo": sci[0], "sens_hi": sci[1],
                         "spec": spec, "spec_lo": spci[0], "spec_hi": spci[1]})
            print(f"{enc:10s} {metric:9s} sens {sens:.3f} [{sci[0]:.3f}, {sci[1]:.3f}] | "
                  f"spec {spec:.3f} [{spci[0]:.3f}, {spci[1]:.3f}]")
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "operating_point.csv", index=False)
    print("Saved operating_point.csv")


if __name__ == "__main__":
    main()
