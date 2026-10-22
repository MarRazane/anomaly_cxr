"""Bootstrap, tables, scoring ablations, and operating points."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import average_precision_score, roc_auc_score

from .artifacts import ENCODERS, atomic_write, read_json, versions, write_json
from .data import load_data
from .scoring import class_aurocs, group_diff, operating_point, scores


def record_analysis(cfg, data, stage, details=None):
    path = cfg.run_dir / "analysis_manifest.json"
    value = read_json(path) if path.exists() else {}
    if value.get("data_fingerprint") != data.fingerprint:
        value = {"data_fingerprint": data.fingerprint, "stages": {}}
    value.update(
        {
            "config_path": str(cfg.path),
            "config_toml": cfg.path.read_text(),
            "effective_config": {
                "paths": {
                    "labels_csv": str(cfg.labels_csv),
                    "image_dir": str(cfg.image_dir),
                    "run_dir": str(cfg.run_dir),
                },
                "data": cfg.data,
                "scoring": cfg.scoring,
                "extraction": cfg.extraction,
            },
            "versions": versions(),
            "rarity_definition": "image-finding pair fraction",
        }
    )
    value["stages"][stage] = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        **(details or {}),
    }
    write_json(path, value)


def bootstrap(cfg, data=None, resamples=None, force=False):
    data = load_data(cfg) if data is None else data
    resamples = cfg.scoring["bootstrap_resamples"] if resamples is None else resamples
    if resamples < 1:
        raise ValueError("Bootstrap resamples must be positive")
    path = cfg.directory("cache") / "bootstrap.npz"
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as cache:
            if str(cache["fingerprint"]) == data.fingerprint and int(cache["B"]) == resamples:
                print(f"Using bootstrap cache ({resamples} resamples)")
                return
        print("Bootstrap inputs/settings changed; rebuilding cache")
    test_scores = {enc: scores(cfg, data, enc)[0] for enc in ENCODERS}
    overall = {enc: np.zeros(resamples) for enc in ENCODERS}
    per_class = {enc: np.zeros((resamples, len(data.classes))) for enc in ENCODERS}
    rng = np.random.default_rng(cfg.data["seed"])
    for b in range(resamples):
        idx = rng.integers(0, len(data.y), len(data.y))
        while len(np.unique(data.y[idx])) < 2:
            idx = rng.integers(0, len(data.y), len(data.y))
        for encoder, score in test_scores.items():
            overall[encoder][b] = roc_auc_score(data.y[idx], score[idx])
            per_class[encoder][b] = class_aurocs(score, data.y, data.M, idx)
        if (b + 1) % 200 == 0 or b + 1 == resamples:
            print(f"bootstrap {b + 1}/{resamples}")
    arrays = {"fingerprint": data.fingerprint, "B": resamples, "seed": cfg.data["seed"]}
    for encoder in ENCODERS:
        arrays[f"overall_{encoder}"] = overall[encoder]
        arrays[f"cls_{encoder}"] = per_class[encoder]
    atomic_write(path, lambda handle: np.savez_compressed(handle, **arrays))
    record_analysis(cfg, data, "bootstrap", {"resamples": resamples})


def summary(cfg, data=None):
    data = load_data(cfg) if data is None else data
    cache = cfg.directory("cache") / "bootstrap.npz"
    if not cache.exists():
        raise FileNotFoundError("No bootstrap cache. Run anomaly-cxr bootstrap first.")
    with np.load(cache, allow_pickle=False) as handle:
        z = {key: handle[key] for key in handle.files}
    if str(z["fingerprint"]) != data.fingerprint:
        raise ValueError("Bootstrap cache is stale. Run anomaly-cxr bootstrap again.")
    print(f"Summary uses {int(z['B'])} paired bootstrap resamples")
    result, estimates = {}, {}
    for encoder, (display, _) in ENCODERS.items():
        score = scores(cfg, data, encoder)[0]
        points = class_aurocs(score, data.y, data.M)
        estimates[encoder] = points
        distribution = group_diff(z[f"cls_{encoder}"], data.is_rare)
        u, p = mannwhitneyu(points[data.is_rare], points[~data.is_rare], alternative="two-sided")
        result[display] = {
            "overall_auroc": float(roc_auc_score(data.y, score)),
            "overall_ci": np.percentile(z[f"overall_{encoder}"], [2.5, 97.5]).tolist(),
            "auprc": float(average_precision_score(data.y, score)),
            "rare_mean": float(np.nanmean(points[data.is_rare])),
            "common_mean": float(np.nanmean(points[~data.is_rare])),
            "group_diff": float(group_diff(points, data.is_rare)),
            "group_diff_ci": np.nanpercentile(distribution, [2.5, 97.5]).tolist(),
            "mannwhitney_p": float(p),
            "mannwhitney_u": float(u),
            "bootstrap_fraction_rare_at_least_common": float(
                np.mean(distribution[np.isfinite(distribution)] <= 0)
            ),
        }
        print(
            f"{display}: AUROC {result[display]['overall_auroc']:.3f}; "
            f"rare {result[display]['rare_mean']:.3f}, common {result[display]['common_mean']:.3f}"
        )
    difference = z["overall_rad-dino"] - z["overall_resnet50"]
    result["paired_overall_diff"] = {
        "diff": result["RAD-DINO"]["overall_auroc"] - result["ResNet-50"]["overall_auroc"],
        "ci": np.percentile(difference, [2.5, 97.5]).tolist(),
    }
    folder = cfg.directory("tables")
    folder.mkdir(parents=True, exist_ok=True)
    rows, latex = [], []
    for j in np.argsort(-estimates["rad-dino"]):
        row = {
            "class": data.classes[j],
            "group": "rare" if data.is_rare[j] else "common",
            "n": int(data.n_pos[j]),
        }
        cells = []
        for encoder, (display, _) in ENCODERS.items():
            lo, hi = np.nanpercentile(z[f"cls_{encoder}"][:, j], [2.5, 97.5])
            cell = f"{estimates[encoder][j]:.3f} [{lo:.3f}, {hi:.3f}]"
            row[display] = cell
            row[f"{display}_auroc"] = float(estimates[encoder][j])
            row[f"{display}_lo"], row[f"{display}_hi"] = float(lo), float(hi)
            cells.append(cell)
        rows.append(row)
        name = data.classes[j].replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
        latex.append(f"{name} & {data.n_pos[j]} & {' & '.join(cells)}" + r"\\")
    pd.DataFrame(rows).to_csv(folder / "per_class_table.csv", index=False)
    (folder / "per_class_rows.tex").write_text("\n".join(latex) + "\n")
    write_json(folder / "final_summary.json", result)
    record_analysis(
        cfg,
        data,
        "summary",
        {"resamples": int(z["B"]), "paired_difference_direction": "RAD-DINO minus ResNet-50"},
    )
    print(f"Saved summary and per-class tables: {folder}")


def ablation(cfg, data=None, force=False):
    data = load_data(cfg) if data is None else data
    rows = []
    for encoder, (display, _) in ENCODERS.items():
        for k in cfg.scoring["ablation_k"]:
            for metric in cfg.scoring["ablation_metrics"]:
                score = scores(cfg, data, encoder, k=k, metric=metric, force=force)[0]
                points = class_aurocs(score, data.y, data.M)
                rows.append(
                    {
                        "encoder": display,
                        "k": k,
                        "metric": metric,
                        "overall": roc_auc_score(data.y, score),
                        "rare": np.nanmean(points[data.is_rare]),
                        "common": np.nanmean(points[~data.is_rare]),
                    }
                )
    folder = cfg.directory("tables")
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "ablation_both_encoders.csv", index=False)
    print(frame.round(3).to_string(index=False))
    record_analysis(cfg, data, "ablation")


def operating_points(cfg, data=None):
    data = load_data(cfg) if data is None else data
    rows = []
    for encoder, (display, _) in ENCODERS.items():
        for metric in cfg.scoring["ablation_metrics"]:
            test, val = scores(cfg, data, encoder, metric=metric)
            sensitivity, sci, specificity, spci = operating_point(
                val,
                test[data.y == 1],
                repeats=cfg.scoring["calibration_repeats"],
                seed=cfg.data["seed"] + 1,
                percentile=cfg.scoring["threshold_percentile"],
            )
            rows.append(
                {
                    "encoder": display,
                    "metric": metric,
                    "sens": sensitivity,
                    "sens_lo": sci[0],
                    "sens_hi": sci[1],
                    "spec": specificity,
                    "spec_lo": spci[0],
                    "spec_hi": spci[1],
                }
            )
    folder = cfg.directory("tables")
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "operating_point.csv", index=False)
    print(frame.round(3).to_string(index=False))
    record_analysis(
        cfg,
        data,
        "operating-point",
        {"uncertainty": "calibration-split variability only; fixed abnormal test images"},
    )
