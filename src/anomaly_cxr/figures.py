"""Figures generated from the same validated scores as the numerical analyses."""

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from .analysis import record_analysis
from .artifacts import ENCODERS, write_json
from .data import load_data
from .scoring import class_aurocs, scores


def figures(cfg, data=None, qualitative=False):
    data = load_data(cfg) if data is None else data
    folder = cfg.directory("figures")
    folder.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    points = {}
    for encoder, (display, _) in ENCODERS.items():
        score = scores(cfg, data, encoder)[0]
        false_positive, true_positive, _ = roc_curve(data.y, score)
        label = f"{display} (AUROC {roc_auc_score(data.y, score):.3f})"
        for axis in axes:
            axis.plot(false_positive, true_positive, label=label)
        points[encoder] = class_aurocs(score, data.y, data.M)
    for axis in axes:
        axis.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
        axis.set(xlabel="False-positive rate", ylabel="Sensitivity", ylim=(0, 1))
        axis.legend(fontsize=8, loc="lower right")
        axis.grid(alpha=0.2)
    axes[0].set(xlim=(0, 1), title="Overall ROC")
    axes[1].set(xlim=(0, 0.1), title="High-specificity region")
    for extension in ("png", "pdf"):
        fig.savefig(folder / f"roc_curves.{extension}", dpi=200)
    plt.close(fig)

    order = np.argsort(points["rad-dino"])
    fig, axis = plt.subplots(figsize=(8, max(4, len(order) * 0.36)), layout="constrained")
    positions = np.arange(len(order))
    for offset, (encoder, (display, _)) in zip((-0.12, 0.12), ENCODERS.items(), strict=True):
        axis.scatter(points[encoder][order], positions + offset, label=display)
    names = [f"{data.classes[j]} ({'rare' if data.is_rare[j] else 'common'})" for j in order]
    axis.set(yticks=positions, yticklabels=names, xlabel="AUROC", xlim=(0, 1))
    axis.axvline(0.5, linestyle="--", color="gray", linewidth=1)
    axis.legend()
    axis.grid(axis="x", alpha=0.2)
    for extension in ("png", "pdf"):
        fig.savefig(folder / f"per_class_auroc.{extension}", dpi=200)
    plt.close(fig)
    if qualitative:
        qualitative_examples(cfg, data)
    record_analysis(cfg, data, "figures", {"qualitative": qualitative})
    print(f"Saved figures: {folder}")


def qualitative_examples(cfg, data):
    from .encoders import load_dicom_as_image

    score, val = scores(cfg, data, "rad-dino")
    threshold = float(np.percentile(val, cfg.scoring["threshold_percentile"]))
    has_rare = data.M[:, data.is_rare].any(axis=1)
    masks = [
        ("Rare TP", (data.y == 1) & has_rare & (score > threshold), True),
        ("Rare FN", (data.y == 1) & has_rare & (score <= threshold), False),
        ("Normal FP", (data.y == 0) & (score > threshold), True),
    ]
    examples = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 6), layout="constrained")
    try:
        for axis, (title, mask, descending) in zip(axes, masks, strict=True):
            candidates = np.flatnonzero(mask)
            axis.axis("off")
            if not len(candidates):
                axis.set_title(f"{title}: no examples")
                continue
            index = candidates[
                np.argmax(score[candidates]) if descending else np.argmin(score[candidates])
            ]
            row = data.test.iloc[index]
            path = cfg.image_dir / f"{row['image_id']}{cfg.data['image_extension']}"
            axis.imshow(load_dicom_as_image(path))
            names = ", ".join(sorted(row["class_set"]))
            axis.set_title(
                f"{title}\nscore={score[index]:.2f}\n" + textwrap.fill(names, 38), fontsize=9
            )
            examples.append(
                {
                    "category": title,
                    "image_id": row["image_id"],
                    "labels": sorted(row["class_set"]),
                    "score": float(score[index]),
                }
            )
        folder = cfg.directory("figures")
        fig.savefig(folder / "qualitative_examples.png", dpi=200)
        write_json(
            folder / "qualitative_examples.json",
            {
                "threshold": threshold,
                "calibration": "all held-out normals, for illustration only",
                "selection": "extreme scores, not representative cases",
                "examples": examples,
            },
        )
    finally:
        plt.close(fig)
