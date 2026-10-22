"""Deterministic splits and validation of image/embedding alignment."""

import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import (
    ENCODERS,
    SPLITS,
    digest_file,
    digest_values,
    embedding_path,
    read_json,
    write_json,
)


def read_labels(cfg):
    if not cfg.labels_csv.is_file():
        raise FileNotFoundError(f"Missing labels: {cfg.labels_csv}. See data/README.md.")
    raw = pd.read_csv(cfg.labels_csv, dtype={"image_id": str})
    if not {"image_id", "class_name"} <= set(raw.columns):
        raise ValueError("Labels CSV must contain image_id and class_name columns")
    if raw[["image_id", "class_name"]].isna().any().any():
        raise ValueError("Missing image IDs or class names in labels")
    if raw.empty:
        raise ValueError("Labels CSV is empty")
    ids = raw["image_id"]
    if ids.str.contains(r"[/\\]").any() or ids.isin([".", ".."]).any():
        raise ValueError("image_id must be a filename stem, without directory components")
    return raw.groupby("image_id")["class_name"].apply(set)


def class_frequencies(labels, normal_label, threshold):
    abnormal = labels[labels.apply(lambda s: s != {normal_label})]
    # Original definition: unique (image, finding) pairs, not annotation boxes or image prevalence.
    findings = [c for label_set in abnormal for c in sorted(label_set) if c != normal_label]
    counts = pd.Series(findings, dtype=str).value_counts().sort_index()
    table = pd.DataFrame({"class": counts.index, "n_images": counts.values})
    table["abnormal_image_fraction"] = table["n_images"] / max(len(abnormal), 1)
    table["pair_fraction"] = table["n_images"] / max(len(findings), 1)
    table["group"] = np.where(table["pair_fraction"] < threshold, "rare", "common")
    return table


def split_signature(cfg):
    return {"labels_sha256": digest_file(cfg.labels_csv), "data": cfg.data}


def prepare(cfg, force=False):
    labels = read_labels(cfg)
    folder = cfg.directory("splits")
    paths = [folder / f"{split}.csv" for split in SPLITS]
    manifest = folder / "manifest.json"
    signature = split_signature(cfg)
    if any(p.exists() for p in paths) and not force:
        if not all(p.exists() for p in paths) or not manifest.exists():
            raise ValueError("Incomplete splits. Import artifacts or rerun prepare --force.")
        previous = read_json(manifest)
        if previous["signature"] != signature:
            raise ValueError("Labels/split settings changed. Use a new run_dir or prepare --force.")
        if previous.get("files") != {p.name: digest_file(p) for p in paths}:
            raise ValueError(
                "Split files changed since preparation. Import again or prepare --force."
            )
        print(f"Using existing splits: {folder}")
        return
    normal = labels[labels.apply(lambda s: s == {cfg.data["normal_label"]})]
    normal = normal.sample(frac=1, random_state=cfg.data["seed"])
    cut = int(len(normal) * cfg.data["train_normal_fraction"])
    train, val = normal.iloc[:cut], normal.iloc[cut:]
    abnormal = labels[labels.apply(lambda s: s != {cfg.data["normal_label"]})]
    frequencies = class_frequencies(
        labels, cfg.data["normal_label"], cfg.data["rare_pair_fraction"]
    )
    if train.empty or len(val) < 2 or abnormal.empty:
        raise ValueError(
            "Need normal memory-bank images, at least two held-out normals, and abnormalities"
        )
    selected = []
    for cls in frequencies["class"]:
        candidates = abnormal[abnormal.apply(lambda s: cls in s)]
        sampled = candidates.sample(
            min(len(candidates), cfg.data["samples_per_class"]), random_state=cfg.data["seed"]
        )
        selected.extend(sampled.index)
    selected = list(dict.fromkeys(selected))
    test_normals = val.sample(min(len(val), len(selected)), random_state=cfg.data["seed"])
    test = pd.concat([labels.loc[selected], test_normals])
    folder.mkdir(parents=True, exist_ok=True)
    for split, values in zip(SPLITS, (train, val, test), strict=True):
        frame = pd.DataFrame({"image_id": values.index})
        frame.to_csv(folder / f"{split}.csv", index=False)
        print(f"{split}: {len(frame)} unique images")
    frequencies.to_csv(folder / "class_frequencies.csv", index=False)
    write_json(
        manifest,
        {
            "signature": signature,
            "origin": "prepared",
            "files": {p.name: digest_file(p) for p in paths},
            "rarity_definition": "fraction of unique image-finding pairs",
        },
    )


def read_splits(cfg, labels):
    frames = {}
    normal_label = cfg.data["normal_label"]
    for split in SPLITS:
        path = cfg.directory("splits") / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run prepare or import-artifacts first.")
        frame = pd.read_csv(path, dtype={"image_id": str})
        if "image_id" not in frame or frame.empty or frame["image_id"].isna().any():
            raise ValueError(f"{path} needs nonempty image_id rows")
        if not frame["image_id"].isin(labels.index).all():
            raise ValueError(f"{path} contains IDs absent from the labels CSV")
        frame = frame[["image_id"]].copy()
        frame["class_set"] = frame["image_id"].map(labels)
        if split != "test_eval":
            if frame["image_id"].duplicated().any():
                raise ValueError(f"Duplicate IDs in {split}")
            if not frame["class_set"].apply(lambda s: s == {normal_label}).all():
                raise ValueError(f"{split} contains abnormal images")
        frames[split] = frame
    train_ids = set(frames["train_normal"]["image_id"])
    if train_ids & set(frames["val_normal"]["image_id"]) or train_ids & set(
        frames["test_eval"]["image_id"]
    ):
        raise ValueError("Memory bank overlaps held-out normal/test images")
    if len(frames["val_normal"]) < 2:
        raise ValueError("At least two held-out normals are required for calibration")
    test = frames["test_eval"].drop_duplicates("image_id")
    normal = test["class_set"].apply(lambda s: s == {normal_label})
    if not normal.any() or normal.all():
        raise ValueError("Test set needs both normal and abnormal images")
    if not set(test.loc[normal, "image_id"]) <= set(frames["val_normal"]["image_id"]):
        raise ValueError(
            "Test normals must come from val_normal for the existing evaluation protocol"
        )
    return frames


@dataclass
class Data:
    test: pd.DataFrame
    y: np.ndarray
    classes: list
    M: np.ndarray
    is_rare: np.ndarray
    n_pos: np.ndarray
    emb: dict
    fingerprint: str


def load_data(cfg):
    labels = read_labels(cfg)
    frames = read_splits(cfg, labels)
    keep = ~frames["test_eval"]["image_id"].duplicated().to_numpy()
    test = frames["test_eval"].loc[keep].reset_index(drop=True)
    y = test["class_set"].apply(lambda s: s != {cfg.data["normal_label"]}).to_numpy(int)
    classes = sorted(set().union(*test["class_set"]) - {cfg.data["normal_label"]})
    frequencies = class_frequencies(
        labels, cfg.data["normal_label"], cfg.data["rare_pair_fraction"]
    )
    rare = set(frequencies.loc[frequencies["group"] == "rare", "class"])
    is_rare = np.array([c in rare for c in classes])
    if not is_rare.any() or is_rare.all():
        raise ValueError("Evaluation needs at least one rare and one common class")
    matrix = np.array([[c in s for c in classes] for s in test["class_set"]])
    embeddings, hashes = {}, {}
    for encoder in ENCODERS:
        embeddings[encoder] = {}
        for split in SPLITS:
            path = embedding_path(cfg, split, encoder)
            if not path.exists():
                raise FileNotFoundError(f"Missing {path}. Run extract or import-artifacts first.")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if array.ndim != 2 or len(array) != len(frames[split]) or not array.shape[1]:
                raise ValueError(f"Embedding shape does not match {split}: {path}")
            if not np.issubdtype(array.dtype, np.floating) or not np.isfinite(array).all():
                raise ValueError(f"Embeddings must contain finite floating-point features: {path}")
            metadata_path = path.with_suffix(".json")
            if not metadata_path.exists():
                raise ValueError(
                    f"Missing embedding provenance: {metadata_path}. Use import-artifacts."
                )
            metadata = read_json(metadata_path)
            ids_hash = digest_values(frames[split]["image_id"].tolist())
            if metadata.get("image_ids_sha256") != ids_hash:
                raise ValueError(f"Embedding row order no longer matches split: {path}")
            hashes[path.name] = digest_file(path)
            if metadata.get("array_sha256") != hashes[path.name]:
                raise ValueError(f"Embedding contents changed since extraction/import: {path}")
            embeddings[encoder][split] = array[keep] if split == "test_eval" else array
        if len({a.shape[1] for a in embeddings[encoder].values()}) != 1:
            raise ValueError(f"Inconsistent feature dimensions for {encoder}")
    signature = {
        "ids": test["image_id"].tolist(),
        "labels": [sorted(s) for s in test["class_set"]],
        "classes": classes,
        "rare": is_rare.tolist(),
        "embeddings": hashes,
        "k": cfg.scoring["k"],
        "metric": cfg.scoring["metric"],
        "seed": cfg.data["seed"],
    }
    print(
        f"Evaluation: {len(test)} unique images ({int((y == 0).sum())} normal, "
        f"{int(y.sum())} abnormal); removed {int((~keep).sum())} duplicate rows"
    )
    return Data(
        test, y, classes, matrix, is_rare, matrix.sum(0), embeddings, digest_values(signature)
    )


def import_artifacts(cfg, source, force=False):
    """Import flat Kaggle exports without changing row ordering or historical arrays."""
    source = Path(source).expanduser().resolve()
    mapping = {source / f"{s}.csv": cfg.directory("splits") / f"{s}.csv" for s in SPLITS}
    for encoder in ENCODERS:
        for split in SPLITS:
            dest = embedding_path(cfg, split, encoder)
            mapping[source / dest.name] = dest
    for src, dest in mapping.items():
        if not src.is_file():
            raise FileNotFoundError(f"Incomplete export: missing {src}")
        if dest.exists() and not force:
            raise FileExistsError(f"{dest} already exists. Use a new run_dir or --force.")
        if src == dest:
            raise ValueError("Import source and destination must differ")
    labels = read_labels(cfg)
    # Validate inputs before copying any artifacts.
    import tempfile
    from dataclasses import replace

    with tempfile.TemporaryDirectory() as temporary:
        validation = replace(cfg, run_dir=Path(temporary))
        validation.directory("splits").mkdir()
        for split in SPLITS:
            shutil.copy2(source / f"{split}.csv", validation.directory("splits") / f"{split}.csv")
        frames = read_splits(validation, labels)
    for encoder in ENCODERS:
        widths = set()
        for split in SPLITS:
            path = source / embedding_path(cfg, split, encoder).name
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if (
                array.ndim != 2
                or len(array) != len(frames[split])
                or not array.shape[1]
                or not np.issubdtype(array.dtype, np.floating)
                or not np.isfinite(array).all()
            ):
                raise ValueError(f"Invalid embedding array or row count: {path}")
            widths.add(array.shape[1])
        if len(widths) != 1:
            raise ValueError(f"Inconsistent feature dimensions in {encoder} export")
    for src, dest in mapping.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    for encoder in ENCODERS:
        for split in SPLITS:
            dest = embedding_path(cfg, split, encoder)
            write_json(
                dest.with_suffix(".json"),
                {
                    "origin": "legacy import; row alignment assumed from supplied CSVs",
                    "source": str(source),
                    "encoder": encoder,
                    "image_ids_sha256": digest_values(frames[split]["image_id"].tolist()),
                    "array_sha256": digest_file(dest),
                    "preprocessing": "historical; exact model revision/backend not recorded",
                },
            )
    paths = [cfg.directory("splits") / f"{s}.csv" for s in SPLITS]
    write_json(
        cfg.directory("splits") / "manifest.json",
        {
            "origin": "legacy import; original generation settings not independently verified",
            "source": str(source),
            "signature": split_signature(cfg),
            "files": {p.name: digest_file(p) for p in paths},
        },
    )
    frequencies = class_frequencies(
        labels, cfg.data["normal_label"], cfg.data["rare_pair_fraction"]
    )
    frequencies.to_csv(cfg.directory("splits") / "class_frequencies.csv", index=False)
    print(f"Imported {len(mapping)} artifacts into {cfg.run_dir}")
