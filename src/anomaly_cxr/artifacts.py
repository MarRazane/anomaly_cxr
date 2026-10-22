"""Artifact paths, atomic writes, and content fingerprints."""

import hashlib
import importlib.metadata
import json
import os
import tempfile
from pathlib import Path

import numpy as np

ENCODERS = {"rad-dino": ("RAD-DINO", ""), "resnet50": ("ResNet-50", "_resnet")}
SPLITS = ("train_normal", "val_normal", "test_eval")


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_values(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            writer(handle)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(
        path,
        lambda handle: handle.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode()),
    )


def read_json(path):
    return json.loads(Path(path).read_text())


def save_array(path, value):
    atomic_write(path, lambda handle: np.save(handle, value, allow_pickle=False))


def embedding_path(cfg, split, encoder):
    return cfg.directory("embeddings") / f"{split}_embeddings{ENCODERS[encoder][1]}.npy"


def versions():
    result = {}
    for name in (
        "anomaly-cxr",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "torch",
        "torchvision",
        "transformers",
        "pydicom",
        "Pillow",
    ):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return result
