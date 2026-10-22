"""Configuration shared by the command line and notebooks."""

import tomllib
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

DEFAULTS = {
    "paths": {
        "labels_csv": "../data/vinbigdata/train.csv",
        "image_dir": "../data/vinbigdata/train",
        "run_dir": "../runs/default",
    },
    "data": {
        "seed": 42,
        "normal_label": "No finding",
        "train_normal_fraction": 0.9,
        "samples_per_class": 100,
        # Preserve the original notebook's image-finding-pair denominator.
        "rare_pair_fraction": 0.05,
        "image_extension": ".dicom",
    },
    "scoring": {
        "k": 5,
        "metric": "euclidean",
        "bootstrap_resamples": 2000,
        "calibration_repeats": 200,
        "threshold_percentile": 95,
        "ablation_k": [1, 3, 5, 10, 20],
        "ablation_metrics": ["euclidean", "cosine"],
    },
    "extraction": {
        "device": "auto",
        "batch_size": 16,
        "rad_dino_model": "microsoft/rad-dino",
        # Pinned for new runs; the historical revision/backend were not recorded.
        "rad_dino_revision": "110cbc18d5133582e320b43d53bf5c44e410c936",
        "rad_dino_use_fast": True,
        "resnet_weights": "IMAGENET1K_V2",
    },
}


def find_config():
    """Find the checkout's default config from the root or any subdirectory."""
    for directory in (Path.cwd(), *Path.cwd().parents):
        candidate = directory / "configs" / "default.toml"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Run from the repository, or pass --config /path/to/config.toml")


@dataclass(frozen=True)
class Config:
    path: Path
    labels_csv: Path
    image_dir: Path
    run_dir: Path
    data: dict
    scoring: dict
    extraction: dict

    def directory(self, name):
        return self.run_dir / name


def load_config(path=None):
    path = (find_config() if path is None else Path(path).expanduser()).resolve()
    with path.open("rb") as handle:
        overrides = tomllib.load(handle)
    if set(overrides) - set(DEFAULTS):
        raise ValueError(f"Unknown config sections: {sorted(set(overrides) - set(DEFAULTS))}")
    # Copy mutable defaults so notebook edits never affect another loaded configuration.
    values = deepcopy(DEFAULTS)
    for section, settings in overrides.items():
        if not isinstance(settings, dict) or set(settings) - set(DEFAULTS[section]):
            raise ValueError(f"Unknown keys in [{section}]; supported: {sorted(DEFAULTS[section])}")
        values[section].update(settings)
    data, scoring, extraction = (values[k] for k in ("data", "scoring", "extraction"))
    for name in ("train_normal_fraction", "rare_pair_fraction"):
        if not 0 < data[name] < 1:
            raise ValueError(f"{name} must be between 0 and 1")
    for name, value in {
        "seed": data["seed"],
        "samples_per_class": data["samples_per_class"],
        "k": scoring["k"],
        "bootstrap_resamples": scoring["bootstrap_resamples"],
        "calibration_repeats": scoring["calibration_repeats"],
        "batch_size": extraction["batch_size"],
    }.items():
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < (0 if name == "seed" else 1)
        ):
            raise ValueError(
                f"{name} must be a {'nonnegative' if name == 'seed' else 'positive'} integer"
            )
    if not 0 < scoring["threshold_percentile"] < 100:
        raise ValueError("threshold_percentile must be between 0 and 100")
    if not scoring["ablation_k"] or any(
        not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in scoring["ablation_k"]
    ):
        raise ValueError("ablation_k must be a nonempty list of positive integers")
    if (
        scoring["metric"] not in {"euclidean", "cosine"}
        or not scoring["ablation_metrics"]
        or any(m not in {"euclidean", "cosine"} for m in scoring["ablation_metrics"])
    ):
        raise ValueError("Supported metrics: euclidean, cosine")
    if not isinstance(extraction["rad_dino_use_fast"], bool):
        raise ValueError("rad_dino_use_fast must be true or false")
    paths = {
        key: (path.parent / Path(value).expanduser()).resolve()
        for key, value in values["paths"].items()
    }
    return Config(path, **paths, data=data, scoring=scoring, extraction=extraction)
