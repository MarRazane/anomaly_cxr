"""DICOM loading and frozen encoder extraction."""

import random

import numpy as np
from PIL import Image

from .artifacts import (
    ENCODERS,
    SPLITS,
    digest_file,
    digest_values,
    embedding_path,
    read_json,
    save_array,
    versions,
    write_json,
)
from .data import read_labels, read_splits


# Bump this whenever image preprocessing changes. It is part of the extraction
# signature, so cached embeddings made with older preprocessing are never reused.
PREPROCESSING_VERSION = "v2-monochrome1-inverted"
PREPROCESSING_DESCRIPTION = (
    "MONOCHROME1 inverted to MONOCHROME2 polarity, then per-image min-max to uint8 RGB "
    "(no VOI LUT, no rescale-slope/intercept correction)"
)


def load_dicom_as_image(path):
    try:
        import pydicom
    except ImportError as error:
        raise ImportError("Install the project: pip install -r requirements.txt") from error
    ds = pydicom.dcmread(path)
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected a single grayscale DICOM frame: {path}")
    # MONOCHROME1 stores low values as white. Invert so every image has the same
    # polarity (bone bright, air dark). v1 skipped this step; see PREPROCESSING_VERSION.
    if getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        arr = arr.max() - arr
    # Otherwise unchanged from v1: no VOI LUT or rescale-slope/intercept correction.
    arr = arr - arr.min()
    if arr.max() > 0:
        arr = arr / arr.max()
    return Image.fromarray((arr * 255).astype(np.uint8)).convert("RGB")


def load_encoder(cfg, encoder):
    try:
        import torch
        import torchvision.models as models
        import torchvision.transforms as transforms
    except ImportError as error:
        raise ImportError("Install the project: pip install -r requirements.txt") from error
    random.seed(cfg.data["seed"])
    np.random.seed(cfg.data["seed"])
    torch.manual_seed(cfg.data["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device_name = cfg.extraction["device"]
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if encoder == "rad-dino":
        from transformers import AutoImageProcessor, AutoModel

        processor = AutoImageProcessor.from_pretrained(
            cfg.extraction["rad_dino_model"],
            revision=cfg.extraction["rad_dino_revision"],
            use_fast=cfg.extraction["rad_dino_use_fast"],
        )
        model = AutoModel.from_pretrained(
            cfg.extraction["rad_dino_model"], revision=cfg.extraction["rad_dino_revision"]
        )
        metadata = {
            "model": cfg.extraction["rad_dino_model"],
            "requested_revision": cfg.extraction["rad_dino_revision"],
            "resolved_revision": getattr(model.config, "_commit_hash", None),
            "processor": processor.to_dict(),
            "processor_class": type(processor).__name__,
        }

        def forward(images):
            inputs = processor(images=images, return_tensors="pt").to(device)
            output = model(**inputs)
            pooled = getattr(output, "pooler_output", None)
            return pooled if pooled is not None else output.last_hidden_state[:, 0, :]
    else:
        weights = models.ResNet50_Weights[cfg.extraction["resnet_weights"]]
        model = models.resnet50(weights=weights)
        model.fc = torch.nn.Identity()
        # Preserve the notebook's direct square resize, rather than weights.transforms().
        transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        metadata = {
            "model": "torchvision/resnet50",
            "weights": weights.name,
            "weights_url": weights.url,
            "processor": str(transform),
        }

        def forward(images):
            return model(torch.stack([transform(image) for image in images]).to(device))

    model.to(device).eval().requires_grad_(False)

    def encode(images):
        with torch.inference_mode():
            return forward(images).cpu().numpy()

    return encode, {**metadata, "device": str(device), "versions": versions()}


def extract(cfg, encoder="all", splits=None, force=False):
    labels = read_labels(cfg)
    frames = read_splits(cfg, labels)
    selected = list(ENCODERS) if encoder == "all" else [encoder]
    split_names = SPLITS if splits is None else splits
    requests = {}
    for split in split_names:
        ids = frames[split]["image_id"].tolist()
        paths = [cfg.image_dir / f"{image_id}{cfg.data['image_extension']}" for image_id in ids]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Missing image {path}. Check image_dir in your config.")
        # Hash source bytes, not only mtimes, so replacement DICOMs invalidate cached extraction.
        image_hashes = {path.name: digest_file(path) for path in dict.fromkeys(paths)}
        requests[split] = (ids, paths, image_hashes)
    for encoder_name in selected:
        pending = []
        for split, (ids, paths, image_hashes) in requests.items():
            destination = embedding_path(cfg, split, encoder_name)
            signature = digest_values(
                {
                    "ids": ids,
                    "image_hashes": image_hashes,
                    "extraction": cfg.extraction,
                    "seed": cfg.data["seed"],
                    "encoder": encoder_name,
                    "versions": versions(),
                    "preprocessing": PREPROCESSING_VERSION,
                }
            )
            metadata_path = destination.with_suffix(".json")
            if destination.exists() and not force:
                if not metadata_path.exists():
                    raise ValueError(
                        f"Missing provenance for {destination}; import artifacts or use --force"
                    )
                metadata = read_json(metadata_path)
                if metadata.get("request_sha256") == signature and metadata.get(
                    "array_sha256"
                ) == digest_file(destination):
                    print(f"Using existing embeddings: {destination.name}")
                    continue
                raise ValueError(
                    f"Extraction inputs/settings differ for {destination.name}. "
                    "Use a new run_dir or extract --force; use run --skip-extraction "
                    "to analyze imported historical embeddings."
                )
            pending.append((split, ids, paths, image_hashes, destination, signature))
        if not pending:
            continue
        encode, provenance = load_encoder(cfg, encoder_name)
        for split, ids, paths, image_hashes, destination, signature in pending:
            chunks = []
            batch_size = cfg.extraction["batch_size"]
            for start in range(0, len(paths), batch_size):
                images = [load_dicom_as_image(path) for path in paths[start : start + batch_size]]
                chunks.append(encode(images))
                if start == 0 or (start // batch_size) % 25 == 0:
                    print(
                        f"{encoder_name} / {split}: {min(start + batch_size, len(paths))}/{len(paths)}"
                    )
            embeddings = np.concatenate(chunks, axis=0)
            save_array(destination, embeddings)
            write_json(
                destination.with_suffix(".json"),
                {
                    "origin": "extracted",
                    "encoder": encoder_name,
                    "split": split,
                    "image_ids_sha256": digest_values(ids),
                    "image_sha256": image_hashes,
                    "array_sha256": digest_file(destination),
                    "request_sha256": signature,
                    "shape": list(embeddings.shape),
                    "preprocessing": PREPROCESSING_DESCRIPTION,
                    "preprocessing_version": PREPROCESSING_VERSION,
                    **provenance,
                },
            )
            print(f"Saved {destination}: {embeddings.shape}")