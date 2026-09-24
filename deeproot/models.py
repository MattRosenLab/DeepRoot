"""Load only inference artifacts, with integrity checks before deserialization."""
import hashlib
import json
from pathlib import Path

import torch


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_models(directory, stages=("sr", "segment")):
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run bash scripts/get_models.sh to obtain "
            "the pretrained models from rosenlab/deeproot:0.1.0."
        )
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format_version") != 1:
        raise ValueError("Unsupported model manifest format")
    required = ["sr.pth"] if "sr" in stages else []
    if "segment" in stages:
        required += ["segment.pth", "plans.json", "dataset.json"]
    for name in required:
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing model artifact: {path}")
        if sha256(path) != manifest["files"][name]["sha256"]:
            raise ValueError(f"Model checksum mismatch: {path}; re-extract the model bundle")
    return manifest


def load_weights(path):
    # Export strips optimizer state and NumPy pickle metadata from old checkpoints.
    return torch.load(path, map_location="cpu", weights_only=True)
