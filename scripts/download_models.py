#!/usr/bin/env python3
"""Download and verify DeepRoot's pretrained models using only Python's stdlib."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request

VERSION = "0.2.0"
URL = f"https://github.com/hongweilibran/DeepRoot/releases/download/v{VERSION}/deeproot-models-v{VERSION}.tar.gz"
ARCHIVE_SHA256 = "4492cec37ab87611fe105a5ea27de0e83885ad8eb56eeff771479d6564291082"
MANIFEST_SHA256 = "60c5c3ac8cb2993393f6e636beaab0df8cba6ff7d15db21c645f6409b5b79842"
FILES = ("dataset.json", "plans.json", "sr.pth", "segment.pth", "manifest.json")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(directory):
    try:
        manifest_path = directory / "manifest.json"
        if sha256(manifest_path) != MANIFEST_SHA256:
            return False
        manifest = json.loads(manifest_path.read_text())
        return all((directory / name).stat().st_size == info["bytes"] and
                   sha256(directory / name) == info["sha256"]
                   for name, info in manifest["files"].items())
    except (OSError, ValueError, KeyError):
        return False


def install_archive(archive_path, directory, overwrite=False):
    if sha256(archive_path) != ARCHIVE_SHA256:
        raise ValueError("Model archive checksum mismatch; the destination was not changed")
    directory = Path(directory)
    with tempfile.TemporaryDirectory(prefix="deeproot-models-") as temporary:
        stage = Path(temporary)
        with tarfile.open(archive_path, "r:gz") as archive:
            for name in FILES:
                member = archive.getmember("models/" + name)
                if not member.isfile():
                    raise ValueError(f"Expected a regular model file: {name}")
                with archive.extractfile(member) as source, (stage / name).open("wb") as dest:
                    shutil.copyfileobj(source, dest)
        if not verified(stage):
            raise ValueError("Extracted model checksums do not match; the destination was not changed")
        for name in FILES:
            target = directory / name
            if target.exists() and sha256(target) != sha256(stage / name) and not overwrite:
                raise ValueError(f"Different file already exists: {target}; use --overwrite to replace it")
        directory.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            target = directory / name
            if target.exists() and sha256(target) == sha256(stage / name):
                continue
            temporary_path = directory / (name + ".download")
            try:
                shutil.copyfile(stage / name, temporary_path)
                temporary_path.replace(target)
            finally:
                temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "models")
    parser.add_argument("--archive", type=Path, help="Install an already-downloaded release archive (offline)")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing files with different checksums")
    args = parser.parse_args()
    if verified(args.output):
        print(f"Pretrained models already verified: {args.output}")
        return
    try:
        if args.archive:
            install_archive(args.archive, args.output, args.overwrite)
        else:
            print(f"Downloading pretrained models (~129 MB) from {URL}", flush=True)
            with tempfile.TemporaryDirectory(prefix="deeproot-download-") as temporary:
                archive = Path(temporary) / "models.tar.gz"
                request = urllib.request.Request(URL, headers={"User-Agent": f"DeepRoot/{VERSION}"})
                with urllib.request.urlopen(request, timeout=60) as response, archive.open("wb") as stream:
                    shutil.copyfileobj(response, stream, length=1024 * 1024)
                install_archive(archive, args.output, args.overwrite)
        print(f"Pretrained models downloaded and verified: {args.output}")
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        parser.exit(1, f"Model download failed: {exc}\n")


if __name__ == "__main__":
    main()
