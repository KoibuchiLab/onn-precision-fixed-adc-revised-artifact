#!/usr/bin/env python3
"""Restore the pinned CIFAR-10 ResNet checkpoints from the public Git artifact."""
from pathlib import Path
import hashlib, shutil

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "resnet_revision" / "assets"
NATIVE_ASSETS = ROOT / "inhouse_resnet_revision" / "assets"

def hash_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def verify(path, expected):
    observed = hash_file(path)
    if observed != expected:
        raise RuntimeError(f"{path}: expected SHA256 {expected}, obtained {observed}")
    print(f"verified {path.relative_to(ROOT)} {observed}")

def main():
    twenty = ASSETS / "cifar10_resnet20-4118986f.pt"
    verify(twenty, "4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8")
    fiftysix = ASSETS / "cifar10_resnet56-187c023a.pt"
    parts = [ASSETS / "model_parts" / f"cifar10_resnet56-187c023a.pt.part{i:02d}" for i in range(1, 6)]
    with open(fiftysix.with_suffix(".pt.tmp"), "wb") as out:
        for part in parts:
            with open(part, "rb") as inp:
                shutil.copyfileobj(inp, out)
    tmp = fiftysix.with_suffix(".pt.tmp")
    verify(tmp, "187c023aee0c9cf3093a682d9447a538cbaf5489f7ae78a7df4edf2246ce380b")
    tmp.replace(fiftysix)
    NATIVE_ASSETS.mkdir(parents=True, exist_ok=True)
    for src in (twenty, fiftysix):
        dst = NATIVE_ASSETS / src.name
        shutil.copyfile(src, dst)
        verify(dst, hash_file(src))
    print("Model weights restored. The native phase6 transfer caches and frozen calibration are separate archival inputs.")

if __name__ == "__main__":
    main()
