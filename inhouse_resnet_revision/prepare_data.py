#!/usr/bin/env python3
"""Download and verify the official CIFAR-10 archive; no remote writes."""
from pathlib import Path
import argparse
import hashlib
import tarfile
import urllib.request

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
MD5 = "c58f30108f718f92721af3b95e74349a"


def verify(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest() == SHA256


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    args = p.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    archive = args.data / "cifar-10-python.tar.gz"
    if not archive.exists():
        part = archive.with_suffix(".gz.part")
        print("Downloading official CIFAR-10 (170,498,071 bytes).", flush=True)
        with urllib.request.urlopen(URL, timeout=60) as response, part.open("wb") as f:
            while block := response.read(1 << 20):
                f.write(block)
        if not verify(part):
            raise RuntimeError("Downloaded CIFAR-10 SHA256 does not match the verified official archive.")
        part.replace(archive)
    elif not verify(archive):
        raise RuntimeError("Existing CIFAR-10 archive SHA256 mismatch; inspect it before retrying.")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(args.data, filter="data")
    print(f"Verified and extracted: {args.data.resolve()}", flush=True)


if __name__ == "__main__":
    main()
