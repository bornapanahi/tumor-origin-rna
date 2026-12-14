#!/usr/bin/env python3
"""Download the TCGA PANCAN HiSeq extract (UCI dataset 401) and verify every byte.

Source: a GitHub copy of UCI dataset 401 ("gene expression cancer RNA-Seq",
Fiorini 2016, doi:10.24432/C5R88H, CC BY 4.0), pinned to one commit. The mirror has
no licence of its own; the data are used under UCI's CC BY 4.0 terms with
attribution to UCI/Fiorini 2016 and Weinstein et al. 2013 (doi:10.1038/ng.2764).
See DATA_SOURCES.md for provenance and what is and is not verified.

Each file's SHA-256 is checked against the values below; any mismatch aborts.

Usage:
    python scripts/download_data.py [--dest data/raw/TCGA-PANCAN-HiSeq-801x20531]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MIRROR_REPO = "smoothy100x/StatLearn"
MIRROR_COMMIT = "5b2ce849092a2518927b0951c92dd96c7b68ac98"
MIRROR_BASE = f"https://raw.githubusercontent.com/{MIRROR_REPO}/{MIRROR_COMMIT}/TCGA-PANCAN-HiSeq"
DEFAULT_DEST = Path("data/raw/TCGA-PANCAN-HiSeq-801x20531")


@dataclass(frozen=True)
class RemoteFile:
    remote_name: str
    local_name: str
    sha256_download: str
    sha256_final: str  # after decompression (same as download if not gzipped)
    gzipped: bool


FILES = (
    RemoteFile(
        remote_name="data.csv.gz",
        local_name="data.csv",
        sha256_download="26fde7d6e2b42f3d11a41cc2db523018c0ac39c2ff08f80cd6255ebf3682f030",
        sha256_final="e3e7eff51f4a5fe5f121fb183c09786c767c755ef10d1c7b3ce3c193a7082ca9",
        gzipped=True,
    ),
    RemoteFile(
        remote_name="labels.csv",
        local_name="labels.csv",
        sha256_download="e1653ccf5a630deb3b953ccac5a8b331b89adc5433e5d2d3444c1fc01d79e7aa",
        sha256_final="e1653ccf5a630deb3b953ccac5a8b331b89adc5433e5d2d3444c1fc01d79e7aa",
        gzipped=False,
    ),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _check(path: Path, expected: str, label: str) -> None:
    got = sha256_file(path)
    if got != expected:
        raise ValueError(f"checksum mismatch for {label}\n  expected {expected}\n  got      {got}")
    print(f"  sha256 OK  {label}")


def fetch(spec: RemoteFile, dest: Path, tmp: Path) -> None:
    final = dest / spec.local_name
    if final.is_file() and sha256_file(final) == spec.sha256_final:
        print(f"  present    {final} (checksum OK, skipping)")
        return
    url = f"{MIRROR_BASE}/{spec.remote_name}"
    downloaded = tmp / spec.remote_name
    print(f"  download   {url}")
    with urllib.request.urlopen(url, timeout=300) as resp, downloaded.open("wb") as out:
        shutil.copyfileobj(resp, out)
    _check(downloaded, spec.sha256_download, spec.remote_name)
    staged = tmp / f"{spec.local_name}.staged"
    if spec.gzipped:
        with gzip.open(downloaded, "rb") as src, staged.open("wb") as out:
            shutil.copyfileobj(src, out)
    else:
        shutil.copyfile(downloaded, staged)
    _check(staged, spec.sha256_final, spec.local_name)
    shutil.move(staged, final)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="output directory")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    print(f"Source: {MIRROR_REPO}@{MIRROR_COMMIT[:12]} (UCI 401, CC BY 4.0)")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for spec in FILES:
                fetch(spec, args.dest, Path(tmp))
    except (OSError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    print(f"Done: {args.dest}. Next: tumor-origin validate-data")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
