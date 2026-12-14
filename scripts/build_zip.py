"""Build a shareable project zip: code, docs, tests, report and charts.

Usage:
    python scripts/build_zip.py                # -> dist/tumor-origin-rna-<version>.zip
    python scripts/build_zip.py --output my.zip

Only git-tracked files are included, so raw data, trained models, the experiment
database and out-of-fold outputs (all git-ignored) are never bundled. An explicit
exclusion list in ``tumor_origin.bundle`` double-checks this. Run it from a clean
checkout so the zip matches a commit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tumor_origin.bundle import BundleError, build_zip

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, help="zip path (default: dist/<name>.zip)")
    args = parser.parse_args()
    try:
        path, files = build_zip(REPO, args.output)
    except BundleError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    size_mb = path.stat().st_size / 1e6
    print(f"wrote {path} ({len(files)} files, {size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
