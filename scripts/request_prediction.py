#!/usr/bin/env python3
"""Send one sample from an expression CSV to a running prediction service.

Research and education only. Not medical advice and not a diagnostic tool.

The samples in data/raw/... are the ones the served model was trained on, so the
answer for them demonstrates the API, not accuracy. Accuracy estimates come from
nested cross-validation (reports/results/summary.md).

Usage:
    tumor-origin serve &                    # after `tumor-origin train`
    python scripts/request_prediction.py --sample sample_0 [--top-k 5]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_CSV = Path("data/raw/TCGA-PANCAN-HiSeq-801x20531/data.csv")


def read_sample(path: Path, sample_id: str) -> dict[str, float]:
    with path.open(newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        for row in reader:
            if row[0] == sample_id:
                return {g: float(v) for g, v in zip(header[1:], row[1:], strict=True)}
    raise SystemExit(f"sample {sample_id!r} not found in {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--sample", default="sample_0")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    body = {
        "samples": [{"sample_id": args.sample, "expression": read_sample(args.csv, args.sample)}],
        "top_k": args.top_k,
    }
    request = urllib.request.Request(
        f"{args.url}/predict",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as resp:
            print(json.dumps(json.load(resp), indent=2))
    except urllib.error.HTTPError as err:
        print(f"HTTP {err.code}: {err.read().decode()}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
