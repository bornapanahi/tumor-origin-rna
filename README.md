# Tumor Origin from RNA

A calibrated, explainable classifier that predicts tumor type from TCGA RNA-Seq gene
expression, built as a reproducible, tested Python package.

> **Research and education only.** This project is not medical advice and is not a
> diagnostic tool. Do not use it to make clinical decisions.

## Status

Step 1 of 4 (package skeleton). What exists today:

| Component | Module | State |
|---|---|---|
| Typed config (TOML) | `tumor_origin.config` | done |
| Fixed-seed utilities | `tumor_origin.seed` | done |
| Data loader with shape / label / value checks | `tumor_origin.data` | done, verified on the real data |
| SQLite experiment tracker (runs, params, metrics, artifacts) | `tumor_origin.tracker` | done |
| CLI (`info`, `validate-data`, `runs list/show`) | `tumor_origin.cli` | skeleton |
| Nested CV models, calibration, decision curves, SHAP | | step 2 |
| FastAPI `/predict` service | | step 3 |
| Report | | step 4 |

No model results exist yet. None will be reported until the code produces them on the
real dataset.

## Data

The primary dataset is the TCGA PANCAN HiSeq extract distributed as UCI Machine Learning
Repository dataset 401, ["gene expression cancer RNA-Seq"](https://archive.ics.uci.edu/dataset/401)
(originally Synapse `syn4301332`, from the TCGA Pan-Cancer Analysis Project,
Weinstein et al., *Nat Genet* 2013, [doi:10.1038/ng.2764](https://doi.org/10.1038/ng.2764)).
The loader expects 801 samples x 20,531 genes and five tumor types: BRCA, COAD, KIRC,
LUAD, PRAD.

Raw data are **not** stored in this repository. UCI distributes the dataset under
CC BY 4.0. Because UCI is not reachable from the build environment, the download
script fetches a GitHub copy pinned to one commit and checks every file's SHA-256;
full provenance, checksums and what is still unverified are in
[DATA_SOURCES.md](DATA_SOURCES.md).

```bash
python scripts/download_data.py   # ~73 MB download, checksum-verified
tumor-origin validate-data        # shape, labels, class counts, checksums
```

## Install and use

Requires Python 3.12+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

tumor-origin info                 # version and disclaimer
tumor-origin validate-data        # load + check data/raw/... against configs/default.toml
tumor-origin runs list            # tracked experiments (runs/experiments.db)
tumor-origin runs show <run_id>
```

## Development

```bash
pytest                 # unit tests (+ a real-data check, skipped if data not downloaded)
ruff check . && ruff format --check .
mypy                   # strict type checking of src/tumor_origin
```

Tests use tiny random CSV fixtures generated at test time to exercise parsing and
validation. They are labeled test-only, are never committed, and are never used for any
result.

## Reproducibility

* All randomness flows from `seed` in `configs/default.toml` via `tumor_origin.seed`.
* The data loader records SHA-256 hashes of both input files.
* Each tracked run stores its seed, git commit, Python version and platform.
* Scaling and feature selection will be fit inside cross-validation folds only (no
  leakage); the loader deliberately does no preprocessing.

## License

Not yet chosen; pending confirmation of the dataset's terms of use.
