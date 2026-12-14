# Tumor Origin from RNA

A calibrated, explainable classifier that predicts tumor type from TCGA RNA-Seq gene
expression, built as a reproducible, tested Python package.

> **Research and education only.** This project is not medical advice and is not a
> diagnostic tool. Do not use it to make clinical decisions.

## Status

Step 2 of 4 (models and evaluation).

| Component | Module | State |
|---|---|---|
| Typed config (TOML) | `tumor_origin.config` | done |
| Fixed-seed utilities | `tumor_origin.seed` | done |
| Data loader with shape / label / value checks | `tumor_origin.data` | done, verified on the real data |
| SQLite experiment tracker (runs, params, metrics, artifacts) | `tumor_origin.tracker` | done |
| Five models in leakage-safe pipelines | `tumor_origin.models` | done |
| Nested CV, bootstrap CIs, calibration, decision curves | `tumor_origin.evaluation` | done |
| SHAP + permutation importance with stability checks | `tumor_origin.explain` | done |
| Charts | `tumor_origin.plots` -> `reports/figures/` | done |
| CLI (`info`, `validate-data`, `runs`, `evaluate`) | `tumor_origin.cli` | done |
| FastAPI `/predict` service | | step 3 |
| Report | | step 4 |

## Results

All numbers are produced by `tumor-origin evaluate` and written to
[`reports/results/summary.md`](reports/results/summary.md); charts are in
[`reports/figures/`](reports/figures/). How they are computed, what was pre-specified,
and the known limitations are in [`docs/EVALUATION.md`](docs/EVALUATION.md).

Headline (out-of-fold, 5x3 nested CV, 95% bootstrap intervals):

| Model | Log loss | Brier | Macro AUROC | Errors |
|---|---|---|---|---|
| Logistic regression (L2) | 0.0035 [0.0009, 0.0077] | 0.0019 [0.0002, 0.0050] | 1.0000 | 1 / 801 |
| SVM (RBF, Platt) | 0.0195 [0.0120, 0.0324] | 0.0046 [0.0007, 0.0107] | 1.0000 | 2 / 801 |
| Random forest | 0.0357 [0.0278, 0.0448] | 0.0115 [0.0071, 0.0166] | 1.0000 | 5 / 801 |
| Gradient boosting (hist) | 0.0227 [0.0024, 0.0601] | 0.0064 [0.0014, 0.0139] | 0.9998 | 4 / 801 |
| Neural net (MLP, 64) | 0.0035 [0.0009, 0.0073] | 0.0018 [0.0001, 0.0044] | 1.0000 | 1 / 801 |
| Logistic regression, no class weights (ablation) | 0.0039 [0.0007, 0.0093] | 0.0022 [0.0001, 0.0060] | 1.0000 | 1 / 801 |

What these numbers do and do not say:

* The five tumor types are almost perfectly separable from expression. Every model makes
  between 1 and 5 errors out of 801, so accuracy cannot tell the models apart. Near-ceiling
  accuracy matches prior work on this dataset and is **not** a new finding.
* The probabilities differ more than the labels do. Logistic regression and the MLP have
  clearly lower log loss than the random forest and the SVM (the 95% intervals do not
  overlap), so their probabilities are sharper while staying correct.
* Each tumor type comes from its own TCGA project, there is no external cohort, and the
  intervals ignore model-refit variability. Treat the numbers as an upper bound on what
  this pipeline would do on new data.
* With labels shuffled, the same pipeline scores macro AUROC 0.477 (chance is 0.5),
  evidence that gene selection and scaling do not leak labels.
* Class weights made no material difference (the unweighted ablation row); COAD, the
  smallest class (78 samples), was recalled by every model at 0.987 or higher.
* Top genes per class are stable only in part: fold-to-fold Jaccard overlap of the top-20
  SHAP genes is 0.42, likely because many correlated genes carry overlapping signal
  (shuffling any single gene barely changes the loss). Gene names in this extract are anonymised, so no biological check is claimed.

![Log loss with 95% CIs](reports/figures/log_loss_ci.png)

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
tumor-origin evaluate --n-jobs 4  # nested CV for all models, charts, SHAP (~10 min on 4 cores)
tumor-origin runs list            # tracked experiments (runs/experiments.db)
tumor-origin runs show <run_id>
```

## Development

```bash
pytest                 # unit tests (+ a real-data check, skipped if data not downloaded)
ruff check . && ruff format --check .
mypy                   # strict type checking of src/tumor_origin
```

Tests use tiny random data generated at test time (`tests/conftest.py`,
`tests/synthetic.py`) to exercise parsing, validation and modelling code. They are
labeled test-only, are never committed, and are never used for any result.

`tests/test_leakage.py` holds the leakage guards: a spy step proves preprocessing is
only ever fitted on outer-training rows, pure-noise data must score at chance, and a
positive control shows that selecting genes before splitting would be caught.

## Reproducibility

* All randomness flows from `seed` in `configs/default.toml` via `tumor_origin.seed`.
* The data loader records SHA-256 hashes of both input files.
* Each tracked run stores its seed, git commit, Python version and platform.
* Scaling and feature selection are fitted inside cross-validation folds only (no
  leakage); the loader deliberately does no preprocessing.
* Out-of-fold predictions are written to `outputs/` and model runs to the tracker; neither
  is committed. Trained model files are never committed.

## License

Not yet chosen; pending confirmation of the dataset's terms of use.
