# Tumor Origin from RNA

A calibrated, explainable classifier that predicts tumor type from TCGA RNA-Seq gene
expression, built as a reproducible, tested Python package.

> **Research and education only.** This project is not medical advice and is not a
> diagnostic tool. Do not use it to make clinical decisions.

## Status

Step 3 of 4 (prediction service, CLI and tests).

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
| Final model: train, save, hash-checked load, predict | `tumor_origin.serving` | done |
| FastAPI `/predict`, `/health`, `/models` | `tumor_origin.api` | done |
| CLI (`info`, `validate-data`, `runs`, `evaluate`, `train`, `models`, `predict`, `serve`) | `tumor_origin.cli` | done |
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

## Prediction API

> **Research and education only.** Not medical advice and not a diagnostic tool. The API
> repeats this in every response, in its OpenAPI docs, and in an
> `X-Research-Use-Only: true` header.

Model files are not in the repository. Train the primary model (logistic regression) on
the downloaded data, then start the service:

```bash
tumor-origin train --n-jobs 4     # ~15 s; writes models/logreg.joblib + models/logreg.json
tumor-origin serve                # API docs at http://127.0.0.1:8000/docs
python scripts/request_prediction.py --sample sample_1   # in a second shell
```

`POST /predict` takes up to 32 samples, each with all 20,531 gene values (as a
`{gene: value}` map in any order, or a list in the model's gene order), and returns
per-class probabilities for BRCA, COAD, KIRC, LUAD and PRAD, the genes that contributed
most to the predicted class, and a warning when values fall outside the training range.
Wrong or missing genes, wrong counts and NaN/Infinity are rejected with HTTP 422.

For batch prediction without the server:

```bash
tumor-origin predict --input my_samples.csv --output predictions.csv
```

The served model is refit on all 801 samples, so it has no held-out data of its own; its
expected performance is the nested-CV estimate above. Gene names are anonymised
(`gene_N`), so the top genes are model explanations, not biological findings. Full
details: [docs/API.md](docs/API.md).

## Development

```bash
pytest                 # unit tests (+ real-data checks, skipped if data not downloaded)
pytest --cov=tumor_origin --cov-report=term-missing   # CI requires >= 90% coverage
ruff check . && ruff format --check .
mypy                   # strict type checking of src/tumor_origin
```

Tests use tiny random data generated at test time (`tests/conftest.py`,
`tests/synthetic.py`) to exercise parsing, validation and modelling code. They are
labeled test-only, are never committed, and are never used for any result.

`tests/test_leakage.py` holds the leakage guards: a spy step proves preprocessing is
only ever fitted on outer-training rows, pure-noise data must score at chance, and a
positive control shows that selecting genes before splitting would be caught.
`tests/test_serving.py` adds the same spy check for the final model's tuning, and checks
that a served prediction does not depend on the other samples in its batch.

`tests/test_api.py` covers every endpoint with FastAPI's `TestClient`, including all
validation errors and the OpenAPI schema. API and CLI tests use TEST-ONLY models trained
on the synthetic data above.

## Reproducibility

* All randomness flows from `seed` in `configs/default.toml` via `tumor_origin.seed`.
* The data loader records SHA-256 hashes of both input files.
* Each tracked run stores its seed, git commit, Python version and platform.
* Scaling and feature selection are fitted inside cross-validation folds only (no
  leakage); the loader deliberately does no preprocessing.
* Out-of-fold predictions are written to `outputs/` and model runs to the tracker; neither
  is committed. Trained model files are never committed (`models/` is git-ignored).
* `tumor-origin train` with the same data and seed rebuilt a byte-identical model file in
  two separate runs; each model's metadata records the data hashes, tuned parameters,
  library versions and the model file's SHA-256, which is checked before loading.

## License

Not yet chosen; pending confirmation of the dataset's terms of use.
