# Tumor Origin from RNA

[![CI](https://github.com/bornapanahi/tumor-origin-rna/actions/workflows/ci.yml/badge.svg)](https://github.com/bornapanahi/tumor-origin-rna/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![Research use only](https://img.shields.io/badge/use-research%20%26%20education%20only-orange)

A classifier that predicts tumor type from TCGA RNA-Seq gene expression, evaluated for
probability quality and leakage with nested cross-validation, seed repeats, a permutation
null and a leave-one-class-out test, and reported following TRIPOD+AI. Built as a typed,
tested Python package with a CLI, a SQLite experiment tracker and a FastAPI prediction
service.

**Author:** Borna Panahi

> **Research and education only.** This project is not medical advice and is not a
> diagnostic tool. Do not use it to make clinical decisions. It was built and tested on
> one public research dataset and has not been validated on any independent cohort.

**Read the study report:** [`reports/report.pdf`](reports/report.pdf) (or the
self-contained [`reports/report.html`](reports/report.html)).

## At a glance

| | |
|---|---|
| **Input** | Expression of 20,531 genes from one tumor sample |
| **Output** | A probability for each of five TCGA tumor types, plus the genes that drove it |
| **Classes** | Breast (BRCA), colon (COAD), kidney clear cell (KIRC), lung adenocarcinoma (LUAD), prostate (PRAD) |
| **Data** | 801 TCGA samples (UCI dataset 401) |
| **Evaluation** | Nested 5x3 cross-validation, 10 seed repeats, 50-permutation null, leave-one-class-out |
| **Primary model** | L2 logistic regression: log loss 0.0030, 1 error in 801 out-of-fold predictions |
| **Engineering** | Typed package, pytest suite, CLI, SQLite run tracker, FastAPI `/predict` |

<p align="center">
  <img src="reports/figures/prob_dist_logreg.png" width="85%"
       alt="Out-of-fold predicted-probability distributions per class for the logistic regression model">
</p>
<p align="center"><sub>
<b>How confident is the primary model?</b> Each dot is one sample's out-of-fold probability
for a class (log-odds scale; dashed line = 0.5). Samples of that class (coloured) sit far to
the right, all other samples (grey) far to the left, with only a handful near the middle.
</sub></p>

## What and why

Pathology foundation models such as CHIEF ([Nature 2024](https://doi.org/10.1038/s41586-024-07894-z))
and MUSK ([Nature 2025](https://doi.org/10.1038/s41586-024-08378-w)) address tumor origin
from **whole-slide images**; this project is the **molecular counterpart**, asking the same
kind of question from bulk RNA-Seq expression, as a small baseline whose numbers are not
comparable with theirs.

On this dataset the five types are almost perfectly separable, and prior work already
reports near-100% accuracy, so a higher accuracy would not be a contribution. The focus
here is **how well the evaluation holds up**:

* nested cross-validation with gene selection and scaling fitted inside every fold, a
  leakage test that can fail, and a 50-permutation null distribution;
* proper scoring rules (log loss, Brier) with bootstrap intervals, fold SD and the spread
  over 10 seed repeats; calibration and predicted-probability distributions following
  Van Calster et al. ([Lancet Digit Health 2025](https://doi.org/10.1016/j.landig.2025.100916));
  and risk-coverage (abstention) curves;
* a leave-one-class-out test that shows what an unseen tumor type receives;
* SHAP and permutation explanations with fold-to-fold stability checks, including a
  correlation-aware overlap;
* a TRIPOD+AI ([BMJ 2024](https://doi.org/10.1136/bmj-2023-078378)) style report that is
  generated from the results files, so it cannot quote a number the code did not produce.

## Results

All numbers come from `tumor-origin evaluate` and `tumor-origin robustness` and are written
to [`reports/results/summary.md`](reports/results/summary.md) and
[`reports/results/robustness.md`](reports/results/robustness.md). Out-of-fold predictions,
5-fold outer / 3-fold inner nested CV (seed 42) with 95% bootstrap intervals and the
fold-to-fold SD, next to the spread over 10 more seeds:

| Model | Log loss | Fold SD | Log loss over 10 seeds (mean ± SD) | Macro AUROC | Errors |
|---|---|---|---|---|---|
| Logistic regression (L2), primary | 0.0030 [0.0005, 0.0072] | 0.0055 | 0.0042 ± 0.0010 | 1.0000 | 1 / 801 |
| SVM (RBF, Platt) | 0.0172 [0.0105, 0.0290] | 0.0120 | 0.0230 ± 0.0028 | 1.0000 | 1 / 801 |
| Random forest | 0.0361 [0.0280, 0.0453] | 0.0131 | 0.0350 ± 0.0012 | 1.0000 | 5 / 801 |
| Gradient boosting (hist) | 0.0227 [0.0024, 0.0601] | 0.0354 | 0.0177 ± 0.0077 | 0.9998 | 4 / 801 |
| Neural net (MLP, 64) | 0.0035 [0.0009, 0.0073] | 0.0044 | 0.0057 ± 0.0031 | 1.0000 | 1 / 801 |
| Logistic regression, no class weights (ablation) | 0.0034 [0.0005, 0.0087] | 0.0064 | 0.0051 ± 0.0009 | 1.0000 | 1 / 801 |

<table>
  <tr>
    <td width="50%"><img src="reports/figures/log_loss_ci.png" alt="Multiclass log loss with 95% bootstrap intervals for each model"></td>
    <td width="50%"><img src="reports/figures/calibration_ovr.png" alt="One-vs-rest calibration curves for each class and model"></td>
  </tr>
  <tr>
    <td><sub><b>Model comparison.</b> Multiclass log loss (lower is better) with 95% bootstrap
    intervals. Accuracy cannot separate the models; probability quality can.</sub></td>
    <td><sub><b>Calibration.</b> One-vs-rest reliability curves. Almost every prediction is near
    0 or 1, so the middle bins hold only a few samples and the zig-zags are noise, not a
    finding.</sub></td>
  </tr>
  <tr>
    <td><img src="reports/figures/top_genes_shap.png" alt="Top ten genes per class by mean absolute SHAP value"></td>
    <td><img src="reports/figures/closed_set_logreg.png" alt="Leave-one-class-out test: confidence for known and unseen tumor types"></td>
  </tr>
  <tr>
    <td><sub><b>Top genes.</b> The 10 genes with the largest mean |SHAP| per class for the
    primary model. Gene names in this extract are anonymised ids, so no biology is
    claimed.</sub></td>
    <td><sub><b>Unseen tumor types.</b> Leave-one-class-out: train on four types, score the fifth.
    The unseen type (orange) still gets one of the known labels, with confidence spread lower
    than for the known types (grey).</sub></td>
  </tr>
</table>

What these numbers do and do not say:

* Every model makes between 1 and 5 errors out of 801, so accuracy and AUROC cannot tell
  them apart. Near-ceiling accuracy matches prior work and is **not** a new finding.
* The probabilities differ more than the labels do. Over 10 extra seeds, logistic
  regression, its unweighted ablation and the MLP had lower log loss than the SVM,
  gradient boosting and the random forest in every seed; the order inside each group
  changed from seed to seed, so it is not a ranking. The bootstrap intervals are narrower
  than the fold SD and should not be used to rank models.
* Two LUAD samples are misclassified as BRCA again and again: `sample_129` in 46 of 60
  seed x model runs (5 of 6 configurations) and `sample_599` in 37 (all 6). The extract
  has no barcodes or clinical fields, so why cannot be settled here.
* Under 50 label permutations the full pipeline scores macro AUROC 0.497 on
  average (maximum 0.533).
* Leave-one-class-out: an unseen tumor type is always given one of the known labels,
  sometimes with probability above 0.99, but its confidence is lower than for known
  types; a cut-off that keeps 95% of known samples flags 0.957 to
  1.000 of unseen samples for the primary model.
* With abstention, the primary model makes no error on its 99.75% most confident
  samples.
* Top genes are only partly stable across folds (top-20 SHAP Jaccard 0.27, or
  0.46 when correlated genes count as agreeing), and gene names in this extract
  are anonymised, so no biological claim is made.
* There is no external validation cohort, and each tumor type comes from its own TCGA
  project, so part of the signal may be technical. Treat these as optimistic, internal
  estimates.

<details>
<summary><b>More figures</b>: risk-coverage, permutation null, seed spread, decision curves</summary>

<br>

![Risk-coverage curves](reports/figures/risk_coverage.png)
<sub>Risk-coverage: error rate among the samples the model keeps, as it abstains on the least confident ones.</sub>

![Permutation null](reports/figures/permutation_null.png)
<sub>Permutation null: macro AUROC and balanced accuracy of the full pipeline rerun on 50 label-shuffled copies of the data; the real-label scores are far off the right edge.</sub>

![Seed spread](reports/figures/seed_spread.png)
<sub>Seed spread: log loss of every model over 10 extra nested-CV seeds (dots), next to the seed-42 estimate and its bootstrap interval.</sub>

![Decision curves](reports/figures/decision_curves.png)
<sub>Decision curves (net benefit), one-vs-rest.</sub>

</details>

All charts, including confusion matrices and probability distributions for every model,
are in [`reports/figures/`](reports/figures/); the protocol and the pre-specified choices
are in [`docs/EVALUATION.md`](docs/EVALUATION.md).

## Prediction API

> **Research and education only.** Not medical advice and not a diagnostic tool. The API
> repeats this in every response, in its OpenAPI docs, and in an
> `X-Research-Use-Only: true` header.

`tumor-origin serve` starts a FastAPI service with interactive docs at `/docs`:

<p align="center">
  <img src="docs/images/api_docs.png" width="85%" alt="Screenshot of the FastAPI interactive docs page for the prediction service">
</p>

`POST /predict` takes up to 32 samples, each with all 20,531 gene values (a
`{gene: value}` map in any order, or a list in the model's gene order). It returns
per-class probabilities, the genes that contributed most to the predicted class, and a
warning when values fall outside the training range. Wrong or missing genes, wrong
counts and NaN/Infinity are rejected with HTTP 422. Details: [`docs/API.md`](docs/API.md).

Example: the response of a locally running service to
`python scripts/request_prediction.py --sample sample_1 --top-k 3` (model metadata
shortened). `sample_1` is labelled LUAD in the dataset, and it is one of the 801 samples
the served model was trained on, so this shows how the API works, not how accurate it is;
accuracy comes from the nested-CV estimates above.

```json
{
  "disclaimer": "Research and education only. This software is not medical advice and is not a diagnostic tool. Do not use it to make clinical decisions.",
  "model": { "name": "logreg", "label": "Logistic regression (L2)", "n_genes": 20531, "n_selected_genes": 25, "...": "..." },
  "predictions": [
    {
      "sample_id": "sample_1",
      "predicted_class": "LUAD",
      "probabilities": {
        "BRCA": 1.857836718707469e-06,
        "COAD": 1.1479683659130534e-06,
        "KIRC": 1.796959320022157e-07,
        "LUAD": 0.9999948203415805,
        "PRAD": 1.994157402843394e-06
      },
      "top_genes": [
        { "gene": "gene_15895", "contribution": 3.730680193013443, "value": 10.0688320086 },
        { "gene": "gene_15898", "contribution": 3.235409387656871, "value": 13.6092133735 },
        { "gene": "gene_3523", "contribution": 0.9311169619408483, "value": 1.3271699704 }
      ],
      "n_genes_outside_training_range": 0,
      "warnings": []
    }
  ],
  "explanation_method": "exact linear attribution (coefficient x centred, standardised expression)",
  "gene_name_note": "Gene identifiers are the anonymised column names of the UCI extract (gene_0 ... gene_20530). They are not gene symbols, so no biological meaning is claimed."
}
```

## Quickstart

Requires Python 3.12+.

```bash
git clone https://github.com/bornapanahi/tumor-origin-rna.git
cd tumor-origin-rna
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python scripts/download_data.py   # ~73 MB, every file checked against a fixed SHA-256
tumor-origin validate-data        # shape, labels, class counts, checksums
tumor-origin train --n-jobs 4     # ~15 s; writes models/logreg.joblib (git-ignored)
tumor-origin serve                # API docs at http://127.0.0.1:8000/docs
python scripts/request_prediction.py --sample sample_1   # in a second shell
```

## Reproduce everything

```bash
tumor-origin evaluate --n-jobs 4 --models logreg svm random_forest gradient_boosting mlp logreg_unweighted
                                  # nested CV, all models, charts, SHAP (~15 min on 4 cores)
tumor-origin robustness --n-jobs 4  # seed repeats, permutation null, closed set (~2 h, resumable)
tumor-origin report --pdf         # reports/report.html + reports/report.pdf
python scripts/build_zip.py       # dist/tumor-origin-rna-<version>.zip
tumor-origin runs list            # every run in the SQLite tracker (runs/experiments.db)
```

* All randomness flows from `seed` in [`configs/default.toml`](configs/default.toml).
* Each tracked run stores its seed, git commit, Python version and platform; the data
  loader records the SHA-256 of both input files.
* `tumor-origin report` copies every table from `summary.md` and `robustness.md` cell by
  cell and fails if a number quoted in the text is missing from them. PDF output needs a Chromium or Chrome
  binary (found on `PATH`, or pass `--browser` / set `REPORT_BROWSER`).
* `tumor-origin train` with the same data and seed rebuilt a byte-identical model file in
  two separate runs; model metadata records data hashes, tuned parameters, library
  versions and the model file's SHA-256, which is checked before loading.
* `scripts/build_zip.py` packs only git-tracked files and also refuses data, model,
  database and output files by pattern, so the zip never contains raw data or models.

## Command line

| Command | What it does |
|---|---|
| `tumor-origin info` | version and disclaimer |
| `tumor-origin validate-data` | load and check the dataset against `configs/default.toml` |
| `tumor-origin evaluate` | nested CV for all models, charts, explanations, tracking |
| `tumor-origin robustness` | seed repeats, permutation null and closed-set test (after `evaluate`) |
| `tumor-origin report [--pdf]` | build the study report from the evaluation outputs |
| `tumor-origin train` | fit the final model on all samples and save it |
| `tumor-origin models list` | list saved models |
| `tumor-origin predict --input X.csv` | batch predictions without the server |
| `tumor-origin serve` | start the FastAPI service |
| `tumor-origin runs list` / `runs show ID` | inspect the experiment tracker |

## Project layout

<details>
<summary>Show the package layout</summary>

```
src/tumor_origin/
  config.py  seed.py  data.py      typed config, seeds, verified data loader
  tracker.py                       SQLite experiment tracker (runs, params, metrics, artifacts)
  models.py  evaluation.py         leakage-safe pipelines, nested CV, metrics, bootstrap CIs
  explain.py  plots.py             SHAP + permutation importance, stability, charts
  experiment.py                    `evaluate` orchestration -> reports/results, reports/figures
  robustness.py                    seed repeats, permutation null, closed-set test
  serving.py  api.py  cli.py       final model, FastAPI service, command line
  report.py  report_template.html  TRIPOD+AI-style report (HTML/PDF)
  bundle.py                        project zip builder
tests/                             pytest suite (synthetic test-only data; real-data checks skip without data)
reports/                           report.pdf, report.html, figures/, results/
docs/                              EVALUATION.md (protocol), API.md (service)
scripts/                           download_data.py, request_prediction.py, build_zip.py
```

</details>

## Development

```bash
pytest                 # unit tests (+ real-data checks, skipped if data not downloaded)
pytest --cov=tumor_origin --cov-report=term-missing   # CI requires >= 90% coverage
ruff check . && ruff format --check .
mypy                   # strict type checking of src/tumor_origin
```

Tests use tiny random data generated at test time (`tests/conftest.py`,
`tests/synthetic.py`). It is labeled test-only, never committed and never used for any
result. `tests/test_leakage.py` holds the leakage guards: a spy step proves preprocessing
is only ever fitted on outer-training rows, pure-noise data must score at chance, and a
positive control shows that selecting genes before splitting would be caught.
`tests/test_report.py` checks that the report quotes only numbers present in the
results and that the template contains no hard-coded results.

## Data

The dataset is the TCGA PANCAN HiSeq extract distributed as UCI Machine Learning
Repository dataset 401, ["gene expression cancer RNA-Seq"](https://archive.ics.uci.edu/dataset/401)
(Fiorini 2016, [doi:10.24432/C5R88H](https://doi.org/10.24432/C5R88H), CC BY 4.0;
originally Synapse `syn4301332`), from The Cancer Genome Atlas (Weinstein et al.,
*Nat Genet* 2013, [doi:10.1038/ng.2764](https://doi.org/10.1038/ng.2764)). 801 samples x
20,531 genes: BRCA 300, KIRC 146, LUAD 141, PRAD 136, COAD 78.

Raw data are **not** stored in this repository. Because UCI was not reachable from the
build environment, the download script fetches a GitHub copy pinned to one commit and
checks every file's SHA-256. Provenance, checksums and what is still unverified are in
[DATA_SOURCES.md](DATA_SOURCES.md).

## Limitations

* Five easy classes: accuracy is saturated and cannot rank models.
* One dataset, no external validation; tumor type is confounded with TCGA project.
* The label is the TCGA project (a provenance tag), and the input normalisation is not
  documented.
* Gene names are anonymised, so the gene signatures cannot be checked against known
  markers. Recovering symbols from the original Synapse file is the first next step; the
  source was unreachable from the build environment.
* Calibration could be checked only on average: most classes are perfectly separated, so
  slopes are not identifiable and ECE says little.
* Explanations are only partly stable across folds.
* Closed set: the model cannot answer "none of these", and the leave-one-class-out test
  shows unseen types receiving confident known labels.

The full list, with references, is in section 4 of the report.

## Related work

The closest independent project on the same data is
[itn24/cancer-type-classification-rna-seq](https://github.com/itn24/cancer-type-classification-rna-seq),
which also uses nested CV with selection inside folds. This repository is unrelated to
it; the report compares the two.

## Acknowledgements

I thank Masoud Mehrgardi, an electrochemist, analytical chemist and Research Scientist at
Stanford University, for a detailed review of an earlier draft.

## Citation

If you use this project, please cite it using [`CITATION.cff`](CITATION.cff) (GitHub's
"Cite this repository" button reads it), and cite the dataset as described above.

## License

The code is released under the [MIT License](LICENSE).

The dataset is not redistributed here and keeps its own terms: UCI dataset 401 is
CC BY 4.0, so any use of the data, and of the results, report and figures derived from
it, should credit UCI/Fiorini 2016 (doi:10.24432/C5R88H) and TCGA/Weinstein et al. 2013
(doi:10.1038/ng.2764).
