# Prediction service and CLI (step 3)

> **Research and education only.** This software is not medical advice and is not a
> diagnostic tool. Do not use it to make clinical decisions. Every API response and the
> OpenAPI page repeat this, and every response carries the header
> `X-Research-Use-Only: true`.

## What the model is, and is not

* The served model is the pre-specified primary model, L2-regularised multinomial
  logistic regression (`tumor_origin.models.PRIMARY_MODEL`), in the same leakage-safe
  pipeline used for evaluation:
  `VarianceThreshold -> SelectKBest(ANOVA F, k) -> StandardScaler -> LogisticRegression`.
* `tumor-origin train` tunes `k` and the penalty with stratified 3-fold CV on **all**
  801 labeled samples, then refits on all of them (one outer fold of the nested CV, with
  every sample as the training split). The final model has no held-out data of its own:
  its expected performance is the nested-CV estimate in
  [`reports/results/summary.md`](../reports/results/summary.md).
* It knows five tumor types only (BRCA, COAD, KIRC, LUAD, PRAD). It cannot answer
  "none of these", and it was trained on one preprocessing of TCGA data. Probabilities
  for samples from other cohorts, platforms or normalisations are not validated.
* Gene identifiers are the anonymised column names of the UCI extract (`gene_0` ...
  `gene_20530`). They are not gene symbols, so the API makes no biological claim about
  any gene.

## Train, then serve

```bash
python scripts/download_data.py      # once; checksum-verified
tumor-origin train                   # ~15 s on 4 cores with --n-jobs 4
tumor-origin models list
tumor-origin serve                   # http://127.0.0.1:8000/docs
python scripts/request_prediction.py --sample sample_1 --top-k 5   # in another shell
```

`tumor-origin train` writes two files and logs a `train_logreg` run to the SQLite
tracker (parameters, inner-CV log loss, both files as artifacts):

| File | Contents |
|---|---|
| `models/logreg.joblib` | fitted pipeline, per-gene training min/max, training mean in model space |
| `models/logreg.json` | metadata: classes, gene order, tuned parameters, data SHA-256s, library versions, the `.joblib` file's SHA-256, tracker run id |

`models/` is git-ignored: model files are never committed. Rerunning `tumor-origin
train` with the same data and seed reproduces the same model; on the build machine two
separate runs wrote byte-identical `.joblib` files (same SHA-256). Identical bytes across
different library versions or platforms are not guaranteed.

The service refuses to start if a `.joblib` file's SHA-256 does not match its metadata,
and it refuses files written in another bundle format. joblib files are pickles, which can
run code when loaded: only load model files you trained yourself.

The service loads every model in `TUMOR_ORIGIN_MODEL_DIR` (default `models/`) at start-up.
`tumor-origin serve --model-dir DIR` sets it for you; `uvicorn tumor_origin.api:app` also
works.

## Endpoints

| Method and path | Returns |
|---|---|
| `GET /health` | `status` (`ok` or `no_model`), loaded models, default model, disclaimer |
| `GET /models` | metadata for each loaded model (no gene list) |
| `GET /models/{name}/genes` | the gene order that `values` must follow |
| `POST /predict?model=logreg` | per-class probabilities, predicted class, top genes, warnings |
| `GET /docs`, `GET /openapi.json` | interactive docs and schema, both with the disclaimer |

### `POST /predict`

```json
{
  "samples": [
    {"sample_id": "my-sample", "expression": {"gene_0": 0.0, "gene_1": 2.01, "...": 0.0}}
  ],
  "top_k": 10
}
```

Each sample gives **exactly one** of:

* `expression`: `{gene: value}` for every one of the model's 20,531 genes, in any order;
* `values`: a list of 20,531 numbers in the order of `GET /models/{name}/genes`.

Up to 32 samples per request. `top_k` is 0 to 50 (default 10).

Validation (all return HTTP 422 with the failing location, never echoing the input back):

* missing or unexpected gene names (the message names the first few), or the wrong count
  of `values`;
* `NaN`, `Infinity` or `-Infinity` (Python's JSON parser accepts these literals, so the
  schema rejects them explicitly), `null`, or non-numeric values;
* both or neither of `expression` and `values`, unknown fields, an empty or oversized
  batch, `top_k` out of range.

Other errors: 404 for a model that is not loaded, 503 when no model is loaded.

### Response

```json
{
  "disclaimer": "Research and education only. ...",
  "model": {"name": "logreg", "version": "29a579ca91ef", "n_genes": 20531,
            "n_selected_genes": 500, "explainable": true, "...": "..."},
  "predictions": [
    {
      "sample_id": "my-sample",
      "predicted_class": "LUAD",
      "probabilities": {"BRCA": 0.00002, "COAD": 0.000002, "KIRC": 0.0000009,
                        "LUAD": 0.99997, "PRAD": 0.000001},
      "top_genes": [{"gene": "gene_15899", "contribution": 0.297, "value": 12.70}],
      "n_genes_outside_training_range": 0,
      "warnings": []
    }
  ],
  "explanation_method": "exact linear attribution (coefficient x centred, standardised expression)",
  "gene_name_note": "Gene identifiers are the anonymised column names ..."
}
```

The numbers above are rounded from a real response of the model trained by `tumor-origin
train` (version `29a579ca91ef`) for `sample_1`, whose label is LUAD. That sample was in
the training data, so this shows the response format, not accuracy.

**Top genes.** For a linear model the class score (logit) splits exactly into one term
per selected gene: `contribution = w[class, gene] * (z - mean_z)`, where `z` is the
sample's standardised expression and `mean_z` the training mean. The contributions plus a
per-class baseline add up to the logit (tested), and they equal what
`shap.LinearExplainer` returns for the same model and background (tested against the
evaluation code in `tumor_origin.explain`). `top_genes` lists the largest by absolute
value for the predicted class; positive values push towards it. They explain this model's
arithmetic, not biology. Non-linear models return no top genes.

**Warnings.** `n_genes_outside_training_range` counts genes whose value is below the
training minimum or above the training maximum; any such gene adds a warning that the
prediction may be unreliable.

**Batch independence.** Each sample is predicted on its own: nothing is fitted or
normalised across a batch, so the answer for a sample does not depend on what it is sent
with (tested).

## CLI reference

| Command | Purpose |
|---|---|
| `tumor-origin train [--model logreg] [--model-dir models] [--n-jobs N]` | fit and save the final model |
| `tumor-origin models list [--model-dir models]` | saved models, versions and tuned parameters |
| `tumor-origin predict --input data.csv [--output preds.csv] [--top-k 5]` | batch prediction from a CSV in the UCI layout (first column = sample id); columns may be in any order |
| `tumor-origin serve [--host 127.0.0.1] [--port 8000] [--model-dir models]` | start the API |

Exit codes: 0 success, 1 validation or model error, 2 missing input files.

## Tests

* `tests/test_api.py`: every endpoint with FastAPI's `TestClient`, all 422/404/503 paths,
  NaN/Infinity handling, and the OpenAPI contract (disclaimer, paths, required fields).
* `tests/test_serving.py`: training metadata, save/load round trip, tamper detection,
  input alignment, batch independence, out-of-range warnings, and the explanation
  identities above. It also has a leakage guard for the final model: while tuning, every
  preprocessing fit sees only an inner-training split; only the final refit sees all rows.
* `tests/test_cli_serving.py`: `train`, `models list` and `predict`, including tracker
  logging and error exit codes.
* `tests/test_real_data.py`: trains on the real files and calls `/predict` (skipped when
  the data are not downloaded, as in CI).

All models in these tests, apart from the real-data check, are TEST-ONLY models fitted on
random numbers generated at test time (`tests/synthetic.py`). They never produce reported
results.
