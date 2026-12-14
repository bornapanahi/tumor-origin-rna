"""Final-model training, persistence, input alignment and prediction.

All models here are TEST-ONLY: fitted on the synthetic generator in tests/synthetic.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

import tumor_origin.serving as serving
from tumor_origin.data import Dataset
from tumor_origin.explain import linear_contributions, linear_shap
from tumor_origin.models import build_pipeline
from tumor_origin.serving import (
    BundleError,
    InputValidationError,
    ModelBundle,
    Prediction,
    align_frame,
    align_mapping,
    available_models,
    bundle_paths,
    check_values,
    load_all,
    load_bundle,
    predict,
    read_metadata,
    save_bundle,
    train_final_model,
)

from .conftest import TEST_K_GRID
from .synthetic import make_dataset

# ----- training ----------------------------------------------------------------------


def test_metadata_describes_the_training_run(
    test_only_bundle: ModelBundle, test_only_dataset: Dataset
) -> None:
    meta = test_only_bundle.metadata
    assert meta.model == "logreg"
    assert meta.classes == ["BRCA", "COAD", "KIRC", "LUAD", "PRAD"]
    assert meta.gene_names == list(test_only_dataset.X.columns)
    assert meta.n_selected_genes in TEST_K_GRID
    assert meta.best_params["select__k"] == meta.n_selected_genes
    assert meta.n_train == test_only_dataset.n_samples
    assert meta.class_counts == test_only_dataset.class_counts()
    assert meta.data_expression_sha256 == test_only_dataset.expression_sha256
    assert meta.explainable
    assert meta.inner_cv_log_loss >= 0
    assert "gene_names" not in meta.summary()
    assert meta.summary()["n_genes"] == 40
    # the arrays used for range checks and explanations
    X = test_only_dataset.X.to_numpy()
    np.testing.assert_array_equal(test_only_bundle.feature_min, X.min(axis=0))
    np.testing.assert_array_equal(test_only_bundle.feature_max, X.max(axis=0))
    assert test_only_bundle.background_mean is not None
    assert test_only_bundle.background_mean.shape == (meta.n_selected_genes,)


def test_non_linear_model_is_marked_not_explainable() -> None:
    ds = make_dataset(n_per_class=8, n_genes=20, seed=4)
    bundle = train_final_model(ds, "random_forest", seed=0, inner_folds=2, k_grid=(5,))
    assert not bundle.metadata.explainable
    assert bundle.background_mean is None
    out = predict(bundle, ds.X.to_numpy()[:2], top_k=5)
    assert all(p.top_genes == [] for p in out)


def test_training_is_deterministic_for_a_fixed_seed(test_only_dataset: Dataset) -> None:
    a = train_final_model(test_only_dataset, "logreg", seed=3, k_grid=TEST_K_GRID)
    b = train_final_model(test_only_dataset, "logreg", seed=3, k_grid=TEST_K_GRID)
    X = test_only_dataset.X.to_numpy()
    np.testing.assert_array_equal(a.pipeline.predict_proba(X), b.pipeline.predict_proba(X))
    assert a.metadata.best_params == b.metadata.best_params


FIT_LOG: list[set[float]] = []


class FitSpy(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Identity step that records which rows (by a unique fingerprint) it is fitted on."""

    def fit(self, X: Any, y: Any = None) -> Self:
        FIT_LOG.append({round(float(v), 10) for v in np.asarray(X)[:, 0]})
        return self

    def transform(self, X: Any) -> Any:
        return X


def _spy_pipeline(classifier: Any, k: int = 500) -> Pipeline:
    return Pipeline([("spy", FitSpy()), *build_pipeline(classifier, k).steps])


def test_final_model_tuning_fits_preprocessing_on_inner_training_rows_only(
    monkeypatch: pytest.MonkeyPatch, test_only_dataset: Dataset
) -> None:
    """Leakage guard for the final model: while tuning, every fit of the preprocessing
    steps sees only an inner-training split (never all rows); only the final refit,
    after tuning, uses every sample."""
    FIT_LOG.clear()
    monkeypatch.setattr(serving, "build_pipeline", _spy_pipeline)
    train_final_model(test_only_dataset, "logreg", seed=3, inner_folds=3, k_grid=TEST_K_GRID)
    all_rows = {round(float(v), 10) for v in test_only_dataset.X.iloc[:, 0]}
    assert len(all_rows) == test_only_dataset.n_samples, "fingerprints must be unique"
    n_grid = len(TEST_K_GRID) * 5  # k values x alpha values
    assert len(FIT_LOG) == n_grid * 3 + 1
    for rows in FIT_LOG[:-1]:
        assert rows < all_rows
        assert len(rows) < len(all_rows)
    assert FIT_LOG[-1] == all_rows


# ----- persistence -------------------------------------------------------------------


def test_save_and_load_round_trip(
    tmp_path: Path, test_only_bundle: ModelBundle, test_only_dataset: Dataset
) -> None:
    saved = save_bundle(test_only_bundle, tmp_path, tracker_run_id="run123")
    blob, meta_path = bundle_paths(tmp_path, "logreg")
    assert blob.is_file() and meta_path.is_file()
    assert saved.metadata.bundle_sha256 is not None
    assert saved.version == saved.metadata.bundle_sha256[:12]
    assert not list(tmp_path.glob("*.tmp")), "temporary files must be renamed away"

    raw = json.loads(meta_path.read_text())
    assert raw["tracker_run_id"] == "run123"
    assert raw["disclaimer"].startswith("Research and education only")

    loaded = load_bundle(tmp_path, "logreg")
    assert loaded.metadata == saved.metadata
    X = test_only_dataset.X.to_numpy()
    np.testing.assert_array_equal(
        loaded.pipeline.predict_proba(X), test_only_bundle.pipeline.predict_proba(X)
    )
    assert available_models(tmp_path) == ["logreg"]
    assert list(load_all(tmp_path)) == ["logreg"]


def test_saving_twice_gives_identical_files(tmp_path: Path, test_only_bundle: ModelBundle) -> None:
    a = save_bundle(test_only_bundle, tmp_path / "a")
    b = save_bundle(test_only_bundle, tmp_path / "b")
    assert a.metadata.bundle_sha256 == b.metadata.bundle_sha256


def test_tampered_model_file_is_refused(tmp_path: Path, test_only_bundle: ModelBundle) -> None:
    save_bundle(test_only_bundle, tmp_path)
    blob, _ = bundle_paths(tmp_path, "logreg")
    blob.write_bytes(blob.read_bytes() + b"x")
    with pytest.raises(BundleError, match="does not match"):
        load_bundle(tmp_path, "logreg")


def test_missing_or_invalid_files_raise_bundle_error(
    tmp_path: Path, test_only_bundle: ModelBundle
) -> None:
    with pytest.raises(BundleError, match="not found"):
        load_bundle(tmp_path, "logreg")
    save_bundle(test_only_bundle, tmp_path)
    blob, meta_path = bundle_paths(tmp_path, "logreg")

    raw = json.loads(meta_path.read_text())
    raw["format_version"] = 999
    meta_path.write_text(json.dumps(raw))
    with pytest.raises(BundleError, match="format 999"):
        read_metadata(meta_path)

    meta_path.write_text("{not json")
    with pytest.raises(BundleError, match="invalid model metadata"):
        load_bundle(tmp_path, "logreg")

    save_bundle(test_only_bundle, tmp_path)
    blob.unlink()
    assert available_models(tmp_path) == []
    with pytest.raises(BundleError, match="model file not found"):
        load_bundle(tmp_path, "logreg")


def test_available_models_of_missing_directory_is_empty(tmp_path: Path) -> None:
    assert available_models(tmp_path / "nope") == []


# ----- input alignment ---------------------------------------------------------------


def test_mapping_is_reordered_to_model_gene_order(
    test_only_bundle: ModelBundle, test_only_dataset: Dataset
) -> None:
    row = test_only_dataset.X.iloc[0]
    shuffled = dict(reversed(list(row.items())))
    np.testing.assert_array_equal(align_mapping(test_only_bundle, shuffled), row.to_numpy())


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda d: d.pop("gene_3"), "1 missing: gene_3"),
        (lambda d: d.update({"gene_999": 1.0}), "1 unexpected: gene_999"),
        (lambda d: d.update({"gene_7": float("nan")}), "non-finite.*gene_7"),
        (lambda d: d.update({"gene_8": float("inf")}), "non-finite.*gene_8"),
    ],
)
def test_bad_mappings_are_rejected(
    test_only_bundle: ModelBundle, test_only_dataset: Dataset, edit: Any, message: str
) -> None:
    sample = {str(k): float(v) for k, v in test_only_dataset.X.iloc[0].items()}
    edit(sample)
    with pytest.raises(InputValidationError, match=message):
        align_mapping(test_only_bundle, sample)


def test_values_must_have_the_model_length(test_only_bundle: ModelBundle) -> None:
    with pytest.raises(InputValidationError, match="expected 40 values"):
        check_values(test_only_bundle, [1.0] * 39)
    with pytest.raises(InputValidationError, match="non-finite"):
        check_values(test_only_bundle, [1.0] * 39 + [float("nan")])


def test_frame_columns_are_reordered(
    test_only_bundle: ModelBundle, test_only_dataset: Dataset
) -> None:
    X = test_only_dataset.X
    shuffled = X[list(reversed(X.columns))]
    np.testing.assert_array_equal(align_frame(test_only_bundle, shuffled), X.to_numpy())


def test_bad_frames_are_rejected(test_only_bundle: ModelBundle, test_only_dataset: Dataset) -> None:
    X = test_only_dataset.X.head(3)
    with pytest.raises(InputValidationError, match="1 missing"):
        align_frame(test_only_bundle, X.drop(columns=["gene_0"]))
    with pytest.raises(InputValidationError, match="duplicate"):
        align_frame(test_only_bundle, pd.concat([X, X[["gene_0"]]], axis=1))
    text = X.astype(object)
    text["gene_1"] = "high"
    with pytest.raises(InputValidationError, match="non-numeric"):
        align_frame(test_only_bundle, text)
    holes = X.copy()
    holes.iloc[0, 0] = np.nan
    with pytest.raises(InputValidationError, match="non-finite"):
        align_frame(test_only_bundle, holes)


# ----- prediction --------------------------------------------------------------------


def test_predictions_are_probabilities_with_top_genes(
    test_only_bundle: ModelBundle, test_only_dataset: Dataset
) -> None:
    out = predict(test_only_bundle, test_only_dataset.X.to_numpy()[:5], top_k=3)
    for p in out:
        assert set(p.probabilities) == set(test_only_bundle.classes)
        assert sum(p.probabilities.values()) == pytest.approx(1.0)
        assert p.predicted_class == max(p.probabilities, key=lambda c: p.probabilities[c])
        assert len(p.top_genes) == 3
        mags = [abs(g.contribution) for g in p.top_genes]
        assert mags == sorted(mags, reverse=True)
        assert p.n_genes_outside_training_range == 0 and p.warnings == []
    assert predict(test_only_bundle, test_only_dataset.X.to_numpy()[:1], top_k=0)[0].top_genes == []


def test_top_gene_values_echo_the_input(
    test_only_bundle: ModelBundle, test_only_dataset: Dataset
) -> None:
    row = test_only_dataset.X.iloc[[2]]
    (p,) = predict(test_only_bundle, row.to_numpy(), top_k=5)
    for g in p.top_genes:
        assert g.value == row[g.gene].iloc[0]


def _same(a: Prediction, b: Prediction) -> bool:
    """Equal up to floating-point rounding (BLAS may sum in a different order)."""
    return (
        a.predicted_class == b.predicted_class
        and [g.gene for g in a.top_genes] == [g.gene for g in b.top_genes]
        and np.allclose(list(a.probabilities.values()), list(b.probabilities.values()), atol=1e-12)
        and np.allclose(
            [g.contribution for g in a.top_genes], [g.contribution for g in b.top_genes], atol=1e-12
        )
    )


def test_each_sample_is_predicted_independently_of_its_batch(
    test_only_bundle: ModelBundle, test_only_dataset: Dataset
) -> None:
    """Leakage guard at serving time: nothing is fitted on, or normalised across, the
    submitted batch, so one sample's output is the same alone or in any batch."""
    X = test_only_dataset.X.to_numpy()
    batch = predict(test_only_bundle, X[:10], top_k=5)
    for i in (0, 4, 9):
        (alone,) = predict(test_only_bundle, X[i : i + 1], top_k=5)
        assert _same(alone, batch[i])
    # a batch made of very different samples must not shift anyone's output either
    shifted = np.vstack([X[:1], X[1:10] + 50.0])
    assert _same(predict(test_only_bundle, shifted, top_k=5)[0], batch[0])


def test_out_of_range_values_are_flagged(
    test_only_bundle: ModelBundle, test_only_dataset: Dataset
) -> None:
    row = test_only_dataset.X.to_numpy()[:1].copy()
    row[0, :3] = test_only_bundle.feature_max[:3] + 100.0
    (p,) = predict(test_only_bundle, row)
    assert p.n_genes_outside_training_range == 3
    assert "outside the range seen in training" in p.warnings[0]


def test_predict_rejects_bad_arrays(test_only_bundle: ModelBundle) -> None:
    with pytest.raises(InputValidationError, match="expected shape"):
        predict(test_only_bundle, np.zeros((2, 39)))
    bad = np.zeros((1, 40))
    bad[0, 0] = np.nan
    with pytest.raises(InputValidationError, match="non-finite"):
        predict(test_only_bundle, bad)
    with pytest.raises(ValueError, match="top_k"):
        predict(test_only_bundle, np.zeros((1, 40)), top_k=-1)


# ----- explanations ------------------------------------------------------------------


def test_contributions_add_up_to_the_class_logits(
    test_only_bundle: ModelBundle, test_only_dataset: Dataset
) -> None:
    X = test_only_dataset.X.to_numpy()[:6]
    assert test_only_bundle.background_mean is not None
    c = linear_contributions(
        test_only_bundle.pipeline, X, test_only_bundle.background_mean, test_only_bundle.gene_names
    )
    logits = test_only_bundle.pipeline.decision_function(X)
    np.testing.assert_allclose(c.baseline + c.per_gene.sum(axis=1), logits, rtol=1e-9, atol=1e-9)
    assert len(c.genes) == test_only_bundle.metadata.n_selected_genes


def test_contributions_match_shap_linear_explainer(
    test_only_bundle: ModelBundle, test_only_dataset: Dataset
) -> None:
    """Cross-check the per-request formula against the SHAP code used in evaluation."""
    X = test_only_dataset.X.to_numpy()
    assert test_only_bundle.background_mean is not None
    c = linear_contributions(
        test_only_bundle.pipeline, X, test_only_bundle.background_mean, test_only_bundle.gene_names
    )
    reference = linear_shap(test_only_bundle.pipeline, X, X, c.genes, test_only_bundle.classes)
    np.testing.assert_allclose(np.abs(c.per_gene).mean(axis=0), reference.to_numpy(), rtol=1e-6)


def test_contributions_need_a_linear_model(test_only_dataset: Dataset) -> None:
    ds = make_dataset(n_per_class=8, n_genes=20, seed=4)
    rf = train_final_model(ds, "random_forest", seed=0, inner_folds=2, k_grid=(5,))
    with pytest.raises(TypeError, match="not a linear model"):
        linear_contributions(rf.pipeline, ds.X.to_numpy(), np.zeros(5), list(ds.X.columns))
