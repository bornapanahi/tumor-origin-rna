"""Leakage guards: preprocessing must only ever be fitted on training rows."""

from __future__ import annotations

from typing import Any, Self

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

import tumor_origin.evaluation as evaluation
from tumor_origin.evaluation import nested_cv
from tumor_origin.models import build_pipeline

from .synthetic import make_xy

FIT_LOG: list[set[float]] = []


class FitSpy(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Identity transformer that records a fingerprint of every row it is fitted on."""

    def fit(self, X: Any, y: Any = None) -> Self:
        FIT_LOG.append({round(float(v), 10) for v in np.asarray(X)[:, 0]})
        return self

    def transform(self, X: Any) -> Any:
        return X


def _spy_pipeline(classifier: Any, k: int = 500) -> Pipeline:
    pipe = build_pipeline(classifier, k)
    return Pipeline([("spy", FitSpy()), *pipe.steps])


def test_preprocessing_never_fitted_on_outer_test_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every fit made while tuning/refitting fold f uses only fold f's training rows."""
    X, y = make_xy(n_per_class=12, n_genes=40, seed=1)
    FIT_LOG.clear()
    boundaries: list[int] = []
    monkeypatch.setattr(evaluation, "build_pipeline", _spy_pipeline)
    res = nested_cv(
        X,
        y,
        "logreg",
        seed=3,
        outer_folds=3,
        inner_folds=2,
        k_grid=(5, 10),
        progress=lambda _msg: boundaries.append(len(FIT_LOG)),
    )
    first_col = X.iloc[:, 0].round(10).to_numpy()
    assert len(set(first_col.tolist())) == len(first_col), "fingerprints must be unique"
    starts = [0, *boundaries[:-1]]
    for fold, lo, hi in zip(res.folds, starts, boundaries, strict=True):
        train_keys = set(first_col[fold.train_idx].tolist())
        test_keys = set(first_col[fold.test_idx].tolist())
        fits = FIT_LOG[lo:hi]
        # inner fits (one per inner split and grid point) plus the final refit
        assert len(fits) == 2 * 5 * 2 + 1  # k values x alpha values x inner splits + refit
        for rows in fits:
            assert rows <= train_keys
            assert not rows & test_keys
        assert fits[-1] == train_keys, "final refit should use the whole outer training split"


def test_outer_folds_partition_samples_and_each_sample_predicted_once() -> None:
    X, y = make_xy(n_per_class=10, n_genes=30, seed=2)
    res = nested_cv(X, y, "logreg", seed=0, outer_folds=4, inner_folds=2, k_grid=(5,))
    test_idx = np.concatenate([f.test_idx for f in res.folds])
    assert sorted(test_idx.tolist()) == list(range(len(y)))
    for f in res.folds:
        assert not set(f.train_idx) & set(f.test_idx)
    assert np.allclose(res.proba.sum(axis=1), 1.0)


def _noise(seed: int) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    n, p = 120, 3000
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"gene_{j}" for j in range(p)])
    y = pd.Series(rng.permutation(np.repeat(["A", "B"], n // 2)), name="Class")
    return X, y


def test_pure_noise_gives_chance_auroc_with_in_fold_selection() -> None:
    X, y = _noise(0)
    res = nested_cv(X, y, "logreg", seed=0, outer_folds=5, inner_folds=3, k_grid=(20,))
    auc = roc_auc_score((res.y_true == 1).astype(int), res.proba[:, 1])
    assert auc < 0.7, f"AUROC {auc:.2f} on pure noise suggests leakage"


def test_leaky_selection_would_be_detected() -> None:
    """Positive control: selecting genes on all samples first inflates AUROC on noise."""
    X, y = _noise(0)
    y_int = (y == "B").astype(int).to_numpy()
    X_leaky = SelectKBest(f_classif, k=20).fit_transform(X.to_numpy(), y_int)
    proba = cross_val_predict(
        LogisticRegression(max_iter=2000),
        X_leaky,
        y_int,
        cv=StratifiedKFold(5, shuffle=True, random_state=0),
        method="predict_proba",
    )
    assert roc_auc_score(y_int, proba[:, 1]) > 0.8


def test_nested_cv_is_deterministic_for_a_fixed_seed() -> None:
    X, y = make_xy(n_per_class=10, n_genes=30, seed=5)
    a = nested_cv(X, y, "random_forest", seed=7, outer_folds=3, inner_folds=2, k_grid=(5,))
    b = nested_cv(X, y, "random_forest", seed=7, outer_folds=3, inner_folds=2, k_grid=(5,))
    np.testing.assert_array_equal(a.proba, b.proba)
