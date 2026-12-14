"""Model zoo: pipeline order, grids, imbalance handling."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone

from tumor_origin.models import (
    MAIN_MODELS,
    MODEL_SPECS,
    PRIMARY_MODEL,
    BalancedMLPClassifier,
    build_pipeline,
    get_spec,
    param_grid,
)

from .synthetic import make_xy


def test_five_main_models_and_primary_is_prespecified() -> None:
    assert len(MAIN_MODELS) == 5
    assert PRIMARY_MODEL == "logreg"
    assert set(MAIN_MODELS) <= set(MODEL_SPECS)


def test_pipeline_fits_preprocessing_before_classifier() -> None:
    spec = get_spec("logreg")
    pipe = build_pipeline(spec.factory(0), k=7)
    assert [n for n, _ in pipe.steps] == ["variance", "select", "scale", "clf"]
    assert pipe.named_steps["select"].k == 7


def test_param_grid_tunes_number_of_genes() -> None:
    grid = param_grid(get_spec("svm"), (10, 20))
    assert grid["select__k"] == [10, 20]
    assert "clf__estimator__C" in grid


@pytest.mark.parametrize("name", sorted(MODEL_SPECS))
def test_every_model_fits_and_predicts_probabilities(name: str) -> None:
    X, y = make_xy(n_per_class=8, n_genes=20, seed=0)
    pipe = build_pipeline(get_spec(name).factory(0), k=10)
    pipe.fit(X.to_numpy(), y.to_numpy())
    proba = pipe.predict_proba(X.to_numpy())
    assert proba.shape == (len(y), 5)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_main_models_use_class_weighting() -> None:
    for name in MAIN_MODELS:
        clf = get_spec(name).factory(0)
        if isinstance(clf, BalancedMLPClassifier):
            continue
        params = clf.get_params()
        weight = params.get("class_weight", params.get("estimator__class_weight"))
        assert weight in {"balanced", "balanced_subsample"}
    assert get_spec("logreg_unweighted").factory(0).get_params()["class_weight"] is None


def test_balanced_mlp_passes_balanced_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, np.ndarray] = {}
    from sklearn.neural_network import MLPClassifier

    original = MLPClassifier.fit

    def spy(self: MLPClassifier, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray) -> object:
        captured["w"] = np.asarray(sample_weight)
        return original(self, X, y, sample_weight=sample_weight)

    monkeypatch.setattr(MLPClassifier, "fit", spy)
    y = np.array([0] * 30 + [1] * 10)
    X = np.random.default_rng(0).normal(size=(40, 3))
    clone(BalancedMLPClassifier(max_iter=50, random_state=0)).fit(X, y)
    w = captured["w"]
    assert w[y == 1][0] == pytest.approx(3 * w[y == 0][0])
