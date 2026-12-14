"""Unit tests for the evaluation measures (hand-checkable cases)."""

from __future__ import annotations

import numpy as np
import pytest

from tumor_origin.evaluation import (
    bootstrap_ci,
    calibration_ovr,
    encode_labels,
    multiclass_brier,
    net_benefit,
    net_benefit_treat_all,
    point_metrics,
    reliability_curve,
)

CLASSES = ["A", "B", "C"]


def test_brier_perfect_and_worst() -> None:
    y = np.array([0, 1, 2])
    assert multiclass_brier(y, np.eye(3)) == 0.0
    worst = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float)
    assert multiclass_brier(y, worst) == pytest.approx(2.0)


def test_net_benefit_matches_hand_calculation() -> None:
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.4, 0.6, 0.1, 0.2])
    # t = 0.5: act on samples 0 and 2 -> TP=1, FP=1, n=5 -> 1/5 - 1/5 * 1 = 0
    assert net_benefit(y, p, np.array([0.5]))[0] == pytest.approx(0.0)
    # t = 0.3: act on 0, 1, 2 -> TP=2, FP=1 -> 2/5 - 1/5 * 0.3/0.7
    assert net_benefit(y, p, np.array([0.3]))[0] == pytest.approx(0.4 - 0.2 * 0.3 / 0.7)


def test_treat_all_equals_net_benefit_of_always_acting() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    t = np.linspace(0.05, 0.9, 10)
    np.testing.assert_allclose(net_benefit(y, np.ones(200), t), net_benefit_treat_all(y, t))


def test_point_metrics_on_perfect_predictions() -> None:
    y = np.array([0, 1, 2, 0, 1, 2])
    proba = np.eye(3)[y] * 0.97 + 0.01
    m = point_metrics(y, proba, CLASSES)
    assert m["accuracy"] == 1.0
    assert m["auroc_macro_ovr"] == 1.0
    assert m["recall_B"] == 1.0
    assert m["log_loss"] == pytest.approx(-np.log(0.98))


def test_bootstrap_ci_is_deterministic_and_brackets_estimate() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 150)
    logits = rng.normal(size=(150, 3)) + 2 * np.eye(3)[y]
    proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    a = bootstrap_ci(y, proba, CLASSES, n_boot=200, seed=3)
    b = bootstrap_ci(y, proba, CLASSES, n_boot=200, seed=3)
    assert a == b
    est = point_metrics(y, proba, CLASSES)
    for key in ("log_loss", "accuracy", "auroc_macro_ovr"):
        lo, hi = a[key]
        assert lo <= est[key] <= hi


def test_calibration_of_well_calibrated_predictions() -> None:
    rng = np.random.default_rng(0)
    n = 20000
    logits = rng.normal(size=(n, 3))
    proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=p) for p in proba])
    for cs in calibration_ovr(y, proba, CLASSES):
        assert cs.slope == pytest.approx(1.0, abs=0.1)
        assert cs.intercept == pytest.approx(0.0, abs=0.1)
        assert cs.ece < 0.03
        assert not cs.separated


def test_calibration_detects_overconfidence() -> None:
    rng = np.random.default_rng(0)
    n = 20000
    logits = rng.normal(size=(n, 3))
    true_p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=p) for p in true_p])
    over = np.exp(3 * logits) / np.exp(3 * logits).sum(axis=1, keepdims=True)
    slopes = [cs.slope for cs in calibration_ovr(y, over, CLASSES)]
    assert all(s < 0.6 for s in slopes)


def test_calibration_flags_perfect_separation() -> None:
    y = np.array([0, 0, 1, 1, 2, 2])
    proba = np.eye(3)[y] * 0.9 + 0.1 / 3
    assert all(cs.separated for cs in calibration_ovr(y, proba, CLASSES))


def test_reliability_curve_counts_cover_all_samples() -> None:
    rng = np.random.default_rng(0)
    p = rng.random(500)
    y = (rng.random(500) < p).astype(np.int64)
    mp, obs, cnt = reliability_curve(y, p, n_bins=10)
    assert cnt.sum() == 500
    assert len(mp) == len(obs) == len(cnt) == 10


def test_encode_labels_sorted() -> None:
    import pandas as pd

    y_int, classes = encode_labels(pd.Series(["PRAD", "BRCA", "COAD", "BRCA"]))
    assert classes == ["BRCA", "COAD", "PRAD"]
    assert y_int.tolist() == [2, 0, 1, 0]
