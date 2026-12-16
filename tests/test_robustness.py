"""Tests for the robustness studies, on TEST-ONLY synthetic data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tumor_origin import robustness as rb
from tumor_origin.cli import main
from tumor_origin.evaluation import adaptive_ece, risk_coverage
from tumor_origin.explain import correlated_overlap, mean_pairwise_spearman

from .synthetic import make_xy


def test_risk_coverage_puts_confident_errors_last() -> None:
    y = np.array([0, 0, 1, 1])
    proba = np.array([[0.99, 0.01], [0.6, 0.4], [0.2, 0.8], [0.55, 0.45]])
    rc = risk_coverage(y, proba)
    # ranked by confidence: 0.99 (ok), 0.8 (ok), 0.6 (ok), 0.55 (wrong)
    assert rc.coverage.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert rc.error.tolist() == [0.0, 0.0, 0.0, 0.25]
    assert rc.coverage_at_zero_error() == 0.75
    assert rc.error_at(1.0) == 0.25
    assert rc.error_at(0.5) == 0.0
    assert rc.aurc == pytest.approx(0.0625)


def test_risk_coverage_first_error_means_zero_coverage() -> None:
    y = np.array([1, 0])
    proba = np.array([[0.9, 0.1], [0.6, 0.4]])
    assert risk_coverage(y, proba).coverage_at_zero_error() == 0.0


def test_adaptive_ece_differs_from_equal_width_on_piled_predictions() -> None:
    y = np.array([0] * 90 + [1] * 10)
    p = np.array([0.001] * 90 + [0.3] * 10)
    # equal-mass bins put the ten positives in their own bin: |1 - 0.3| * 0.1
    assert adaptive_ece(y, p, 10) == pytest.approx(0.07 + 0.9 * 0.001)


def test_spearman_and_correlated_overlap() -> None:
    import pandas as pd

    a = pd.Series({"g1": 3.0, "g2": 2.0, "g3": 1.0})
    b = pd.Series({"g1": 3.0, "g2": 2.0, "g3": 1.0, "g4": 0.5})
    assert mean_pairwise_spearman([a, b]) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    base = rng.normal(size=200)
    X = pd.DataFrame(
        {
            "g1": base,
            "g2": base + rng.normal(scale=0.01, size=200),  # near-copy of g1
            "g3": rng.normal(size=200),
        }
    )
    # Jaccard would score {g1} vs {g2} as 0; correlated overlap recovers it.
    assert correlated_overlap([{"g1"}, {"g2"}], X, 0.8) == 1.0
    assert correlated_overlap([{"g1"}, {"g3"}], X, 0.8) == 0.0


def test_studies_on_synthetic_data(tmp_path: Path) -> None:
    X, y = make_xy(n_per_class=12, n_genes=30, seed=3)
    kw = {"outer_folds": 3, "inner_folds": 2, "k_grid": (5, 10)}
    recs = rb.seed_repeats(X, y, ["logreg"], [1, 2], tmp_path, progress=lambda _m: None, **kw)
    assert [r["seed"] for r in recs] == [1, 2]
    # cached: second call reads the files instead of refitting
    again = rb.seed_repeats(X, y, ["logreg"], [1, 2], tmp_path, progress=lambda _m: None, **kw)
    assert again == recs
    head = {"logreg": {"log_loss": 0.1, "log_loss_lo": 0.0, "log_loss_hi": 0.2}}
    s = rb.summarise_seeds(recs, head)
    assert s["per_model"]["logreg"]["times_ranked_first"] == 2
    assert s["orderings_identical"]

    null = rb.permutation_null(X, y, 3, tmp_path, progress=lambda _m: None, **kw)
    obs = {"auroc_macro_ovr": 1.0, "accuracy": 1.0, "balanced_accuracy": 1.0, "log_loss": 0.0}
    ns = rb.summarise_null(null, obs, 0.2)
    assert ns["n_permutations"] == 3
    assert ns["auroc_macro_ovr"]["p_value"] == pytest.approx(0.25)
    assert ns["auroc_macro_ovr"]["mean"] < 0.8

    closed = rb.closed_set(X, y, ["logreg"], tmp_path, progress=lambda _m: None, **kw)
    rows = rb.summarise_closed_set(closed)
    assert len(rows) == 5
    for r in rows:
        assert r["n_unseen"] == 12
        assert r["held_out"] not in r["assigned"]
        assert 0.0 <= r["ood_auroc"] <= 1.0

    md = rb.render_markdown(s, ns, rows, {"logreg": "Logistic regression (L2)"})
    for heading in ("## Seed repeats", "## Permutation null distribution", "## Closed-set test"):
        assert heading in md
    written = rb.write_outputs(
        tmp_path / "res",
        tmp_path / "fig",
        seeds=s,
        null=ns,
        closed_rows=rows,
        closed_records=closed,
        headline=head,
        labels={"logreg": "Logistic regression (L2)"},
    )
    assert all(p.is_file() for p in written)
    payload = json.loads((tmp_path / "res" / "robustness.json").read_text())
    assert set(payload) == {"seed_repeats", "permutation_null", "closed_set"}


def test_cli_robustness_requires_evaluate_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["robustness", "--reports-dir", str(tmp_path), "--seeds", "0", "--null", "0"])
    assert rc == 2
    assert "run `tumor-origin evaluate` first" in capsys.readouterr().err
