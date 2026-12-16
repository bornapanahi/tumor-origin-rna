"""End-to-end smoke test of ``run_evaluation`` on TEST-ONLY synthetic data."""

from __future__ import annotations

import json
from pathlib import Path

from tumor_origin.config import CVConfig, DataConfig, ProjectConfig, TrackingConfig
from tumor_origin.experiment import run_evaluation
from tumor_origin.tracker import ExperimentTracker

from .synthetic import make_dataset


def test_run_evaluation_writes_reports_and_tracks_runs(tmp_path: Path) -> None:
    ds = make_dataset(n_per_class=10, n_genes=30, seed=0)
    cfg = ProjectConfig(
        data=DataConfig(expression_path=tmp_path / "x", labels_path=tmp_path / "y"),
        seed=1,
        cv=CVConfig(outer_folds=3, inner_folds=2),
        tracking=TrackingConfig(db_path=tmp_path / "runs.db"),
    )
    out = run_evaluation(
        ds,
        cfg,
        models=("logreg", "random_forest"),
        reports_dir=tmp_path / "reports",
        outputs_dir=tmp_path / "outputs",
        n_boot=20,
        k_grid=(5, 10),
        progress=lambda _m: None,
    )
    assert set(out.results) == {"logreg", "random_forest"}
    summary = json.loads((tmp_path / "reports/results/summary.json").read_text())
    assert summary["primary_model"] == "logreg"
    assert "log_loss" in summary["models"]["logreg"]
    assert {r["model"] for r in summary["risk_coverage"]} == {"logreg", "random_forest"}
    assert isinstance(summary["misclassified"], list)
    md = (tmp_path / "reports/results/summary.md").read_text()
    assert "## Risk-coverage (abstention)" in md
    assert "## Misclassified samples" in md
    assert (tmp_path / "reports/results/summary.md").read_text().startswith("# Nested")
    assert (tmp_path / "reports/results/explanations.json").is_file()
    for name in (
        "calibration_ovr",
        "decision_curves",
        "prob_dist_logreg",
        "top_genes_shap",
        "risk_coverage",
    ):
        assert (tmp_path / "reports/figures" / f"{name}.png").stat().st_size > 1000
    assert (tmp_path / "outputs/oof_logreg.csv.gz").is_file()

    with ExperimentTracker(tmp_path / "runs.db") as tracker:
        runs = tracker.list_runs()
        names = [r.name for r in runs]
        assert names == [
            "nested_cv:logreg",
            "nested_cv:random_forest",
            "explain:logreg",
            "report",
        ]
        assert all(r.status == "finished" for r in runs)
        metrics = tracker.get_metrics(out.run_ids["logreg"])
        assert set(metrics["fold_log_loss"]) == {0, 1, 2}
        assert "oof_auroc_macro_ovr_ci_lo" in metrics
