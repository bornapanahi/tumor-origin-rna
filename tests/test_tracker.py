from pathlib import Path

import pytest

from tumor_origin.tracker import ExperimentTracker


def test_run_lifecycle(tmp_path: Path) -> None:
    db = tmp_path / "sub" / "runs.db"
    artifact = tmp_path / "fig.png"
    artifact.write_bytes(b"not really a png")
    with ExperimentTracker(db) as tracker:
        with tracker.start_run("baseline", seed=42, notes="unit test") as run:
            run.log_params({"C": 1.0, "penalty": "l2", "genes": ["a", "b"]})
            run.log_metric("auroc", 0.5, step=0)
            run.log_metrics({"auroc": 0.6, "brier": 0.2}, step=1)
            run.log_artifact(artifact, kind="figure")
        rid = run.run_id
        rec = tracker.get_run(rid)
        assert rec.status == "finished"
        assert rec.seed == 42
        assert rec.ended_at is not None
        assert tracker.get_params(rid) == {"C": 1.0, "penalty": "l2", "genes": ["a", "b"]}
        assert tracker.get_metrics(rid) == {"auroc": {0: 0.5, 1: 0.6}, "brier": {1: 0.2}}
        arts = tracker.get_artifacts(rid)
        assert arts[0]["kind"] == "figure"
        assert arts[0]["sha256"] is not None
    # persists across connections
    with ExperimentTracker(db) as tracker:
        assert [r.run_id for r in tracker.list_runs()] == [rid]


def test_failed_run_is_marked(tmp_path: Path) -> None:
    with ExperimentTracker(tmp_path / "runs.db") as tracker:
        with pytest.raises(RuntimeError), tracker.start_run("boom"):
            raise RuntimeError("fail")
        (rec,) = tracker.list_runs()
        assert rec.status == "failed"


def test_nan_metric_rejected(tmp_path: Path) -> None:
    with (
        ExperimentTracker(tmp_path / "runs.db") as tracker,
        tracker.start_run("x") as run,
        pytest.raises(ValueError, match="NaN"),
    ):
        run.log_metric("m", float("nan"))


def test_delete_cascades(tmp_path: Path) -> None:
    with ExperimentTracker(tmp_path / "runs.db") as tracker:
        with tracker.start_run("x") as run:
            run.log_param("a", 1)
            run.log_metric("m", 1.0)
        tracker.delete_run(run.run_id)
        assert tracker.list_runs() == []
        assert tracker.get_params(run.run_id) == {}
        with pytest.raises(KeyError):
            tracker.get_run(run.run_id)
