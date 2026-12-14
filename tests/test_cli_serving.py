"""CLI tests for train / models / predict. Inputs and models are TEST-ONLY synthetic data."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from tests.conftest import SyntheticFiles
from tumor_origin.cli import main
from tumor_origin.tracker import ExperimentTracker

from .test_cli import _config


@pytest.fixture
def trained(tmp_path: Path, synthetic_files: SyntheticFiles) -> tuple[Path, Path]:
    """Config path and model dir after `tumor-origin train` on TEST-ONLY data."""
    cfg = _config(tmp_path, synthetic_files)
    model_dir = tmp_path / "models"
    assert main(["--config", str(cfg), "train", "--model-dir", str(model_dir)]) == 0
    return cfg, model_dir


def test_train_saves_model_and_tracks_the_run(
    capsys: pytest.CaptureFixture[str], trained: tuple[Path, Path], tmp_path: Path
) -> None:
    _, model_dir = trained
    out = capsys.readouterr().out
    assert "saved" in out and "not a diagnostic tool" in out
    meta = json.loads((model_dir / "logreg.json").read_text())
    assert (model_dir / "logreg.joblib").is_file()
    assert meta["n_train"] == 20 and meta["seed"] == 7
    with ExperimentTracker(tmp_path / "runs.db") as tracker:
        (run,) = tracker.list_runs()
        assert run.name == "train_logreg" and run.status == "finished"
        assert meta["tracker_run_id"] == run.run_id
        params = tracker.get_params(run.run_id)
        assert params["kind"] == "final_model"
        assert params["bundle_sha256"] == meta["bundle_sha256"]
        assert {a["kind"] for a in tracker.get_artifacts(run.run_id)} == {"model"}


def test_train_without_data_explains_how_to_get_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        f'[data]\nexpression_path = "{(tmp_path / "x.csv").as_posix()}"\n'
        f'labels_path = "{(tmp_path / "y.csv").as_posix()}"\n'
    )
    assert main(["--config", str(cfg), "train", "--model-dir", str(tmp_path / "m")]) == 2
    assert "download_data.py" in capsys.readouterr().err


def test_models_list(trained: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    _, model_dir = trained
    capsys.readouterr()
    assert main(["models", "list", "--model-dir", str(model_dir)]) == 0
    assert "logreg" in capsys.readouterr().out
    assert main(["models", "list", "--model-dir", str(model_dir / "empty")]) == 0
    assert "tumor-origin train" in capsys.readouterr().out
    (model_dir / "logreg.json").write_text("{")
    assert main(["models", "list", "--model-dir", str(model_dir)]) == 1


def test_predict_writes_a_csv(
    trained: tuple[Path, Path],
    synthetic_files: SyntheticFiles,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, model_dir = trained
    out_csv = tmp_path / "preds" / "p.csv"
    code = main(
        [
            "predict",
            "--model-dir",
            str(model_dir),
            "--input",
            str(synthetic_files.expression),
            "--output",
            str(out_csv),
            "--top-k",
            "3",
        ]
    )
    assert code == 0
    assert "not a diagnostic tool" in capsys.readouterr().out
    preds = pd.read_csv(out_csv)
    assert len(preds) == synthetic_files.n_samples
    probs = preds[[f"p_{c}" for c in ("BRCA", "COAD", "KIRC", "LUAD", "PRAD")]]
    assert ((probs.sum(axis=1) - 1).abs() < 1e-5).all()
    assert preds["top_genes"].str.count(";").eq(2).all()


def test_predict_prints_a_table(
    trained: tuple[Path, Path], synthetic_files: SyntheticFiles, capsys: pytest.CaptureFixture[str]
) -> None:
    _, model_dir = trained
    capsys.readouterr()
    args = ["predict", "--model-dir", str(model_dir), "--input", str(synthetic_files.expression)]
    assert main(args) == 0
    assert "predicted_class" in capsys.readouterr().out


def test_predict_errors(
    trained: tuple[Path, Path],
    synthetic_files: SyntheticFiles,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, model_dir = trained
    base = ["predict", "--model-dir", str(model_dir), "--input"]
    assert main([*base, str(tmp_path / "missing.csv")]) == 2

    bad = tmp_path / "bad.csv"
    pd.read_csv(synthetic_files.expression, index_col=0).drop(columns=["gene_0"]).to_csv(bad)
    capsys.readouterr()
    assert main([*base, str(bad)]) == 1
    assert "1 missing (gene_0)" in capsys.readouterr().err

    no_model = ["predict", "--model-dir", str(tmp_path / "none"), "--input"]
    assert main([*no_model, str(synthetic_files.expression)]) == 1
    assert "tumor-origin train" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        main([*base, str(synthetic_files.expression), "--top-k", "-1"])
