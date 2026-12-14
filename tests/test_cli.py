"""CLI tests. Data inputs are TEST-ONLY synthetic fixtures (see conftest.py)."""

from pathlib import Path

import pytest

from tests.conftest import SyntheticFiles
from tumor_origin.cli import main
from tumor_origin.tracker import ExperimentTracker


def _config(tmp_path: Path, files: SyntheticFiles) -> Path:
    cfg = tmp_path / "test.toml"
    cfg.write_text(
        f"""
seed = 7
[data]
expression_path = "{files.expression.as_posix()}"
labels_path = "{files.labels.as_posix()}"
expected_n_samples = {files.n_samples}
expected_n_genes = {files.n_genes}
[tracking]
db_path = "{(tmp_path / "runs.db").as_posix()}"
"""
    )
    return cfg


def test_info(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["info"]) == 0
    assert "not a diagnostic tool" in capsys.readouterr().out


def test_validate_data_ok(
    tmp_path: Path, synthetic_files: SyntheticFiles, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--config", str(_config(tmp_path, synthetic_files)), "validate-data"]) == 0
    assert "OK: dataset passed all checks" in capsys.readouterr().out


def test_validate_data_shape_failure(
    synthetic_files: SyntheticFiles, capsys: pytest.CaptureFixture[str]
) -> None:
    # default config expects 801 x 20531, synthetic fixture is far smaller
    code = main(
        [
            "validate-data",
            "--expression",
            str(synthetic_files.expression),
            "--labels",
            str(synthetic_files.labels),
        ]
    )
    assert code == 1
    assert "validation failed" in capsys.readouterr().err


def test_validate_data_missing_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        ["validate-data", "--expression", str(tmp_path / "x"), "--labels", str(tmp_path / "y")]
    )
    assert code == 2
    assert "download_data.py" in capsys.readouterr().err


def test_runs_list_and_show(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "runs.db"
    assert main(["runs", "--db", str(db), "list"]) == 0
    assert "no runs recorded" in capsys.readouterr().out
    with ExperimentTracker(db) as tracker, tracker.start_run("demo", seed=1) as run:
        run.log_metric("auroc", 0.9)
    assert main(["runs", "--db", str(db), "list"]) == 0
    assert "demo" in capsys.readouterr().out
    assert main(["runs", "--db", str(db), "show", run.run_id]) == 0
    assert '"auroc"' in capsys.readouterr().out
    assert main(["runs", "--db", str(db), "show", "nope"]) == 1
