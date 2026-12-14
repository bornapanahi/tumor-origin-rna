"""Tests for the project zip builder (no data files are ever bundled)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from tumor_origin.bundle import BundleError, build_zip, is_excluded, select_files, tracked_files

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "path",
    [
        "data/raw/x/data.csv",
        "data/README.md",
        "models/logreg.joblib",
        "models/logreg.json",
        "runs/experiments.db",
        "outputs/oof.npz",
        "dist/old.zip",
        "nested/thing.joblib",
        "labels.csv",
        "data.csv.gz",
        ".env",
    ],
)
def test_excluded(path: str) -> None:
    assert is_excluded(path)


@pytest.mark.parametrize(
    "path",
    ["README.md", "src/tumor_origin/cli.py", "reports/report.pdf", "reports/results/summary.json"],
)
def test_included(path: str) -> None:
    assert not is_excluded(path)


def test_select_files_splits() -> None:
    inc, exc = select_files(["README.md", "data/a.csv", "models/m.joblib"])
    assert inc == ["README.md"]
    assert exc == ["data/a.csv", "models/m.joblib"]


def _tree(tmp_path: Path) -> list[str]:
    files = {
        "README.md": "readme",
        "src/pkg/a.py": "x = 1",
        "data/raw/data.csv": "secret,data",
        "models/m.joblib": "binary",
    }
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return sorted(files)


def test_build_zip_excludes_data_and_is_deterministic(tmp_path: Path) -> None:
    files = _tree(tmp_path)
    out1, included = build_zip(tmp_path, tmp_path / "o1.zip", prefix="proj", files=files)
    out2, _ = build_zip(tmp_path, tmp_path / "o2.zip", prefix="proj", files=files)
    assert included == ["README.md", "src/pkg/a.py"]
    with zipfile.ZipFile(out1) as zf:
        assert sorted(zf.namelist()) == ["proj/README.md", "proj/src/pkg/a.py"]
        assert zf.read("proj/src/pkg/a.py") == b"x = 1"
    assert out1.read_bytes() == out2.read_bytes()


def test_build_zip_default_path(tmp_path: Path) -> None:
    files = _tree(tmp_path)
    out, _ = build_zip(tmp_path, files=files)
    assert out.parent == tmp_path / "dist"
    assert out.name.startswith("tumor-origin-rna-")


def test_build_zip_missing_tracked_file(tmp_path: Path) -> None:
    with pytest.raises(BundleError, match="missing"):
        build_zip(tmp_path, tmp_path / "o.zip", files=["gone.py"])


def test_tracked_files_real_repo() -> None:
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    files = tracked_files(ROOT)
    assert "README.md" in files
    _, excluded = select_files(files)
    assert excluded == [], f"data/model files are tracked by git: {excluded}"


def test_tracked_files_not_a_repo(tmp_path: Path) -> None:
    with pytest.raises(BundleError):
        tracked_files(tmp_path)
