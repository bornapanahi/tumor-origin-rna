"""Data loader tests. All inputs are TEST-ONLY synthetic fixtures (see conftest.py)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.conftest import CLASSES, SyntheticFiles
from tumor_origin.data import DataValidationError, load_dataset, sha256_file, validate


def _load(files: SyntheticFiles) -> object:
    return load_dataset(
        files.expression,
        files.labels,
        expected_n_samples=files.n_samples,
        expected_n_genes=files.n_genes,
    )


def test_loads_and_aligns(synthetic_files: SyntheticFiles) -> None:
    ds = load_dataset(
        synthetic_files.expression,
        synthetic_files.labels,
        expected_n_samples=synthetic_files.n_samples,
        expected_n_genes=synthetic_files.n_genes,
    )
    assert ds.X.shape == (synthetic_files.n_samples, synthetic_files.n_genes)
    assert list(ds.y.index) == list(ds.X.index)
    assert ds.classes == CLASSES
    assert ds.class_counts() == dict.fromkeys(CLASSES, 4)
    assert ds.X.dtypes.unique().tolist() == [np.dtype("float64")]
    assert ds.expression_sha256 == sha256_file(synthetic_files.expression)


def test_wrong_sample_count(synthetic_files: SyntheticFiles) -> None:
    with pytest.raises(DataValidationError, match="expected 801 samples"):
        load_dataset(synthetic_files.expression, synthetic_files.labels, expected_n_genes=None)


def test_wrong_gene_count(synthetic_files: SyntheticFiles) -> None:
    with pytest.raises(DataValidationError, match="expected 20531 genes"):
        load_dataset(synthetic_files.expression, synthetic_files.labels, expected_n_samples=None)


def test_missing_file(tmp_path: Path, synthetic_files: SyntheticFiles) -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv", synthetic_files.labels)


def _frames(files: SyntheticFiles) -> tuple[pd.DataFrame, pd.Series]:
    X = pd.read_csv(files.expression, index_col=0)
    y = pd.read_csv(files.labels, index_col=0)["Class"]
    return X, y


def test_unexpected_class(synthetic_files: SyntheticFiles) -> None:
    X, y = _frames(synthetic_files)
    y.iloc[0] = "GBM"
    with pytest.raises(DataValidationError, match="label set mismatch"):
        validate(X, y)


def test_missing_class(synthetic_files: SyntheticFiles) -> None:
    X, y = _frames(synthetic_files)
    keep = y[y != "PRAD"].index
    with pytest.raises(DataValidationError, match="missing \\['PRAD'\\]"):
        validate(X.loc[keep], y.loc[keep])


def test_misaligned_ids(synthetic_files: SyntheticFiles) -> None:
    X, y = _frames(synthetic_files)
    y = y.rename(index={y.index[0]: "sample_999"})
    with pytest.raises(DataValidationError, match="sample ids differ"):
        validate(X, y)


def test_duplicate_ids(synthetic_files: SyntheticFiles) -> None:
    X, y = _frames(synthetic_files)
    X = pd.concat([X, X.iloc[[0]]])
    with pytest.raises(DataValidationError, match="duplicate sample ids"):
        validate(X, y)


def test_non_finite_values(synthetic_files: SyntheticFiles) -> None:
    X, y = _frames(synthetic_files)
    X.iloc[0, 0] = np.nan
    with pytest.raises(DataValidationError, match="non-finite"):
        validate(X, y)


def test_non_numeric_column(synthetic_files: SyntheticFiles) -> None:
    X, y = _frames(synthetic_files)
    X["gene_0"] = "x"
    with pytest.raises(DataValidationError, match="non-numeric"):
        validate(X, y)


def test_missing_label_column(tmp_path: Path, synthetic_files: SyntheticFiles) -> None:
    bad = tmp_path / "bad_labels.csv"
    pd.DataFrame({"Label": ["BRCA"]}, index=["sample_0"]).to_csv(bad)
    with pytest.raises(DataValidationError, match="no 'Class' column"):
        load_dataset(synthetic_files.expression, bad)


def test_class_count_mismatch(synthetic_files: SyntheticFiles) -> None:
    X, y = _frames(synthetic_files)
    wrong = dict.fromkeys(CLASSES, 4) | {"BRCA": 5}
    with pytest.raises(DataValidationError, match="class counts"):
        validate(X, y, expected_class_counts=wrong)
    validate(X, y, expected_class_counts=dict.fromkeys(CLASSES, 4))


def test_checksum_mismatch(synthetic_files: SyntheticFiles) -> None:
    with pytest.raises(DataValidationError, match="SHA-256"):
        load_dataset(
            synthetic_files.expression,
            synthetic_files.labels,
            expected_n_samples=None,
            expected_n_genes=None,
            expected_expression_sha256="0" * 64,
        )
