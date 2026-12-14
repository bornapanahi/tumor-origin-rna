"""Loading and validating the TCGA PANCAN HiSeq gene-expression extract.

The expected on-disk layout mirrors the UCI "gene expression cancer RNA-Seq"
dataset (UCI id 401): two CSV files whose first column is a sample identifier.

* ``data.csv``   - one row per sample, one column per gene (numeric expression).
* ``labels.csv`` - one row per sample with a single ``Class`` column.

This module never creates or modifies data. It only reads files supplied by the
user (see ``scripts/download_data.py``) and checks them.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tumor_origin.config import DEFAULT_CLASSES, DataConfig

LABEL_COLUMN = "Class"


class DataValidationError(ValueError):
    """Raised when the expression matrix or labels fail a validation check."""


@dataclass(frozen=True)
class Dataset:
    """A validated expression matrix with aligned labels.

    Attributes:
        X: samples x genes float matrix, indexed by sample id.
        y: tumor-type label per sample, aligned to ``X.index``.
        expression_sha256: SHA-256 of the expression file (provenance).
        labels_sha256: SHA-256 of the labels file (provenance).
    """

    X: pd.DataFrame
    y: pd.Series
    expression_sha256: str
    labels_sha256: str

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self.X.shape[1])

    @property
    def classes(self) -> tuple[str, ...]:
        return tuple(sorted(str(c) for c in self.y.unique()))

    def class_counts(self) -> dict[str, int]:
        counts = self.y.value_counts().sort_index()
        return {str(k): int(v) for k, v in counts.items()}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the hex SHA-256 digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def read_expression(path: Path) -> pd.DataFrame:
    """Read the samples x genes expression CSV (first column = sample id)."""
    if not path.is_file():
        raise FileNotFoundError(f"expression file not found: {path}")
    frame = pd.read_csv(path, index_col=0)
    frame.index = frame.index.astype(str)
    frame.index.name = "sample_id"
    return frame


def read_labels(path: Path, label_column: str = LABEL_COLUMN) -> pd.Series:
    """Read the labels CSV (first column = sample id) and return the label column."""
    if not path.is_file():
        raise FileNotFoundError(f"labels file not found: {path}")
    frame = pd.read_csv(path, index_col=0)
    if label_column not in frame.columns:
        raise DataValidationError(
            f"labels file has no '{label_column}' column (found: {list(frame.columns)})"
        )
    labels = frame[label_column].astype(str).str.strip()
    labels.index = labels.index.astype(str)
    labels.index.name = "sample_id"
    labels.name = label_column
    return labels


def validate(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    expected_n_samples: int | None = None,
    expected_n_genes: int | None = None,
    expected_classes: Iterable[str] | None = DEFAULT_CLASSES,
    expected_class_counts: Mapping[str, int] | None = None,
) -> None:
    """Check shape, alignment, value sanity, label set and class counts.

    Raises :class:`DataValidationError` on the first failure.
    """
    if X.index.has_duplicates:
        dupes = X.index[X.index.duplicated()].unique().tolist()[:5]
        raise DataValidationError(f"duplicate sample ids in expression data: {dupes}")
    if y.index.has_duplicates:
        dupes = y.index[y.index.duplicated()].unique().tolist()[:5]
        raise DataValidationError(f"duplicate sample ids in labels: {dupes}")
    if X.columns.has_duplicates:
        dupes = X.columns[X.columns.duplicated()].unique().tolist()[:5]
        raise DataValidationError(f"duplicate gene columns: {dupes}")

    missing_labels = X.index.difference(y.index)
    extra_labels = y.index.difference(X.index)
    if len(missing_labels) or len(extra_labels):
        raise DataValidationError(
            "sample ids differ between expression and labels: "
            f"{len(missing_labels)} without a label, {len(extra_labels)} labels without data"
        )

    if expected_n_samples is not None and X.shape[0] != expected_n_samples:
        raise DataValidationError(f"expected {expected_n_samples} samples, found {X.shape[0]}")
    if expected_n_genes is not None and X.shape[1] != expected_n_genes:
        raise DataValidationError(f"expected {expected_n_genes} genes, found {X.shape[1]}")

    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        raise DataValidationError(f"non-numeric gene columns: {non_numeric[:5]}")
    values = X.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        n_bad = int((~np.isfinite(values)).sum())
        raise DataValidationError(f"expression matrix has {n_bad} missing or non-finite values")

    if y.isna().any() or (y == "").any() or (y == "nan").any():
        raise DataValidationError("labels contain missing values")
    if expected_classes is not None:
        expected = set(expected_classes)
        found = set(y.unique())
        if found != expected:
            raise DataValidationError(
                f"label set mismatch: missing {sorted(expected - found)}, "
                f"unexpected {sorted(found - expected)}"
            )
    if expected_class_counts is not None:
        counts = {str(k): int(v) for k, v in y.value_counts().items()}
        if counts != dict(expected_class_counts):
            raise DataValidationError(
                f"class counts {dict(sorted(counts.items()))} != expected "
                f"{dict(sorted(expected_class_counts.items()))}"
            )


def load_dataset(
    expression_path: Path,
    labels_path: Path,
    *,
    expected_n_samples: int | None = 801,
    expected_n_genes: int | None = 20531,
    expected_classes: Iterable[str] | None = DEFAULT_CLASSES,
    expected_class_counts: Mapping[str, int] | None = None,
    expected_expression_sha256: str | None = None,
    expected_labels_sha256: str | None = None,
) -> Dataset:
    """Read, align and validate the expression matrix and labels.

    Labels are re-ordered to match the expression rows. Expression values are cast
    to ``float64``. No scaling or feature selection happens here: those steps must
    be fit inside cross-validation folds to avoid leakage.
    """
    X = read_expression(expression_path)
    y = read_labels(labels_path)
    expr_hash = sha256_file(expression_path)
    labels_hash = sha256_file(labels_path)
    for name, got, want in (
        ("expression", expr_hash, expected_expression_sha256),
        ("labels", labels_hash, expected_labels_sha256),
    ):
        if want is not None and got != want.lower():
            raise DataValidationError(f"{name} file SHA-256 {got} != expected {want}")
    validate(
        X,
        y,
        expected_n_samples=expected_n_samples,
        expected_n_genes=expected_n_genes,
        expected_classes=expected_classes,
        expected_class_counts=expected_class_counts,
    )
    X = X.astype(np.float64)
    y = y.loc[X.index]
    return Dataset(X=X, y=y, expression_sha256=expr_hash, labels_sha256=labels_hash)


def load_from_config(config: DataConfig) -> Dataset:
    """Convenience wrapper around :func:`load_dataset` using a :class:`DataConfig`."""
    return load_dataset(
        config.expression_path,
        config.labels_path,
        expected_n_samples=config.expected_n_samples,
        expected_n_genes=config.expected_n_genes,
        expected_classes=config.expected_classes,
        expected_class_counts=config.expected_class_counts,
        expected_expression_sha256=config.expression_sha256,
        expected_labels_sha256=config.labels_sha256,
    )
