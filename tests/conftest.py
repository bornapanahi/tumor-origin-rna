"""Shared pytest fixtures.

TEST-ONLY SYNTHETIC DATA: the tiny CSV fixtures below are random numbers generated
at test time purely to exercise file parsing and validation logic. They are not
TCGA data, are never written into the repository, and must never be used for any
reported result.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tumor_origin.data import Dataset
from tumor_origin.serving import ModelBundle, train_final_model

from .synthetic import make_dataset

CLASSES = ("BRCA", "COAD", "KIRC", "LUAD", "PRAD")
N_PER_CLASS = 4
N_GENES = 12


@dataclass(frozen=True)
class SyntheticFiles:
    expression: Path
    labels: Path
    n_samples: int
    n_genes: int


def write_synthetic(tmp_path: Path, *, seed: int = 0) -> SyntheticFiles:
    """Write a TEST-ONLY random expression/labels pair in the UCI CSV layout."""
    rng = np.random.default_rng(seed)
    n = N_PER_CLASS * len(CLASSES)
    ids = [f"sample_{i}" for i in range(n)]
    genes = [f"gene_{j}" for j in range(N_GENES)]
    X = pd.DataFrame(rng.random((n, N_GENES)), index=ids, columns=genes)
    labels = [c for c in CLASSES for _ in range(N_PER_CLASS)]
    y = pd.DataFrame({"Class": labels}, index=ids)
    # shuffle label row order so alignment logic is exercised
    y = y.sample(frac=1.0, random_state=seed)
    expr_path = tmp_path / "data.csv"
    lab_path = tmp_path / "labels.csv"
    X.to_csv(expr_path)
    y.to_csv(lab_path)
    return SyntheticFiles(expr_path, lab_path, n, N_GENES)


@pytest.fixture
def synthetic_files(tmp_path: Path) -> SyntheticFiles:
    return write_synthetic(tmp_path)


# ----- TEST-ONLY trained models --------------------------------------------------------
# Small models fitted on the synthetic generator in tests/synthetic.py. They exist only
# to exercise saving, loading, the CLI and the API, and never produce reported results.

TEST_K_GRID = (5, 10)


@pytest.fixture(scope="session")
def test_only_bundle() -> ModelBundle:
    """TEST-ONLY logistic-regression bundle trained on synthetic data."""
    ds = make_dataset(n_per_class=12, n_genes=40, seed=11)
    return train_final_model(ds, "logreg", seed=3, inner_folds=3, k_grid=TEST_K_GRID)


@pytest.fixture(scope="session")
def test_only_dataset() -> Dataset:
    """The synthetic dataset behind ``test_only_bundle`` (TEST-ONLY)."""
    return make_dataset(n_per_class=12, n_genes=40, seed=11)
