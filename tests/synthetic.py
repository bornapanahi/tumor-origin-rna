"""TEST-ONLY synthetic expression generator.

Random numbers generated at test time to exercise the modelling code. Not TCGA
data, never written into the repository, never used for any reported result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tumor_origin.data import Dataset

CLASSES = ("BRCA", "COAD", "KIRC", "LUAD", "PRAD")


def make_xy(
    *,
    n_per_class: int = 20,
    n_genes: int = 60,
    n_informative: int = 10,
    shift: float = 2.0,
    classes: tuple[str, ...] = CLASSES,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series]:
    """Gaussian noise; each class gets +``shift`` on its own block of informative genes."""
    rng = np.random.default_rng(seed)
    n = n_per_class * len(classes)
    X = rng.normal(size=(n, n_genes))
    labels = np.repeat(np.arange(len(classes)), n_per_class)
    per = max(1, n_informative // len(classes))
    for c in range(len(classes)):
        X[labels == c, c * per : (c + 1) * per] += shift
    order = rng.permutation(n)
    ids = [f"sample_{i}" for i in range(n)]
    frame = pd.DataFrame(X[order], index=ids, columns=[f"gene_{j}" for j in range(n_genes)])
    y = pd.Series([classes[i] for i in labels[order]], index=ids, name="Class")
    return frame, y


def make_dataset(**kwargs: object) -> Dataset:
    X, y = make_xy(**kwargs)  # type: ignore[arg-type]
    return Dataset(X=X, y=y, expression_sha256="0" * 64, labels_sha256="0" * 64)
