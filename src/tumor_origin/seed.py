"""Fixed-seed utilities for reproducible experiments."""

from __future__ import annotations

import os
import random

import numpy as np

DEFAULT_SEED = 42


def set_global_seed(seed: int = DEFAULT_SEED) -> np.random.Generator:
    """Seed Python's ``random``, NumPy's legacy global RNG and ``PYTHONHASHSEED``.

    Returns a fresh :class:`numpy.random.Generator` seeded with ``seed``; prefer
    passing that generator (or ``seed``-derived integers) explicitly to library code
    such as scikit-learn's ``random_state`` instead of relying on global state.

    Note: setting ``PYTHONHASHSEED`` here only affects child processes; the current
    interpreter's hash seed is fixed at start-up.
    """
    if seed < 0:
        raise ValueError("seed must be non-negative")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - intentionally seed legacy global state too
    return np.random.default_rng(seed)


def derive_seeds(seed: int, n: int) -> list[int]:
    """Derive ``n`` independent, reproducible child seeds from one parent seed.

    Uses :class:`numpy.random.SeedSequence` so child streams do not overlap. Useful
    for giving each outer CV fold or repeat its own deterministic seed.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    children = np.random.SeedSequence(seed).spawn(n)
    return [int(child.generate_state(1, dtype=np.uint32)[0]) for child in children]
