import os
import random

import numpy as np
import pytest

from tumor_origin.seed import derive_seeds, set_global_seed


def test_set_global_seed_is_reproducible() -> None:
    rng1 = set_global_seed(123)
    a = (random.random(), np.random.rand(), rng1.random())  # noqa: NPY002
    rng2 = set_global_seed(123)
    b = (random.random(), np.random.rand(), rng2.random())  # noqa: NPY002
    assert a == b
    assert os.environ["PYTHONHASHSEED"] == "123"


def test_different_seeds_differ() -> None:
    assert set_global_seed(1).random() != set_global_seed(2).random()


def test_negative_seed_rejected() -> None:
    with pytest.raises(ValueError):
        set_global_seed(-1)


def test_derive_seeds_deterministic_and_distinct() -> None:
    s1 = derive_seeds(42, 5)
    assert s1 == derive_seeds(42, 5)
    assert len(set(s1)) == 5
    assert derive_seeds(42, 0) == []
