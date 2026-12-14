"""Integration check against the real UCI 401 files, if they have been downloaded.

Skipped when ``data/raw/...`` is absent (e.g. in CI). Run
``python scripts/download_data.py`` first to enable it.
"""

from pathlib import Path

import pytest

from tumor_origin.config import load_config
from tumor_origin.data import load_from_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(REPO_ROOT / "configs" / "default.toml", base_dir=REPO_ROOT)

pytestmark = pytest.mark.skipif(
    not CONFIG.data.expression_path.is_file(), reason="real dataset not downloaded"
)


def test_real_dataset_matches_published_shape_and_counts() -> None:
    ds = load_from_config(CONFIG.data)  # validates shape, classes, counts and checksums
    assert (ds.n_samples, ds.n_genes) == (801, 20531)
    assert ds.class_counts() == {"BRCA": 300, "COAD": 78, "KIRC": 146, "LUAD": 141, "PRAD": 136}
