"""Integration check against the real UCI 401 files, if they have been downloaded.

Skipped when ``data/raw/...`` is absent (e.g. in CI). Run
``python scripts/download_data.py`` first to enable it.
"""

from pathlib import Path

import pytest

from tumor_origin.config import load_config
from tumor_origin.data import load_from_config
from tumor_origin.models import DEFAULT_K_GRID

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(REPO_ROOT / "configs" / "default.toml", base_dir=REPO_ROOT)

pytestmark = pytest.mark.skipif(
    not CONFIG.data.expression_path.is_file(), reason="real dataset not downloaded"
)


def test_real_dataset_matches_published_shape_and_counts() -> None:
    ds = load_from_config(CONFIG.data)  # validates shape, classes, counts and checksums
    assert (ds.n_samples, ds.n_genes) == (801, 20531)
    assert ds.class_counts() == {"BRCA": 300, "COAD": 78, "KIRC": 146, "LUAD": 141, "PRAD": 136}


def test_final_model_on_real_data_serves_a_valid_prediction() -> None:
    """End-to-end on the real files: train the primary model, then call /predict.

    The sample sent is one the model was trained on, so this checks wiring and
    provenance only; it says nothing about accuracy (see reports/results/summary.md).
    """
    from fastapi.testclient import TestClient

    from tumor_origin.api import create_app
    from tumor_origin.serving import train_final_model

    ds = load_from_config(CONFIG.data)
    bundle = train_final_model(ds, "logreg", seed=CONFIG.seed, inner_folds=CONFIG.cv.inner_folds)
    assert bundle.metadata.data_expression_sha256 == CONFIG.data.expression_sha256
    assert bundle.metadata.n_selected_genes in DEFAULT_K_GRID
    with TestClient(create_app(bundles={"logreg": bundle})) as client:
        sample = {str(k): float(v) for k, v in ds.X.iloc[0].items()}
        r = client.post("/predict", json={"samples": [{"expression": sample}], "top_k": 5})
    assert r.status_code == 200, r.text
    pred = r.json()["predictions"][0]
    assert abs(sum(pred["probabilities"].values()) - 1.0) < 1e-9
    assert len(pred["top_genes"]) == 5
    assert all(g["gene"].startswith("gene_") for g in pred["top_genes"])
