"""FastAPI service tests (TestClient). Models are TEST-ONLY, trained on synthetic data."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tumor_origin import DISCLAIMER
from tumor_origin.api import MAX_BATCH, MODEL_DIR_ENV, create_app
from tumor_origin.data import Dataset
from tumor_origin.serving import BundleError, ModelBundle, bundle_paths, predict, save_bundle

RESEARCH_HEADER = "x-research-use-only"


@pytest.fixture
def client(test_only_bundle: ModelBundle) -> Iterator[TestClient]:
    with TestClient(create_app(bundles={"logreg": test_only_bundle})) as c:
        yield c


def _expr(ds: Dataset, i: int = 0) -> dict[str, float]:
    return {str(k): float(v) for k, v in ds.X.iloc[i].items()}


# ----- health and models -------------------------------------------------------------


def test_health_reports_loaded_models(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.headers[RESEARCH_HEADER] == "true"
    body = r.json()
    assert body == {
        "status": "ok",
        "version": body["version"],
        "models_loaded": ["logreg"],
        "default_model": "logreg",
        "disclaimer": DISCLAIMER,
    }


def test_without_models_health_says_so_and_predict_is_503() -> None:
    with TestClient(create_app(bundles={})) as c:
        assert c.get("/health").json()["status"] == "no_model"
        r = c.post("/predict", json={"samples": [{"values": [1.0]}]})
        assert r.status_code == 503
        assert "tumor-origin train" in r.json()["detail"]
        assert c.get("/models").json()["models"] == []


def test_models_lists_metadata_without_the_gene_list(
    client: TestClient, test_only_bundle: ModelBundle
) -> None:
    body = client.get("/models").json()
    assert body["disclaimer"] == DISCLAIMER
    (info,) = body["models"]
    assert info["name"] == "logreg" and info["is_default"]
    assert info["version"] == test_only_bundle.version
    assert "gene_names" not in info["metadata"]
    assert info["metadata"]["n_genes"] == 40
    assert info["metadata"]["classes"] == test_only_bundle.classes


def test_genes_endpoint_gives_the_value_order(
    client: TestClient, test_only_bundle: ModelBundle
) -> None:
    body = client.get("/models/logreg/genes").json()
    assert body["genes"] == test_only_bundle.gene_names
    assert body["n_genes"] == 40
    assert "not gene symbols" in body["gene_name_note"]
    assert client.get("/models/nope/genes").status_code == 404


# ----- predict -----------------------------------------------------------------------


def test_predict_matches_the_library_and_carries_the_disclaimer(
    client: TestClient, test_only_bundle: ModelBundle, test_only_dataset: Dataset
) -> None:
    r = client.post(
        "/predict", json={"samples": [{"sample_id": "s0", "expression": _expr(test_only_dataset)}]}
    )
    assert r.status_code == 200, r.text
    assert r.headers[RESEARCH_HEADER] == "true"
    body = r.json()
    assert body["disclaimer"] == DISCLAIMER
    assert "not gene symbols" in body["gene_name_note"]
    assert body["model"]["name"] == "logreg"
    assert body["model"]["version"] == test_only_bundle.version
    assert body["explanation_method"].startswith("exact linear attribution")
    (pred,) = body["predictions"]
    (expected,) = predict(test_only_bundle, test_only_dataset.X.to_numpy()[:1], top_k=10)
    assert pred["sample_id"] == "s0"
    assert pred["predicted_class"] == expected.predicted_class
    assert pred["probabilities"] == pytest.approx(expected.probabilities)
    assert sum(pred["probabilities"].values()) == pytest.approx(1.0)
    assert [g["gene"] for g in pred["top_genes"]] == [g.gene for g in expected.top_genes]
    assert len(pred["top_genes"]) == 10


def test_values_and_shuffled_mapping_give_the_same_answer(
    client: TestClient, test_only_dataset: Dataset
) -> None:
    expr = _expr(test_only_dataset, 3)
    shuffled = dict(reversed(list(expr.items())))
    values = test_only_dataset.X.iloc[3].tolist()
    r = client.post(
        "/predict",
        json={"samples": [{"expression": expr}, {"expression": shuffled}, {"values": values}]},
    )
    assert r.status_code == 200, r.text
    a, *others = r.json()["predictions"]
    # Rows of one batch may differ in the last bits (BLAS summation order), so compare
    # labels and gene lists exactly and numbers to 1e-12.
    for o in others:
        assert o["predicted_class"] == a["predicted_class"]
        assert o["probabilities"] == pytest.approx(a["probabilities"], abs=1e-12)
        assert [g["gene"] for g in o["top_genes"]] == [g["gene"] for g in a["top_genes"]]
        assert [g["value"] for g in o["top_genes"]] == [g["value"] for g in a["top_genes"]]
        assert [g["contribution"] for g in o["top_genes"]] == pytest.approx(
            [g["contribution"] for g in a["top_genes"]], abs=1e-12
        )


def test_batches_echo_ids_in_order(client: TestClient, test_only_dataset: Dataset) -> None:
    samples = [{"sample_id": f"id{i}", "expression": _expr(test_only_dataset, i)} for i in range(4)]
    r = client.post("/predict", json={"samples": samples, "top_k": 0})
    assert [p["sample_id"] for p in r.json()["predictions"]] == ["id0", "id1", "id2", "id3"]
    assert all(p["top_genes"] == [] for p in r.json()["predictions"])
    assert r.json()["explanation_method"] is None


def test_unknown_model_is_404(client: TestClient, test_only_dataset: Dataset) -> None:
    r = client.post(
        "/predict?model=svm", json={"samples": [{"expression": _expr(test_only_dataset)}]}
    )
    assert r.status_code == 404
    assert "available: ['logreg']" in r.json()["detail"]


# ----- validation --------------------------------------------------------------------


def _first_error(r: Any) -> str:
    assert r.status_code == 422, r.text
    return str(r.json()["detail"][0]["msg"])


def test_missing_and_unexpected_genes_are_422(
    client: TestClient, test_only_dataset: Dataset
) -> None:
    expr = _expr(test_only_dataset)
    del expr["gene_5"]
    msg = _first_error(client.post("/predict", json={"samples": [{"expression": expr}]}))
    assert "expected 40 genes, got 39" in msg and "gene_5" in msg

    expr = _expr(test_only_dataset) | {"BRCA1": 3.0}
    msg = _first_error(client.post("/predict", json={"samples": [{"expression": expr}]}))
    assert "unexpected: BRCA1" in msg


def test_error_points_at_the_bad_sample(client: TestClient, test_only_dataset: Dataset) -> None:
    good = {"values": test_only_dataset.X.iloc[0].tolist()}
    r = client.post("/predict", json={"samples": [good, {"values": [1.0, 2.0]}]})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "samples", 1]
    assert "expected 40 values" in r.json()["detail"][0]["msg"]


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_are_422_not_500(
    client: TestClient, test_only_dataset: Dataset, token: str
) -> None:
    """Python's JSON parser accepts NaN/Infinity literals; the schema must reject them."""
    values = [str(v) for v in test_only_dataset.X.iloc[0].tolist()]
    values[7] = token
    raw = '{"samples": [{"values": [' + ", ".join(values) + "]}]}"
    r = client.post("/predict", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "samples", 0, "values", 7]
    assert "input" not in r.json()["detail"][0], "errors must not echo the input back"

    expr = ", ".join(f'"gene_{j}": {v}' for j, v in enumerate(values))
    raw = '{"samples": [{"expression": {' + expr + "}}]}"
    r = client.post("/predict", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 422


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        ({"samples": []}, "at least 1"),
        ({"samples": [{}]}, "exactly one of 'expression' or 'values'"),
        ({"samples": [{"values": [1.0], "expression": {"gene_0": 1.0}}]}, "exactly one"),
        ({"samples": [{"values": ["high"]}]}, "valid number"),
        ({"samples": [{"values": [None]}]}, "valid number"),
        ({"samples": [{"values": [1.0], "colour": "red"}]}, "Extra inputs"),
        ({"samples": [{"values": [1.0]}], "top_k": -1}, "greater than or equal to 0"),
        ({"samples": [{"values": [1.0]}], "top_k": 51}, "less than or equal to 50"),
        ({"samples": [{"values": [1.0]}] * (MAX_BATCH + 1)}, f"at most {MAX_BATCH}"),
    ],
)
def test_schema_rejects_malformed_requests(
    client: TestClient, body: dict[str, Any], fragment: str
) -> None:
    assert fragment in _first_error(client.post("/predict", json=body))


def test_invalid_json_is_422(client: TestClient) -> None:
    r = client.post("/predict", content="{", headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert r.headers[RESEARCH_HEADER] == "true"


# ----- OpenAPI schema ----------------------------------------------------------------


def test_openapi_shows_the_disclaimer_and_contract(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    assert DISCLAIMER in spec["info"]["description"]
    assert "research only" in spec["info"]["title"]
    post = spec["paths"]["/predict"]["post"]
    assert DISCLAIMER in post["description"]
    assert {"200", "404", "422", "503"} <= set(post["responses"])
    assert set(spec["paths"]) == {"/health", "/models", "/models/{name}/genes", "/predict"}

    schemas = spec["components"]["schemas"]
    assert set(schemas["PredictRequest"]["properties"]) == {"samples", "top_k"}
    assert schemas["PredictRequest"]["properties"]["samples"]["maxItems"] == MAX_BATCH
    assert set(schemas["SampleIn"]["properties"]) == {"sample_id", "expression", "values"}
    assert schemas["SampleIn"]["additionalProperties"] is False
    assert set(schemas["PredictResponse"]["required"]) == {
        "disclaimer",
        "model",
        "predictions",
        "explanation_method",
        "gene_name_note",
    }
    assert set(schemas["SamplePrediction"]["required"]) == {
        "sample_id",
        "predicted_class",
        "probabilities",
        "top_genes",
        "n_genes_outside_training_range",
        "warnings",
    }
    assert (
        "not a gene symbol" in schemas["GeneContributionOut"]["properties"]["gene"]["description"]
    )
    assert client.get("/docs").status_code == 200


# ----- loading from disk -------------------------------------------------------------


def test_app_loads_models_from_a_directory(
    tmp_path: Path, test_only_bundle: ModelBundle, test_only_dataset: Dataset
) -> None:
    saved = save_bundle(test_only_bundle, tmp_path)
    with TestClient(create_app(model_dir=tmp_path)) as c:
        assert c.get("/health").json()["models_loaded"] == ["logreg"]
        r = c.post("/predict", json={"samples": [{"expression": _expr(test_only_dataset)}]})
        assert r.json()["model"]["version"] == saved.version


def test_app_reads_the_model_dir_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, test_only_bundle: ModelBundle
) -> None:
    save_bundle(test_only_bundle, tmp_path)
    monkeypatch.setenv(MODEL_DIR_ENV, str(tmp_path))
    with TestClient(create_app()) as c:
        assert c.get("/health").json()["models_loaded"] == ["logreg"]


def test_app_refuses_to_start_with_a_tampered_model(
    tmp_path: Path, test_only_bundle: ModelBundle
) -> None:
    save_bundle(test_only_bundle, tmp_path)
    _, meta_path = bundle_paths(tmp_path, "logreg")
    raw = json.loads(meta_path.read_text())
    raw["bundle_sha256"] = "0" * 64
    meta_path.write_text(json.dumps(raw))
    with pytest.raises(BundleError), TestClient(create_app(model_dir=tmp_path)):
        pass


def test_non_default_model_can_be_selected(
    test_only_bundle: ModelBundle, test_only_dataset: Dataset
) -> None:
    with TestClient(create_app(bundles={"other": test_only_bundle})) as c:
        assert c.get("/health").json()["default_model"] == "other"
        r = c.post(
            "/predict?model=other", json={"samples": [{"expression": _expr(test_only_dataset)}]}
        )
        assert r.status_code == 200
        assert np.isclose(sum(r.json()["predictions"][0]["probabilities"].values()), 1.0)
