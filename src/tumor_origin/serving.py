"""Train, save, load and run a final model for prediction.

The nested cross-validation in :mod:`tumor_origin.evaluation` estimates how well the
*procedure* (tune on inner folds, refit) works. To serve predictions, that same
procedure is run once on all labeled samples: :func:`train_final_model` tunes the
pipeline's hyper-parameters with stratified inner CV on the full data and refits the
best pipeline on every sample. The nested-CV numbers are the performance estimate
for this model; the final model has no held-out data of its own.

Model files are never committed to git. ``tumor-origin train`` writes two files::

    models/<name>.joblib   fitted pipeline + arrays (pickle format, via joblib)
    models/<name>.json     metadata, including the SHA-256 of the .joblib file

:func:`load_bundle` checks that hash *before* unpickling. Pickle files can run code
when loaded, so only load model files you trained yourself.

Research and education only. Not medical advice and not a diagnostic tool.
"""

from __future__ import annotations

import json
import platform
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from numpy.typing import NDArray
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from tumor_origin import DISCLAIMER, __version__
from tumor_origin.data import Dataset, sha256_file
from tumor_origin.evaluation import encode_labels
from tumor_origin.explain import linear_contributions, model_space_mean, selected_gene_names
from tumor_origin.models import DEFAULT_K_GRID, build_pipeline, get_spec, param_grid

FloatArray = NDArray[np.float64]

#: Bumped whenever the on-disk layout changes; older files are refused.
BUNDLE_FORMAT_VERSION = 1

#: Shown wherever gene identifiers appear.
GENE_NAME_NOTE = (
    "Gene identifiers are the anonymised column names of the UCI extract (gene_0 ... "
    "gene_20530). They are not gene symbols, so no biological meaning is claimed."
)


class InputValidationError(ValueError):
    """Raised when a sample does not match the genes the model was trained on."""


class BundleError(RuntimeError):
    """Raised when a model file is missing, corrupt, or from an incompatible version."""


@dataclass(frozen=True)
class ModelMetadata:
    """Everything needed to describe and audit a trained model (stored as JSON)."""

    model: str
    label: str
    classes: list[str]
    gene_names: list[str]
    n_selected_genes: int
    best_params: dict[str, Any]
    inner_cv_log_loss: float
    inner_folds: int
    k_grid: list[int]
    seed: int
    n_train: int
    class_counts: dict[str, int]
    data_expression_sha256: str
    data_labels_sha256: str
    trained_at: str
    fit_seconds: float
    package_version: str = __version__
    sklearn_version: str = sklearn.__version__
    numpy_version: str = np.__version__
    python_version: str = platform.python_version()
    format_version: int = BUNDLE_FORMAT_VERSION
    explainable: bool = False
    tracker_run_id: str | None = None
    bundle_sha256: str | None = None
    disclaimer: str = DISCLAIMER
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """Metadata without the (long) gene list, for listings and API responses."""
        out = asdict(self)
        out.pop("gene_names")
        out["n_genes"] = len(self.gene_names)
        return out


@dataclass(frozen=True)
class ModelBundle:
    """A fitted pipeline plus the arrays needed to validate inputs and explain outputs."""

    pipeline: Pipeline
    metadata: ModelMetadata
    feature_min: FloatArray
    feature_max: FloatArray
    background_mean: FloatArray | None

    @property
    def name(self) -> str:
        return self.metadata.model

    @property
    def classes(self) -> list[str]:
        return self.metadata.classes

    @property
    def gene_names(self) -> list[str]:
        return self.metadata.gene_names

    @property
    def version(self) -> str:
        """Short content hash identifying this exact model file."""
        return (self.metadata.bundle_sha256 or "unsaved")[:12]


# ----- training ----------------------------------------------------------------------


def train_final_model(
    dataset: Dataset,
    model: str,
    *,
    seed: int = 42,
    inner_folds: int = 3,
    k_grid: tuple[int, ...] = DEFAULT_K_GRID,
    n_jobs: int = 1,
) -> ModelBundle:
    """Tune with stratified inner CV on all samples, then refit the best pipeline.

    This mirrors one outer fold of :func:`tumor_origin.evaluation.nested_cv`, using
    every sample as the training split. Gene selection and scaling are pipeline steps,
    so during tuning they are fitted on inner-training rows only.
    """
    spec = get_spec(model)
    X = dataset.X
    y_int, classes = encode_labels(dataset.y)
    X_np = X.to_numpy(dtype=np.float64)
    gene_names = [str(c) for c in X.columns]
    grid = param_grid(spec, tuple(k for k in k_grid if k <= X.shape[1]) or (X.shape[1],))
    search = GridSearchCV(
        build_pipeline(spec.factory(seed)),
        grid,
        scoring="neg_log_loss",
        cv=StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed),
        n_jobs=n_jobs,
        refit=True,
        error_score="raise",
    )
    start = time.perf_counter()
    search.fit(X_np, y_int)
    elapsed = time.perf_counter() - start
    pipe: Pipeline = search.best_estimator_

    clf = pipe.named_steps["clf"]
    explainable = hasattr(clf, "coef_") and hasattr(clf, "intercept_")
    background = model_space_mean(pipe, X_np) if explainable else None
    notes = [
        "Final model refit on all labeled samples; its expected performance is the "
        "nested cross-validation estimate in reports/results/summary.md.",
        GENE_NAME_NOTE,
    ]
    if not explainable:
        notes.append("Not a linear model: per-sample gene contributions are unavailable.")

    metadata = ModelMetadata(
        model=spec.name,
        label=spec.label,
        classes=classes,
        gene_names=gene_names,
        n_selected_genes=len(selected_gene_names(pipe, gene_names)),
        best_params={k: _jsonable(v) for k, v in search.best_params_.items()},
        inner_cv_log_loss=float(-search.best_score_),
        inner_folds=inner_folds,
        k_grid=list(k_grid),
        seed=seed,
        n_train=dataset.n_samples,
        class_counts=dataset.class_counts(),
        data_expression_sha256=dataset.expression_sha256,
        data_labels_sha256=dataset.labels_sha256,
        trained_at=datetime.now(UTC).isoformat(timespec="seconds"),
        fit_seconds=round(elapsed, 3),
        explainable=explainable,
        notes=notes,
    )
    return ModelBundle(
        pipeline=pipe,
        metadata=metadata,
        feature_min=X_np.min(axis=0),
        feature_max=X_np.max(axis=0),
        background_mean=background,
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


# ----- persistence -------------------------------------------------------------------


def bundle_paths(model_dir: Path, name: str) -> tuple[Path, Path]:
    """``(<dir>/<name>.joblib, <dir>/<name>.json)``."""
    return model_dir / f"{name}.joblib", model_dir / f"{name}.json"


def save_bundle(
    bundle: ModelBundle, model_dir: Path, *, tracker_run_id: str | None = None
) -> ModelBundle:
    """Write the bundle and its metadata; return the bundle with its hash filled in.

    Both files are written to temporary names first and then renamed, so a crash
    never leaves a half-written model next to valid metadata.
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    blob_path, meta_path = bundle_paths(model_dir, bundle.name)
    payload = {
        "format_version": BUNDLE_FORMAT_VERSION,
        "pipeline": bundle.pipeline,
        "feature_min": bundle.feature_min,
        "feature_max": bundle.feature_max,
        "background_mean": bundle.background_mean,
    }
    with tempfile.NamedTemporaryFile(dir=model_dir, suffix=".joblib.tmp", delete=False) as tmp:
        tmp_blob = Path(tmp.name)
    tmp_blob.chmod(0o644)
    joblib.dump(payload, tmp_blob, compress=3)
    digest = sha256_file(tmp_blob)
    meta = _replace_meta(bundle.metadata, bundle_sha256=digest, tracker_run_id=tracker_run_id)
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(asdict(meta), indent=2) + "\n")
    tmp_blob.replace(blob_path)
    tmp_meta.replace(meta_path)
    return ModelBundle(
        pipeline=bundle.pipeline,
        metadata=meta,
        feature_min=bundle.feature_min,
        feature_max=bundle.feature_max,
        background_mean=bundle.background_mean,
    )


def _replace_meta(meta: ModelMetadata, **changes: Any) -> ModelMetadata:
    data = asdict(meta)
    data.update(changes)
    return ModelMetadata(**data)


def read_metadata(meta_path: Path) -> ModelMetadata:
    """Read a model's JSON metadata without loading the model itself."""
    try:
        raw = json.loads(meta_path.read_text())
        meta = ModelMetadata(**raw)
    except FileNotFoundError:
        raise BundleError(f"model metadata not found: {meta_path}") from None
    except (json.JSONDecodeError, TypeError) as err:
        raise BundleError(f"invalid model metadata {meta_path}: {err}") from None
    if meta.format_version != BUNDLE_FORMAT_VERSION:
        raise BundleError(
            f"{meta_path} has format {meta.format_version}; this version reads "
            f"{BUNDLE_FORMAT_VERSION}. Retrain with `tumor-origin train`."
        )
    return meta


def load_bundle(model_dir: Path, name: str) -> ModelBundle:
    """Load ``<name>`` from ``model_dir`` after verifying the file's SHA-256."""
    blob_path, meta_path = bundle_paths(model_dir, name)
    meta = read_metadata(meta_path)
    if not blob_path.is_file():
        raise BundleError(f"model file not found: {blob_path}")
    digest = sha256_file(blob_path)
    if meta.bundle_sha256 != digest:
        raise BundleError(
            f"{blob_path} SHA-256 {digest} does not match its metadata "
            f"({meta.bundle_sha256}); refusing to load it"
        )
    payload = joblib.load(blob_path)
    if not isinstance(payload, dict) or payload.get("format_version") != BUNDLE_FORMAT_VERSION:
        raise BundleError(f"{blob_path} is not a tumor-origin model bundle")
    pipe = payload["pipeline"]
    if not isinstance(pipe, Pipeline):
        raise BundleError(f"{blob_path} does not contain a scikit-learn Pipeline")
    background = payload["background_mean"]
    return ModelBundle(
        pipeline=pipe,
        metadata=meta,
        feature_min=np.asarray(payload["feature_min"], dtype=np.float64),
        feature_max=np.asarray(payload["feature_max"], dtype=np.float64),
        background_mean=None if background is None else np.asarray(background, np.float64),
    )


def available_models(model_dir: Path) -> list[str]:
    """Names of models in ``model_dir`` that have both a metadata and a model file."""
    if not model_dir.is_dir():
        return []
    return sorted(
        p.stem for p in model_dir.glob("*.json") if bundle_paths(model_dir, p.stem)[0].is_file()
    )


def load_all(model_dir: Path) -> dict[str, ModelBundle]:
    """Load every model in ``model_dir``; raise :class:`BundleError` on the first bad one."""
    return {name: load_bundle(model_dir, name) for name in available_models(model_dir)}


# ----- input alignment ---------------------------------------------------------------


def _preview(items: Sequence[str] | set[str], n: int = 5) -> str:
    listed = sorted(items)[:n]
    more = len(items) - len(listed)
    return ", ".join(listed) + (f" (+{more} more)" if more > 0 else "")


def align_mapping(bundle: ModelBundle, expression: Mapping[str, float]) -> FloatArray:
    """Order a ``{gene: value}`` mapping by the model's gene order (exact gene set)."""
    expected = bundle.gene_names
    if len(expression) != len(expected) or set(expression) != set(expected):
        missing = set(expected) - set(expression)
        unexpected = set(expression) - set(expected)
        parts = [f"expected {len(expected)} genes, got {len(expression)}"]
        if missing:
            parts.append(f"{len(missing)} missing: {_preview(missing)}")
        if unexpected:
            parts.append(f"{len(unexpected)} unexpected: {_preview(unexpected)}")
        raise InputValidationError("; ".join(parts))
    row = np.fromiter((expression[g] for g in expected), dtype=np.float64, count=len(expected))
    return check_values(bundle, row)


def check_values(bundle: ModelBundle, values: Sequence[float] | FloatArray) -> FloatArray:
    """Validate a vector already in the model's gene order (length, finiteness)."""
    row = np.asarray(values, dtype=np.float64)
    if row.ndim != 1 or row.shape[0] != len(bundle.gene_names):
        raise InputValidationError(
            f"expected {len(bundle.gene_names)} values in model gene order, got {row.size}"
        )
    bad = ~np.isfinite(row)
    if bad.any():
        where = [bundle.gene_names[i] for i in np.flatnonzero(bad)]
        raise InputValidationError(
            f"{int(bad.sum())} non-finite values (NaN/inf): {_preview(where)}"
        )
    return row


def align_frame(bundle: ModelBundle, frame: pd.DataFrame) -> FloatArray:
    """Reorder a samples x genes frame to the model's gene order and validate it."""
    cols = [str(c) for c in frame.columns]
    if len(set(cols)) != len(cols):
        raise InputValidationError("duplicate gene columns in input")
    expected = bundle.gene_names
    if set(cols) != set(expected):
        missing = set(expected) - set(cols)
        unexpected = set(cols) - set(expected)
        raise InputValidationError(
            f"gene columns differ from the model: {len(missing)} missing "
            f"({_preview(missing)}), {len(unexpected)} unexpected ({_preview(unexpected)})"
        )
    non_numeric = [c for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])]
    if non_numeric:
        raise InputValidationError(
            f"non-numeric gene columns: {_preview([str(c) for c in non_numeric])}"
        )
    X = frame.set_axis(cols, axis=1)[expected].to_numpy(dtype=np.float64)
    bad = ~np.isfinite(X)
    if bad.any():
        raise InputValidationError(f"input has {int(bad.sum())} missing or non-finite values")
    return X


# ----- prediction --------------------------------------------------------------------


@dataclass(frozen=True)
class GeneContribution:
    gene: str
    contribution: float
    value: float


@dataclass(frozen=True)
class Prediction:
    """One sample's output. ``top_genes`` explain the predicted class."""

    predicted_class: str
    probabilities: dict[str, float]
    top_genes: list[GeneContribution]
    n_genes_outside_training_range: int
    warnings: list[str]


def predict(bundle: ModelBundle, X: FloatArray, *, top_k: int = 10) -> list[Prediction]:
    """Class probabilities, predicted class and top gene contributions for each row.

    Each row is predicted independently: nothing is fitted or normalised across the
    rows of a batch, so a sample's output does not depend on what it is sent with.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != len(bundle.gene_names):
        raise InputValidationError(
            f"expected shape (n, {len(bundle.gene_names)}), got {tuple(X.shape)}"
        )
    if not np.isfinite(X).all():
        raise InputValidationError("input has missing or non-finite values")
    if top_k < 0:
        raise ValueError("top_k must be >= 0")

    proba = np.asarray(bundle.pipeline.predict_proba(X), dtype=np.float64)
    pred_idx = proba.argmax(axis=1)
    col_index = {g: j for j, g in enumerate(bundle.gene_names)}
    contrib = None
    if top_k > 0 and bundle.metadata.explainable and bundle.background_mean is not None:
        contrib = linear_contributions(
            bundle.pipeline, X, bundle.background_mean, bundle.gene_names
        )

    outside = np.less(X, bundle.feature_min) | np.greater(X, bundle.feature_max)
    out: list[Prediction] = []
    for i in range(X.shape[0]):
        c = int(pred_idx[i])
        top: list[GeneContribution] = []
        if contrib is not None:
            vals = contrib.per_gene[i, :, c]
            order = np.argsort(-np.abs(vals), kind="stable")[:top_k]
            top = [
                GeneContribution(
                    gene=contrib.genes[j],
                    contribution=float(vals[j]),
                    value=float(X[i, col_index[contrib.genes[j]]]),
                )
                for j in order
            ]
        n_out = int(outside[i].sum())
        warnings: list[str] = []
        if n_out:
            warnings.append(
                f"{n_out} of {X.shape[1]} gene values are outside the range seen in "
                "training; the prediction may be unreliable for this sample."
            )
        out.append(
            Prediction(
                predicted_class=bundle.classes[c],
                probabilities={k: float(p) for k, p in zip(bundle.classes, proba[i], strict=True)},
                top_genes=top,
                n_genes_outside_training_range=n_out,
                warnings=warnings,
            )
        )
    return out
