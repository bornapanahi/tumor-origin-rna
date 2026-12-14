"""FastAPI prediction service: ``/predict``, ``/health``, ``/models``.

Run it with ``tumor-origin serve`` (or ``uvicorn tumor_origin.api:app``) after
training a model with ``tumor-origin train``. Models are loaded from the directory
in ``TUMOR_ORIGIN_MODEL_DIR`` (default ``models/``) when the app starts.

Research and education only. Not medical advice and not a diagnostic tool.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Self

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tumor_origin import DISCLAIMER, __version__
from tumor_origin.models import PRIMARY_MODEL
from tumor_origin.serving import (
    GENE_NAME_NOTE,
    InputValidationError,
    ModelBundle,
    align_mapping,
    check_values,
    load_all,
    predict,
)

MODEL_DIR_ENV = "TUMOR_ORIGIN_MODEL_DIR"
DEFAULT_MODEL_DIR = Path("models")

#: Most samples accepted in one request (each sample is ~20,000 numbers).
MAX_BATCH = 32
MAX_TOP_K = 50

API_DESCRIPTION = f"""
**{DISCLAIMER}**

Predicts which of five TCGA tumor types (BRCA, COAD, KIRC, LUAD, PRAD) an RNA-Seq
expression profile most resembles, using a model trained on the UCI 401 extract of
the TCGA PANCAN HiSeq data (801 samples, 20,531 genes). The model has only ever seen
these five types: it cannot say "none of these", and its probabilities are only
meaningful for samples processed the same way as the training data.

{GENE_NAME_NOTE}

Run `tumor-origin train` to create a model before starting the service.
"""

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


# ----- schemas -----------------------------------------------------------------------


class SampleIn(BaseModel):
    """One expression profile. Give exactly one of ``expression`` or ``values``."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str | None = Field(
        default=None, max_length=200, description="Optional identifier echoed back."
    )
    expression: dict[str, FiniteFloat] | None = Field(
        default=None,
        description="Gene name -> expression value, for every gene the model was trained "
        "on (any order). Names as in GET /models/{name}/genes.",
    )
    values: list[FiniteFloat] | None = Field(
        default=None,
        description="Expression values in exactly the order of GET /models/{name}/genes.",
    )

    @model_validator(mode="after")
    def _exactly_one_input(self) -> Self:
        if (self.expression is None) == (self.values is None):
            raise ValueError("give exactly one of 'expression' or 'values'")
        return self


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    samples: list[SampleIn] = Field(min_length=1, max_length=MAX_BATCH)
    top_k: int = Field(
        default=10,
        ge=0,
        le=MAX_TOP_K,
        description="How many top contributing genes to return per sample (0 = none).",
    )


class GeneContributionOut(BaseModel):
    gene: str = Field(description="Anonymised gene identifier (not a gene symbol).")
    contribution: float = Field(
        description="Additive contribution to the predicted class's logit, relative to "
        "the average training sample. Positive values push towards the predicted class."
    )
    value: float = Field(description="The submitted expression value for this gene.")


class SamplePrediction(BaseModel):
    sample_id: str | None
    predicted_class: str
    probabilities: dict[str, float]
    top_genes: list[GeneContributionOut]
    n_genes_outside_training_range: int
    warnings: list[str]


class ModelSummary(BaseModel):
    name: str
    label: str
    version: str = Field(description="First 12 hex digits of the model file's SHA-256.")
    trained_at: str
    classes: list[str]
    n_genes: int
    n_selected_genes: int
    explainable: bool


class PredictResponse(BaseModel):
    disclaimer: str
    model: ModelSummary
    predictions: list[SamplePrediction]
    explanation_method: str | None
    gene_name_note: str


class HealthResponse(BaseModel):
    status: str
    version: str
    models_loaded: list[str]
    default_model: str | None
    disclaimer: str


class ModelInfo(BaseModel):
    name: str
    is_default: bool
    version: str
    metadata: dict[str, Any]


class ModelsResponse(BaseModel):
    disclaimer: str
    models: list[ModelInfo]


class GenesResponse(BaseModel):
    model: str
    n_genes: int
    genes: list[str]
    gene_name_note: str


# ----- app ---------------------------------------------------------------------------


def _summary(bundle: ModelBundle) -> ModelSummary:
    meta = bundle.metadata
    return ModelSummary(
        name=meta.model,
        label=meta.label,
        version=bundle.version,
        trained_at=meta.trained_at,
        classes=meta.classes,
        n_genes=len(meta.gene_names),
        n_selected_genes=meta.n_selected_genes,
        explainable=meta.explainable,
    )


def default_model_name(bundles: Mapping[str, ModelBundle]) -> str | None:
    """The pre-specified primary model if loaded, else the first by name."""
    if PRIMARY_MODEL in bundles:
        return PRIMARY_MODEL
    return min(bundles) if bundles else None


def create_app(
    *,
    model_dir: Path | None = None,
    bundles: Mapping[str, ModelBundle] | None = None,
) -> FastAPI:
    """Build the app. Pass ``bundles`` directly (tests) or a ``model_dir`` to load from.

    With neither, the directory comes from ``TUMOR_ORIGIN_MODEL_DIR`` (default
    ``models/``) and is read when the app starts.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if bundles is not None:
            app.state.bundles = dict(bundles)
        else:
            directory = model_dir or Path(os.environ.get(MODEL_DIR_ENV, DEFAULT_MODEL_DIR))
            app.state.bundles = load_all(directory)
            app.state.model_dir = directory
        yield

    app = FastAPI(
        title="Tumor Origin from RNA (research only)",
        version=__version__,
        description=API_DESCRIPTION,
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default handler echoes the offending input back. That breaks on NaN
        # (not valid JSON) and would return ~20,000 numbers, so report location and
        # message only.
        errors = [
            {"loc": list(e.get("loc", ())), "msg": str(e.get("msg", "")), "type": e.get("type")}
            for e in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})

    @app.middleware("http")
    async def research_only_header(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers["X-Research-Use-Only"] = "true"
        return response

    def loaded(request: Request) -> dict[str, ModelBundle]:
        state: dict[str, ModelBundle] = request.app.state.bundles
        return state

    def pick(request: Request, name: str | None) -> ModelBundle:
        all_bundles = loaded(request)
        if not all_bundles:
            raise HTTPException(
                status_code=503,
                detail="No model is loaded. Train one with `tumor-origin train` and restart "
                "the service (see README).",
            )
        chosen = name or default_model_name(all_bundles)
        if chosen not in all_bundles:
            raise HTTPException(
                status_code=404,
                detail=f"model '{chosen}' is not loaded; available: {sorted(all_bundles)}",
            )
        return all_bundles[chosen]

    @app.get("/health", response_model=HealthResponse, summary="Service status")
    def health(request: Request) -> HealthResponse:
        all_bundles = loaded(request)
        return HealthResponse(
            status="ok" if all_bundles else "no_model",
            version=__version__,
            models_loaded=sorted(all_bundles),
            default_model=default_model_name(all_bundles),
            disclaimer=DISCLAIMER,
        )

    @app.get("/models", response_model=ModelsResponse, summary="Loaded models and metadata")
    def models(request: Request) -> ModelsResponse:
        all_bundles = loaded(request)
        default = default_model_name(all_bundles)
        return ModelsResponse(
            disclaimer=DISCLAIMER,
            models=[
                ModelInfo(
                    name=name,
                    is_default=name == default,
                    version=b.version,
                    metadata=b.metadata.summary(),
                )
                for name, b in sorted(all_bundles.items())
            ],
        )

    @app.get(
        "/models/{name}/genes",
        response_model=GenesResponse,
        summary="Gene order expected by `values`",
    )
    def genes(request: Request, name: str) -> GenesResponse:
        bundle = pick(request, name)
        return GenesResponse(
            model=bundle.name,
            n_genes=len(bundle.gene_names),
            genes=bundle.gene_names,
            gene_name_note=GENE_NAME_NOTE,
        )

    @app.post(
        "/predict",
        response_model=PredictResponse,
        summary="Predict tumor type (research only, not a diagnosis)",
        description=f"**{DISCLAIMER}** Returns per-class probabilities and, for linear "
        "models, the genes that contributed most to the predicted class.",
        responses={
            404: {"description": "Requested model is not loaded"},
            422: {"description": "Invalid input (gene set, count, or non-finite values)"},
            503: {"description": "No model loaded"},
        },
    )
    def predict_endpoint(
        request: Request,
        body: PredictRequest,
        model: Annotated[
            str | None, Query(description="Model name; default is the primary model.")
        ] = None,
    ) -> PredictResponse:
        bundle = pick(request, model)
        rows = []
        for i, sample in enumerate(body.samples):
            try:
                if sample.expression is not None:
                    rows.append(align_mapping(bundle, sample.expression))
                else:
                    assert sample.values is not None  # guaranteed by the schema validator
                    rows.append(check_values(bundle, sample.values))
            except InputValidationError as err:
                raise HTTPException(
                    status_code=422,
                    detail=[
                        {"loc": ["body", "samples", i], "msg": str(err), "type": "value_error"}
                    ],
                ) from None
        results = predict(bundle, np.vstack(rows), top_k=body.top_k)
        method = (
            "exact linear attribution (coefficient x centred, standardised expression)"
            if bundle.metadata.explainable and body.top_k > 0
            else None
        )
        return PredictResponse(
            disclaimer=DISCLAIMER,
            model=_summary(bundle),
            predictions=[
                SamplePrediction(
                    sample_id=sample.sample_id,
                    predicted_class=r.predicted_class,
                    probabilities=r.probabilities,
                    top_genes=[
                        GeneContributionOut(gene=g.gene, contribution=g.contribution, value=g.value)
                        for g in r.top_genes
                    ],
                    n_genes_outside_training_range=r.n_genes_outside_training_range,
                    warnings=r.warnings,
                )
                for sample, r in zip(body.samples, results, strict=True)
            ],
            explanation_method=method,
            gene_name_note=GENE_NAME_NOTE,
        )

    return app


#: ASGI entry point for ``uvicorn tumor_origin.api:app``. Models load at startup; a
#: corrupt or tampered model file stops the service with a ``BundleError``.
app = create_app()
