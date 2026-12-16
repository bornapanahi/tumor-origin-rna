"""Model zoo: leakage-safe scikit-learn pipelines and their tuning grids.

Every model is wrapped in the same :class:`~sklearn.pipeline.Pipeline`::

    VarianceThreshold -> SelectKBest(ANOVA F) -> StandardScaler -> classifier

Because the whole pipeline is what gets fitted, cross-validation refits the
variance filter, the gene selection and the scaler on each training split only.
Nothing learned from a test fold ever reaches the model (no leakage).

Class imbalance (COAD has 78 of 801 samples) is handled with inverse-frequency
("balanced") class weights for every model, plus stratified folds in
:mod:`tumor_origin.evaluation`. ``logreg_unweighted`` is kept as an ablation to
show what the weighting changes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

#: The model chosen *before* looking at any results as the primary model for
#: explanations and headline reporting (simplest, most interpretable; TRIPOD+AI
#: asks for pre-specification). The others are comparisons.
PRIMARY_MODEL = "logreg"

#: Genes kept by SelectKBest; tuned in the inner loop. Version 0.1.0 used
#: (100, 500, 2000); the random forest then chose k=100, the grid's lower edge, in
#: every outer fold, so the grid now extends down to 10.
DEFAULT_K_GRID: tuple[int, ...] = (10, 25, 50, 100, 500, 2000)


class BalancedMLPClassifier(MLPClassifier):  # type: ignore[misc]
    """``MLPClassifier`` that applies balanced sample weights automatically.

    scikit-learn's MLP has no ``class_weight`` argument, so this subclass computes
    inverse-frequency sample weights from the labels it is fitted on (the training
    split only) and passes them to :meth:`MLPClassifier.fit`.
    """

    def fit(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", np.asarray(y))
        super().fit(X, y, sample_weight=sample_weight)
        return self


@dataclass(frozen=True)
class ModelSpec:
    """A named classifier factory plus its hyper-parameter grid (pipeline-prefixed)."""

    name: str
    label: str
    factory: Callable[[int], BaseEstimator]
    grid: dict[str, list[Any]] = field(default_factory=dict)


def _logreg(seed: int) -> BaseEstimator:
    # scikit-learn >= 1.10 parameterises the penalty as alpha = 1 / C.
    return LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=5000, random_state=seed)


def _logreg_unweighted(seed: int) -> BaseEstimator:
    return LogisticRegression(alpha=10.0, class_weight=None, max_iter=5000, random_state=seed)


def _svm(seed: int) -> BaseEstimator:
    # SVMs output margins, not probabilities. Platt (sigmoid) scaling is fitted with an
    # internal stratified 5-fold CV on the training split only (scikit-learn >= 1.9
    # replaces SVC(probability=True) with this wrapper).
    return CalibratedClassifierCV(
        SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=seed),
        method="sigmoid",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        ensemble=False,
    )


def _random_forest(seed: int) -> BaseEstimator:
    return RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=seed,
    )


def _gradient_boosting(seed: int) -> BaseEstimator:
    return HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_iter=200,
        early_stopping=False,
        class_weight="balanced",
        random_state=seed,
    )


def _mlp(seed: int) -> BaseEstimator:
    return BalancedMLPClassifier(
        hidden_layer_sizes=(64,),
        alpha=1e-2,
        learning_rate_init=1e-3,
        max_iter=500,
        random_state=seed,
    )


MODEL_SPECS: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in (
        ModelSpec(
            "logreg",
            "Logistic regression (L2)",
            _logreg,
            {"clf__alpha": [10.0, 1.0, 0.1, 0.01, 0.001]},
        ),
        ModelSpec(
            "svm",
            "SVM (RBF, Platt)",
            _svm,
            {"clf__estimator__C": [1.0, 10.0]},
        ),
        ModelSpec(
            "random_forest",
            "Random forest",
            _random_forest,
            {"clf__min_samples_leaf": [1, 3]},
        ),
        ModelSpec(
            "gradient_boosting",
            "Gradient boosting (hist)",
            _gradient_boosting,
            {"clf__max_depth": [3, None]},
        ),
        ModelSpec(
            "mlp",
            "Neural net (MLP, 64)",
            _mlp,
            {"clf__alpha": [1e-3, 1e-1]},
        ),
        ModelSpec(
            "logreg_unweighted",
            "Logistic regression, no class weights (ablation)",
            _logreg_unweighted,
            {"clf__alpha": [10.0, 1.0, 0.1, 0.01, 0.001]},
        ),
    )
}

#: The five main models (the unweighted ablation is opt-in).
MAIN_MODELS: tuple[str, ...] = (
    "logreg",
    "svm",
    "random_forest",
    "gradient_boosting",
    "mlp",
)


def get_spec(name: str) -> ModelSpec:
    try:
        return MODEL_SPECS[name]
    except KeyError:
        raise KeyError(f"unknown model '{name}'; choose from {sorted(MODEL_SPECS)}") from None


def build_pipeline(classifier: BaseEstimator, k: int = 500) -> Pipeline:
    """Wrap a classifier in the leakage-safe preprocessing pipeline."""
    return Pipeline(
        [
            ("variance", VarianceThreshold(threshold=0.0)),
            ("select", SelectKBest(score_func=f_classif, k=k)),
            ("scale", StandardScaler()),
            ("clf", classifier),
        ]
    )


def param_grid(spec: ModelSpec, k_grid: tuple[int, ...] = DEFAULT_K_GRID) -> dict[str, list[Any]]:
    """Full inner-loop grid: the model's own grid plus the number of genes kept."""
    grid: dict[str, list[Any]] = {"select__k": list(k_grid)}
    grid.update(spec.grid)
    return grid
