"""Nested cross-validation and performance measures for multiclass probabilities.

Nested CV
---------
The outer loop (stratified K-fold) estimates performance. Inside each outer
training split, :class:`~sklearn.model_selection.GridSearchCV` tunes the pipeline
(including how many genes to keep) with its own stratified inner folds, scored by
log loss, a proper scoring rule. The tuned pipeline is refit on the outer training
split and predicts the untouched outer test split. Each sample therefore gets
exactly one out-of-fold (OOF) probability vector from a model that never saw it.

Measures
--------
Following Van Calster et al. (Lancet Digit Health 2025; arXiv 2412.10288), which
recommends AUROC, a calibration plot, decision curves (net benefit) and probability
distributions per outcome category. That paper covers binary outcomes; here each
class is treated one-vs-rest (OvR) and multiclass proper scores (log loss, Brier)
are added.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from tumor_origin.models import DEFAULT_K_GRID, build_pipeline, get_spec, param_grid
from tumor_origin.seed import derive_seeds

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Probabilities are clipped to [EPS, 1 - EPS] before taking logits.
EPS = 1e-6


@dataclass
class FoldResult:
    """What one outer fold produced."""

    fold: int
    train_idx: IntArray
    test_idx: IntArray
    best_params: dict[str, Any]
    inner_best_score: float
    selected_genes: list[str]
    fit_seconds: float
    estimator: Pipeline


@dataclass
class NestedCVResult:
    """Out-of-fold predictions plus per-fold details for one model."""

    model: str
    classes: list[str]
    y_true: IntArray
    proba: FloatArray
    folds: list[FoldResult] = field(default_factory=list)

    @property
    def y_pred(self) -> IntArray:
        return np.asarray(self.proba.argmax(axis=1), dtype=np.int64)


def encode_labels(y: pd.Series, classes: Sequence[str] | None = None) -> tuple[IntArray, list[str]]:
    """Map string labels to 0..K-1 using sorted class names."""
    cls = sorted(str(c) for c in y.unique()) if classes is None else list(classes)
    lookup = {c: i for i, c in enumerate(cls)}
    return np.asarray([lookup[str(v)] for v in y], dtype=np.int64), cls


def nested_cv(
    X: pd.DataFrame,
    y: pd.Series,
    model: str,
    *,
    seed: int = 42,
    outer_folds: int = 5,
    inner_folds: int = 3,
    k_grid: tuple[int, ...] = DEFAULT_K_GRID,
    n_jobs: int = 1,
    progress: Callable[[str], None] | None = None,
) -> NestedCVResult:
    """Run leakage-free nested CV for one model and return OOF probabilities.

    Scaling and gene selection are steps of the pipeline, so they are fitted on the
    inner training splits during tuning and on the outer training split for the
    final fold model, never on held-out samples.
    """
    spec = get_spec(model)
    y_int, classes = encode_labels(y)
    n_genes = X.shape[1]
    grid = param_grid(spec, tuple(k for k in k_grid if k <= n_genes) or (n_genes,))
    outer_seed, *fold_seeds = derive_seeds(seed, outer_folds + 1)
    outer = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=outer_seed)

    X_np = X.to_numpy(dtype=np.float64)
    gene_names = np.asarray(X.columns.astype(str))
    proba = np.full((len(y_int), len(classes)), np.nan)
    result = NestedCVResult(model=model, classes=classes, y_true=y_int, proba=proba)

    for fold, (train_idx, test_idx) in enumerate(outer.split(X_np, y_int)):
        fold_seed = fold_seeds[fold]
        inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=fold_seed)
        search = GridSearchCV(
            build_pipeline(spec.factory(fold_seed)),
            grid,
            scoring="neg_log_loss",
            cv=inner,
            n_jobs=n_jobs,
            refit=True,
            error_score="raise",
        )
        start = time.perf_counter()
        search.fit(X_np[train_idx], y_int[train_idx])
        elapsed = time.perf_counter() - start
        best: Pipeline = search.best_estimator_
        proba[test_idx] = best.predict_proba(X_np[test_idx])

        kept_var = best.named_steps["variance"].get_support()
        kept_sel = best.named_steps["select"].get_support()
        selected = gene_names[kept_var][kept_sel].tolist()
        result.folds.append(
            FoldResult(
                fold=fold,
                train_idx=np.asarray(train_idx, dtype=np.int64),
                test_idx=np.asarray(test_idx, dtype=np.int64),
                best_params=dict(search.best_params_),
                inner_best_score=float(search.best_score_),
                selected_genes=selected,
                fit_seconds=elapsed,
                estimator=best,
            )
        )
        if progress is not None:
            progress(
                f"{model} fold {fold + 1}/{outer_folds}: {search.best_params_} ({elapsed:.1f}s)"
            )

    if np.isnan(proba).any():
        raise RuntimeError("some samples received no out-of-fold prediction")
    return result


# ----- scalar metrics ----------------------------------------------------------------


def one_hot(y: IntArray, n_classes: int) -> FloatArray:
    out = np.zeros((len(y), n_classes))
    out[np.arange(len(y)), y] = 1.0
    return out


def multiclass_brier(y: IntArray, proba: FloatArray) -> float:
    """Mean over samples of sum_k (p_k - 1[y=k])^2. 0 is perfect, 2 is worst."""
    return float(np.mean(np.sum((proba - one_hot(y, proba.shape[1])) ** 2, axis=1)))


def point_metrics(y: IntArray, proba: FloatArray, classes: Sequence[str]) -> dict[str, float]:
    """Headline and per-class metrics computed on one set of predictions."""
    k = len(classes)
    labels = list(range(k))
    pred = proba.argmax(axis=1)
    out: dict[str, float] = {
        "log_loss": float(log_loss(y, proba, labels=labels)),
        "brier": multiclass_brier(y, proba),
        "auroc_macro_ovr": float(
            roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=labels)
        ),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
    }
    recalls = recall_score(y, pred, average=None, labels=labels, zero_division=0)
    for i, c in enumerate(classes):
        y_bin = (y == i).astype(int)
        if 0 < y_bin.sum() < len(y_bin):
            out[f"auroc_{c}"] = float(roc_auc_score(y_bin, proba[:, i]))
        out[f"recall_{c}"] = float(recalls[i])
    return out


def bootstrap_ci(
    y: IntArray,
    proba: FloatArray,
    classes: Sequence[str],
    *,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap CIs for :func:`point_metrics`, resampling samples.

    Resampling the pooled OOF predictions captures sampling variability of the
    test set but not the variability of refitting the models, so the intervals
    are, if anything, too narrow. Resamples missing a class are skipped.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    draws: dict[str, list[float]] = {}
    k = len(classes)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < k:
            continue
        for key, value in point_metrics(yb, proba[idx], classes).items():
            draws.setdefault(key, []).append(value)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        key: (float(np.percentile(vals, lo)), float(np.percentile(vals, hi)))
        for key, vals in draws.items()
    }


def fold_metrics(result: NestedCVResult) -> list[dict[str, float]]:
    """Metrics computed separately on each outer test fold."""
    return [
        point_metrics(result.y_true[f.test_idx], result.proba[f.test_idx], result.classes)
        for f in result.folds
    ]


# ----- calibration -------------------------------------------------------------------


def _logit(p: FloatArray) -> FloatArray:
    q = np.clip(p, EPS, 1 - EPS)
    return np.asarray(np.log(q / (1 - q)), dtype=np.float64)


@dataclass(frozen=True)
class CalibrationStats:
    """One-vs-rest calibration summary for one class."""

    cls: str
    mean_predicted: float
    observed_rate: float
    intercept: float
    slope: float
    ece: float
    ece_adaptive: float
    separated: bool


def calibration_ovr(
    y: IntArray, proba: FloatArray, classes: Sequence[str], n_bins: int = 10
) -> list[CalibrationStats]:
    """Per-class OvR calibration: calibration-in-the-large, slope, and binned ECE.

    * slope: coefficient b in logit P(y=k) = a + b * logit(p_k) (ideal 1).
    * intercept: a with the slope fixed at 1 (calibration in the large, ideal 0).
    * ece: weighted mean |observed - predicted| over equal-width bins.
    * ece_adaptive: the same over equal-mass (quantile) bins. With predictions piled at
      0 and 1, equal-width ECE is dominated by the two end bins and is small by
      construction; equal-mass bins spread the samples evenly, which is less
      flattering (but most bins still hold near-0 predictions when the class is rare).

    When predictions perfectly separate the class from the rest, the maximum
    likelihood slope does not exist; ``separated`` flags that case and the slope
    reported is from a lightly penalised fit (alpha=1e-4), so treat it as unstable.
    """
    stats: list[CalibrationStats] = []
    for i, c in enumerate(classes):
        y_bin = (y == i).astype(int)
        p = proba[:, i]
        lp = _logit(p)
        pos, neg = lp[y_bin == 1], lp[y_bin == 0]
        separated = bool(pos.min() > neg.max()) if len(pos) and len(neg) else True

        slope_fit = LogisticRegression(alpha=1e-4, max_iter=10000).fit(lp.reshape(-1, 1), y_bin)
        slope = float(slope_fit.coef_[0, 0])
        intercept = _intercept_with_offset(y_bin, lp)

        edges = np.linspace(0.0, 1.0, n_bins + 1)
        which = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
        ece = 0.0
        for b in range(n_bins):
            mask = which == b
            if mask.any():
                ece += mask.mean() * abs(y_bin[mask].mean() - p[mask].mean())
        stats.append(
            CalibrationStats(
                cls=c,
                mean_predicted=float(p.mean()),
                observed_rate=float(y_bin.mean()),
                intercept=intercept,
                slope=slope,
                ece=float(ece),
                ece_adaptive=adaptive_ece(y_bin, p, n_bins),
                separated=separated,
            )
        )
    return stats


def adaptive_ece(y_bin: IntArray, p: FloatArray, n_bins: int = 10) -> float:
    """ECE over equal-mass bins: samples sorted by ``p`` and split into ``n_bins`` groups."""
    order = np.argsort(p, kind="stable")
    ece = 0.0
    for chunk in np.array_split(order, n_bins):
        if len(chunk):
            ece += len(chunk) / len(p) * abs(float(y_bin[chunk].mean()) - float(p[chunk].mean()))
    return float(ece)


def _intercept_with_offset(y_bin: IntArray, offset: FloatArray, iters: int = 50) -> float:
    """Newton solve for a in logit P(y=1) = a + offset (calibration-in-the-large)."""
    a = 0.0
    for _ in range(iters):
        mu = 1.0 / (1.0 + np.exp(-(a + offset)))
        grad = float(np.sum(y_bin - mu))
        hess = float(np.sum(mu * (1 - mu)))
        if hess < 1e-12:
            break
        step = grad / hess
        a += step
        if abs(step) < 1e-10:
            break
    return float(a)


def reliability_curve(
    y_bin: IntArray, p: FloatArray, n_bins: int = 10
) -> tuple[FloatArray, FloatArray, IntArray]:
    """Equal-width bins: (mean predicted, observed fraction, count) for non-empty bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    mp, obs, cnt = [], [], []
    for b in range(n_bins):
        mask = which == b
        if mask.any():
            mp.append(p[mask].mean())
            obs.append(y_bin[mask].mean())
            cnt.append(int(mask.sum()))
    return np.asarray(mp), np.asarray(obs), np.asarray(cnt, dtype=np.int64)


# ----- selective prediction (abstention) --------------------------------------------


@dataclass(frozen=True)
class RiskCoverage:
    """Selective-prediction curve: keep the most confident samples, abstain on the rest.

    Samples are ranked by confidence (the largest class probability). ``coverage[j]``
    is the fraction kept after the ``j + 1`` most confident samples; ``error[j]`` is
    the misclassification rate and ``log_loss[j]`` the mean log loss among them.
    """

    coverage: FloatArray
    error: FloatArray
    log_loss: FloatArray
    aurc: float  # area under the error-coverage curve (lower is better)

    def error_at(self, coverage: float) -> float:
        """Error rate among the most confident ``coverage`` fraction of samples."""
        j = max(int(np.ceil(coverage * len(self.coverage))) - 1, 0)
        return float(self.error[j])

    def coverage_at_zero_error(self) -> float:
        """Largest coverage at which no kept sample is misclassified (0 if none)."""
        ok = np.flatnonzero(self.error == 0)
        if len(ok) == 0 or ok[0] != 0:
            return 0.0
        breaks = np.flatnonzero(self.error > 0)
        last = breaks[0] - 1 if len(breaks) else len(self.error) - 1
        return float(self.coverage[last])


def risk_coverage(y: IntArray, proba: FloatArray) -> RiskCoverage:
    """Risk-coverage curve for a closed-set classifier that may abstain.

    Ties in confidence are broken by sample order (stable sort), so the curve is
    deterministic.
    """
    conf = proba.max(axis=1)
    order = np.argsort(-conf, kind="stable")
    wrong = (proba.argmax(axis=1) != y)[order].astype(np.float64)
    p_true = np.clip(proba[np.arange(len(y)), y], EPS, 1.0)[order]
    nll = -np.log(p_true)
    kept = np.arange(1, len(y) + 1, dtype=np.float64)
    error = np.cumsum(wrong) / kept
    return RiskCoverage(
        coverage=kept / len(y),
        error=error,
        log_loss=np.cumsum(nll) / kept,
        aurc=float(error.mean()),
    )


def misclassified(result: NestedCVResult, sample_ids: Sequence[str]) -> list[dict[str, Any]]:
    """Every out-of-fold error: sample id, true and predicted class, and the probabilities."""
    rows: list[dict[str, Any]] = []
    for i in np.flatnonzero(result.y_pred != result.y_true):
        rows.append(
            {
                "sample": str(sample_ids[int(i)]),
                "true": result.classes[int(result.y_true[i])],
                "predicted": result.classes[int(result.y_pred[i])],
                "p_true": float(result.proba[i, result.y_true[i]]),
                "p_predicted": float(result.proba[i, result.y_pred[i]]),
            }
        )
    return rows


# ----- decision curves ---------------------------------------------------------------


def net_benefit(y_bin: IntArray, p: FloatArray, thresholds: FloatArray) -> FloatArray:
    """Net benefit of 'act if p >= t' (Vickers & Elkin 2006): TP/n - FP/n * t/(1-t)."""
    n = len(y_bin)
    out = np.empty(len(thresholds))
    for j, t in enumerate(thresholds):
        act = p >= t
        tp = np.sum(act & (y_bin == 1))
        fp = np.sum(act & (y_bin == 0))
        out[j] = tp / n - fp / n * (t / (1 - t))
    return out


def net_benefit_treat_all(y_bin: IntArray, thresholds: FloatArray) -> FloatArray:
    prev = float(np.mean(y_bin))
    return np.asarray(prev - (1 - prev) * thresholds / (1 - thresholds), dtype=np.float64)


# ----- summaries ---------------------------------------------------------------------


def confusion(result: NestedCVResult) -> pd.DataFrame:
    labels = list(range(len(result.classes)))
    cm = confusion_matrix(result.y_true, result.y_pred, labels=labels)
    return pd.DataFrame(cm, index=result.classes, columns=result.classes)


def gene_selection_frequency(result: NestedCVResult) -> pd.Series:
    """Fraction of outer folds whose tuned pipeline kept each gene."""
    counts: dict[str, int] = {}
    for f in result.folds:
        for g in f.selected_genes:
            counts[g] = counts.get(g, 0) + 1
    n = len(result.folds)
    return pd.Series({g: c / n for g, c in counts.items()}, dtype=float).sort_values(
        ascending=False
    )
