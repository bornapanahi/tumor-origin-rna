"""Explanations for fitted fold models: SHAP, permutation importance, stability.

Every explanation is computed per outer fold, on that fold's *held-out* samples,
using the pipeline that was tuned and fitted without them. Aggregating over folds
then shows which genes are consistently important (stable) rather than artefacts
of one split.

Gene names in the UCI extract are anonymised (``gene_0`` ... ``gene_20530``), so
the signatures reported here are column identifiers, not gene symbols.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from tumor_origin.evaluation import NestedCVResult

FloatArray = NDArray[np.float64]


def _transform_to_model_space(pipe: Pipeline, X: FloatArray) -> FloatArray:
    """Apply every pipeline step except the classifier."""
    out = X
    for _, step in pipe.steps[:-1]:
        out = step.transform(out)
    return np.asarray(out, dtype=np.float64)


def _selected_names(pipe: Pipeline, gene_names: NDArray[np.str_]) -> list[str]:
    kept_var = pipe.named_steps["variance"].get_support()
    kept_sel = pipe.named_steps["select"].get_support()
    return [str(g) for g in gene_names[kept_var][kept_sel]]


def selected_gene_names(pipe: Pipeline, gene_names: list[str]) -> list[str]:
    """Names of the genes that reach the classifier, in model-space column order."""
    return _selected_names(pipe, np.asarray(gene_names))


def model_space_mean(pipe: Pipeline, X_train: FloatArray) -> FloatArray:
    """Mean of the training data after preprocessing (the SHAP background mean)."""
    return _transform_to_model_space(pipe, X_train).mean(axis=0)


@dataclass(frozen=True)
class LinearContributions:
    """Exact per-sample additive explanation of a linear classifier's class scores.

    For each sample ``i`` and class ``c``::

        score[i, c] = baseline[c] + per_gene[i, :, c].sum()

    where ``score`` is the classifier's linear decision value (the multinomial
    logit fed into the softmax) and ``per_gene[i, j, c] = w[c, j] * (z[i, j] - m[j])``
    with ``z`` the preprocessed sample and ``m`` the training-data mean in the same
    space. This is what ``shap.LinearExplainer`` returns for a linear model with an
    independent-features background, computed directly so a single request does not
    need the training data.
    """

    genes: list[str]
    baseline: FloatArray  # (n_classes,)
    per_gene: FloatArray  # (n_samples, n_genes_selected, n_classes)


def linear_contributions(
    pipe: Pipeline, X: FloatArray, background_mean: FloatArray, gene_names: list[str]
) -> LinearContributions:
    """Per-sample, per-gene, per-class contributions for a fitted linear pipeline."""
    clf = pipe.named_steps["clf"]
    if not hasattr(clf, "coef_") or not hasattr(clf, "intercept_"):
        raise TypeError(f"{type(clf).__name__} is not a linear model; no exact contributions")
    coef = np.asarray(clf.coef_, dtype=np.float64)
    intercept = np.asarray(clf.intercept_, dtype=np.float64)
    if coef.shape[0] == 1:  # binary: sklearn stores one row for the positive class
        coef = np.vstack([-coef, coef])
        intercept = np.concatenate([-intercept, intercept])
    Z = _transform_to_model_space(pipe, X)
    if Z.shape[1] != coef.shape[1] or background_mean.shape != (coef.shape[1],):
        raise ValueError("background mean does not match the fitted model's selected genes")
    per_gene = (Z - background_mean)[:, :, None] * coef.T[None, :, :]
    baseline = intercept + coef @ background_mean
    return LinearContributions(
        genes=selected_gene_names(pipe, gene_names), baseline=baseline, per_gene=per_gene
    )


@dataclass
class FoldImportance:
    """Importance of each selected gene in one outer fold.

    ``shap`` has one column per class (mean |SHAP| on the held-out fold) and
    ``permutation`` is the mean increase in log loss when that gene is shuffled.
    """

    fold: int
    shap: pd.DataFrame
    permutation: pd.Series


def linear_shap(
    pipe: Pipeline,
    X_train: FloatArray,
    X_test: FloatArray,
    gene_names: list[str],
    classes: list[str],
) -> pd.DataFrame:
    """Mean |SHAP| per gene and class for a linear classifier (``shap.LinearExplainer``)."""
    import shap

    Z_train = _transform_to_model_space(pipe, X_train)
    Z_test = _transform_to_model_space(pipe, X_test)
    clf = pipe.named_steps["clf"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Use every training sample as background (no random subsampling), so the
        # result is deterministic. Linear SHAP is exact given the background mean.
        masker = shap.maskers.Independent(Z_train, max_samples=len(Z_train))
        explainer = shap.LinearExplainer(clf, masker)
        values = explainer.shap_values(Z_test)
    arr = np.asarray(values, dtype=np.float64)
    # shap returns (n_samples, n_features, n_classes) for multiclass linear models;
    # older versions return a list of (n_samples, n_features) arrays per class.
    if arr.ndim == 3 and arr.shape[0] == len(classes) and arr.shape[2] != len(classes):
        arr = np.moveaxis(arr, 0, 2)
    if arr.ndim != 3:
        raise ValueError(f"unexpected SHAP value shape {arr.shape}")
    mean_abs = np.abs(arr).mean(axis=0)
    return pd.DataFrame(mean_abs, index=gene_names, columns=classes)


def fold_importances(
    result: NestedCVResult,
    X: pd.DataFrame,
    *,
    n_repeats: int = 10,
    seed: int = 42,
    with_shap: bool = True,
    n_jobs: int = 1,
) -> list[FoldImportance]:
    """SHAP (linear models) and permutation importance for every outer fold."""
    X_np = X.to_numpy(dtype=np.float64)
    names = np.asarray(X.columns.astype(str))
    out: list[FoldImportance] = []
    for f in result.folds:
        pipe = f.estimator
        genes = _selected_names(pipe, names)
        X_tr, X_te = X_np[f.train_idx], X_np[f.test_idx]
        y_te = result.y_true[f.test_idx]

        Z_te = _transform_to_model_space(pipe, X_te)
        perm = permutation_importance(
            pipe.named_steps["clf"],
            Z_te,
            y_te,
            scoring="neg_log_loss",
            n_repeats=n_repeats,
            random_state=seed + f.fold,
            n_jobs=n_jobs,
        )
        perm_s = pd.Series(perm.importances_mean, index=genes, dtype=float)

        if with_shap:
            shap_df = linear_shap(pipe, X_tr, X_te, genes, result.classes)
        else:
            shap_df = pd.DataFrame(index=genes, columns=result.classes, dtype=float)
        out.append(FoldImportance(fold=f.fold, shap=shap_df, permutation=perm_s))
    return out


def aggregate_shap(importances: list[FoldImportance]) -> pd.DataFrame:
    """Mean |SHAP| per gene and class across folds (0 where a fold dropped the gene)."""
    frames = [imp.shap for imp in importances]
    combined = pd.concat(frames, keys=range(len(frames))).fillna(0.0)
    total = combined.groupby(level=1).sum() / len(frames)
    total["overall"] = total.sum(axis=1)
    return total.sort_values("overall", ascending=False)


def aggregate_permutation(importances: list[FoldImportance]) -> pd.Series:
    frame = pd.concat([imp.permutation for imp in importances], axis=1).fillna(0.0)
    return frame.mean(axis=1).sort_values(ascending=False)


def top_k_sets(scores: list[pd.Series], k: int) -> list[set[str]]:
    return [set(s.sort_values(ascending=False).index[:k]) for s in scores]


def mean_pairwise_jaccard(sets: list[set[str]]) -> float:
    """Average Jaccard index over all pairs of sets (1 = identical top lists)."""
    pairs = list(itertools.combinations(sets, 2))
    if not pairs:
        return float("nan")
    return float(np.mean([len(a & b) / len(a | b) if a | b else 1.0 for a, b in pairs]))


def mean_pairwise_spearman(scores: list[pd.Series]) -> float:
    """Average Spearman correlation of two folds' importances over the genes both kept."""
    vals: list[float] = []
    for a, b in itertools.combinations(scores, 2):
        common = a.index.intersection(b.index)
        if len(common) < 3:
            continue
        ra = a.loc[common].rank().to_numpy(dtype=float)
        rb = b.loc[common].rank().to_numpy(dtype=float)
        if ra.std() == 0 or rb.std() == 0:
            continue
        vals.append(float(np.corrcoef(ra, rb)[0, 1]))
    return float(np.mean(vals)) if vals else float("nan")


def correlated_overlap(sets: list[set[str]], X: pd.DataFrame, threshold: float = 0.8) -> float:
    """Correlation-aware top-k agreement, averaged over pairs of folds.

    For folds A and B, a gene in A's top-k counts as recovered when B's top-k holds the
    same gene or one whose expression correlates with it at ``|Pearson r| >= threshold``
    across all samples (a label-free, descriptive similarity). The score is the mean
    recovered fraction in both directions. Unlike Jaccard, two lists that pick different
    members of one co-expressed module still agree.
    """
    genes = sorted(set().union(*sets))
    if not genes:
        return float("nan")
    corr = np.abs(np.nan_to_num(np.corrcoef(X[genes].to_numpy(dtype=float), rowvar=False)))
    pos = {g: i for i, g in enumerate(genes)}
    vals: list[float] = []
    for a, b in itertools.combinations(sets, 2):
        for src, dst in ((a, b), (b, a)):
            if not src:
                continue
            di = [pos[g] for g in dst]
            hits = sum(1 for g in src if g in dst or corr[pos[g], di].max() >= threshold)
            vals.append(hits / len(src))
    return float(np.mean(vals)) if vals else float("nan")


def stability_table(
    importances: list[FoldImportance],
    ks: tuple[int, ...] = (10, 20, 50),
    X: pd.DataFrame | None = None,
    corr_threshold: float = 0.8,
) -> dict[str, float]:
    """Fold-to-fold agreement of the top-k genes, for SHAP and permutation rankings.

    With ``X``, also the correlation-aware overlap (:func:`correlated_overlap`); the
    Spearman correlation of whole rankings is always included.
    """
    shap_scores = [imp.shap.sum(axis=1) for imp in importances]
    perm_scores = [imp.permutation for imp in importances]
    out: dict[str, float] = {
        "shap_spearman": mean_pairwise_spearman(shap_scores),
        "perm_spearman": mean_pairwise_spearman(perm_scores),
        "corr_threshold": corr_threshold,
    }
    for k in ks:
        shap_sets = top_k_sets(shap_scores, k)
        perm_sets = top_k_sets(perm_scores, k)
        out[f"shap_top{k}_jaccard"] = mean_pairwise_jaccard(shap_sets)
        out[f"perm_top{k}_jaccard"] = mean_pairwise_jaccard(perm_sets)
        if X is not None:
            out[f"shap_top{k}_corr_overlap"] = correlated_overlap(shap_sets, X, corr_threshold)
            out[f"perm_top{k}_corr_overlap"] = correlated_overlap(perm_sets, X, corr_threshold)
    # agreement between the two methods on the aggregated ranking
    agg_shap = aggregate_shap(importances)["overall"]
    agg_perm = aggregate_permutation(importances)
    for k in ks:
        a = set(agg_shap.index[:k])
        b = set(agg_perm.index[:k])
        out[f"shap_vs_perm_top{k}_overlap"] = len(a & b) / k
    return out


def class_signatures(
    shap_agg: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    classes: list[str],
    top_n: int = 10,
) -> pd.DataFrame:
    """Top genes per class by mean |SHAP|, with direction from class mean expression.

    ``direction`` is "up" when the gene's mean expression in that class is higher
    than in the other classes (a descriptive check on the full data, not used for
    any modelling decision).
    """
    rows = []
    for c in classes:
        top = shap_agg[c].sort_values(ascending=False).head(top_n)
        in_c = (y == c).to_numpy()
        for rank, (gene, value) in enumerate(top.items(), start=1):
            col = X[str(gene)].to_numpy(dtype=float)
            mean_in = float(col[in_c].mean())
            mean_out = float(col[~in_c].mean())
            rows.append(
                {
                    "class": c,
                    "rank": rank,
                    "gene": gene,
                    "mean_abs_shap": float(value),
                    "mean_expr_in_class": mean_in,
                    "mean_expr_other": mean_out,
                    "direction": "up" if mean_in > mean_out else "down",
                }
            )
    return pd.DataFrame(rows)
