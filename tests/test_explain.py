"""Explanations: SHAP/permutation per fold, stability, signatures."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tumor_origin.evaluation import nested_cv
from tumor_origin.explain import (
    aggregate_permutation,
    aggregate_shap,
    class_signatures,
    fold_importances,
    mean_pairwise_jaccard,
    stability_table,
)

from .synthetic import make_xy


def test_jaccard() -> None:
    assert mean_pairwise_jaccard([{"a", "b"}, {"a", "b"}]) == 1.0
    assert mean_pairwise_jaccard([{"a"}, {"b"}]) == 0.0
    assert mean_pairwise_jaccard([{"a", "b"}, {"b", "c"}]) == 1 / 3


def test_explanations_recover_informative_genes() -> None:
    # 5 classes x 2 informative genes each = gene_0..gene_9 carry the signal
    X, y = make_xy(n_per_class=15, n_genes=40, n_informative=10, shift=3.0, seed=4)
    res = nested_cv(X, y, "logreg", seed=0, outer_folds=3, inner_folds=2, k_grid=(20,))
    imps = fold_importances(res, X, n_repeats=3, seed=0)
    assert len(imps) == 3
    shap_agg = aggregate_shap(imps)
    assert set(shap_agg.columns) == {*res.classes, "overall"}
    informative = {f"gene_{j}" for j in range(10)}
    assert set(shap_agg.index[:10]) == informative
    assert len(set(aggregate_permutation(imps).index[:10]) & informative) >= 8

    stab = stability_table(imps, ks=(10,))
    assert stab["shap_top10_jaccard"] >= 0.6

    sigs = class_signatures(shap_agg, X, y, res.classes, top_n=2)
    assert len(sigs) == 2 * len(res.classes)
    # the informative block for class c is shifted up, so its top genes read "up"
    brca = sigs[sigs["class"] == "BRCA"]
    assert set(brca["gene"]) == {"gene_0", "gene_1"}
    assert (brca["direction"] == "up").all()


def test_aggregate_shap_fills_missing_genes_with_zero() -> None:
    from tumor_origin.explain import FoldImportance

    a = FoldImportance(0, pd.DataFrame({"X": [1.0]}, index=["g1"]), pd.Series({"g1": 0.1}))
    b = FoldImportance(1, pd.DataFrame({"X": [3.0]}, index=["g2"]), pd.Series({"g2": 0.3}))
    agg = aggregate_shap([a, b])
    assert agg.loc["g2", "X"] == 1.5
    assert agg.loc["g1", "X"] == 0.5
    assert np.isclose(aggregate_permutation([a, b])["g2"], 0.15)
