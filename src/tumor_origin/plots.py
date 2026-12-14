"""Static matplotlib figures (PNG) for the evaluation report.

Colours follow a fixed categorical order: a model or class always keeps the same
colour in every figure, whatever is filtered out.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from tumor_origin.evaluation import (
    NestedCVResult,
    net_benefit,
    net_benefit_treat_all,
    reliability_curve,
)

PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#9c9c9c"

MODEL_ORDER = (
    "logreg",
    "svm",
    "random_forest",
    "gradient_boosting",
    "mlp",
    "logreg_unweighted",
)


def model_color(name: str) -> str:
    idx = MODEL_ORDER.index(name) if name in MODEL_ORDER else len(MODEL_ORDER)
    return PALETTE[idx % len(PALETTE)]


def class_color(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def _style(ax: Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(REFERENCE)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _footer(fig: Figure, text: str) -> None:
    fig.text(0.01, -0.02, text, fontsize=7, color=TEXT_2, ha="left", va="top", wrap=True)


def metric_forest(
    summary: pd.DataFrame, metric: str, path: Path, *, title: str, lower_is_better: bool
) -> Path:
    """Point estimate + 95% bootstrap CI per model for one metric."""
    fig, ax = plt.subplots(figsize=(6.0, 0.5 + 0.45 * len(summary)))
    models = list(summary.index)[::-1]
    for i, m in enumerate(models):
        est = summary.loc[m, metric]
        lo, hi = summary.loc[m, f"{metric}_lo"], summary.loc[m, f"{metric}_hi"]
        ax.plot([lo, hi], [i, i], color=model_color(m), linewidth=2, solid_capstyle="round")
        ax.plot(est, i, "o", color=model_color(m), markersize=8, markeredgecolor="white")
        ax.annotate(
            f"{est:.4f}",
            (hi, i),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    ax.set_yticks(range(len(models)), [summary.loc[m, "label"] for m in models], fontsize=8)
    better = "lower is better" if lower_is_better else "higher is better"
    ax.set_xlabel(f"{metric} ({better}); bars are 95% bootstrap CIs")
    ax.set_title(title, fontsize=10, loc="left")
    _style(ax)
    ax.margins(x=0.25)
    return _save(fig, path)


def calibration_grid(
    results: Mapping[str, NestedCVResult], labels: Mapping[str, str], path: Path, n_bins: int = 10
) -> Path:
    """One-vs-rest reliability diagrams, one panel per class, all models overlaid."""
    first = next(iter(results.values()))
    classes = first.classes
    fig, axes = plt.subplots(1, len(classes), figsize=(3.1 * len(classes), 3.4), sharey=True)
    for i, (ax, c) in enumerate(zip(axes, classes, strict=True)):
        ax.plot([0, 1], [0, 1], linestyle="--", color=REFERENCE, linewidth=1)
        for name, res in results.items():
            y_bin = (res.y_true == i).astype(np.int64)
            mp, obs, cnt = reliability_curve(y_bin, res.proba[:, i], n_bins=n_bins)
            ax.plot(mp, obs, "-", color=model_color(name), linewidth=1, alpha=0.5)
            # Marker area grows with the number of samples in the bin, so a bin that
            # holds 1-2 samples reads as less trustworthy than one that holds 500.
            ax.scatter(
                mp,
                obs,
                s=8 + 4 * np.sqrt(cnt),
                color=model_color(name),
                edgecolors="white",
                linewidths=0.8,
                alpha=0.9,
                zorder=3,
                label=labels[name],
            )
        ax.set_title(f"{c} vs rest", fontsize=10, loc="left")
        ax.set_xlabel("Predicted probability")
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.02, 1.02)
        _style(ax)
    axes[0].set_ylabel("Observed fraction")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        ncol=len(results),
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, 1.08),
    )
    _footer(
        fig,
        f"Out-of-fold predictions from nested CV, {n_bins} equal-width bins; empty "
        "bins omitted. Marker area grows with the samples in each bin; most predictions sit "
        "near 0 or 1, so middle bins hold only a few samples.",
    )
    return _save(fig, path)


def probability_distributions(result: NestedCVResult, label: str, path: Path) -> Path:
    """For each class k: predicted P(k) split by whether the sample truly is k.

    The per-outcome-category distribution plot recommended by Van Calster et al.,
    applied one-vs-rest. Log-odds axis so the near-0 and near-1 mass is visible.
    """
    classes = result.classes
    fig, axes = plt.subplots(1, len(classes), figsize=(3.4 * len(classes), 3.2))
    fig.subplots_adjust(wspace=0.45)
    rng = np.random.default_rng(0)
    for i, (ax, c) in enumerate(zip(axes, classes, strict=True)):
        p = np.clip(result.proba[:, i], 1e-6, 1 - 1e-6)
        lp = np.log10(p / (1 - p))
        is_c = result.y_true == i
        for row, (mask, color) in enumerate(((~is_c, REFERENCE), (is_c, class_color(i)))):
            jitter = rng.uniform(-0.18, 0.18, size=int(mask.sum()))
            ax.scatter(lp[mask], row + jitter, s=9, color=color, alpha=0.6, linewidths=0)
            med = float(np.median(lp[mask]))
            ax.plot([med, med], [row - 0.3, row + 0.3], color=TEXT, linewidth=2)
        ax.axvline(0, color=REFERENCE, linestyle="--", linewidth=1)
        ax.set_yticks(
            [0, 1],
            [f"true: other\n(n={int((~is_c).sum())})", f"true: {c}\n(n={int(is_c.sum())})"],
            fontsize=8,
        )
        ax.set_xlabel(f"log10 odds of P({c})")
        ax.set_xlim(-6.3, 6.3)
        ax.set_title(f"P({c})", fontsize=10, loc="left")
        _style(ax)
    fig.suptitle(
        f"Predicted-probability distributions per class: {label}",
        fontsize=10,
        x=0.01,
        ha="left",
        y=1.04,
        color=TEXT,
    )
    _footer(
        fig,
        "Each dot is one sample's out-of-fold probability (jittered vertically); black "
        "bar = median; dashed line = P = 0.5. Probabilities clipped to [1e-6, 1-1e-6].",
    )
    return _save(fig, path)


def decision_curves(
    results: Mapping[str, NestedCVResult],
    labels: Mapping[str, str],
    path: Path,
    thresholds: np.ndarray | None = None,
) -> Path:
    """One-vs-rest decision curves (net benefit vs threshold) per class."""
    t = np.linspace(0.01, 0.95, 95) if thresholds is None else thresholds
    first = next(iter(results.values()))
    classes = first.classes
    fig, axes = plt.subplots(1, len(classes), figsize=(3.1 * len(classes), 3.4), sharey=False)
    for i, (ax, c) in enumerate(zip(axes, classes, strict=True)):
        y_bin = (first.y_true == i).astype(np.int64)
        prev = float(y_bin.mean())
        ax.plot(
            t,
            net_benefit_treat_all(y_bin, t),
            color=REFERENCE,
            linestyle="--",
            linewidth=1.2,
            label="Treat all as this class",
        )
        ax.axhline(0, color=TEXT_2, linewidth=1, label="Treat none")
        for name, res in results.items():
            nb = net_benefit((res.y_true == i).astype(np.int64), res.proba[:, i], t)
            ax.plot(t, nb, color=model_color(name), linewidth=2, label=labels[name], alpha=0.9)
        ax.set_ylim(-0.05, prev * 1.15)
        ax.set_title(f"{c} vs rest (prevalence {prev:.2f})", fontsize=9, loc="left")
        ax.set_xlabel("Threshold probability")
        _style(ax)
    axes[0].set_ylabel("Net benefit")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        ncol=4,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, 1.12),
    )
    _footer(
        fig,
        "Net benefit = TP/n - FP/n x t/(1-t) (Vickers & Elkin 2006). No clinical "
        "threshold exists for this research task;\ncurves show behaviour across thresholds.",
    )
    return _save(fig, path)


def confusion_heatmap(cm: pd.DataFrame, label: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    vals = cm.to_numpy()
    norm = vals / vals.sum(axis=1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for r in range(vals.shape[0]):
        for c in range(vals.shape[1]):
            ax.text(
                c,
                r,
                str(vals[r, c]),
                ha="center",
                va="center",
                fontsize=9,
                color="white" if norm[r, c] > 0.6 else TEXT,
            )
    ax.set_xticks(range(len(cm.columns)), cm.columns, fontsize=8)
    ax.set_yticks(range(len(cm.index)), cm.index, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix (counts): {label}", fontsize=9, loc="left", color=TEXT)
    return _save(fig, path)


def top_genes_bar(
    signatures: pd.DataFrame, classes: Sequence[str], path: Path, top_n: int = 10
) -> Path:
    """Horizontal bars of mean |SHAP| for the top genes of each class."""
    fig, axes = plt.subplots(1, len(classes), figsize=(3.9 * len(classes), 3.6))
    fig.subplots_adjust(wspace=0.75)
    for i, (ax, c) in enumerate(zip(axes, classes, strict=True)):
        sub = signatures[signatures["class"] == c].head(top_n).iloc[::-1]
        ax.barh(range(len(sub)), sub["mean_abs_shap"], color=class_color(i), height=0.7)
        ticks = [
            f"{g} ({'+' if d == 'up' else '-'})"
            for g, d in zip(sub["gene"], sub["direction"], strict=True)
        ]
        ax.set_yticks(range(len(sub)), ticks, fontsize=7)
        ax.set_title(c, fontsize=10, loc="left")
        ax.set_xlabel("mean |SHAP|")
        _style(ax)
    _footer(
        fig,
        "Logistic regression, mean |SHAP| on held-out folds averaged over 5 outer folds. "
        "(+)/(-): higher/lower mean expression in that class than in the others. Gene "
        "names in the UCI extract are anonymised column ids.",
    )
    return _save(fig, path)


def stability_heatmap(freq: pd.DataFrame, path: Path) -> Path:
    """Rows = top genes, columns = folds; cell = rank within that fold's top list."""
    fig, ax = plt.subplots(figsize=(4.2, 0.25 * len(freq) + 1.2))
    vals = freq.to_numpy(dtype=float)
    ax.imshow(
        np.where(np.isnan(vals), 0, 1 / np.where(np.isnan(vals), 1, vals)),
        cmap="Blues",
        vmin=0,
        vmax=1,
        aspect="auto",
    )
    for r in range(vals.shape[0]):
        for c in range(vals.shape[1]):
            v = vals[r, c]
            ax.text(
                c,
                r,
                "-" if np.isnan(v) else str(int(v)),
                ha="center",
                va="center",
                fontsize=7,
                color=TEXT if np.isnan(v) or v > 2 else "white",
            )
    ax.set_xticks(range(vals.shape[1]), [f"fold {i + 1}" for i in range(vals.shape[1])], fontsize=8)
    ax.set_yticks(range(len(freq)), freq.index, fontsize=7)
    ax.set_title("Rank of top genes in each fold (SHAP)", fontsize=9, loc="left", color=TEXT)
    _footer(
        fig,
        "Rank of each overall-top gene within each outer fold's own SHAP ranking "
        "('-' = outside that fold's top 50 or not selected).",
    )
    return _save(fig, path)
