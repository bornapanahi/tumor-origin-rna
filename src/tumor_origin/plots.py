"""Static matplotlib figures (PNG) for the evaluation report.

Colours follow a fixed categorical order: a model or class always keeps the same
colour in every figure, whatever is filtered out.
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from tumor_origin.evaluation import (
    NestedCVResult,
    RiskCoverage,
    net_benefit,
    net_benefit_treat_all,
    reliability_curve,
)

PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#9c9c9c"

# Font sizes (points at the saved size). Multi-panel figures use at most
# GRID_COLS columns so they shrink less when placed on an A4 page.
TICK_SIZE = 10
LABEL_SIZE = 11
TITLE_SIZE = 12
NOTE_SIZE = 10
GRID_COLS = 3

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
    ax.tick_params(colors=TEXT_2, labelsize=TICK_SIZE)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.xaxis.label.set_fontsize(LABEL_SIZE)
    ax.yaxis.label.set_fontsize(LABEL_SIZE)
    ax.title.set_color(TEXT)


def _save(fig: Figure, path: Path, tight: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight" if tight else None, facecolor="white")
    plt.close(fig)
    return path


def _footer(fig: Figure, text: str, y: float = -0.02) -> None:
    fig.text(0.01, y, text, fontsize=NOTE_SIZE, color=TEXT_2, ha="left", va="top", wrap=True)


def _class_grid(
    n: int, panel_w: float, panel_h: float, sharey: bool = False
) -> tuple[Figure, list[Axes], Axes | None]:
    """Panels in rows of at most ``GRID_COLS``, so a printed page keeps the text legible.

    Returns the figure, one axis per class, and the first unused slot (or None),
    which callers may use for a legend.
    """
    cols = min(n, GRID_COLS)
    rows = -(-n // cols)
    fig, grid = plt.subplots(
        rows, cols, figsize=(panel_w * cols, panel_h * rows), sharey=sharey, squeeze=False
    )
    flat = list(grid.ravel())
    spare = flat[n:]
    for ax in spare:
        ax.set_axis_off()
    return fig, flat[:n], (spare[0] if spare else None)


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
            fontsize=TICK_SIZE - 1,
            color=TEXT,
        )
    ax.set_yticks(range(len(models)), [summary.loc[m, "label"] for m in models], fontsize=8)
    better = "lower is better" if lower_is_better else "higher is better"
    ax.set_xlabel(f"{metric} ({better}); bars are 95% bootstrap CIs")
    ax.set_title(title, fontsize=10, loc="left")
    _style(ax)
    ax.margins(x=0.25)
    return _save(fig, path)


def _legend(fig: Figure, ax: Axes, spare: Axes | None, n_models: int) -> None:
    """Legend in the spare grid slot when there is one, else above the panels."""
    handles, leg_labels = ax.get_legend_handles_labels()
    if spare is not None:
        spare.legend(handles, leg_labels, loc="center left", fontsize=TICK_SIZE, frameon=False)
    else:
        fig.legend(
            handles,
            leg_labels,
            loc="upper center",
            ncol=min(n_models, 4),
            fontsize=TICK_SIZE,
            frameon=False,
            bbox_to_anchor=(0.5, 1.08),
        )


def calibration_grid(
    results: Mapping[str, NestedCVResult], labels: Mapping[str, str], path: Path, n_bins: int = 10
) -> Path:
    """One-vs-rest reliability diagrams, one panel per class, all models overlaid."""
    first = next(iter(results.values()))
    classes = first.classes
    fig, axes, spare = _class_grid(len(classes), 3.1, 2.9)
    fig.subplots_adjust(hspace=0.5, wspace=0.28)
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
        ax.set_title(f"{c} vs rest", fontsize=TITLE_SIZE, loc="left")
        ax.set_xlabel("Predicted probability")
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.02, 1.02)
        _style(ax)
        if i % GRID_COLS == 0:
            ax.set_ylabel("Observed fraction", fontsize=LABEL_SIZE)
    _legend(fig, axes[0], spare, n_models=len(results))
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
    fig, axes, _ = _class_grid(len(classes), 3.9, 2.9)
    fig.subplots_adjust(wspace=0.55, hspace=0.6)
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
            fontsize=TICK_SIZE,
        )
        ax.set_xlabel(f"log10 odds of P({c})")
        ax.set_xlim(-6.3, 6.3)
        ax.set_title(f"P({c})", fontsize=TITLE_SIZE, loc="left")
        _style(ax)
    fig.suptitle(
        f"Predicted-probability distributions per class: {label}",
        fontsize=TITLE_SIZE,
        x=0.01,
        ha="left",
        y=0.98,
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
    fig, axes, spare = _class_grid(len(classes), 3.6, 3.4)
    fig.subplots_adjust(hspace=0.5, wspace=0.3)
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
        ax.set_title(f"{c} vs rest (prevalence {prev:.2f})", fontsize=TICK_SIZE + 1, loc="left")
        ax.set_xlabel("Threshold probability")
        _style(ax)
        if i % GRID_COLS == 0:
            ax.set_ylabel("Net benefit", fontsize=LABEL_SIZE)
    _legend(fig, axes[0], spare, n_models=len(results) + 2)
    _footer(
        fig,
        "Net benefit = TP/n - FP/n x t/(1-t) (Vickers & Elkin 2006). No clinical "
        "threshold exists for this research task; curves show behaviour across thresholds.",
    )
    return _save(fig, path)


def confusion_heatmap(cm: pd.DataFrame, label: str, path: Path) -> Path:
    # Fixed canvas (no tight bounding box) so every matrix is saved at the same
    # pixel size and they line up in a grid; long model names wrap.
    fig, ax = plt.subplots(figsize=(4.6, 4.5))
    fig.subplots_adjust(left=0.2, right=0.95, bottom=0.14, top=0.82)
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
                fontsize=LABEL_SIZE + 1,
                color="white" if norm[r, c] > 0.6 else TEXT,
            )
    ax.set_xticks(range(len(cm.columns)), cm.columns, fontsize=TICK_SIZE)
    ax.set_yticks(range(len(cm.index)), cm.index, fontsize=TICK_SIZE)
    ax.set_xlabel("Predicted", fontsize=LABEL_SIZE)
    ax.set_ylabel("True", fontsize=LABEL_SIZE)
    title = "Confusion matrix (counts)\n" + textwrap.fill(label, 34)
    fig.text(0.02, 0.98, title, fontsize=LABEL_SIZE, ha="left", va="top", color=TEXT)
    return _save(fig, path, tight=False)


def top_genes_bar(
    signatures: pd.DataFrame, classes: Sequence[str], path: Path, top_n: int = 10
) -> Path:
    """Horizontal bars of mean |SHAP| for the top genes of each class."""
    fig, axes, _ = _class_grid(len(classes), 4.0, 3.6)
    fig.subplots_adjust(wspace=0.85, hspace=0.45)
    for i, (ax, c) in enumerate(zip(axes, classes, strict=True)):
        sub = signatures[signatures["class"] == c].head(top_n).iloc[::-1]
        ax.barh(range(len(sub)), sub["mean_abs_shap"], color=class_color(i), height=0.7)
        ticks = [
            f"{g} ({'+' if d == 'up' else '-'})"
            for g, d in zip(sub["gene"], sub["direction"], strict=True)
        ]
        ax.set_yticks(range(len(sub)), ticks, fontsize=TICK_SIZE)
        ax.set_title(c, fontsize=TITLE_SIZE, loc="left")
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
    """Rows = outer folds, columns = top genes; cell = the gene's rank within that fold.

    Laid out wide (genes across) so it prints at full page width with legible labels.
    """
    vals = freq.to_numpy(dtype=float).T  # folds x genes
    n_folds, n_genes = vals.shape
    fig, ax = plt.subplots(figsize=(max(8.0, 0.5 * n_genes + 1.6), 0.55 * n_folds + 2.1))
    ax.imshow(
        np.where(np.isnan(vals), 0, 1 / np.where(np.isnan(vals), 1, vals)),
        cmap="Blues",
        vmin=0,
        vmax=1,
        aspect="auto",
    )
    for r in range(n_folds):
        for c in range(n_genes):
            v = vals[r, c]
            ax.text(
                c,
                r,
                "-" if np.isnan(v) else str(int(v)),
                ha="center",
                va="center",
                fontsize=TICK_SIZE,
                color=TEXT if np.isnan(v) or v > 2 else "white",
            )
    ax.set_yticks(range(n_folds), [f"fold {i + 1}" for i in range(n_folds)], fontsize=TICK_SIZE)
    ax.set_xticks(range(n_genes), freq.index, fontsize=TICK_SIZE, rotation=60, ha="right")
    ax.set_title(
        "Rank of the overall top genes in each fold (SHAP)",
        fontsize=TITLE_SIZE,
        loc="left",
        color=TEXT,
    )
    _footer(
        fig,
        "Columns: the 20 genes with the highest mean |SHAP| over all folds. Cell: that gene's "
        "rank within the fold's own SHAP ranking ('-' = outside that fold's top 50 or not "
        "selected). Darker = higher rank.",
        y=-0.08,
    )
    return _save(fig, path)


def risk_coverage_plot(
    curves: Mapping[str, RiskCoverage], labels: Mapping[str, str], path: Path
) -> Path:
    """Error rate among the kept samples as the model abstains on the least confident."""
    floor = min(rc.coverage_at_zero_error() for rc in curves.values())
    lo = min(0.9, np.floor(floor * 20) / 20)
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    for name, rc in curves.items():
        ax.step(
            rc.coverage,
            100 * rc.error,
            where="post",
            color=model_color(name),
            linewidth=2,
            label=f"{labels[name]} (AURC {rc.aurc:.1e})",
            alpha=0.9,
        )
    ax.set_xlim(lo, 1.0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Coverage (share of samples the model keeps)")
    ax.set_ylabel("Error among kept samples (%)")
    ax.set_title("Risk-coverage curves (out-of-fold)", fontsize=TITLE_SIZE, loc="left")
    _style(ax)
    ax.legend(fontsize=TICK_SIZE - 1, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    _footer(
        fig,
        f"Samples ranked by the largest class probability; the model abstains on the least "
        f"confident first. No model makes an error among its {100 * floor:.1f}% most "
        f"confident samples, so the x axis starts at {100 * lo:.0f}%.",
    )
    return _save(fig, path)


def seed_spread(
    by_seed: Mapping[str, Mapping[str, float]],
    headline: Mapping[str, Mapping[str, Any]],
    labels: Mapping[str, str],
    path: Path,
) -> Path:
    """Log loss per model across seeds, beside the seed-42 bootstrap interval."""
    models = sorted(
        next(iter(by_seed.values())).keys(),
        key=lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else len(MODEL_ORDER),
    )
    fig, ax = plt.subplots(figsize=(7.4, 0.7 + 0.62 * len(models)))
    rng = np.random.default_rng(0)
    for i, m in enumerate(models[::-1]):
        vals = np.asarray([by_seed[s][m] for s in by_seed], dtype=float)
        h = headline.get(m, {})
        if h:
            ax.plot(
                [h["log_loss_lo"], h["log_loss_hi"]],
                [i + 0.22, i + 0.22],
                color=REFERENCE,
                linewidth=3,
                solid_capstyle="round",
            )
            ax.plot(h["log_loss"], i + 0.22, "D", color=TEXT_2, markersize=5)
        ax.scatter(
            vals,
            i - 0.12 + rng.uniform(-0.08, 0.08, len(vals)),
            s=26,
            color=model_color(m),
            edgecolors="white",
            linewidths=0.6,
            zorder=3,
        )
    ax.set_yticks(range(len(models)), [labels.get(m, m) for m in models[::-1]], fontsize=TICK_SIZE)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _pos: f"{x:g}"))
    ax.set_xlabel("Out-of-fold multiclass log loss (log scale; lower is better)")
    ax.set_title(f"Log loss across {len(by_seed)} nested-CV seeds", fontsize=TITLE_SIZE, loc="left")
    _style(ax)
    _footer(
        fig,
        "Dots: one full nested-CV run per seed (new folds, new model seeds). Grey bar and "
        "diamond: the seed-42 headline estimate and its 95% bootstrap interval.",
    )
    return _save(fig, path)


def null_distribution(null: Mapping[str, Any], path: Path) -> Path:
    """Histogram of macro AUROC and balanced accuracy under permuted labels.

    The real-label value is far off the null range, so it is written on the panel
    instead of stretching the axis.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6))
    fig.subplots_adjust(wspace=0.3)
    for ax, key, title in (
        (axes[0], "auroc_macro_ovr", "Macro AUROC"),
        (axes[1], "balanced_accuracy", "Balanced accuracy"),
    ):
        d = null[key]
        vals = np.asarray(d["values"], dtype=float)
        counts, _, _ = ax.hist(vals, bins=12, color=PALETTE[0], alpha=0.85, edgecolor="white")
        ax.set_ylim(0, float(np.max(counts)) * 1.45)
        ax.axvline(d["q975"], color=TEXT_2, linestyle="--", linewidth=1, label="null 97.5th pct")
        ax.axvline(d["mean"], color=TEXT, linewidth=1.5, label="null mean")
        ax.text(
            0.98,
            0.95,
            f"real labels: {d['observed']:.4f}\n(far right, off scale)",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=TICK_SIZE,
            color=PALETTE[7],
        )
        ax.set_title(
            f"{title}, {null['n_permutations']} label permutations",
            fontsize=TITLE_SIZE,
            loc="left",
        )
        ax.set_xlabel(title)
        ax.set_ylabel("Permutations")
        _style(ax)
    axes[0].legend(fontsize=TICK_SIZE - 1, frameon=False, loc="upper left")
    _footer(
        fig,
        "Each permutation reruns the whole nested-CV pipeline (gene selection, scaling, "
        "tuning) for logistic regression on an independently shuffled label vector.",
        y=-0.04,
    )
    return _save(fig, path)


def closed_set_plot(
    rows: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]], model: str, path: Path
) -> Path:
    """Largest-class probability for unseen vs known samples, one panel per held-out class."""
    recs = [r for r in records if r["model"] == model]
    fig, axes, spare = _class_grid(len(recs), 3.6, 3.0)
    fig.subplots_adjust(hspace=0.75, wspace=0.3)
    bins = [float(b) for b in np.linspace(0.2, 1.0, 33)]
    for ax, r in zip(axes, recs, strict=True):
        pk = np.asarray(r["known_proba"], dtype=float).max(axis=1)
        pu = np.asarray(r["unseen_proba"], dtype=float).max(axis=1)
        ax.hist(pk, bins=bins, color=REFERENCE, alpha=0.7, density=True, label="known classes")
        ax.hist(
            pu,
            bins=bins,
            color=PALETTE[1],
            alpha=0.75,
            density=True,
            label="held-out (unseen) class",
        )
        row = next(x for x in rows if x["model"] == model and x["held_out"] == r["held_out"])
        ax.set_title(
            f"{r['held_out']} unseen -> mostly {row['top_assigned']}",
            fontsize=TICK_SIZE + 1,
            loc="left",
        )
        ax.set_xlabel("Largest class probability")
        ax.set_yticks([])
        _style(ax)
    if spare is not None:
        h, lab = axes[0].get_legend_handles_labels()
        spare.legend(h, lab, loc="center left", fontsize=TICK_SIZE, frameon=False)
    _footer(
        fig,
        "Each panel: train on four tumor types (nested CV), then score the fifth. Grey: "
        "out-of-fold confidence on the known types. Orange: confidence the four-class model "
        "assigns to samples of a type it never saw (densities; y axes not comparable).",
    )
    return _save(fig, path)
