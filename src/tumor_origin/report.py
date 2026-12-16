"""Build the TRIPOD+AI-style study report (HTML, optionally PDF).

The report is assembled only from files that ``tumor-origin evaluate`` wrote:

* ``reports/results/summary.md``: every results table is copied from here cell by cell,
  so the report cannot show a number that the evaluation did not produce.
* ``reports/results/summary.json``: the few numbers quoted in the prose are formatted
  from here with the same rounding that ``summary.md`` uses (a test checks that each one
  appears verbatim in ``summary.md``).
* ``reports/results/robustness.md`` and ``robustness.json``: written by
  ``tumor-origin robustness`` (seed repeats, permutation null, closed-set test), used the
  same way.
* ``reports/figures/*.png``: embedded as data URIs so the HTML is one self-contained file.

The narrative lives in ``report_template.html`` (a :class:`string.Template`). The PDF is
printed from the HTML with a headless Chromium or Chrome, if one is installed.

Research and education only. Not medical advice and not a diagnostic tool.
"""

from __future__ import annotations

import base64
import datetime as dt
import html
import json
import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from string import Template
from typing import Any

from tumor_origin import DISCLAIMER, __version__

TEMPLATE_NAME = "report_template.html"

#: Headings in ``summary.md`` whose first table the report embeds.
SECTION_HEADLINE = "Nested cross-validation results"
SECTION_RECALL = "Per-class recall (sensitivity)"
SECTION_CALIBRATION = "One-vs-rest calibration"
SECTION_STABILITY = "Explanation stability (primary model)"
SECTION_TOP_GENES = "Top genes per class (mean |SHAP|, primary model)"
SECTION_MISCLASSIFIED = "Misclassified samples"
SECTION_RISK = "Risk-coverage (abstention)"
REQUIRED_SECTIONS = (
    SECTION_HEADLINE,
    SECTION_RECALL,
    SECTION_CALIBRATION,
    SECTION_STABILITY,
    SECTION_TOP_GENES,
    SECTION_MISCLASSIFIED,
    SECTION_RISK,
)

#: Headings in ``robustness.md``.
SECTION_SEEDS = "Seed repeats"
SECTION_PAIRWISE = "Pairwise wins across seeds"
SECTION_RECURRING = "Recurring errors across seeds and models"
SECTION_NULL = "Permutation null distribution"
SECTION_CLOSED = "Closed-set test (leave one tumor type out)"
ROBUSTNESS_SECTIONS = (
    SECTION_SEEDS,
    SECTION_PAIRWISE,
    SECTION_RECURRING,
    SECTION_NULL,
    SECTION_CLOSED,
)

#: Figures the template places, by file stem.
FIGURES = (
    "log_loss_ci",
    "brier_ci",
    "auroc_ci",
    "calibration_ovr",
    "decision_curves",
    "risk_coverage",
    "seed_spread",
    "permutation_null",
    "closed_set_logreg",
    "prob_dist_logreg",
    "confusion_logreg",
    "top_genes_shap",
    "shap_rank_stability",
    "confusion_svm",
    "confusion_random_forest",
    "confusion_gradient_boosting",
    "confusion_mlp",
    "confusion_logreg_unweighted",
    "prob_dist_svm",
    "prob_dist_random_forest",
    "prob_dist_gradient_boosting",
    "prob_dist_mlp",
    "prob_dist_logreg_unweighted",
)

BROWSER_CANDIDATES = (
    "chromium",
    "chromium-browser",
    "google-chrome",
    "google-chrome-stable",
    "chrome",
    "msedge",
)


class ReportError(RuntimeError):
    """Raised when the inputs needed for the report are missing or inconsistent."""


Table = list[list[str]]


# --------------------------------------------------------------------------- parsing


def parse_markdown_tables(markdown: str) -> dict[str, Table]:
    """Return the first pipe table under each heading, keyed by heading text.

    Each table is a list of rows (header first) of stripped cell strings. The separator
    row (``|---|---|``) is dropped.
    """
    tables: dict[str, Table] = {}
    heading: str | None = None
    current: Table = []

    def close() -> None:
        nonlocal current
        if heading is not None and current and heading not in tables:
            tables[heading] = current
        current = []

    for raw in markdown.splitlines():
        line = raw.strip()
        if line.startswith("#"):
            close()
            heading = line.lstrip("#").strip()
        elif line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line[1:-1].split("|")]
            if all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                continue
            current.append(cells)
        elif current:
            close()
    close()
    return tables


def filter_rows(table: Table, column: int, keep: Sequence[str]) -> Table:
    """Header plus the rows whose ``column`` value is in ``keep``."""
    return [table[0], *[r for r in table[1:] if r[column] in keep]]


# --------------------------------------------------------------------------- rendering


def _inline(text: str) -> str:
    """Escape a cell and turn ``code`` spans into <code>."""
    escaped = html.escape(text)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)


def table_html(table: Table, caption: str | None = None, css_class: str = "") -> str:
    """Render a parsed table. Numeric-looking cells are right-aligned."""
    if not table:
        raise ReportError("cannot render an empty table")
    header, *rows = table
    out = [f'<table class="{css_class}">' if css_class else "<table>"]
    if caption:
        out.append(f"<caption>{_inline(caption)}</caption>")
    out.append("<thead><tr>" + "".join(f"<th>{_inline(h)}</th>" for h in header) + "</tr></thead>")
    out.append("<tbody>")
    for row in rows:
        cells = []
        for c in row:
            num = re.match(r"^-?\d[\d.,]*(\s|$|\s*\[)", c) is not None
            cells.append(f'<td class="num">{_inline(c)}</td>' if num else f"<td>{_inline(c)}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def figure_html(path: Path, caption: str = "", embed: bool = True) -> str:
    """An <img> for ``path``: a base64 data URI when ``embed`` else a relative path."""
    if not path.is_file():
        raise ReportError(f"figure not found: {path}")
    if embed:
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        src = f"data:image/png;base64,{data}"
    else:
        src = path.as_posix()
    alt = html.escape(caption or path.stem)
    return f'<img src="{src}" alt="{alt}">'


def _fmt(v: float, digits: int = 4) -> str:
    return f"{v:.{digits}f}"


def _fmt_ci(m: Mapping[str, Any], key: str, digits: int = 4) -> str:
    return f"{m[key]:.{digits}f} [{m[f'{key}_lo']:.{digits}f}, {m[f'{key}_hi']:.{digits}f}]"


@dataclass(frozen=True)
class ReportValues:
    """Values the prose quotes.

    ``metrics`` are formatted exactly like ``summary.md`` and must each appear there
    verbatim. ``facts`` are counts and settings that ``summary.md`` does not print.
    """

    metrics: dict[str, str]
    facts: dict[str, str]

    def all(self) -> dict[str, str]:
        return {**self.facts, **self.metrics}


def report_values(
    summary: Mapping[str, Any],
    explanations: Mapping[str, Any],
    robustness: Mapping[str, Any] | None = None,
) -> ReportValues:
    """Format every number quoted in the narrative from the JSON results."""
    models: Mapping[str, Mapping[str, Any]] = summary["models"]
    if "logreg" not in models:
        raise ReportError("summary.json has no 'logreg' (primary model) entry")
    metrics: dict[str, str] = {}
    for name, m in models.items():
        metrics[f"{name}_ll"] = _fmt(m["log_loss"])
        metrics[f"{name}_ll_ci"] = _fmt_ci(m, "log_loss")
        metrics[f"{name}_ll_fold_sd"] = _fmt(m["log_loss_fold_sd"])
        metrics[f"{name}_brier"] = _fmt(m["brier"])
        metrics[f"{name}_brier_ci"] = _fmt_ci(m, "brier")
        metrics[f"{name}_auroc"] = _fmt(m["auroc_macro_ovr"])
        metrics[f"{name}_acc_ci"] = _fmt_ci(m, "accuracy")
        metrics[f"{name}_bacc_ci"] = _fmt_ci(m, "balanced_accuracy")
        metrics[f"{name}_errors"] = f"{int(m['n_errors'])} / {summary['data']['n_samples']}"
    min_coad = min(float(m["recall_COAD"]) for m in models.values())
    metrics["min_recall_coad"] = _fmt(min_coad, 3)
    metrics["logreg_recall_luad"] = _fmt(float(models["logreg"]["recall_LUAD"]), 3)

    st = explanations["stability"]
    for k in (10, 20, 50):
        metrics[f"shap{k}_j"] = _fmt(st[f"shap_top{k}_jaccard"], 2)
        metrics[f"perm{k}_j"] = _fmt(st[f"perm_top{k}_jaccard"], 2)
        metrics[f"shap{k}_corr"] = _fmt(st[f"shap_top{k}_corr_overlap"], 2)
        metrics[f"perm{k}_corr"] = _fmt(st[f"perm_top{k}_corr_overlap"], 2)
        metrics[f"shap_vs_perm{k}"] = _fmt(st[f"shap_vs_perm_top{k}_overlap"], 2)
    metrics["shap_spearman"] = _fmt(st["shap_spearman"], 2)
    metrics["perm_spearman"] = _fmt(st["perm_spearman"], 2)

    calib = [c for c in summary["calibration_ovr"] if c["model"] == "logreg"]
    metrics["logreg_max_ece"] = _fmt(max(float(c["ece"]) for c in calib))
    metrics["logreg_max_ece_adaptive"] = _fmt(max(float(c["ece_adaptive"]) for c in calib))

    for rr in summary["risk_coverage"]:
        metrics[f"{rr['model']}_aurc"] = f"{rr['aurc']:.2e}"
        metrics[f"{rr['model']}_cov0"] = _fmt(rr["coverage_at_zero_error"])

    d = summary["data"]
    counts: Mapping[str, int] = d["class_counts"]
    n = int(d["n_samples"])
    smallest = min(counts, key=lambda c: counts[c])
    largest = max(counts, key=lambda c: counts[c])
    alphas = [p.get("clf__alpha") for p in summary["best_params_by_fold"]["logreg"]]
    smallest_alpha = min(a for a in alphas if a is not None)
    errors = [int(m["n_errors"]) for m in models.values()]
    k_grid = [int(k) for k in d["k_grid"]]
    rf_k = [int(p["select__k"]) for p in summary["best_params_by_fold"].get("random_forest", [])]
    mis: list[Mapping[str, Any]] = summary["misclassified"]
    luad_brca = [e for e in mis if e["true"] == "LUAD" and e["predicted"] == "BRCA"]
    lb_samples = sorted({str(e["sample"]) for e in luad_brca})
    by_sample: dict[str, set[str]] = {}
    for e in luad_brca:
        by_sample.setdefault(str(e["sample"]), set()).add(str(e["model"]))
    lb_top = max(sorted(by_sample), key=lambda k: len(by_sample[k])) if by_sample else "none"
    lb_top_models = by_sample.get(lb_top, set())
    lb_missing = [m for m in models if m not in lb_top_models]
    facts = {
        "min_errors": str(min(errors)),
        "max_errors": str(max(errors)),
        "n_models": str(len(models)),
        "n_samples": f"{n:,}",
        "n_genes": f"{int(d['n_genes']):,}",
        "n_classes": str(len(counts)),
        "class_list": ", ".join(sorted(counts)),
        "smallest_class": smallest,
        "smallest_n": str(counts[smallest]),
        "smallest_pct": f"{100 * counts[smallest] / n:.1f}",
        "largest_class": largest,
        "largest_n": str(counts[largest]),
        "largest_pct": f"{100 * counts[largest] / n:.1f}",
        "outer_folds": str(d["outer_folds"]),
        "inner_folds": str(d["inner_folds"]),
        "k_grid": ", ".join(str(k) for k in k_grid),
        "k_min": str(min(k_grid)),
        "rf_k_by_fold": ", ".join(str(k) for k in rf_k),
        "n_boot": f"{int(d['n_boot']):,}",
        "seed": str(summary["seed"]),
        "expr_sha": str(d["data_expression_sha256"]),
        "labels_sha": str(d["data_labels_sha256"]),
        "logreg_ll_fold_sd": _fmt(float(models["logreg"]["log_loss_fold_sd"])),
        "logreg_alpha_min": f"{smallest_alpha:g}",
        "logreg_alpha_min_folds": str(sum(1 for a in alphas if a == smallest_alpha)),
        "n_folds_total": str(len(alphas)),
        "genes_all_folds": str(explanations.get("n_genes_selected_in_all_folds", "n/a")),
        "genes_any_fold": str(explanations.get("n_genes_selected_in_any_fold", "n/a")),
        "corr_threshold": f"{float(st['corr_threshold']):.1f}",
        "n_errors_total": str(len(mis)),
        "luad_brca_n_models": str(len({e["model"] for e in luad_brca})),
        "luad_brca_samples": ", ".join(lb_samples) if lb_samples else "none",
        "luad_brca_n_samples": str(len(lb_samples)),
        "lb_top_sample": lb_top,
        "lb_top_n_models": str(len(lb_top_models)),
        "lb_top_missing": ", ".join(str(models[m]["label"]) for m in lb_missing) or "none",
    }
    if robustness is not None:
        _robustness_values(robustness, metrics, facts)
    return ReportValues(metrics=metrics, facts=facts)


def _robustness_values(
    rob: Mapping[str, Any], metrics: dict[str, str], facts: dict[str, str]
) -> None:
    seeds = rob.get("seed_repeats")
    if seeds:
        n = len(seeds["seeds"])
        facts["n_seeds"] = str(n)
        facts["seed_list"] = ", ".join(str(x) for x in seeds["seeds"])
        facts["n_seed_runs"] = str(seeds["n_runs_total"])
        facts["modal_ordering_count"] = str(seeds["modal_ordering_count"])
        facts["orderings_identical"] = "yes" if seeds["orderings_identical"] else "no"
        for m, d in seeds["per_model"].items():
            metrics[f"{m}_seed_mean"] = _fmt(d["mean"])
            metrics[f"{m}_seed_sd"] = _fmt(d["sd"])
            metrics[f"{m}_seed_min"] = _fmt(d["min"])
            metrics[f"{m}_seed_max"] = _fmt(d["max"])
            facts[f"{m}_first"] = str(d["times_ranked_first"])
        for key, wins in seeds["pairwise_wins"].items():
            a, b = key.split("<")
            facts[f"wins_{a}_{b}"] = str(wins)
            facts[f"wins_{b}_{a}"] = str(n - wins)
        rec = seeds["recurring_errors"]
        if rec:
            top = rec[0]
            facts["rec_sample"] = str(top["sample"])
            facts["rec_true"] = str(top["true"])
            facts["rec_pred"] = str(top["predicted"])
            facts["rec_runs"] = str(top["n_runs"])
            facts["rec_models"] = str(top["n_models"])
            facts["rec_seeds"] = str(top["n_seeds"])
            facts["n_distinct_errors"] = str(len({e["sample"] for e in rec}))
            if len(rec) > 1:
                nxt = rec[1]
                facts["rec2_sample"] = str(nxt["sample"])
                facts["rec2_true"] = str(nxt["true"])
                facts["rec2_pred"] = str(nxt["predicted"])
                facts["rec2_runs"] = str(nxt["n_runs"])
                facts["rec2_models"] = str(nxt["n_models"])
    null = rob.get("permutation_null")
    if null:
        facts["n_perm"] = str(null["n_permutations"])
        a = null["auroc_macro_ovr"]
        b = null["balanced_accuracy"]
        metrics["null_auroc_mean"] = _fmt(a["mean"], 3)
        metrics["null_auroc_q975"] = _fmt(a["q975"], 3)
        metrics["null_auroc_max"] = _fmt(a["max"], 3)
        metrics["null_auroc_p"] = _fmt(a["p_value"], 4)
        metrics["null_bacc_mean"] = _fmt(b["mean"], 3)
        metrics["null_bacc_q975"] = _fmt(b["q975"], 3)
        metrics["null_majority"] = _fmt(null["majority_class_rate"], 3)
    closed = rob.get("closed_set")
    if closed:
        for r in closed:
            key = f"cs_{r['model']}_{r['held_out']}"
            facts[f"{key}_top"] = str(r["top_assigned"])
            metrics[f"{key}_share"] = _fmt(r["top_assigned_share"], 3)
            metrics[f"{key}_med"] = _fmt(r["unseen_median_maxp"], 3)
            metrics[f"{key}_p90"] = _fmt(r["unseen_frac_maxp_ge_0.9"], 3)
            metrics[f"{key}_p99"] = _fmt(r["unseen_frac_maxp_ge_0.99"], 3)
            metrics[f"{key}_ood"] = _fmt(r["ood_auroc"], 3)
            metrics[f"{key}_flag"] = _fmt(r["unseen_flagged_at_known95"], 3)
        p90 = [float(r["unseen_frac_maxp_ge_0.9"]) for r in closed]
        ood = [float(r["ood_auroc"]) for r in closed]
        known = [float(r["known_frac_maxp_ge_0.99"]) for r in closed]
        metrics["cs_p90_min"] = _fmt(min(p90), 3)
        metrics["cs_p90_max"] = _fmt(max(p90), 3)
        metrics["cs_ood_min"] = _fmt(min(ood), 3)
        metrics["cs_ood_max"] = _fmt(max(ood), 3)
        metrics["cs_known99_min"] = _fmt(min(known), 3)
        flag_lr = [float(r["unseen_flagged_at_known95"]) for r in closed if r["model"] == "logreg"]
        if flag_lr:
            metrics["cs_logreg_flag_min"] = _fmt(min(flag_lr), 3)
            metrics["cs_logreg_flag_max"] = _fmt(max(flag_lr), 3)


def _join(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def seed_tiers(seeds: Mapping[str, Any]) -> list[list[str]]:
    """Split models (ordered by mean log loss) into tiers that every seed agrees on.

    A boundary is placed after position ``i`` only when, in every seed, every model up to
    ``i`` has lower log loss than every model after it.
    """
    by_seed: Mapping[str, Mapping[str, float]] = seeds["log_loss_by_seed"]
    models = sorted(seeds["per_model"], key=lambda m: seeds["per_model"][m]["mean"])
    tiers: list[list[str]] = [[models[0]]]
    for i in range(1, len(models)):
        before, after = models[:i], models[i:]
        clean = all(max(v[m] for m in before) < min(v[m] for m in after) for v in by_seed.values())
        if clean:
            tiers.append([models[i]])
        else:
            tiers[-1].append(models[i])
    return tiers


def robustness_prose(
    summary: Mapping[str, Any], rob: Mapping[str, Any], values: ReportValues
) -> dict[str, str]:
    """Sentences whose content depends on the robustness results (escaped HTML).

    Built only from ``values`` (already checked against the markdown) and from counts in
    ``robustness.json``, so the prose cannot drift from the results.
    """
    v = values.all()
    labels = {m: str(d["label"]) for m, d in summary["models"].items()}

    def lab(m: str) -> str:
        return labels.get(m, m)

    out: dict[str, str] = {}
    seeds = rob["seed_repeats"]
    n = len(seeds["seeds"])
    tiers = seed_tiers(seeds)
    best = max(seeds["per_model"], key=lambda m: seeds["per_model"][m]["times_ranked_first"])
    if len(tiers) == 1:
        tier_text = (
            f"no model had lower log loss than all others in every one of the {n} seeds; "
            "the ordering changed from seed to seed"
        )
    elif all(len(t) == 1 for t in tiers):
        tier_text = f"the full ordering of the models was the same in all {n} seeds"
    else:
        groups = [_join([lab(m) for m in t]) for t in tiers]
        tier_text = (
            f"in all {n} seeds, every model in each group below had lower log loss than "
            "every model in the groups after it: "
            + "; then ".join(f"({g})" for g in groups)
            + ". Within a group the order changed between seeds"
        )
    out["ranking_sentence"] = (
        f"Across those repeats, {tier_text}. {lab(best)} had the lowest log loss in "
        f"{v[f'{best}_first']} of {n} seeds."
    )
    out["abstract_seeds"] = f"Across {n} repeats of the nested CV with other seeds, {tier_text}."

    lr = "logreg"
    parts = [
        f"Across the {n} seeds, the primary model's log loss ranged from {v[f'{lr}_seed_min']} "
        f"to {v[f'{lr}_seed_max']} (mean {v[f'{lr}_seed_mean']}, SD {v[f'{lr}_seed_sd']}), "
        f"compared with the seed-{v['seed']} estimate {v[f'{lr}_ll_ci']} and fold SD "
        f"{v[f'{lr}_ll_fold_sd']}."
    ]
    if "random_forest" in seeds["per_model"]:
        parts.append(
            f"The random forest ranged from {v['random_forest_seed_min']} to "
            f"{v['random_forest_seed_max']}, and the primary model had the lower log loss "
            f"in {v['wins_logreg_random_forest']} of {n} seeds."
        )
    if "mlp" in seeds["per_model"]:
        parts.append(
            f"Against the neural network, the primary model was lower in "
            f"{v['wins_logreg_mlp']} of {n} seeds."
        )
    if len(tiers) == 1:
        parts.append("So no part of the ranking survives seed variation.")
    elif all(len(t) == 1 for t in tiers):
        parts.append("So the full ranking survives seed variation.")
    else:
        parts.append(
            "So the split into the groups named in Section 3.2 survives seed variation, "
            "but the order within each group does not; the seed-42 differences inside a "
            "group should not be read as a ranking."
        )
    out["seeds_paragraph"] = " ".join(parts)

    rec = seeds["recurring_errors"]
    if len(rec) > 1:
        out["abstract_errors"] = (
            f"The most frequent errors across all {v['n_seed_runs']} seed &times; model runs "
            f"were {v['rec_true']} sample {v['rec_sample']} predicted as {v['rec_pred']} "
            f"({v['rec_runs']} runs, {v['rec_models']} of {v['n_models']} configurations) and "
            f"{v['rec2_true']} sample {v['rec2_sample']} predicted as {v['rec2_pred']} "
            f"({v['rec2_runs']} runs, {v['rec2_models']} configurations)."
        )
    else:
        out["abstract_errors"] = ""
    if rec:
        same = v["rec_sample"] == v.get("lb_top_sample")
        out["recurring_paragraph"] = (
            f"Over all {v['n_seed_runs']} seed &times; model runs, {v['n_distinct_errors']} "
            f"distinct samples were misclassified at least once. The most frequent error is "
            f"<code>{v['rec_sample']}</code> ({v['rec_true']} predicted as {v['rec_pred']}), "
            f"made in {v['rec_runs']} of {v['n_seed_runs']} runs, by {v['rec_models']} of "
            f"{v['n_models']} model configurations and in {v['rec_seeds']} of {n} seeds"
            + (", the same sample as in Section 3.3." if same else ".")
            + (
                f" The next most frequent is <code>{v['rec2_sample']}</code> "
                f"({v['rec2_true']} predicted as {v['rec2_pred']}, {v['rec2_runs']} runs, "
                f"{v['rec2_models']} configurations)."
                if "rec2_sample" in v
                else ""
            )
            + " A reproducible error in one direction across model families and fold "
            "assignments points to something about the sample rather than to noise; what "
            "that is cannot be determined from this extract (Section 3.3)."
        )
    else:
        out["recurring_paragraph"] = "No sample was misclassified in any seed repeat."

    closed = [r for r in rob["closed_set"] if r["model"] == "logreg"]
    assigned = [
        f"{r['held_out']} &rarr; {r['top_assigned']} ({v[f'cs_logreg_{r["held_out"]}_share']})"
        for r in closed
    ]
    p99 = [f"{r['held_out']} {v[f'cs_logreg_{r["held_out"]}_p99']}" for r in closed]
    flagged = [f"{r['held_out']} {v[f'cs_logreg_{r["held_out"]}_flag']}" for r in closed]
    out["closed_paragraph"] = (
        "With one tumor type removed, the four-class primary model assigns that type's "
        "samples mostly to a single known type (held-out type &rarr; main assigned type, "
        "share): " + "; ".join(assigned) + ". Share of unseen samples given a largest "
        "probability of at least 0.99: " + "; ".join(p99) + ". Across all models and "
        f"held-out types, between {v['cs_p90_min']} and {v['cs_p90_max']} of unseen samples "
        "received a probability of at least 0.9 for a type they do not belong to (table in "
        "A.3). Confidence is nonetheless lower for unseen samples: (1 &minus; largest probability) "
        f"separates unseen from known samples with AUROC between {v['cs_ood_min']} and "
        f"{v['cs_ood_max']}. An abstention rule whose cut-off keeps 95% of known samples "
        "would have flagged this share of each held-out type for the primary model: "
        + "; ".join(flagged)
        + ". So confidence is a useful warning, but without such a rule the model labels "
        "every unseen sample as one of the four types it knows, so the full model's "
        "probabilities are only meaningful for samples that truly belong to one of its five "
        "types."
    )
    out["abstract_closed"] = (
        "In a leave-one-class-out test, the share of samples of an unseen tumor type "
        "assigned to a known type with probability of at least 0.9 ranged from "
        f"{v['cs_p90_min']} to {v['cs_p90_max']} (depending on type and model); "
        "an abstention rule whose cut-off keeps 95% of known samples would "
        f"have flagged {v['cs_logreg_flag_min']} to {v['cs_logreg_flag_max']} of them for the "
        "primary model."
    )
    return out


def class_count_table(summary: Mapping[str, Any]) -> Table:
    counts: Mapping[str, int] = summary["data"]["class_counts"]
    n = int(summary["data"]["n_samples"])
    rows: Table = [["Tumor type (outcome class)", "Samples", "Share"]]
    for cls in sorted(counts, key=lambda c: -counts[c]):
        rows.append([cls, str(counts[cls]), f"{100 * counts[cls] / n:.1f}%"])
    rows.append(["Total", str(n), "100.0%"])
    return rows


def tuned_params_table(summary: Mapping[str, Any]) -> Table:
    """Hyperparameters chosen by the inner loop in each outer fold."""
    labels = {name: m["label"] for name, m in summary["models"].items()}
    by_fold: Mapping[str, list[Mapping[str, Any]]] = summary["best_params_by_fold"]
    n_folds = max(len(v) for v in by_fold.values())
    rows: Table = [["Model", *[f"Fold {i + 1}" for i in range(n_folds)]]]
    for name, folds in by_fold.items():
        cells = []
        for p in folds:
            parts = [f"{k.split('__')[-1]}={v}" for k, v in sorted(p.items())]
            cells.append(", ".join(parts))
        rows.append([labels.get(name, name), *cells])
    return rows


def _git_commit(repo: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


def load_template() -> Template:
    text = resources.files("tumor_origin").joinpath(TEMPLATE_NAME).read_text(encoding="utf-8")
    return Template(text)


def render_report(
    results_dir: Path,
    figures_dir: Path,
    *,
    embed_figures: bool = True,
    generated: dt.date | None = None,
    commit: str | None = None,
) -> str:
    """Render the full HTML report as a string."""
    md_path = results_dir / "summary.md"
    json_path = results_dir / "summary.json"
    expl_path = results_dir / "explanations.json"
    for p in (md_path, json_path, expl_path):
        if not p.is_file():
            raise ReportError(f"missing {p}; run `tumor-origin evaluate` first")
    rob_md_path = results_dir / "robustness.md"
    rob_json_path = results_dir / "robustness.json"
    for p in (rob_md_path, rob_json_path):
        if not p.is_file():
            raise ReportError(f"missing {p}; run `tumor-origin robustness` first")
    markdown = md_path.read_text(encoding="utf-8")
    rob_markdown = rob_md_path.read_text(encoding="utf-8")
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    explanations = json.loads(expl_path.read_text(encoding="utf-8"))
    robustness = json.loads(rob_json_path.read_text(encoding="utf-8"))

    tables = parse_markdown_tables(markdown)
    missing = [s for s in REQUIRED_SECTIONS if s not in tables]
    if missing:
        raise ReportError(f"summary.md lacks tables for: {', '.join(missing)}")
    rob_tables = parse_markdown_tables(rob_markdown)
    missing = [s for s in ROBUSTNESS_SECTIONS if s not in rob_tables]
    if missing:
        raise ReportError(f"robustness.md lacks tables for: {', '.join(missing)}")

    values = report_values(summary, explanations, robustness)
    both = markdown + "\n" + rob_markdown
    absent = [f"{k}={v}" for k, v in values.metrics.items() if v not in both]
    if absent:
        raise ReportError(
            "quoted values do not appear in summary.md or robustness.md (stale results?): "
            + "; ".join(absent)
        )

    mapping: dict[str, str] = {k: html.escape(v) for k, v in values.all().items()}
    mapping.update(robustness_prose(summary, robustness, values))
    mapping.update(
        {
            "version": __version__,
            "commit": html.escape(commit if commit is not None else _git_commit(results_dir)),
            "generated": (generated or dt.datetime.now(dt.UTC).date()).isoformat(),
            "disclaimer": html.escape(DISCLAIMER),
            "table_counts": table_html(class_count_table(summary), css_class="narrow"),
            "table_headline": table_html(tables[SECTION_HEADLINE], css_class="wide"),
            "table_recall": table_html(tables[SECTION_RECALL]),
            "table_calibration_primary": table_html(
                filter_rows(tables[SECTION_CALIBRATION], 0, ["logreg"])
            ),
            "table_calibration_all": table_html(tables[SECTION_CALIBRATION], css_class="compact"),
            "table_stability": table_html(tables[SECTION_STABILITY], css_class="compact"),
            "table_misclassified": table_html(tables[SECTION_MISCLASSIFIED], css_class="compact"),
            "table_risk": table_html(tables[SECTION_RISK], css_class="compact"),
            "table_seeds": table_html(rob_tables[SECTION_SEEDS], css_class="compact"),
            "table_pairwise": table_html(rob_tables[SECTION_PAIRWISE], css_class="compact"),
            "table_recurring": table_html(rob_tables[SECTION_RECURRING], css_class="compact"),
            "table_null": table_html(rob_tables[SECTION_NULL], css_class="compact"),
            "table_closed_primary": table_html(
                filter_rows(rob_tables[SECTION_CLOSED], 1, ["logreg"]), css_class="compact"
            ),
            "table_closed_all": table_html(rob_tables[SECTION_CLOSED], css_class="compact"),
            "table_top_genes": table_html(tables[SECTION_TOP_GENES], css_class="compact"),
            "table_params": table_html(tuned_params_table(summary), css_class="compact"),
        }
    )
    for stem in FIGURES:
        mapping[f"fig_{stem}"] = figure_html(
            figures_dir / f"{stem}.png", caption=stem.replace("_", " "), embed=embed_figures
        )
    try:
        return load_template().substitute(mapping)
    except (KeyError, ValueError) as err:
        raise ReportError(f"report template placeholder problem: {err}") from err


def write_report(
    results_dir: Path,
    figures_dir: Path,
    out_html: Path,
    *,
    embed_figures: bool = True,
    commit: str | None = None,
) -> Path:
    out_html.parent.mkdir(parents=True, exist_ok=True)
    text = render_report(results_dir, figures_dir, embed_figures=embed_figures, commit=commit)
    out_html.write_text(text, encoding="utf-8")
    return out_html


# --------------------------------------------------------------------------- PDF


def find_browser(explicit: str | None = None) -> str | None:
    """Locate a Chromium-family browser: ``explicit``, ``$REPORT_BROWSER``, then PATH."""
    for cand in (explicit, os.environ.get("REPORT_BROWSER")):
        if cand:
            return shutil.which(cand) or (cand if Path(cand).is_file() else None)
    for name in BROWSER_CANDIDATES:
        found = shutil.which(name)
        if found:
            return found
    return None


def html_to_pdf(html_path: Path, pdf_path: Path, browser: str, timeout: float = 180) -> Path:
    """Print ``html_path`` to ``pdf_path`` with a headless Chromium-family browser."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.unlink(missing_ok=True)  # never mistake an old file for fresh output
    cmd = [
        browser,
        "--headless",
        "--no-sandbox",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as err:
        raise ReportError(f"PDF printing failed with {browser}: {err}") from err
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise ReportError(f"{browser} did not write {pdf_path}")
    return pdf_path
