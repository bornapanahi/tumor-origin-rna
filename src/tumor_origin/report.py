"""Build the TRIPOD+AI-style study report (HTML, optionally PDF).

The report is assembled only from files that ``tumor-origin evaluate`` wrote:

* ``reports/results/summary.md``: every results table is copied from here cell by cell,
  so the report cannot show a number that the evaluation did not produce.
* ``reports/results/summary.json``: the few numbers quoted in the prose are formatted
  from here with the same rounding that ``summary.md`` uses (a test checks that each one
  appears verbatim in ``summary.md``).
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
REQUIRED_SECTIONS = (
    SECTION_HEADLINE,
    SECTION_RECALL,
    SECTION_CALIBRATION,
    SECTION_STABILITY,
    SECTION_TOP_GENES,
)

#: Figures the template places, by file stem.
FIGURES = (
    "log_loss_ci",
    "brier_ci",
    "auroc_ci",
    "calibration_ovr",
    "decision_curves",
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


def report_values(summary: Mapping[str, Any], explanations: Mapping[str, Any]) -> ReportValues:
    """Format every number quoted in the narrative from ``summary.json``."""
    models: Mapping[str, Mapping[str, Any]] = summary["models"]
    if "logreg" not in models:
        raise ReportError("summary.json has no 'logreg' (primary model) entry")
    metrics: dict[str, str] = {}
    for name, m in models.items():
        metrics[f"{name}_ll"] = _fmt(m["log_loss"])
        metrics[f"{name}_ll_ci"] = _fmt_ci(m, "log_loss")
        metrics[f"{name}_brier"] = _fmt(m["brier"])
        metrics[f"{name}_brier_ci"] = _fmt_ci(m, "brier")
        metrics[f"{name}_auroc"] = _fmt(m["auroc_macro_ovr"])
        metrics[f"{name}_acc_ci"] = _fmt_ci(m, "accuracy")
        metrics[f"{name}_bacc_ci"] = _fmt_ci(m, "balanced_accuracy")
        metrics[f"{name}_errors"] = f"{int(m['n_errors'])} / {summary['data']['n_samples']}"
    min_coad = min(float(m["recall_COAD"]) for m in models.values())
    metrics["min_recall_coad"] = _fmt(min_coad, 3)
    metrics["logreg_recall_luad"] = _fmt(float(models["logreg"]["recall_LUAD"]), 3)

    ctrl = summary["shuffled_label_control"]
    metrics["ctrl_auroc"] = _fmt(ctrl["auroc_macro_ovr"], 3)
    metrics["ctrl_acc"] = _fmt(ctrl["accuracy"], 3)
    metrics["ctrl_bacc"] = _fmt(ctrl["balanced_accuracy"], 3)
    metrics["ctrl_majority"] = _fmt(ctrl["majority_class_rate"], 3)

    st = explanations["stability"]
    for k in (10, 20, 50):
        metrics[f"shap{k}_j"] = _fmt(st[f"shap_top{k}_jaccard"], 2)
        metrics[f"perm{k}_j"] = _fmt(st[f"perm_top{k}_jaccard"], 2)
        metrics[f"shap_vs_perm{k}"] = _fmt(st[f"shap_vs_perm_top{k}_overlap"], 2)

    calib = [c for c in summary["calibration_ovr"] if c["model"] == "logreg"]
    metrics["logreg_max_ece"] = _fmt(max(float(c["ece"]) for c in calib))

    d = summary["data"]
    counts: Mapping[str, int] = d["class_counts"]
    n = int(d["n_samples"])
    smallest = min(counts, key=lambda c: counts[c])
    largest = max(counts, key=lambda c: counts[c])
    alphas = [p.get("clf__alpha") for p in summary["best_params_by_fold"]["logreg"]]
    smallest_alpha = min(a for a in alphas if a is not None)
    errors = [int(m["n_errors"]) for m in models.values()]
    facts = {
        "min_errors": str(min(errors)),
        "max_errors": str(max(errors)),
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
        "k_grid": ", ".join(str(k) for k in d["k_grid"]),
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
    }
    return ReportValues(metrics=metrics, facts=facts)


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
    markdown = md_path.read_text(encoding="utf-8")
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    explanations = json.loads(expl_path.read_text(encoding="utf-8"))

    tables = parse_markdown_tables(markdown)
    missing = [s for s in REQUIRED_SECTIONS if s not in tables]
    if missing:
        raise ReportError(f"summary.md lacks tables for: {', '.join(missing)}")

    values = report_values(summary, explanations)
    absent = [f"{k}={v}" for k, v in values.metrics.items() if v not in markdown]
    if absent:
        raise ReportError(
            "quoted values do not appear in summary.md (stale results?): " + "; ".join(absent)
        )

    mapping: dict[str, str] = {k: html.escape(v) for k, v in values.all().items()}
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
            "table_stability": table_html(tables[SECTION_STABILITY]),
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
