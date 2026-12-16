"""Robustness studies that go beyond one nested-CV run.

Three studies, each built from the same leakage-safe :func:`~tumor_origin.evaluation.nested_cv`:

* **Seed repeats.** Rerun nested CV with different seeds (new outer and inner fold
  assignments, new model seeds). The spread of each model's log loss across seeds shows
  refit and split variability, which the bootstrap over pooled predictions ignores.
* **Permutation null.** Rerun the primary model's nested CV on many independently
  permuted label vectors. The distribution of macro AUROC under permutation is the null
  against which a leak (or a real signal) is judged; one permutation is not a null.
* **Closed-set (leave-one-class-out) test.** Remove one tumor type entirely, run nested CV
  on the other four, and score the removed samples with the fold models. A closed-set
  classifier must assign an unseen type to one of the classes it knows; the question is
  how confident it is when it does.

Every unit of work (one seed x model, one permutation, one held-out class x model) is cached
as JSON under ``cache_dir`` so an interrupted run resumes where it stopped.

Research and education only. Not medical advice and not a diagnostic tool.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from tumor_origin.evaluation import encode_labels, nested_cv, point_metrics
from tumor_origin.models import DEFAULT_K_GRID, PRIMARY_MODEL
from tumor_origin.seed import derive_seeds

Progress = Callable[[str], None]


def _cached(path: Path, compute: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    if path.is_file():
        loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return loaded
    value = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1), encoding="utf-8")
    tmp.replace(path)
    return value


# --------------------------------------------------------------------------- seeds


def seed_repeats(
    X: pd.DataFrame,
    y: pd.Series,
    models: Sequence[str],
    seeds: Sequence[int],
    cache_dir: Path,
    *,
    outer_folds: int = 5,
    inner_folds: int = 3,
    k_grid: tuple[int, ...] = DEFAULT_K_GRID,
    n_jobs: int = 1,
    progress: Progress = print,
) -> list[dict[str, Any]]:
    """Nested CV for every (seed, model); returns one record per pair."""
    records: list[dict[str, Any]] = []
    ids = [str(i) for i in X.index]
    for seed in seeds:
        for model in models:

            def run(model: str = model, seed: int = seed) -> dict[str, Any]:
                res = nested_cv(
                    X,
                    y,
                    model,
                    seed=seed,
                    outer_folds=outer_folds,
                    inner_folds=inner_folds,
                    k_grid=k_grid,
                    n_jobs=n_jobs,
                )
                pm = point_metrics(res.y_true, res.proba, res.classes)
                wrong = np.flatnonzero(res.y_pred != res.y_true)
                return {
                    "seed": seed,
                    "model": model,
                    "log_loss": pm["log_loss"],
                    "brier": pm["brier"],
                    "auroc_macro_ovr": pm["auroc_macro_ovr"],
                    "accuracy": pm["accuracy"],
                    "n_errors": len(wrong),
                    "errors": [
                        {
                            "sample": ids[i],
                            "true": res.classes[int(res.y_true[i])],
                            "predicted": res.classes[int(res.y_pred[i])],
                        }
                        for i in wrong
                    ],
                    "k_by_fold": [f.best_params.get("select__k") for f in res.folds],
                }

            rec = _cached(cache_dir / "seeds" / f"seed{seed}_{model}.json", run)
            progress(f"seed {seed} {model}: log loss {rec['log_loss']:.4f}")
            records.append(rec)
    return records


def summarise_seeds(
    records: Sequence[dict[str, Any]], headline: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Spread of log loss across seeds, rank stability, and recurring errors.

    ``headline`` maps model -> the seed-42 summary entry (point estimate, bootstrap CI,
    fold SD) so the seed spread can be shown next to the other uncertainty measures.
    """
    df = pd.DataFrame(records)
    models = list(dict.fromkeys(df["model"]))
    seeds = sorted(df["seed"].unique().tolist())
    wide = df.pivot_table(index="seed", columns="model", values="log_loss", aggfunc="first")[models]
    ranks = wide.rank(axis=1, method="min")
    per_model: dict[str, Any] = {}
    for m in models:
        v = wide[m].to_numpy(dtype=float)
        h = headline.get(m, {})
        per_model[m] = {
            "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
            "min": float(v.min()),
            "max": float(v.max()),
            "mean_errors": float(df.loc[df["model"] == m, "n_errors"].mean()),
            "times_ranked_first": int((ranks[m] == 1).sum()),
            "rank_counts": {
                str(int(r)): int((ranks[m] == r).sum()) for r in sorted(ranks[m].unique())
            },
            "headline_log_loss": h.get("log_loss"),
            "headline_ci": [h.get("log_loss_lo"), h.get("log_loss_hi")],
            "headline_fold_sd": h.get("log_loss_fold_sd"),
            "k_chosen": sorted(
                {int(k) for ks in df.loc[df["model"] == m, "k_by_fold"] for k in ks}
            ),
        }
    orderings = [tuple(wide.loc[s].sort_values().index) for s in seeds]
    modal = max(set(orderings), key=orderings.count)
    pairwise: dict[str, int] = {}
    for i, a in enumerate(models):
        for b in models[i + 1 :]:
            pairwise[f"{a}<{b}"] = int((wide[a] < wide[b]).sum())

    errs: dict[tuple[str, str, str], set[tuple[int, str]]] = {}
    for r in records:
        for e in r["errors"]:
            errs.setdefault((e["sample"], e["true"], e["predicted"]), set()).add(
                (int(r["seed"]), str(r["model"]))
            )
    recurring: list[dict[str, Any]] = [
        {
            "sample": s,
            "true": t,
            "predicted": p,
            "n_runs": len(runs),
            "n_models": len({m for _, m in runs}),
            "n_seeds": len({sd for sd, _ in runs}),
        }
        for (s, t, p), runs in errs.items()
    ]
    recurring.sort(key=lambda d: (-int(d["n_runs"]), str(d["sample"])))
    return {
        "seeds": seeds,
        "models": models,
        "n_runs_total": len(records),
        "per_model": per_model,
        "orderings_identical": len(set(orderings)) == 1,
        "modal_ordering": list(modal),
        "modal_ordering_count": orderings.count(modal),
        "pairwise_wins": pairwise,
        "log_loss_by_seed": {str(s): {m: float(wide.loc[s, m]) for m in models} for s in seeds},
        "recurring_errors": recurring,
    }


# --------------------------------------------------------------------------- null


def permutation_null(
    X: pd.DataFrame,
    y: pd.Series,
    n_permutations: int,
    cache_dir: Path,
    *,
    seed: int = 42,
    model: str = PRIMARY_MODEL,
    outer_folds: int = 5,
    inner_folds: int = 3,
    k_grid: tuple[int, ...] = DEFAULT_K_GRID,
    n_jobs: int = 1,
    progress: Progress = print,
) -> list[dict[str, Any]]:
    """Nested CV on ``n_permutations`` independently permuted copies of ``y``.

    Permutation ``i`` uses child seed ``i`` of ``seed`` both to shuffle the labels and
    to split the folds, so each draw is independent and reproducible.
    """
    child = derive_seeds(seed, n_permutations)
    out: list[dict[str, Any]] = []
    for i, s in enumerate(child):

        def run(s: int = s, i: int = i) -> dict[str, Any]:
            rng = np.random.default_rng(s)
            y_perm = pd.Series(rng.permutation(y.to_numpy()), index=y.index, name=y.name)
            res = nested_cv(
                X,
                y_perm,
                model,
                seed=s,
                outer_folds=outer_folds,
                inner_folds=inner_folds,
                k_grid=k_grid,
                n_jobs=n_jobs,
            )
            pm = point_metrics(res.y_true, res.proba, res.classes)
            return {
                "permutation": i,
                "seed": s,
                "model": model,
                "auroc_macro_ovr": pm["auroc_macro_ovr"],
                "accuracy": pm["accuracy"],
                "balanced_accuracy": pm["balanced_accuracy"],
                "log_loss": pm["log_loss"],
            }

        rec = _cached(cache_dir / "null" / f"{model}_perm{i:03d}.json", run)
        progress(f"permutation {i + 1}/{n_permutations}: AUROC {rec['auroc_macro_ovr']:.3f}")
        out.append(rec)
    return out


def summarise_null(
    records: Sequence[dict[str, Any]], observed: dict[str, float], majority_rate: float
) -> dict[str, Any]:
    """Null distribution summary plus the permutation p-value of the observed result.

    p = (1 + #{null >= observed}) / (1 + n) for AUROC and accuracy, and with ``<=`` for
    log loss (lower is better). With n permutations the smallest attainable p is
    1 / (n + 1).
    """
    n = len(records)
    out: dict[str, Any] = {"n_permutations": n, "majority_class_rate": majority_rate}
    for key, better in (
        ("auroc_macro_ovr", "higher"),
        ("balanced_accuracy", "higher"),
        ("accuracy", "higher"),
        ("log_loss", "lower"),
    ):
        v = np.asarray([r[key] for r in records], dtype=float)
        obs = float(observed[key])
        hits = int((v >= obs).sum()) if better == "higher" else int((v <= obs).sum())
        out[key] = {
            "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if n > 1 else float("nan"),
            "min": float(v.min()),
            "max": float(v.max()),
            "q025": float(np.percentile(v, 2.5)),
            "q975": float(np.percentile(v, 97.5)),
            "observed": obs,
            "p_value": (1 + hits) / (1 + n),
            "values": v.tolist(),
        }
    return out


# --------------------------------------------------------------------------- closed set


def closed_set(
    X: pd.DataFrame,
    y: pd.Series,
    models: Sequence[str],
    cache_dir: Path,
    *,
    seed: int = 42,
    outer_folds: int = 5,
    inner_folds: int = 3,
    k_grid: tuple[int, ...] = DEFAULT_K_GRID,
    n_jobs: int = 1,
    progress: Progress = print,
) -> list[dict[str, Any]]:
    """Leave one tumor type out of training and score it with the four-class models.

    The four known classes get ordinary out-of-fold predictions from nested CV. The
    held-out samples are shuffled (seeded) and split into ``outer_folds`` chunks; chunk
    ``i`` is scored by outer fold ``i``'s model, so every unseen sample, like every
    known one, is scored by exactly one model.
    """
    _, all_classes = encode_labels(y)
    out: list[dict[str, Any]] = []
    for held in all_classes:
        for model in models:

            def run(model: str = model, held: str = held) -> dict[str, Any]:
                known = (y != held).to_numpy()
                Xk, yk = X.loc[known], y.loc[known]
                res = nested_cv(
                    Xk,
                    yk,
                    model,
                    seed=seed,
                    outer_folds=outer_folds,
                    inner_folds=inner_folds,
                    k_grid=k_grid,
                    n_jobs=n_jobs,
                )
                X_un = X.loc[~known].to_numpy(dtype=np.float64)
                order = np.random.default_rng(seed).permutation(len(X_un))
                proba_un = np.full((len(X_un), len(res.classes)), np.nan)
                for f, chunk in zip(res.folds, np.array_split(order, outer_folds), strict=True):
                    proba_un[chunk] = f.estimator.predict_proba(X_un[chunk])
                return {
                    "held_out": held,
                    "model": model,
                    "classes": res.classes,
                    "known_true": [res.classes[i] for i in res.y_true],
                    "known_proba": res.proba.tolist(),
                    "unseen_ids": [str(i) for i in X.index[~known]],
                    "unseen_proba": proba_un.tolist(),
                }

            rec = _cached(cache_dir / "closed_set" / f"{held}_{model}.json", run)
            progress(f"closed set: {held} held out, {model} done")
            out.append(rec)
    return out


def summarise_closed_set(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per (held-out class, model): how confidently unseen samples are assigned.

    * ``unseen_median_maxp``: median of the largest class probability for unseen samples.
    * ``unseen_frac_maxp_ge_0.9`` / ``_0.99``: share assigned with at least that confidence.
    * ``assigned``: share of unseen samples assigned to each known class.
    * ``known_*``: the same for the known classes' out-of-fold predictions.
    * ``ood_auroc``: AUROC of (1 - max probability) for telling unseen from known samples;
      0.5 = the model's confidence carries no warning, 1 = perfect warning.
    * ``unseen_flagged_at_known95``: share of unseen samples whose max probability falls
      below the 5th percentile of the known samples' max probability, that is, the share
      an abstention rule that keeps 95% of known samples would flag.
    """
    rows: list[dict[str, Any]] = []
    for r in records:
        classes: list[str] = r["classes"]
        pu = np.asarray(r["unseen_proba"], dtype=float)
        pk = np.asarray(r["known_proba"], dtype=float)
        mu, mk = pu.max(axis=1), pk.max(axis=1)
        assigned = pd.Series([classes[i] for i in pu.argmax(axis=1)]).value_counts(normalize=True)
        known_true = np.asarray(r["known_true"])
        known_pred = np.asarray([classes[i] for i in pk.argmax(axis=1)])
        score = np.concatenate([1 - mk, 1 - mu])
        label = np.concatenate([np.zeros(len(mk)), np.ones(len(mu))])
        rows.append(
            {
                "held_out": r["held_out"],
                "model": r["model"],
                "n_unseen": len(mu),
                "n_known": len(mk),
                "unseen_median_maxp": float(np.median(mu)),
                "unseen_frac_maxp_ge_0.9": float((mu >= 0.9).mean()),
                "unseen_frac_maxp_ge_0.99": float((mu >= 0.99).mean()),
                "known_median_maxp": float(np.median(mk)),
                "known_frac_maxp_ge_0.99": float((mk >= 0.99).mean()),
                "known_accuracy": float((known_true == known_pred).mean()),
                "assigned": {str(k): float(v) for k, v in assigned.items()},
                "top_assigned": str(assigned.index[0]),
                "top_assigned_share": float(assigned.iloc[0]),
                "ood_auroc": float(roc_auc_score(label, score)),
                "unseen_flagged_at_known95": float((mu < np.percentile(mk, 5)).mean()),
            }
        )
    return rows


# --------------------------------------------------------------------------- outputs


def _f(v: float, d: int = 4) -> str:
    return f"{v:.{d}f}"


def render_markdown(
    seeds: dict[str, Any] | None,
    null: dict[str, Any] | None,
    closed: list[dict[str, Any]] | None,
    labels: dict[str, str],
) -> str:
    """Tables for ``reports/results/robustness.md`` (every number the report quotes)."""
    lines = [
        "# Robustness studies",
        "",
        "_Generated by `tumor-origin robustness`. Do not edit by hand. "
        "Research and education only; not a diagnostic tool._",
    ]
    if seeds is not None:
        n = len(seeds["seeds"])
        lines += [
            "",
            "## Seed repeats",
            "",
            f"Nested CV rerun with {n} seeds ({', '.join(str(s) for s in seeds['seeds'])}); "
            "each seed changes the outer and inner fold assignment and the model seeds. "
            "Headline = seed 42 point estimate, its 95% bootstrap interval and its fold SD.",
            "",
            "| Model | Seed mean | Seed SD | Seed min | Seed max | Headline [bootstrap 95%] "
            "| Headline fold SD | Mean errors | Ranked first |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for m, d in seeds["per_model"].items():
            lo, hi = d["headline_ci"]
            head = (
                f"{_f(d['headline_log_loss'])} [{_f(lo)}, {_f(hi)}]"
                if d["headline_log_loss"] is not None
                else "n/a"
            )
            fsd = _f(d["headline_fold_sd"]) if d["headline_fold_sd"] is not None else "n/a"
            lines.append(
                f"| {labels.get(m, m)} | {_f(d['mean'])} | {_f(d['sd'])} | {_f(d['min'])} "
                f"| {_f(d['max'])} | {head} | {fsd} | {d['mean_errors']:.1f} "
                f"| {d['times_ranked_first']} / {n} |"
            )
        lines += [
            "",
            "## Pairwise wins across seeds",
            "",
            "Seeds (of the total) in which the row model had lower log loss than the column model.",
            "",
        ]
        models = seeds["models"]
        lines.append("| Model | " + " | ".join(labels.get(m, m) for m in models) + " |")
        lines.append("|---" * (len(models) + 1) + "|")
        for a in models:
            cells = []
            for b in models:
                if a == b:
                    cells.append("-")
                elif f"{a}<{b}" in seeds["pairwise_wins"]:
                    cells.append(f"{seeds['pairwise_wins'][f'{a}<{b}']} / {n}")
                else:
                    cells.append(f"{n - seeds['pairwise_wins'][f'{b}<{a}']} / {n}")
            lines.append(f"| {labels.get(a, a)} | " + " | ".join(cells) + " |")
        lines += [
            "",
            "## Recurring errors across seeds and models",
            "",
            f"Every misclassified sample over all {seeds['n_runs_total']} seed x model runs, "
            "with how many runs, models and seeds made the same error.",
            "",
            "| Sample | True | Predicted | Runs | Models | Seeds |",
            "|---|---|---|---|---|---|",
        ]
        for e in seeds["recurring_errors"]:
            lines.append(
                f"| {e['sample']} | {e['true']} | {e['predicted']} | {e['n_runs']} "
                f"| {e['n_models']} | {e['n_seeds']} |"
            )
    if null is not None:
        n = null["n_permutations"]
        lines += [
            "",
            "## Permutation null distribution",
            "",
            f"Logistic regression nested CV on {n} independently permuted label vectors "
            f"(majority-class rate {_f(null['majority_class_rate'], 3)}). "
            f"p = (1 + #null at least as good as observed) / (1 + {n}); the smallest "
            f"attainable value is {_f(1 / (n + 1), 4)}.",
            "",
            "| Measure | Null mean | Null SD | Null 2.5% | Null 97.5% | Null min | Null max "
            "| Observed (real labels) | Permutation p |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for key, name in (
            ("auroc_macro_ovr", "Macro AUROC"),
            ("balanced_accuracy", "Balanced accuracy"),
            ("accuracy", "Accuracy"),
            ("log_loss", "Log loss"),
        ):
            d = null[key]
            lines.append(
                f"| {name} | {_f(d['mean'], 3)} | {_f(d['sd'], 3)} | {_f(d['q025'], 3)} "
                f"| {_f(d['q975'], 3)} | {_f(d['min'], 3)} | {_f(d['max'], 3)} "
                f"| {_f(d['observed'], 4)} | {_f(d['p_value'], 4)} |"
            )
    if closed is not None:
        lines += [
            "",
            "## Closed-set test (leave one tumor type out)",
            "",
            "Train on four types, score the fifth. Max p = the largest class probability. "
            "OOD AUROC = how well (1 - max p) separates unseen from known samples "
            "(0.5 = no warning, 1 = perfect warning). Flagged = share of unseen samples an "
            "abstention rule would catch if its cut-off kept 95% of known samples.",
            "",
            "| Held out | Model | n unseen | Unseen median max p | Unseen max p >= 0.9 "
            "| Unseen max p >= 0.99 | Known median max p | Known max p >= 0.99 "
            "| Mostly assigned to | Share | OOD AUROC | Flagged |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in closed:
            lines.append(
                f"| {r['held_out']} | {r['model']} | {r['n_unseen']} "
                f"| {_f(r['unseen_median_maxp'], 3)} | {_f(r['unseen_frac_maxp_ge_0.9'], 3)} "
                f"| {_f(r['unseen_frac_maxp_ge_0.99'], 3)} | {_f(r['known_median_maxp'], 3)} "
                f"| {_f(r['known_frac_maxp_ge_0.99'], 3)} | {r['top_assigned']} "
                f"| {_f(r['top_assigned_share'], 3)} | {_f(r['ood_auroc'], 3)} "
                f"| {_f(r['unseen_flagged_at_known95'], 3)} |"
            )
    return "\n".join(lines) + "\n"


def write_outputs(
    results_dir: Path,
    figures_dir: Path,
    *,
    seeds: dict[str, Any] | None,
    null: dict[str, Any] | None,
    closed_rows: list[dict[str, Any]] | None,
    closed_records: list[dict[str, Any]] | None,
    headline: dict[str, dict[str, Any]],
    labels: dict[str, str],
) -> list[Path]:
    """Write robustness.json, robustness.md and the figures; return the paths written."""
    from tumor_origin import plots

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    payload = {"seed_repeats": seeds, "permutation_null": null, "closed_set": closed_rows}
    jp = results_dir / "robustness.json"
    jp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    mp = results_dir / "robustness.md"
    mp.write_text(render_markdown(seeds, null, closed_rows, labels), encoding="utf-8")
    written += [jp, mp]
    if seeds is not None:
        written.append(
            plots.seed_spread(
                seeds["log_loss_by_seed"], headline, labels, figures_dir / "seed_spread.png"
            )
        )
    if null is not None:
        written.append(plots.null_distribution(null, figures_dir / "permutation_null.png"))
    if closed_rows is not None and closed_records is not None:
        written.append(
            plots.closed_set_plot(
                closed_rows, closed_records, PRIMARY_MODEL, figures_dir / "closed_set_logreg.png"
            )
        )
    return written
