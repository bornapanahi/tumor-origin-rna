"""Command-line interface: ``tumor-origin <command>``.

Commands:
    info            Print version and the research-only disclaimer.
    validate-data   Load the dataset and run shape / label checks.
    runs list       List tracked experiment runs.
    runs show ID    Show params, metrics and artifacts for one run.
    evaluate        Nested CV for all models, figures, explanations, tracking.
    train           Fit the final model on all samples and save it to models/.
    models list     List saved models.
    predict         Predict tumor type for samples in a CSV (research only).
    serve           Start the FastAPI prediction service.
    report          Build the TRIPOD+AI-style study report (HTML, optional PDF).

Exit codes: 0 success, 1 validation or model error, 2 missing input files.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from tumor_origin import DISCLAIMER, __version__
from tumor_origin.config import DataConfig, ProjectConfig, TrackingConfig, load_config
from tumor_origin.data import DataValidationError, load_from_config
from tumor_origin.models import MODEL_SPECS, PRIMARY_MODEL
from tumor_origin.tracker import ExperimentTracker

DEFAULT_CONFIG = Path("configs/default.toml")
DEFAULT_MODEL_DIR = Path("models")


def _load_project_config(path: Path) -> ProjectConfig:
    return load_config(path)


def _cmd_info(_: argparse.Namespace) -> int:
    print(f"tumor-origin {__version__}")
    print(DISCLAIMER)
    return 0


def _cmd_validate_data(args: argparse.Namespace) -> int:
    cfg = _load_project_config(args.config).data
    if args.expression or args.labels:
        cfg = DataConfig(
            expression_path=args.expression or cfg.expression_path,
            labels_path=args.labels or cfg.labels_path,
            expected_n_samples=cfg.expected_n_samples,
            expected_n_genes=cfg.expected_n_genes,
            expected_classes=cfg.expected_classes,
            expected_class_counts=cfg.expected_class_counts,
        )
    try:
        ds = load_from_config(cfg)
    except FileNotFoundError as err:
        print(f"error: {err}", file=sys.stderr)
        print("hint: run scripts/download_data.py first (see README)", file=sys.stderr)
        return 2
    except DataValidationError as err:
        print(f"validation failed: {err}", file=sys.stderr)
        return 1
    summary = {
        "n_samples": ds.n_samples,
        "n_genes": ds.n_genes,
        "class_counts": ds.class_counts(),
        "expression_sha256": ds.expression_sha256,
        "labels_sha256": ds.labels_sha256,
    }
    print(json.dumps(summary, indent=2))
    print("OK: dataset passed all checks")
    return 0


def _db_path(args: argparse.Namespace) -> Path:
    if args.db is not None:
        return Path(args.db)
    return _load_project_config(args.config).tracking.db_path


def _cmd_runs_list(args: argparse.Namespace) -> int:
    with ExperimentTracker(_db_path(args)) as tracker:
        runs = tracker.list_runs()
    if not runs:
        print("no runs recorded")
        return 0
    print(f"{'run_id':<32}  {'name':<24}  {'status':<8}  {'seed':>6}  started_at")
    for r in runs:
        seed = "" if r.seed is None else str(r.seed)
        print(f"{r.run_id:<32}  {r.name[:24]:<24}  {r.status:<8}  {seed:>6}  {r.started_at}")
    return 0


def _cmd_runs_show(args: argparse.Namespace) -> int:
    with ExperimentTracker(_db_path(args)) as tracker:
        try:
            run = tracker.get_run(args.run_id)
        except KeyError as err:
            print(f"error: {err.args[0]}", file=sys.stderr)
            return 1
        payload = {
            "run": run.__dict__,
            "params": tracker.get_params(run.run_id),
            "metrics": tracker.get_metrics(run.run_id),
            "artifacts": tracker.get_artifacts(run.run_id),
        }
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    import warnings

    from tumor_origin.experiment import run_evaluation
    from tumor_origin.models import MAIN_MODELS

    warnings.filterwarnings("ignore", category=FutureWarning)
    config = _load_project_config(args.config)
    if args.db is not None:
        config = replace(config, tracking=TrackingConfig(db_path=args.db))
    try:
        ds = load_from_config(config.data)
    except (FileNotFoundError, DataValidationError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    models = tuple(args.models) if args.models else MAIN_MODELS
    out = run_evaluation(
        ds,
        config,
        models=models,
        reports_dir=args.reports_dir,
        outputs_dir=args.outputs_dir,
        n_boot=args.n_boot,
        n_jobs=args.n_jobs,
        explain=not args.no_explain,
    )
    print(f"wrote {len(out.figures)} figures to {args.reports_dir / 'figures'}")
    print(f"results table: {args.reports_dir / 'results' / 'summary.md'}")
    print(DISCLAIMER)
    return 0


def _cmd_robustness(args: argparse.Namespace) -> int:
    import warnings

    from tumor_origin import robustness as rb
    from tumor_origin.models import MAIN_MODELS, MODEL_SPECS

    warnings.filterwarnings("ignore", category=FutureWarning)
    config = _load_project_config(args.config)
    summary_path = args.reports_dir / "results" / "summary.json"
    if not summary_path.is_file():
        print(f"error: {summary_path} missing; run `tumor-origin evaluate` first", file=sys.stderr)
        return 2
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    try:
        ds = load_from_config(config.data)
    except (FileNotFoundError, DataValidationError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    cache = args.outputs_dir / "robustness"
    labels = {m: spec.label for m, spec in MODEL_SPECS.items()}
    common = {
        "outer_folds": config.cv.outer_folds,
        "inner_folds": config.cv.inner_folds,
        "n_jobs": args.n_jobs,
    }
    seeds = null = closed_rows = closed_records = None
    if args.seeds:
        models = tuple(args.models) if args.models else (*MAIN_MODELS, "logreg_unweighted")
        recs = rb.seed_repeats(ds.X, ds.y, models, list(range(1, args.seeds + 1)), cache, **common)
        seeds = rb.summarise_seeds(recs, summary["models"])
    if args.null:
        nrecs = rb.permutation_null(ds.X, ds.y, args.null, cache, seed=config.seed, **common)
        observed = summary["models"]["logreg"]
        majority = float(ds.y.value_counts(normalize=True).max())
        null = rb.summarise_null(nrecs, observed, majority)
    if args.closed_set:
        closed_records = rb.closed_set(ds.X, ds.y, MAIN_MODELS, cache, seed=config.seed, **common)
        closed_rows = rb.summarise_closed_set(closed_records)
    with ExperimentTracker(config.tracking.db_path) as tracker:
        if seeds is not None:
            with tracker.start_run("robustness:seed_repeats", seed=config.seed) as run:
                run.log_params({"seeds": seeds["seeds"], "models": seeds["models"]})
                for m, d in seeds["per_model"].items():
                    run.log_metric(f"{m}_log_loss_seed_mean", d["mean"])
                    run.log_metric(f"{m}_log_loss_seed_sd", d["sd"])
        if null is not None:
            with tracker.start_run("robustness:permutation_null", seed=config.seed) as run:
                run.log_params({"model": "logreg", "n_permutations": null["n_permutations"]})
                for key in ("auroc_macro_ovr", "balanced_accuracy", "log_loss"):
                    run.log_metric(f"null_{key}_mean", null[key]["mean"])
                    run.log_metric(f"null_{key}_q975", null[key]["q975"])
                    run.log_metric(f"{key}_permutation_p", null[key]["p_value"])
        if closed_rows is not None:
            with tracker.start_run("robustness:closed_set", seed=config.seed) as run:
                run.log_params({"models": list(MAIN_MODELS)})
                for row in closed_rows:
                    key = f"{row['model']}_{row['held_out']}"
                    run.log_metric(f"{key}_unseen_median_maxp", row["unseen_median_maxp"])
                    run.log_metric(f"{key}_ood_auroc", row["ood_auroc"])
    written = rb.write_outputs(
        args.reports_dir / "results",
        args.reports_dir / "figures",
        seeds=seeds,
        null=null,
        closed_rows=closed_rows,
        closed_records=closed_records,
        headline=summary["models"],
        labels=labels,
    )
    for p in written:
        print(f"wrote {p}")
    print(DISCLAIMER)
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    import warnings

    from tumor_origin.seed import set_global_seed
    from tumor_origin.serving import save_bundle, train_final_model

    warnings.filterwarnings("ignore", category=FutureWarning)
    config = _load_project_config(args.config)
    if args.db is not None:
        config = replace(config, tracking=TrackingConfig(db_path=args.db))
    try:
        ds = load_from_config(config.data)
    except FileNotFoundError as err:
        print(f"error: {err}", file=sys.stderr)
        print("hint: run scripts/download_data.py first (see README)", file=sys.stderr)
        return 2
    except DataValidationError as err:
        print(f"validation failed: {err}", file=sys.stderr)
        return 1
    set_global_seed(config.seed)
    print(f"training {args.model} on {ds.n_samples} samples x {ds.n_genes} genes ...")
    with (
        ExperimentTracker(config.tracking.db_path) as tracker,
        tracker.start_run(f"train_{args.model}", seed=config.seed) as run,
    ):
        bundle = train_final_model(
            ds,
            args.model,
            seed=config.seed,
            inner_folds=config.cv.inner_folds,
            n_jobs=args.n_jobs,
        )
        saved = save_bundle(bundle, args.model_dir, tracker_run_id=run.run_id)
        meta = saved.metadata
        run.log_params(
            {
                "kind": "final_model",
                "model": meta.model,
                "best_params": meta.best_params,
                "inner_folds": meta.inner_folds,
                "k_grid": meta.k_grid,
                "n_train": meta.n_train,
                "data_expression_sha256": meta.data_expression_sha256,
                "data_labels_sha256": meta.data_labels_sha256,
                "bundle_sha256": meta.bundle_sha256,
            }
        )
        run.log_metric("inner_cv_log_loss", meta.inner_cv_log_loss)
        run.log_metric("fit_seconds", meta.fit_seconds)
        for path in (
            args.model_dir / f"{meta.model}.joblib",
            args.model_dir / f"{meta.model}.json",
        ):
            run.log_artifact(path, kind="model")
    print(
        json.dumps(
            {
                k: meta.summary()[k]
                for k in ("model", "best_params", "inner_cv_log_loss", "n_selected_genes")
            },
            indent=2,
        )
    )
    print(f"saved {args.model_dir / (meta.model + '.joblib')} (version {saved.version})")
    print("model files are git-ignored; retrain with this command to reproduce them")
    print(DISCLAIMER)
    return 0


def _cmd_models_list(args: argparse.Namespace) -> int:
    from tumor_origin.serving import BundleError, available_models, bundle_paths, read_metadata

    names = available_models(args.model_dir)
    if not names:
        print(f"no models in {args.model_dir} (run `tumor-origin train`)")
        return 0
    print(f"{'name':<20}  {'version':<12}  {'trained_at':<25}  {'genes':>6}  best_params")
    status = 0
    for name in names:
        try:
            meta = read_metadata(bundle_paths(args.model_dir, name)[1])
        except BundleError as err:
            print(f"{name:<20}  error: {err}")
            status = 1
            continue
        version = (meta.bundle_sha256 or "")[:12]
        print(
            f"{name:<20}  {version:<12}  {meta.trained_at:<25}  "
            f"{meta.n_selected_genes:>6}  {json.dumps(meta.best_params)}"
        )
    return status


def _cmd_predict(args: argparse.Namespace) -> int:
    import pandas as pd

    from tumor_origin.serving import BundleError, InputValidationError, align_frame, load_bundle
    from tumor_origin.serving import predict as run_predict

    if not args.input.is_file():
        print(f"error: input file not found: {args.input}", file=sys.stderr)
        return 2
    try:
        bundle = load_bundle(args.model_dir, args.model)
    except BundleError as err:
        print(f"error: {err}", file=sys.stderr)
        print("hint: run `tumor-origin train` first (see README)", file=sys.stderr)
        return 1
    frame = pd.read_csv(args.input, index_col=0)
    try:
        X = align_frame(bundle, frame)
        results = run_predict(bundle, X, top_k=args.top_k)
    except InputValidationError as err:
        print(f"invalid input: {err}", file=sys.stderr)
        return 1
    rows = []
    for sample_id, r in zip(frame.index.astype(str), results, strict=True):
        row: dict[str, object] = {"sample_id": sample_id, "predicted_class": r.predicted_class}
        row |= {f"p_{c}": round(p, 6) for c, p in r.probabilities.items()}
        row["n_genes_outside_training_range"] = r.n_genes_outside_training_range
        row["top_genes"] = ";".join(f"{g.gene}:{g.contribution:+.3f}" for g in r.top_genes)
        rows.append(row)
    out = pd.DataFrame(rows)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.output, index=False)
        print(f"wrote {len(out)} predictions to {args.output}")
    else:
        print(out.drop(columns=["top_genes"]).to_string(index=False))
    print(f"model {bundle.name} version {bundle.version}")
    print(DISCLAIMER)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:  # pragma: no cover - starts a server
    import os

    import uvicorn

    from tumor_origin.api import MODEL_DIR_ENV

    os.environ[MODEL_DIR_ENV] = str(args.model_dir)
    print(DISCLAIMER)
    print(f"API docs: http://{args.host}:{args.port}/docs")
    uvicorn.run("tumor_origin.api:app", host=args.host, port=args.port, log_level="info")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from tumor_origin.report import ReportError, find_browser, html_to_pdf, write_report

    try:
        html_path = write_report(
            args.results_dir, args.figures_dir, args.output, embed_figures=not args.no_embed
        )
    except ReportError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    print(f"wrote {html_path}")
    if args.pdf is None:
        return 0
    browser = find_browser(args.browser)
    if browser is None:
        print(
            "error: no Chromium/Chrome found for PDF output; pass --browser PATH "
            "or set REPORT_BROWSER",
            file=sys.stderr,
        )
        return 2
    try:
        pdf_path = html_to_pdf(html_path, args.pdf, browser)
    except ReportError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    print(f"wrote {pdf_path}")
    return 0


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tumor-origin",
        description="Tumor-type classification from RNA-Seq. " + DISCLAIMER,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG, help="TOML config (default: %(default)s)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="print version and disclaimer")
    p_info.set_defaults(func=_cmd_info)

    p_val = sub.add_parser("validate-data", help="load and validate the dataset")
    p_val.add_argument("--expression", type=Path, help="override expression CSV path")
    p_val.add_argument("--labels", type=Path, help="override labels CSV path")
    p_val.set_defaults(func=_cmd_validate_data)

    p_runs = sub.add_parser("runs", help="inspect the experiment tracker")
    p_runs.add_argument("--db", type=Path, help="override tracker database path")
    runs_sub = p_runs.add_subparsers(dest="runs_command", required=True)
    p_list = runs_sub.add_parser("list", help="list runs")
    p_list.set_defaults(func=_cmd_runs_list)
    p_show = runs_sub.add_parser("show", help="show one run")
    p_show.add_argument("run_id")
    p_show.set_defaults(func=_cmd_runs_show)

    p_eval = sub.add_parser("evaluate", help="run nested CV for all models and write reports")
    p_eval.add_argument("--models", nargs="+", choices=sorted(MODEL_SPECS), help="models to run")
    p_eval.add_argument("--reports-dir", type=Path, default=Path("reports"))
    p_eval.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    p_eval.add_argument("--db", type=Path, help="override tracker database path")
    p_eval.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples")
    p_eval.add_argument("--n-jobs", type=int, default=1, help="parallel inner-CV jobs")
    p_eval.add_argument("--no-explain", action="store_true", help="skip SHAP/permutation")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_rob = sub.add_parser(
        "robustness",
        help="seed repeats, permutation null and closed-set test (after evaluate)",
    )
    p_rob.add_argument(
        "--seeds", type=_non_negative_int, default=10, help="seed repeats (0 = skip)"
    )
    p_rob.add_argument(
        "--null", type=_non_negative_int, default=50, help="label permutations (0 = skip)"
    )
    p_rob.add_argument(
        "--no-closed-set", dest="closed_set", action="store_false", help="skip closed-set test"
    )
    p_rob.add_argument(
        "--models", nargs="+", choices=sorted(MODEL_SPECS), help="seed-repeat models"
    )
    p_rob.add_argument("--reports-dir", type=Path, default=Path("reports"))
    p_rob.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    p_rob.add_argument("--n-jobs", type=int, default=1, help="parallel inner-CV jobs")
    p_rob.set_defaults(func=_cmd_robustness)

    model_dir_help = "directory for model files (default: %(default)s)"
    p_train = sub.add_parser("train", help="fit the final model on all samples and save it")
    p_train.add_argument(
        "--model", choices=sorted(MODEL_SPECS), default=PRIMARY_MODEL, help="default: %(default)s"
    )
    p_train.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help=model_dir_help)
    p_train.add_argument("--db", type=Path, help="override tracker database path")
    p_train.add_argument("--n-jobs", type=int, default=1, help="parallel tuning jobs")
    p_train.set_defaults(func=_cmd_train)

    p_models = sub.add_parser("models", help="inspect saved models")
    models_sub = p_models.add_subparsers(dest="models_command", required=True)
    p_mlist = models_sub.add_parser("list", help="list saved models")
    p_mlist.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help=model_dir_help)
    p_mlist.set_defaults(func=_cmd_models_list)

    p_pred = sub.add_parser(
        "predict", help="predict tumor type for samples in a CSV (research only)"
    )
    p_pred.add_argument(
        "--input",
        type=Path,
        required=True,
        help="CSV with a sample-id first column and one column per gene (UCI layout)",
    )
    p_pred.add_argument("--output", type=Path, help="write predictions CSV here")
    p_pred.add_argument("--model", default=PRIMARY_MODEL, help="saved model name")
    p_pred.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help=model_dir_help)
    p_pred.add_argument("--top-k", type=_non_negative_int, default=5, help="top genes per sample")
    p_pred.set_defaults(func=_cmd_predict)

    p_serve = sub.add_parser("serve", help="start the FastAPI prediction service")
    p_serve.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help=model_dir_help)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.set_defaults(func=_cmd_serve)

    p_report = sub.add_parser(
        "report", help="build the TRIPOD+AI-style study report from evaluate's outputs"
    )
    p_report.add_argument("--results-dir", type=Path, default=Path("reports/results"))
    p_report.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    p_report.add_argument(
        "--output", type=Path, default=Path("reports/report.html"), help="default: %(default)s"
    )
    p_report.add_argument(
        "--pdf",
        type=Path,
        nargs="?",
        const=Path("reports/report.pdf"),
        help="also print a PDF (default path: reports/report.pdf); needs Chromium or Chrome",
    )
    p_report.add_argument("--browser", help="Chromium/Chrome executable for --pdf")
    p_report.add_argument(
        "--no-embed", action="store_true", help="link figures instead of embedding them"
    )
    p_report.set_defaults(func=_cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
