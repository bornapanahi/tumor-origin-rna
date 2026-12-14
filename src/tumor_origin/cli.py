"""Command-line interface: ``tumor-origin <command>``.

Commands:
    info            Print version and the research-only disclaimer.
    validate-data   Load the dataset and run shape / label checks.
    runs list       List tracked experiment runs.
    runs show ID    Show params, metrics and artifacts for one run.
    evaluate        Nested CV for all models, figures, explanations, tracking.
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
from tumor_origin.models import MODEL_SPECS
from tumor_origin.tracker import ExperimentTracker

DEFAULT_CONFIG = Path("configs/default.toml")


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
        permutation_control=not args.no_control,
    )
    print(f"wrote {len(out.figures)} figures to {args.reports_dir / 'figures'}")
    print(f"results table: {args.reports_dir / 'results' / 'summary.md'}")
    print(DISCLAIMER)
    return 0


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
    p_eval.add_argument("--no-control", action="store_true", help="skip shuffled-label control")
    p_eval.set_defaults(func=_cmd_evaluate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
