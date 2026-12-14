"""Typed, immutable project configuration loaded from TOML."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CLASSES: tuple[str, ...] = ("BRCA", "COAD", "KIRC", "LUAD", "PRAD")


class ConfigError(ValueError):
    """Raised when a configuration file is missing keys or has invalid values."""


@dataclass(frozen=True)
class DataConfig:
    """Where the expression matrix and labels live, and what shape to expect."""

    expression_path: Path
    labels_path: Path
    expected_n_samples: int | None = 801
    expected_n_genes: int | None = 20531
    expected_classes: tuple[str, ...] = DEFAULT_CLASSES
    expected_class_counts: dict[str, int] | None = None
    expression_sha256: str | None = None
    labels_sha256: str | None = None


@dataclass(frozen=True)
class CVConfig:
    """Nested cross-validation fold counts."""

    outer_folds: int = 5
    inner_folds: int = 3

    def __post_init__(self) -> None:
        if self.outer_folds < 2 or self.inner_folds < 2:
            raise ConfigError("outer_folds and inner_folds must both be >= 2")


@dataclass(frozen=True)
class TrackingConfig:
    """Location of the SQLite experiment tracker."""

    db_path: Path = Path("runs/experiments.db")


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level configuration."""

    data: DataConfig
    seed: int = 42
    cv: CVConfig = field(default_factory=CVConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)


def _resolve(base: Path, value: Any, key: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"'{key}' must be a non-empty string path")
    path = Path(value)
    return path if path.is_absolute() else base / path


def _optional_int(value: Any, key: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigError(f"'{key}' must be a positive integer")
    return value


def _class_counts(value: Any) -> dict[str, int] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or not all(
        isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v > 0
        for k, v in value.items()
    ):
        raise ConfigError("data.expected_class_counts must map class names to positive ints")
    return dict(value)


def _optional_hex(value: Any, key: str) -> str | None:
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value.lower())
    ):
        raise ConfigError(f"'{key}' must be a 64-character hex SHA-256 digest")
    return value.lower()


def config_from_dict(raw: dict[str, Any], base_dir: Path | None = None) -> ProjectConfig:
    """Build a :class:`ProjectConfig` from a parsed TOML mapping.

    Relative paths are resolved against ``base_dir`` (default: current directory).
    """
    base = base_dir if base_dir is not None else Path.cwd()

    data_raw = raw.get("data")
    if not isinstance(data_raw, dict):
        raise ConfigError("missing [data] section")
    for key in ("expression_path", "labels_path"):
        if key not in data_raw:
            raise ConfigError(f"missing data.{key}")

    classes = data_raw.get("expected_classes", list(DEFAULT_CLASSES))
    if not isinstance(classes, list) or not all(isinstance(c, str) for c in classes):
        raise ConfigError("data.expected_classes must be a list of strings")

    data = DataConfig(
        expression_path=_resolve(base, data_raw["expression_path"], "data.expression_path"),
        labels_path=_resolve(base, data_raw["labels_path"], "data.labels_path"),
        expected_n_samples=_optional_int(
            data_raw.get("expected_n_samples", 801), "data.expected_n_samples"
        ),
        expected_n_genes=_optional_int(
            data_raw.get("expected_n_genes", 20531), "data.expected_n_genes"
        ),
        expected_classes=tuple(sorted(classes)),
        expected_class_counts=_class_counts(data_raw.get("expected_class_counts")),
        expression_sha256=_optional_hex(
            data_raw.get("expression_sha256"), "data.expression_sha256"
        ),
        labels_sha256=_optional_hex(data_raw.get("labels_sha256"), "data.labels_sha256"),
    )

    seed = raw.get("seed", 42)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ConfigError("'seed' must be a non-negative integer")

    cv_raw = raw.get("cv", {})
    cv = CVConfig(
        outer_folds=int(cv_raw.get("outer_folds", 5)),
        inner_folds=int(cv_raw.get("inner_folds", 3)),
    )

    tracking_raw = raw.get("tracking", {})
    tracking = TrackingConfig(
        db_path=_resolve(
            base, tracking_raw.get("db_path", "runs/experiments.db"), "tracking.db_path"
        )
    )

    return ProjectConfig(data=data, seed=seed, cv=cv, tracking=tracking)


def load_config(path: Path, base_dir: Path | None = None) -> ProjectConfig:
    """Load a TOML config file. Relative paths resolve against ``base_dir`` or the cwd."""
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    return config_from_dict(raw, base_dir=base_dir)
