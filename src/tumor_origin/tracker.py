"""A small SQLite experiment tracker: runs, params, metrics and artifacts.

Example::

    with ExperimentTracker(Path("runs/experiments.db")) as tracker:
        with tracker.start_run("logreg-baseline", seed=42) as run:
            run.log_params({"C": 1.0, "penalty": "l2"})
            run.log_metric("auroc_macro", 0.98, step=0)
            run.log_artifact(Path("outputs/calibration.png"), kind="figure")
"""

from __future__ import annotations

import json
import platform
import sqlite3
import subprocess
import sys
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from tumor_origin.data import sha256_file

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_info (
    version INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id       TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    status       TEXT NOT NULL CHECK (status IN ('running', 'finished', 'failed')),
    seed         INTEGER,
    git_commit   TEXT,
    python       TEXT NOT NULL,
    platform     TEXT NOT NULL,
    notes        TEXT,
    started_at   TEXT NOT NULL,
    ended_at     TEXT
);
CREATE TABLE IF NOT EXISTS params (
    run_id  TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    key     TEXT NOT NULL,
    value   TEXT NOT NULL,
    PRIMARY KEY (run_id, key)
);
CREATE TABLE IF NOT EXISTS metrics (
    run_id     TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    key        TEXT NOT NULL,
    value      REAL NOT NULL,
    step       INTEGER NOT NULL DEFAULT 0,
    logged_at  TEXT NOT NULL,
    PRIMARY KEY (run_id, key, step)
);
CREATE TABLE IF NOT EXISTS artifacts (
    run_id     TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    path       TEXT NOT NULL,
    kind       TEXT NOT NULL,
    sha256     TEXT,
    logged_at  TEXT NOT NULL,
    PRIMARY KEY (run_id, path)
);
CREATE INDEX IF NOT EXISTS idx_metrics_key ON metrics(key);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


@dataclass(frozen=True)
class RunRecord:
    """A row from the ``runs`` table."""

    run_id: str
    name: str
    status: str
    seed: int | None
    git_commit: str | None
    python: str
    platform: str
    notes: str | None
    started_at: str
    ended_at: str | None


class Run:
    """Handle for logging to a single run. Obtain via :meth:`ExperimentTracker.start_run`."""

    def __init__(self, conn: sqlite3.Connection, run_id: str) -> None:
        self._conn = conn
        self.run_id = run_id

    def log_param(self, key: str, value: Any) -> None:
        """Store one parameter, JSON-encoded so types round-trip."""
        self._conn.execute(
            "INSERT OR REPLACE INTO params (run_id, key, value) VALUES (?, ?, ?)",
            (self.run_id, key, json.dumps(value, sort_keys=True, default=str)),
        )
        self._conn.commit()

    def log_params(self, params: Mapping[str, Any]) -> None:
        for key, value in params.items():
            self.log_param(key, value)

    def log_metric(self, key: str, value: float, step: int = 0) -> None:
        """Store a numeric metric. ``step`` can index CV folds or epochs."""
        numeric = float(value)
        if numeric != numeric:  # NaN check without importing math
            raise ValueError(f"metric '{key}' is NaN")
        self._conn.execute(
            "INSERT OR REPLACE INTO metrics (run_id, key, value, step, logged_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (self.run_id, key, numeric, step, _now()),
        )
        self._conn.commit()

    def log_metrics(self, metrics: Mapping[str, float], step: int = 0) -> None:
        for key, value in metrics.items():
            self.log_metric(key, value, step=step)

    def log_artifact(self, path: Path, kind: str = "file") -> None:
        """Record an output file's path and SHA-256 (the file itself is not copied)."""
        digest = sha256_file(path) if path.is_file() else None
        self._conn.execute(
            "INSERT OR REPLACE INTO artifacts (run_id, path, kind, sha256, logged_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (self.run_id, str(path), kind, digest, _now()),
        )
        self._conn.commit()


class ExperimentTracker:
    """SQLite-backed store for experiment runs. Use as a context manager."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        if str(db_path) != ":memory:":
            db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(_SCHEMA)
        row = self._conn.execute("SELECT version FROM schema_info").fetchone()
        if row is None:
            self._conn.execute("INSERT INTO schema_info (version) VALUES (?)", (SCHEMA_VERSION,))
        elif int(row["version"]) != SCHEMA_VERSION:
            raise RuntimeError(
                f"tracker schema version {row['version']} != expected {SCHEMA_VERSION}"
            )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @contextmanager
    def start_run(
        self, name: str, *, seed: int | None = None, notes: str | None = None
    ) -> Iterator[Run]:
        """Create a run, yield a :class:`Run`, and mark it finished or failed on exit."""
        run_id = uuid.uuid4().hex
        self._conn.execute(
            "INSERT INTO runs (run_id, name, status, seed, git_commit, python, platform, "
            "notes, started_at) VALUES (?, ?, 'running', ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                name,
                seed,
                _git_commit(),
                sys.version.split()[0],
                platform.platform(),
                notes,
                _now(),
            ),
        )
        self._conn.commit()
        status = "failed"
        try:
            yield Run(self._conn, run_id)
            status = "finished"
        finally:
            self._conn.execute(
                "UPDATE runs SET status = ?, ended_at = ? WHERE run_id = ?",
                (status, _now(), run_id),
            )
            self._conn.commit()

    # ----- queries -----------------------------------------------------------------

    def list_runs(self) -> list[RunRecord]:
        rows = self._conn.execute("SELECT * FROM runs ORDER BY started_at, rowid").fetchall()
        return [RunRecord(**dict(r)) for r in rows]

    def get_run(self, run_id: str) -> RunRecord:
        row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"no run with id {run_id}")
        return RunRecord(**dict(row))

    def get_params(self, run_id: str) -> dict[str, Any]:
        rows = self._conn.execute(
            "SELECT key, value FROM params WHERE run_id = ? ORDER BY key", (run_id,)
        ).fetchall()
        return {r["key"]: json.loads(r["value"]) for r in rows}

    def get_metrics(self, run_id: str) -> dict[str, dict[int, float]]:
        """Return ``{metric_key: {step: value}}`` for one run."""
        rows = self._conn.execute(
            "SELECT key, step, value FROM metrics WHERE run_id = ? ORDER BY key, step",
            (run_id,),
        ).fetchall()
        result: dict[str, dict[int, float]] = {}
        for r in rows:
            result.setdefault(r["key"], {})[int(r["step"])] = float(r["value"])
        return result

    def get_artifacts(self, run_id: str) -> list[dict[str, str | None]]:
        rows = self._conn.execute(
            "SELECT path, kind, sha256 FROM artifacts WHERE run_id = ? ORDER BY path",
            (run_id,),
        ).fetchall()
        return [{"path": r["path"], "kind": r["kind"], "sha256": r["sha256"]} for r in rows]

    def delete_run(self, run_id: str) -> None:
        self._conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
        self._conn.commit()
