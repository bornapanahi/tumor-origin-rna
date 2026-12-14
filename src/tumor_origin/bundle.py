"""Build a shareable zip of the project (code, docs, report, charts).

Only files tracked by git are included, so anything git-ignored (raw data, trained
model files, the experiment database, out-of-fold outputs) is left out by construction.
A second, explicit exclusion list guards against such files being committed by mistake.
"""

from __future__ import annotations

import fnmatch
import subprocess
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath

from tumor_origin import __version__

#: Never shipped, even if tracked: raw data, models, tracker databases, outputs, archives.
EXCLUDE_PATTERNS: tuple[str, ...] = (
    "data/*",
    "models/*",
    "runs/*",
    "outputs/*",
    "artifacts/*",
    "dist/*",
    "*.csv",
    "*.csv.gz",
    "*.tar.gz",
    "*.zip",
    "*.joblib",
    "*.pkl",
    "*.db",
    "*.sqlite",
    "*.sqlite3",
    "*.parquet",
    "*.npz",
    ".env",
    ".env.*",
)


class BundleError(RuntimeError):
    """Raised when the file list cannot be determined."""


def is_excluded(path: str, patterns: Sequence[str] = EXCLUDE_PATTERNS) -> bool:
    """True if ``path`` (POSIX, relative to the repo root) must not be bundled."""
    name = PurePosixPath(path).name
    return any(fnmatch.fnmatch(path, p) or fnmatch.fnmatch(name, p) for p in patterns)


def tracked_files(repo: Path) -> list[str]:
    """Files tracked by git in ``repo`` (POSIX paths, sorted)."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "-z"],
            capture_output=True,
            check=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as err:
        raise BundleError(f"cannot list tracked files in {repo}: {err}") from err
    return sorted(p for p in out.stdout.decode("utf-8").split("\0") if p)


def select_files(paths: Iterable[str]) -> tuple[list[str], list[str]]:
    """Split ``paths`` into (included, excluded)."""
    included: list[str] = []
    excluded: list[str] = []
    for p in paths:
        (excluded if is_excluded(p) else included).append(p)
    return included, excluded


def build_zip(
    repo: Path,
    out_path: Path | None = None,
    *,
    prefix: str | None = None,
    files: Sequence[str] | None = None,
) -> tuple[Path, list[str]]:
    """Write the zip and return its path and the list of files it contains.

    Entries are stored under ``prefix/`` with a fixed timestamp so that the same inputs
    give a byte-identical archive.
    """
    prefix = prefix or f"tumor-origin-rna-{__version__}"
    out_path = out_path or repo / "dist" / f"{prefix}.zip"
    candidates = list(files) if files is not None else tracked_files(repo)
    included, _ = select_files(candidates)
    missing = [p for p in included if not (repo / p).is_file()]
    if missing:
        raise BundleError(f"tracked files missing from the working tree: {', '.join(missing)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in included:
            info = zipfile.ZipInfo(f"{prefix}/{rel}", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, (repo / rel).read_bytes())
    return out_path, included
