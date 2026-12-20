"""Path contract for Phase5 subprocesses launched by the Forecast backend.

The backend creates a fresh, private directory and passes its absolute path
only to the subprocess, never from user input. Stages run serially in that
same workspace; the trainer does not activate or publish artifacts.
"""

import os
import sqlite3
import stat
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


ENV = "NBA_PHASE5_WORKSPACE"
STAGING_HELP = (
    f"Internal staging: {ENV} selects an existing, private job directory. "
    "Job inputs and outputs use fixed paths; standalone defaults are unchanged."
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
LIVE_PATHS = (
    "checkpoints", "results", "models", "data/phase5_cache", "data/l2_cache",
    "data/phase5_games", "data/phase5_games_test", "data/phase_b_cache",
)
GAME_FILES = (
    "metadata.json", "game_ids.npy", "seasons.npy", "l2_vectors.npz",
    "roster_summaries.npz", "team_features.npz", "game_context.npz", "targets.npz",
    "coach_indices.npy", "coach_games.npy",
)


def _check_unlinked(path: Path, *, recurse: bool = False) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if (
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        or (stat.S_ISREG(info.st_mode) and info.st_nlink > 1)
    ):
        raise ValueError(f"Unsafe linked Phase5 workspace path: {path}")
    if recurse and stat.S_ISDIR(info.st_mode):
        for child in path.iterdir():
            _check_unlinked(child, recurse=True)


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise ValueError(f"Missing required Phase5 input: {path}")
    return path


def require_npz(directory: Path) -> None:
    if not any(path.is_file() for path in directory.glob("*.npz")):
        raise ValueError(f"Missing required Phase5 input: {directory} (requires .npz files)")


def require_l1_cache(directory: Path, *, archetypes: bool = False) -> None:
    for name in ("metadata.json", "profiles.npz"):
        require_file(directory / name)
    if archetypes:
        require_file(directory / "archetypes.npz")
    require_npz(directory / "players")


def read_only_sqlite(path: Path, *, static_cache: bool = False) -> sqlite3.Connection:
    path = path.resolve()
    uri = path.as_uri() + "?mode=ro"
    if static_cache:
        # WOWY is a finished training input. Avoid creating SQLite WAL/SHM
        # sidecars beside the live cache, and never ignore pending WAL data.
        wal = path.with_name(path.name + "-wal")
        if wal.exists() and wal.stat().st_size:
            raise ValueError(f"Phase5 WOWY input has a pending WAL; finish its cache build: {path}")
        uri += "&immutable=1"
    return sqlite3.connect(uri, uri=True)


def snapshot_database(source: Path, target: Path) -> None:
    """Reuse the pipeline's WAL-enabled readers on a job-local SQLite backup."""
    require_file(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    with closing(read_only_sqlite(source)) as src, closing(sqlite3.connect(target)) as dst:
        src.backup(dst)


@dataclass(frozen=True)
class TrainingWorkspace:
    root: Path

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints" / "phase5"

    @property
    def results(self) -> Path:
        return self.root / "results" / "phase5"

    @property
    def vectors(self) -> Path:
        return self.root / "data" / "l2_cache" / "l1_vectors"

    @property
    def games(self) -> Path:
        return self.root / "data" / "phase5_games"

    @property
    def database(self) -> Path:
        return self.root / "phase5-inputs" / "training.sqlite"

    def require_games(self, *, phase_c: bool = False) -> None:
        for name in GAME_FILES:
            require_file(self.games / name)
        if phase_c:
            for name in ("dates.npy", "rosters.npy", "player_to_idx.json", "coach_mapping.json"):
                require_file(self.games / name)


def job_workspace(parser) -> TrainingWorkspace | None:
    value = os.environ.get(ENV)
    if value is None:
        return None
    try:
        path = Path(value)
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError(f"{ENV} must be an absolute job directory without '..'")
        root = path.resolve()
        for relative in LIVE_PATHS:
            live = PROJECT_ROOT / relative
            for candidate in (live, live.resolve()):
                if root.is_relative_to(candidate) or candidate.is_relative_to(root):
                    raise ValueError(f"{ENV} overlaps a live Phase5 path: {candidate}")
        if not root.is_dir():
            raise ValueError(f"{ENV} job directory does not exist: {root}")
        if path != root:
            raise ValueError(f"Unsafe linked Phase5 workspace path: {path}")
        _check_unlinked(root, recurse=True)
        return TrainingWorkspace(root)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
