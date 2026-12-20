"""NBA training catalog and staged Forecast jobs; no web registration.

The operation IDs are stable. Artifacts are relative to the private JobContext
root, not the live model directory. Successful training never activates a model.
"""

import os
import re
import shutil
import stat
import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.forecast_jobs.service import JobContext, Operation


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_LEGACY_SCRIPT = 'scripts/train_legacy_models.py'
_PHASE3_SCRIPT = 'scripts/train_phase2.py'
_PHASE3_CONFIG = 'configs/transformer/phase3.yaml'
_SOURCE_UNSAFE_EXIT = 23
_SOURCE_UNSAFE = 'Training source is busy or cannot be snapshotted safely.'
_DATE = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}')
_SEASON = re.compile(r'([0-9]{4})-([0-9]{4})')
_CLI_BOOTSTRAP = '''
import sys

sys.path.insert(0, sys.argv[1])
from src.forecast_runtime.training import _run_cli

_run_cli(*sys.argv[2:])
'''


@dataclass(frozen=True)
class _Field:
    name: str
    label: str
    type: str
    default: int | str
    min: int | None = None
    max: int | None = None
    options: tuple[str, ...] = ()

    def schema(self) -> dict:
        return dict(name=self.name, label=self.label, type=self.type, default=self.default,
                    required=False, min=self.min, max=self.max, options=list(self.options))

    def validate(self, value: Any) -> int | str:
        if self.type == 'integer':
            if type(value) is int and self.min <= value <= self.max:
                return value
        elif type(value) is str:
            if self.type == 'select' and value in self.options:
                return value
            if self.type == 'date' and _DATE.fullmatch(value):
                date.fromisoformat(value)
                return value
            if self.type == 'text' and self.name == 'val_season':
                match = _SEASON.fullmatch(value)
                if match:
                    start, end = map(int, match.groups())
                    if 1900 <= start < end <= 2100 and end == start + 1:
                        return value
        raise ValueError(f'invalid training parameter: {self.name}')


@dataclass(frozen=True)
class _Trainer:
    model: str
    label: str
    script: str
    fields: tuple[_Field, ...]
    dependencies: tuple[str, ...]
    artifacts: tuple[str, ...]
    config: str | None = None
    requires_cuda: bool = False
    interrupt_marker: str | None = None

    @property
    def id(self) -> str:
        return f'train_{self.model}'

    def argv(self, root: Path, values: dict[str, int | str]) -> list[str]:
        args = [str(_PROJECT_ROOT / self.script)]
        if self.config is None:
            args += ['--models', self.model, '--output-dir', str(root)]
        else:
            args += ['--config', str(_PROJECT_ROOT / self.config), '--output-dir', str(root / 'model'),
                     '--cache-dir', str(root / 'cache')]
        for field in self.fields:
            args += ['--' + field.name.replace('_', '-'), str(values[field.name])]
        return args


_COMMON_DEPS = ('numpy', 'torch', 'yaml', 'dotenv')
_LEGACY_DEPS = _COMMON_DEPS + ('pandas',)
_LEGACY_FIELDS = (_Field('cutoff_date', 'Cutoff date', 'date', '2026-03-31'),
                  _Field('val_season', 'Validation season', 'text', '2025-2026'))

# Add another fixed trainer only once its isolated argv and activation bundle
# are known. Phase 5 is deliberately absent from both public factories.
_TRAINERS = (
    _Trainer('ridge', 'Ridge', _LEGACY_SCRIPT, _LEGACY_FIELDS, _LEGACY_DEPS + ('sklearn', 'joblib'),
             ('linear/model.joblib', 'linear/scaler.json', 'linear/metadata.json')),
    _Trainer('xgboost', 'XGBoost', _LEGACY_SCRIPT,
             _LEGACY_FIELDS + (_Field('xgb_trials', 'Optuna trials', 'integer', 50, 1, 500),),
             _LEGACY_DEPS + ('sklearn', 'optuna', 'xgboost'),
             ('tree/home_model.json', 'tree/away_model.json', 'tree/scaler.json', 'tree/metadata.json')),
    _Trainer('mlp', 'MLP', _LEGACY_SCRIPT,
             _LEGACY_FIELDS + (_Field('epochs', 'Epochs', 'integer', 200, 1, 1000),
                               _Field('patience', 'Patience', 'integer', 25, 1, 1000)),
             _LEGACY_DEPS, ('mlp/model.pth', 'mlp/metadata.json')),
    _Trainer('phase3', 'Phase 3', _PHASE3_SCRIPT,
             (_Field('epochs', 'Epochs', 'integer', 100, 1, 1000),
              _Field('device', 'Device', 'select', 'cuda', options=('cuda',))),
             _COMMON_DEPS + ('requests', 'tqdm'),
             ('model/best.pt', 'model/config.yaml', 'cache/game_features.pt', 'cache/season_index.pt',
              'cache/gamestates_cache.pt', 'cache/team_mapping.json', 'cache/player_mapping.json',
              'cache/player_experience.json', 'cache/projected_rosters.json'),
             config=_PHASE3_CONFIG, requires_cuda=True, interrupt_marker='model/interrupted.pt'),
)


def _cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()


def _unavailable_reason(trainer: _Trainer) -> str | None:
    if not sys.executable or not Path(sys.executable).is_file():
        return 'Training interpreter is unavailable.'
    if not (_PROJECT_ROOT / trainer.script).is_file():
        return 'Training script is unavailable.'
    if trainer.config and not (_PROJECT_ROOT / trainer.config).is_file():
        return 'Training config is unavailable.'
    for name in trainer.dependencies:
        if find_spec(name) is None:
            return f'Training dependency is missing: {name}.'
    if trainer.requires_cuda:
        try:
            if not _cuda_available():
                return 'Phase 3 requires a CUDA GPU.'
        except (ImportError, OSError, RuntimeError):
            return 'Phase 3 CUDA support could not be checked.'
    return None


def training_catalog() -> list[dict]:
    """Return fresh UI rows using lightweight local prerequisite checks only.

    Package discovery does not certify versions, source data, or that a run
    will succeed. CUDA is checked locally because Phase 3 CPU is unsupported.
    """
    rows = []
    for trainer in _TRAINERS:
        reason = _unavailable_reason(trainer)
        rows.append(dict(id=trainer.id, label=trainer.label, kind='train', enabled=reason is None,
                         unavailable_reason=reason, fields=[field.schema() for field in trainer.fields]))
    return rows


def _validate(trainer: _Trainer, params: dict[str, Any]) -> dict[str, int | str]:
    if not isinstance(params, dict) or set(params) - {field.name for field in trainer.fields}:
        raise ValueError('unexpected training parameter')
    return {field.name: field.validate(params.get(field.name, field.default)) for field in trainer.fields}


def _stamp(info: os.stat_result) -> tuple:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _require_no_sidecars(source: Path) -> None:
    for suffix in ('-wal', '-shm', '-journal'):
        try:
            source.with_name(source.name + suffix).lstat()
        except FileNotFoundError:
            continue
        raise OSError('source SQLite sidecar present')


def _copy_quiescent_database(source: Path, target: Path) -> None:
    """Copy from a regular file, without opening the shared path with SQLite.

    Reject even empty sidecars. File stamps guard writes/replacement; directory
    stamps guard a WAL or journal appearing and disappearing during the copy.
    This requires a local filesystem that reports these changes reliably.
    """
    parent_stamp = _stamp(source.parent.stat())
    info = source.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_ino:
        raise OSError('source is not an identifiable regular file')
    expected = _stamp(info)
    _require_no_sidecars(source)
    with source.open('rb') as data:
        if _stamp(os.fstat(data.fileno())) != expected:
            raise OSError('source changed before copying')
        with target.open('xb') as snapshot:
            shutil.copyfileobj(data, snapshot, length=1024 * 1024)
        if _stamp(os.fstat(data.fileno())) != expected:
            raise OSError('source changed during copying')
    _require_no_sidecars(source)
    if (_stamp(source.lstat()) != expected or _stamp(source.parent.stat()) != parent_stamp
            or target.stat().st_size != info.st_size):
        raise OSError('source changed during copying')


def _run_cli(script: str, *args: str) -> None:
    """Run the trusted CLI against one private snapshot, never the shared DB."""
    import runpy
    import sqlite3
    from contextlib import closing, contextmanager

    from src import database

    with TemporaryDirectory(prefix='forecast-training-') as scratch:
        target = Path(scratch) / 'source.sqlite'
        try:
            configured = Path(database.DB_PATH)
            if configured.is_symlink():
                raise OSError('source SQLite path is a symlink')
            source = configured.resolve(strict=True)
            _copy_quiescent_database(source, target)
        except (OSError, RuntimeError):
            raise SystemExit(_SOURCE_UNSAFE_EXIT) from None

        # Only the completed, private copy is immutable. The shared source is
        # never opened with SQLite, so it cannot create WAL or SHM sidecars.
        uri = target.as_uri() + '?mode=ro&immutable=1'

        @contextmanager
        def read_only(db_path=None):
            if db_path is not None and Path(db_path).resolve() != source:
                raise ValueError('unexpected training database')
            with closing(sqlite3.connect(uri, uri=True, timeout=5)) as conn:
                conn.execute('PRAGMA query_only=ON')
                yield conn

        database.get_db = read_only
        sys.argv = [script, *args]
        runpy.run_path(script, run_name='__main__')


def _fail(context: JobContext, message: str) -> None:
    context.log(message)
    raise RuntimeError(message) from None


def _run(trainer: _Trainer, context: JobContext, params: dict[str, int | str]) -> None:
    reason = _unavailable_reason(trainer)
    if reason:
        _fail(context, reason)
    context.log('Running staged training.')
    context.progress(10)
    root = context.root.resolve()
    try:
        result = subprocess.run(
            [sys.executable, '-I', '-B', '-c', _CLI_BOOTSTRAP, str(_PROJECT_ROOT),
             *trainer.argv(root, params)],
            cwd=_PROJECT_ROOT, shell=False, check=False,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except OSError:
        _fail(context, 'Training process could not start.')
    if result.returncode == _SOURCE_UNSAFE_EXIT:
        _fail(context, _SOURCE_UNSAFE)
    if result.returncode != 0:
        _fail(context, f'Training process failed (exit {result.returncode}).')
    if trainer.interrupt_marker and (root / trainer.interrupt_marker).exists():
        _fail(context, 'Training was interrupted.')
    try:
        complete = all((root / name).is_file() and (root / name).stat().st_size > 0
                       for name in trainer.artifacts)
    except OSError:
        complete = False
    if not complete:
        _fail(context, 'Training finished without a complete staged bundle.')
    context.progress(95)
    context.log('Training artifacts staged for manual activation.')


def training_operations() -> dict[str, Operation[dict[str, int | str]]]:
    """Build every fixed handler for explicit registration by the caller.

    Validation is deterministic. A handler rechecks availability at runtime
    and fails with a public reason if its local prerequisites are missing.
    """
    return {trainer.id: Operation(validate=partial(_validate, trainer), run=partial(_run, trainer))
            for trainer in _TRAINERS}
