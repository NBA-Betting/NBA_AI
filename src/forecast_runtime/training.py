"""NBA training catalog and staged Forecast jobs; no web registration.

The operation IDs are stable. Artifacts are relative to the private JobContext
root, not the live model directory. Successful training never activates a model.
"""

import os
import re
import shutil
import stat
import struct
import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any

from src.forecast_jobs.service import JobContext, Operation


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_LEGACY_SCRIPT = 'scripts/train_legacy_models.py'
_ROUSE_SCRIPT = 'src/predictions/rouse_model.py'
_PHASE3_SCRIPT = 'scripts/train_phase2.py'
_PHASE3_CONFIG = 'configs/transformer/phase3.yaml'
_SOURCE_UNSAFE_EXIT = 23
_SOURCE_UNSAFE = 'Training source is busy or cannot be snapshotted safely.'
_WAL_BACKUP_SECONDS = 10.0
_WAL_FORMAT_VERSION = 3007000
# Shared process contract with the legacy trainer. Never forward child stderr.
LEGACY_EMPTY_TRAINING_EXIT = 24
LEGACY_EMPTY_VALIDATION_EXIT = 25
LEGACY_EMPTY_BOTH_EXIT = 26
_SPLIT_ADVICE = 'Change the cutoff date or validation season, or add historical games.'
LEGACY_SPLIT_ERRORS = {
    LEGACY_EMPTY_TRAINING_EXIT: f'Training partition is empty. {_SPLIT_ADVICE}',
    LEGACY_EMPTY_VALIDATION_EXIT: f'Validation partition is empty. {_SPLIT_ADVICE}',
    LEGACY_EMPTY_BOTH_EXIT: f'Training and validation partitions are empty. {_SPLIT_ADVICE}',
}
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
        if self.script == _ROUSE_SCRIPT:
            return args + ['--out', str(root / 'rouse' / 'model.json')]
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
    _Trainer('rouse', 'Rouse Adapted (experimental)', _ROUSE_SCRIPT, (),
             ('numpy', 'sklearn'), ('rouse/model.json', 'rouse/evaluation.json')),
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


def _regular_identity(info: os.stat_result) -> tuple[int, int]:
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_ino
            or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise OSError('source SQLite file is not an identifiable regular file')
    return info.st_dev, info.st_ino


def _read_header(path: Path, identity: tuple[int, int], length: int) -> tuple[bytes, int]:
    # Buffered reads can cross into SQLite's locked SHM bytes on Windows.
    with path.open('rb', buffering=0) as stream:
        info = os.fstat(stream.fileno())
        if _regular_identity(info) != identity:
            raise OSError('source SQLite file was replaced')
        return stream.read(length), info.st_size


def _wal_checksum(data: bytes, byte_order: str) -> tuple[int, int]:
    first = second = 0
    for left, right in struct.iter_unpack(byte_order + 'II', data):
        first = (first + left + second) & 0xffffffff
        second = (second + right + first) & 0xffffffff
    return first, second


def _require_wal_headers(paths: tuple[Path, ...], identities: tuple) -> None:
    # Do not let SQLite open a malformed pair and attempt WAL-index recovery.
    # This is a preflight on the file layout; SQLite owns the read transaction
    # and interprets the committed pages, never this header inspection.
    db, _ = _read_header(paths[0], identities[0], 20)
    wal, wal_size = _read_header(paths[1], identities[1], 32)
    index, index_size = _read_header(paths[2], identities[2], 96)
    if (not db.startswith(b'SQLite format 3\0') or db[18:20] != b'\x02\x02'
            or index_size == 0 or index_size % 32768 or len(index) != 96
            or index[:48] != index[48:] or index[12] != 1
            or struct.unpack_from('=I', index)[0] != _WAL_FORMAT_VERSION
            or struct.unpack_from('=II', index, 40) != _wal_checksum(index[:40], '=')):
        raise OSError('invalid SQLite WAL index')
    page_size, frames = struct.unpack_from('=HI', index, 14)
    if page_size == 1:
        page_size = 65536
    if not wal_size and not frames:
        return
    if len(wal) != 32:
        raise OSError('incomplete SQLite WAL header')
    magic, version, wal_page_size = struct.unpack_from('>III', wal)
    if (magic not in (0x377f0682, 0x377f0683) or version != _WAL_FORMAT_VERSION
            or not 512 <= wal_page_size <= 65536 or wal_page_size & (wal_page_size - 1)
            or struct.unpack_from('>II', wal, 24) != _wal_checksum(wal[:24], '>' if magic & 1 else '<')
            or index[32:40] != wal[16:24]
            or (frames and (page_size != wal_page_size
                            or wal_size < 32 + frames * (24 + wal_page_size)))):
        raise OSError('invalid or mismatched SQLite WAL')


def _backup_legacy_wal(source: Path, target: Path, wal: Path, index: Path) -> None:
    """Pin a committed read snapshot using SQLite's WAL locking protocol.

    Only the private destination is writable. SQLite may use the existing SHM
    for its transient reader locks/marks; this never writes DB or WAL pages.
    Check that the names still refer to the same files before accepting the
    snapshot. Writers may append while the read snapshot is pinned.
    """
    import sqlite3
    from contextlib import closing

    paths = (source, wal, index)
    journal = source.with_name(source.name + '-journal')
    parent_stamp = _stamp(source.parent.stat())
    identities = tuple(_regular_identity(path.lstat()) for path in paths)

    def verify_paths() -> None:
        try:
            journal.lstat()
        except FileNotFoundError:
            pass
        else:
            raise OSError('source SQLite rollback journal present')
        if (parent_stamp != _stamp(source.parent.stat())
                or identities != tuple(_regular_identity(path.lstat()) for path in paths)):
            raise OSError('source SQLite files changed')

    _require_wal_headers(paths, identities)
    verify_paths()
    deadline = monotonic() + _WAL_BACKUP_SECONDS

    def check_deadline(status: int, remaining: int, total: int) -> None:
        if monotonic() >= deadline:
            raise OSError('SQLite backup deadline exceeded')

    uri = source.as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True, timeout=0)) as reader:
        reader.execute('PRAGMA query_only=ON')
        reader.execute('BEGIN')
        if reader.execute('PRAGMA journal_mode').fetchone() != ('wal',):
            raise OSError('source no longer uses WAL')
        reader.execute('SELECT 1 FROM sqlite_schema LIMIT 1').fetchall()
        verify_paths()
        with closing(sqlite3.connect(target, timeout=0)) as destination:
            reader.backup(destination, pages=128, progress=check_deadline, sleep=0.01)
        verify_paths()


def _snapshot_legacy_database(source: Path, target: Path) -> None:
    wal = source.with_name(source.name + '-wal')
    index = source.with_name(source.name + '-shm')
    # lexists includes broken symlinks; the backup path must reject those too.
    if os.path.lexists(wal) or os.path.lexists(index):
        _backup_legacy_wal(source, target, wal, index)
    else:
        _copy_quiescent_database(source, target)


def _run_cli(script: str, *args: str) -> None:
    """Run the trusted CLI against one private snapshot, never the shared DB."""
    import runpy
    import sqlite3
    from contextlib import closing, contextmanager, redirect_stdout

    from src import database

    with TemporaryDirectory(prefix='forecast-training-') as scratch:
        target = Path(scratch) / 'source.sqlite'
        try:
            configured = Path(database.DB_PATH)
            legacy = Path(script) == _PROJECT_ROOT / _LEGACY_SCRIPT
            rouse = Path(script) == _PROJECT_ROOT / _ROUSE_SCRIPT
            if legacy or rouse:
                _regular_identity(configured.lstat())
            elif configured.is_symlink():
                raise OSError('source SQLite path is a symlink')
            source = configured.resolve(strict=True)
            if legacy or rouse:
                _snapshot_legacy_database(source, target)
            else:
                _copy_quiescent_database(source, target)
        except (OSError, RuntimeError, sqlite3.Error):
            raise SystemExit(_SOURCE_UNSAFE_EXIT) from None

        if rouse:
            flag, path = args
            if flag != '--out':
                raise ValueError('expected staged Rouse output path')
            model = Path(path)
            model.parent.mkdir(parents=True, exist_ok=True)
            sys.argv = [script, '--db', str(target), '--out', str(model)]
            with model.with_name('evaluation.json').open('x', encoding='utf-8') as report:
                with redirect_stdout(report):
                    runpy.run_path(script, run_name='__main__')
            return

        # Only the completed, private copy is immutable; live WAL visibility
        # was handled by the read-only source connection during backup.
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
    if trainer.script == _LEGACY_SCRIPT and result.returncode in LEGACY_SPLIT_ERRORS:
        _fail(context, LEGACY_SPLIT_ERRORS[result.returncode])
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
