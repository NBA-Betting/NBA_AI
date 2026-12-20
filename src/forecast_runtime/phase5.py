"""Run Phase 5 training privately; selecting a finished bundle is a separate job."""

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from src.forecast_jobs.service import JobContext, Operation
from src.forecast_runtime.activation import BundleLayout, _entry
from src.forecast_runtime.training import _Field, _cuda_available, _fail
from src.phase5.training_workspace import (
    ENV, PROJECT_ROOT as _PROJECT_ROOT, TrainingWorkspace, _check_unlinked,
    read_only_sqlite, require_l1_cache,
)


_FIELDS = (
    _Field('l1_epochs1', 'L1 #1 epochs', 'integer', 100, 1, 1000),
    _Field('l1_epochs2', 'L1 #2 epochs', 'integer', 60, 1, 1000),
    _Field('l2_epochs', 'L2 epochs', 'integer', 30, 1, 1000),
    _Field('b_epochs', 'Phase B epochs', 'integer', 60, 1, 1000),
    _Field('c_epochs', 'Phase C epochs', 'integer', 20, 1, 1000),
    _Field('b_batch_size', 'Phase B batch size', 'integer', 128, 1, 1024),
    _Field('c_batch_size', 'Phase C batch size', 'integer', 64, 1, 1024),
    _Field('device', 'L1/L2 training device', 'select', 'auto', options=('auto', 'cpu', 'cuda')),
)
# Remaining stages choose their own devices; neither device nor path flags
# are forwarded to them. The workspace contract supplies all their paths.
_STAGES = (
    ('L1 training', 'train_phase5_l1', ('--phase', 'both', '--epochs1', '{l1_epochs1}',
                                      '--epochs2', '{l1_epochs2}', '--device', '{device}'),
     ('phase1_best.pt', 'phase2_best.pt')),
    ('vector extraction', 'extract_l1_vectors', (), ()),
    ('L2 training', 'train_phase5_l2', ('--epochs', '{l2_epochs}', '--device', '{device}'), ('l2_best.pt',)),
    ('game cache build', 'build_phase5_cache', (), ()),
    ('B training', 'train_phase5_b', ('--epochs', '{b_epochs}', '--batch-size', '{b_batch_size}'),
     ('phase_b_best.pt',)),
    ('C training', 'train_phase5_c', ('--epochs', '{c_epochs}', '--batch-size', '{c_batch_size}'),
     ('phase_c_best.pt',)),
)
_DEPENDENCIES = ('numpy', 'torch', 'pandas', 'yaml', 'dotenv', 'requests')
_CACHE_FILES = ('metadata.json', 'profiles.npz', 'archetypes.npz')
_WEIGHTS = (('phase2_best.pt', 'l1.pt'), ('l2_best.pt', 'l2.pt'), ('phase_c_best.pt', 'l3l4.pt'))
_BUNDLE_ROOT = 'artifacts/phase5'
_BUNDLE_FILES = tuple(target for _, target in _WEIGHTS) + _CACHE_FILES
_PLAYER_VECTOR = re.compile(r'[1-9][0-9]*\.npz')


def _database_path() -> Path:
    from src.database import DB_PATH

    return Path(DB_PATH)


def _l1_cache() -> Path:
    return _PROJECT_ROOT / 'data/phase5_cache'


def _wowy() -> Path:
    return _PROJECT_ROOT / 'data/l2_cache/wowy.sqlite'


def _nonempty(path: Path) -> os.stat_result:
    info = _entry(path, directory=False)
    if not info.st_size:
        raise ValueError('empty Phase 5 file')
    return info


def _unavailable_reason() -> str | None:
    if not sys.executable or not Path(sys.executable).is_file():
        return 'Training interpreter is unavailable.'
    if any(not (_PROJECT_ROOT / f'scripts/{script}.py').is_file() for _, script, _, _ in _STAGES):
        return 'Phase 5 training script is unavailable.'
    for name in _DEPENDENCIES:
        if find_spec(name) is None:
            return f'Training dependency is missing: {name}.'
    try:
        require_l1_cache(_l1_cache(), archetypes=True)
        for name in _CACHE_FILES:
            _nonempty(_l1_cache() / name)
    except (OSError, ValueError):
        return 'Phase 5 L1 cache is unavailable.'
    try:
        _nonempty(_wowy())
        with closing(read_only_sqlite(_wowy(), static_cache=True)) as db:
            if (db.execute('SELECT 1 FROM PairwiseWOWY LIMIT 1').fetchone() is None or
                    db.execute('SELECT 1 FROM LineupStints LIMIT 1').fetchone() is None):
                return 'Phase 5 WOWY cache is unavailable.'
    except (OSError, ValueError, sqlite3.Error):
        return 'Phase 5 WOWY cache is unavailable.'
    try:
        database = _database_path()
        if not database.is_file() or not database.stat().st_size:
            return 'Phase 5 training database is unavailable.'
    except (ImportError, OSError, ValueError):
        return 'Phase 5 training database is unavailable.'
    return None


def phase5_catalog() -> dict:
    """Return the single Phase 5 catalog row, without loading any trainer."""
    reason = _unavailable_reason()
    return dict(id='train_phase5', label='Phase 5', kind='train', enabled=reason is None,
                unavailable_reason=reason, fields=[field.schema() for field in _FIELDS])


def _validate(params: dict[str, Any]) -> dict[str, int | str]:
    if not isinstance(params, dict) or set(params) - {field.name for field in _FIELDS}:
        raise ValueError('unexpected training parameter')
    return {field.name: field.validate(params.get(field.name, field.default)) for field in _FIELDS}


def _digest(path: Path) -> bytes:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').digest()


def _cache_signature() -> tuple[dict[Path, tuple[int, ...]], dict[str, bytes]]:
    # The staged CLI contract reads these caches in place; it only snapshots
    # the game database. Track the input inventory and file identity/changes
    # without hashing the potentially large player and WOWY caches each time.
    cache = _l1_cache()
    players = cache / 'players'
    entries = {path: _entry(path, directory=True) for path in (cache, players, _wowy().parent)}
    player_files = tuple(players.glob('*.npz'))
    if not player_files:
        raise ValueError('empty Phase 5 player cache')
    for path in (*player_files, *(cache / name for name in _CACHE_FILES), _wowy()):
        entries[path] = _nonempty(path)
    wal = _wowy().with_name('wowy.sqlite-wal')
    if wal.exists() and wal.stat().st_size:
        raise ValueError('pending Phase 5 WOWY changes')
    # Exclude access times, which may be changed by read-only consumers.
    signature = {path: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                 for path, info in entries.items()}
    return signature, {name: _digest(cache / name) for name in _CACHE_FILES}


def _vector_names(directory: Path, checkpoint: Path | None = None) -> tuple[str, ...]:
    _entry(directory, directory=True)
    names = tuple(sorted(path.name for path in directory.glob('*.npz')))
    if not names or any(not _PLAYER_VECTOR.fullmatch(name) for name in names):
        raise ValueError('invalid Phase 5 vector names')
    summary_name = 'summary.json'
    for name in (*names, summary_name):
        _nonempty(directory / name)
    summary = json.loads((directory / summary_name).read_text(encoding='utf-8'))
    if (not isinstance(summary, dict) or summary.get('n_errors') != 0 or summary.get('n_skipped') != 0
            or summary.get('n_players') != len(names) or summary.get('n_processed') != len(names)
            or (checkpoint is not None and summary.get('checkpoint') != str(checkpoint))):
        raise ValueError('incomplete Phase 5 vector extraction')
    return (*names, summary_name)


def phase5_bundle_layout(bundle: Path) -> BundleLayout:
    """Build the exact layout for a trusted, succeeded run's `artifacts/phase5`.

    The backend must resolve this per run, not from browser input: the valid
    vector filenames depend on which players had enough data during extraction.
    """
    _entry(bundle, directory=True)
    for name in _BUNDLE_FILES:
        _nonempty(bundle / name)
    vectors = _vector_names(bundle / 'l1_vectors')
    return BundleLayout('phase5', _BUNDLE_ROOT, _BUNDLE_FILES + tuple(f'l1_vectors/{n}' for n in vectors))


def _run(context: JobContext, params: dict[str, int | str]) -> None:
    reason = _unavailable_reason()
    if reason:
        _fail(context, reason)
    device = params['device']
    if device != 'cpu':
        try:
            cuda = _cuda_available()
        except (ImportError, OSError, RuntimeError):
            _fail(context, 'Phase 5 device support could not be checked.')
        if device == 'cuda' and not cuda:
            _fail(context, 'Phase 5 CUDA is unavailable.')
        device = 'cuda' if cuda else 'cpu'
    params = {**params, 'device': device}
    try:
        signature = _cache_signature()
    except (OSError, ValueError):
        _fail(context, 'Phase 5 source cache is unavailable.')

    def check_cache() -> None:
        try:
            unchanged = _cache_signature() == signature
        except (OSError, ValueError):
            unchanged = False
        if not unchanged:
            _fail(context, 'Phase 5 source cache changed during training.')

    root = context.root.resolve()
    workspace = TrainingWorkspace(root / 'workspace')
    try:
        workspace.root.mkdir()
    except OSError:
        _fail(context, 'Phase 5 could not initialize a fresh workspace.')
    env = {**os.environ, ENV: str(workspace.root)}
    vectors = ()
    for index, (label, script, flags, checkpoints) in enumerate(_STAGES):
        context.log(f'Running Phase 5 {label}.')
        context.progress(10 + index * 13)
        argv = [sys.executable, '-I', '-B', str(_PROJECT_ROOT / f'scripts/{script}.py'),
                *(flag.format_map(params) for flag in flags)]
        try:
            result = subprocess.run(argv, cwd=_PROJECT_ROOT, env=env, shell=False, check=False,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            _fail(context, f'Phase 5 {label} could not start.')
        if result.returncode:
            _fail(context, f'Phase 5 {label} failed (exit {result.returncode}).')
        check_cache()
        try:
            for name in checkpoints:
                _nonempty(workspace.checkpoints / name)
            if script == 'extract_l1_vectors':
                vectors = _vector_names(workspace.vectors, workspace.checkpoints / 'phase2_best.pt')
            if script == 'build_phase5_cache':
                workspace.require_games(phase_c=True)
                _nonempty(workspace.database)
        except (OSError, ValueError):
            _fail(context, f'Phase 5 {label} did not produce a complete output.')

    try:
        _check_unlinked(workspace.root, recurse=True)
        staged = workspace.root / 'phase5-bundle'
        staged_vectors = staged / 'l1_vectors'
        staged_vectors.mkdir(parents=True)
        for source, target in _WEIGHTS:
            shutil.copyfile(workspace.checkpoints / source, staged / target)
        for name in vectors:
            shutil.copyfile(workspace.vectors / name, staged_vectors / name)
        for name in _CACHE_FILES:
            shutil.copyfile(_l1_cache() / name, staged / name)
        phase5_bundle_layout(staged)
        copied_digests = {name: _digest(staged / name) for name in _CACHE_FILES}
    except (OSError, ValueError):
        _fail(context, 'Phase 5 could not assemble a complete staged bundle.')
    check_cache()
    if copied_digests != signature[1]:
        _fail(context, 'Phase 5 source cache changed during training.')
    destination = root / _BUNDLE_ROOT
    try:
        destination.parent.mkdir()
        staged.rename(destination)
    except OSError:
        _fail(context, 'Phase 5 could not finalize its staged bundle.')
    context.progress(95)
    context.log('Phase 5 artifacts staged for manual activation.')


def phase5_operation() -> Operation[dict[str, int | str]]:
    return Operation(validate=_validate, run=_run)
