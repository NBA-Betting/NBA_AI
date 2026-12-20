"""Backend-only Config readiness, staged training selection, and evaluation reads.

The app owns the database path, job callbacks and bundle layouts. None of these
helpers starts a worker, activates a model, or accepts a client-supplied path.
"""

from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import closing
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from typing import Any

from src.forecast_jobs.service import JobContext, Operation, utc_timestamp
from src.forecast_runtime import training
from src.forecast_runtime.activation import BundleLayout, _bundle_path, _entry, _is_run_id, _private_root


_MODELS = {
    'baseline': ('Baseline', None, 'Team PPG formula'),
    'linear': ('Linear', 'train_ridge', 'Ridge regression on 43 historical features'),
    'tree': ('Tree', 'train_xgboost', 'XGBoost with Optuna tuning on the same historical features'),
    'mlp': ('MLP', 'train_mlp', '256–128–64 neural network with Huber loss'),
}
_SETTING_FIELDS = {'tree': frozenset({'xgb_trials'}), 'mlp': frozenset({'epochs', 'patience'})}
_TRAINABLE = tuple(model for model, (_, operation, _) in _MODELS.items() if operation)
_BY_OPERATION = {_MODELS[model][1]: model for model in _TRAINABLE}
_MAE_KEYS = ('home_mae', 'away_mae', 'avg_score_mae', 'spread_mae')
PREPARE_DATA_OPERATION_ID = 'prepare_data'
_READINESS_FILE = 'readiness.json'
_READINESS_LAYOUT = BundleLayout(PREPARE_DATA_OPERATION_ID, '.', (_READINESS_FILE,))
_READINESS_MAX_BYTES = 4096
_READINESS_COUNTS = ('historical_rows', 'incomplete_games', 'duplicate_games',
                     'invalid_candidate_rows', 'n_train', 'n_val')


def model_catalog() -> list[dict]:
    """Describe the four Config models without changing the advanced catalog."""
    advanced = {row['id']: row for row in training.training_catalog()}
    return [
        dict(model=model, label=label, operation=operation, trainable=operation is not None,
             details=details, available=advanced[operation]['enabled'] if operation else True,
             unavailable_reason=advanced[operation]['unavailable_reason'] if operation else None,
             settings=[field for field in advanced[operation]['fields']
                       if field['name'] in _SETTING_FIELDS.get(model, ())] if operation else [])
        for model, (label, operation, details) in _MODELS.items()
    ]


def _split_params(cutoff_date: str, val_season: str) -> dict:
    params = dict(cutoff_date=cutoff_date, val_season=val_season)
    return training.training_operations()['train_ridge'].validate(params)


def training_requests(models: list[str] | str, *, cutoff_date: str = '2026-03-31',
                      val_season: str = '2025-2026', settings: dict | None = None) -> dict:
    """Validate the whole selection and return fixed operation/params requests.

    Pass a list of Config model keys, or the literal 'all' for the trainable
    subset. Baseline appears only in skipped_formula_models if selected.
    """
    if models == 'all':
        models = list(_TRAINABLE)
    if not isinstance(models, list) or not models:
        raise ValueError('Select at least one Config model.')
    if any(not isinstance(model, str) or model not in _MODELS for model in models):
        raise ValueError('Unknown Config model.')
    if len(models) != len(set(models)):
        raise ValueError('Select each Config model only once.')

    settings = {} if settings is None else settings
    if not isinstance(settings, dict) or any(
        model not in models or model not in _SETTING_FIELDS or not isinstance(values, dict)
        or values.keys() - _SETTING_FIELDS[model] for model, values in settings.items()
    ):
        raise ValueError('Unsupported training settings for the selected models.')

    operations = training.training_operations()
    params = _split_params(cutoff_date, val_season)
    requests = []
    for model in models:
        operation = _MODELS[model][1]
        if operation is not None:
            model_params = params | settings.get(model, {})
            operations[operation].validate(model_params)
            requests.append(dict(model=model, operation=operation, params=model_params))
    return dict(requests=requests, skipped_formula_models=[model for model in models if model == 'baseline'])


def enqueue_training(submit: Callable[[str, dict], str], models: list[str] | str, *,
                     cutoff_date: str = '2026-03-31', val_season: str = '2025-2026',
                     settings: dict | None = None) -> dict:
    """Enqueue validated requests via ForecastJobService.submit, in selection order.

    Invalid input never enqueues anything. Separate submissions are not atomic
    against storage failure; callers with a batch enqueue API can instead use
    training_requests() and hand its requests to that owner.
    """
    plan = training_requests(models, cutoff_date=cutoff_date, val_season=val_season, settings=settings)
    jobs = [dict(model=item['model'], operation=item['operation'],
                 run_id=submit(item['operation'], item['params'])) for item in plan['requests']]
    return dict(jobs=jobs, skipped_formula_models=plan['skipped_formula_models'])


# Mirror the row predicates in scripts/train_legacy_models.py:load_data. LEFT
# joins keep historical games with absent inputs visible to the quality summary;
# `candidate` identifies the rows that the trainer's INNER joins would load.
_HISTORY = "g.status = 3 AND g.season_type IN ('Regular Season', 'Post Season')"
_JOINED_HISTORY = f'''
    SELECT g.game_id, g.date_time_utc, g.season, gs.home_score, gs.away_score, f.feature_set,
           (f.feature_set IS NOT NULL AND f.feature_set NOT IN ('{{}}', '')
            AND gs.is_final_state = 1 AND g.date_time_utc < ?) AS candidate
    FROM Games g
    LEFT JOIN Features f ON f.game_id = g.game_id
    LEFT JOIN GameStates gs ON gs.game_id = g.game_id AND gs.is_final_state = 1
    WHERE {_HISTORY}
'''


def _usable_inputs(when, season, home, away, raw_features, feature_names) -> bool:
    if not isinstance(season, str) or not season or raw_features in (None, '', '{}'):
        return False
    try:
        datetime.fromisoformat(when)
        if not all(math.isfinite(float(score)) for score in (home, away)):
            return False
        features = json.loads(raw_features)
        # Missing and NaN feature values are imputed by the existing trainer.
        return isinstance(features, dict) and all(
            name not in features or features[name] is None or not math.isinf(float(features[name]))
            for name in feature_names
        )
    except (TypeError, ValueError, OverflowError, RecursionError):
        return False


def data_readiness(db_path: Path | str, *, cutoff_date: str = '2026-03-31',
                   val_season: str = '2025-2026') -> dict:
    """Read historical quality and split evidence from one read-only SQLite snapshot.

    historical_rows counts completed regular/postseason Games rows, regardless
    of cutoff. incomplete_games and duplicate_games count affected game IDs;
    duplicates mean repeated Games rows or multiple feature/final-state matches
    for the same ID. n_train/n_val count usable joined rows before the exclusive
    cutoff, split by whether their season equals val_season. candidate_seasons
    lists the distinct seasons of those same rows in ascending order, even for
    a split that isn't ready. Invalid inputs the
    trainer would load, or repeated eligible game IDs, block readiness. Missing
    inputs that the trainer excludes are reported but don't block a viable split.
    Ready is evidence about the data, not a guarantee a specific model will fit.
    Raises ValueError for invalid split parameters or RuntimeError if unreadable.
    """
    split = _split_params(cutoff_date, val_season)
    from src.predictions.features import FEATURE_NAMES

    seen: Counter = Counter()
    candidates: Counter = Counter()
    incomplete = set()
    candidate_seasons = set()
    invalid = n_train = n_val = 0
    phase = 'source validation'
    try:
        configured = Path(db_path)
        info = _entry(configured, directory=False)
        if info.st_nlink != 1 or not info.st_ino:
            raise OSError('source is not an identifiable regular file')
        source = configured.resolve(strict=True)
        for suffix in ('-wal', '-shm', '-journal'):
            try:
                _entry(source.with_name(source.name + suffix), directory=False)
            except FileNotFoundError:
                pass
        # SQLite coordinates with the live WAL; immutable would ignore changes
        # to the source. Both queries must see the same committed snapshot.
        uri = source.as_uri() + '?mode=ro'
        phase = 'open'
        with closing(sqlite3.connect(uri, uri=True, timeout=5)) as db:
            phase = 'read'
            db.execute('PRAGMA query_only=ON')
            db.execute('BEGIN')
            historical, = db.execute(f'SELECT COUNT(*) FROM Games g WHERE {_HISTORY}').fetchone()
            for game_id, when, season, home, away, features, candidate in db.execute(
                _JOINED_HISTORY, (split['cutoff_date'],)
            ):
                seen[game_id] += 1
                usable = game_id not in (None, '') and _usable_inputs(when, season, home, away, features, FEATURE_NAMES)
                if not usable:
                    incomplete.add(game_id)
                if candidate:
                    candidates[game_id] += 1
                    if not usable:
                        invalid += 1
                        continue
                    candidate_seasons.add(season)
                    if season == split['val_season']:
                        n_val += 1
                    else:
                        n_train += 1
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        # Keep paths and raw SQLite messages out of job logs, but retain the
        # failing phase and the standard code for a subsequent diagnosis.
        logging.getLogger(__name__).warning('Readiness failed during %s: %s (%s)', phase,
                                            type(error).__name__, getattr(error, 'sqlite_errorname', 'no SQLite code'))
        raise RuntimeError('Training data is unavailable or cannot be snapshotted safely.') from None

    ready = n_train > 0 and n_val > 0 and not invalid and not any(n > 1 for n in candidates.values())
    return dict(**split, ready=ready, historical_rows=historical, incomplete_games=len(incomplete),
                duplicate_games=sum(n > 1 for n in seen.values()), invalid_candidate_rows=invalid,
                n_train=n_train, n_val=n_val, candidate_seasons=sorted(candidate_seasons))


def prepare_data_operation(db_path: Path | str) -> Operation[dict[str, str]]:
    """Register under PREPARE_DATA_OPERATION_ID on the Forecast worker.

    A succeeded run means the check completed, not that the data is ready.
    The UTC timestamp records when the snapshot check finished.
    """
    source = Path(db_path).absolute()

    def validate(params: dict[str, Any]) -> dict[str, str]:
        if not isinstance(params, dict) or set(params) - {'cutoff_date', 'val_season'}:
            raise ValueError('unexpected data preparation parameter')
        return _split_params(params.get('cutoff_date', '2026-03-31'),
                             params.get('val_season', '2025-2026'))

    def run(context: JobContext, params: dict[str, str]) -> None:
        try:
            summary = data_readiness(source, **params)
        except RuntimeError:
            context.log('Training data is unavailable or cannot be snapshotted safely.')
            raise
        summary.update(run_id=context.run_id, prepared_at=utc_timestamp())
        try:
            with TemporaryDirectory(dir=context.root, prefix='.readiness-') as temporary:
                pending = Path(temporary) / _READINESS_FILE
                with pending.open('x', encoding='utf-8') as file:
                    json.dump(summary, file, allow_nan=False)
                    file.flush()
                    os.fsync(file.fileno())
                os.replace(pending, context.root / _READINESS_FILE)
        except OSError:
            message = 'Data readiness result could not be saved.'
            context.log(message)
            raise RuntimeError(message) from None

    return Operation(validate=validate, run=run)


def prepared_data_result(private_root: Path, get_job: Callable[[str], Mapping[str, Any] | None],
                         run_id: str) -> dict | None:
    """Read only the small artifact from a succeeded prepare_data run.

    Returns None for unknown runs, other operations, or invalid results. A
    caller gating training must require ready=True and the requested cutoff
    and validation season to match this result. This is point-in-time evidence.
    Earlier artifacts without candidate_seasons are returned unchanged.
    """
    if not _is_run_id(run_id):
        return None
    job = get_job(run_id)
    if (not job or job.get('run_id') != run_id or job.get('state') != 'succeeded'
            or job.get('operation') != PREPARE_DATA_OPERATION_ID):
        return None
    try:
        root = _bundle_path(_private_root(private_root), run_id, _READINESS_LAYOUT)
        with (root / _READINESS_FILE).open('rb') as file:
            raw = file.read(_READINESS_MAX_BYTES + 1)
        if len(raw) > _READINESS_MAX_BYTES:
            return None
        result = json.loads(raw)
        expected = {'run_id', 'prepared_at', 'cutoff_date', 'val_season', 'ready', *_READINESS_COUNTS}
        if (not isinstance(result, dict) or set(result) not in (expected, expected | {'candidate_seasons'})
                or result['run_id'] != run_id):
            return None
        if 'candidate_seasons' in result:
            seasons = result['candidate_seasons']
            if (not isinstance(seasons, list) or any(not isinstance(season, str) or not season for season in seasons)
                    or seasons != sorted(set(seasons))):
                return None
        if type(result['ready']) is not bool or any(
            type(result[key]) is not int or result[key] < 0 for key in _READINESS_COUNTS
        ):
            return None
        if result['ready'] and (not result['n_train'] or not result['n_val'] or result['invalid_candidate_rows']):
            return None
        _split_params(result['cutoff_date'], result['val_season'])
        if datetime.fromisoformat(result['prepared_at']).utcoffset() != timezone.utc.utcoffset(None):
            return None
    except (OSError, ValueError, TypeError, RecursionError):
        return None
    return result


def _read_result(path: Path, model: str, source: str, run_id: str | None) -> dict | None:
    label, operation, _ = _MODELS[model]
    try:
        _entry(path, directory=False)
        with path.open(encoding='utf-8') as file:
            metadata = json.load(file)
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(metadata, dict) or metadata.get('model_type') != label:
        return None
    actual = metadata.get('metrics')
    if not isinstance(actual, dict):
        return None

    metrics = {}
    for key in (*_MAE_KEYS, 'win_accuracy'):
        value = actual.get(key)
        if type(value) in (int, float) and 0 <= value < math.inf:
            if key != 'win_accuracy' or value <= 1:
                metrics[key] = value
    if not metrics:
        return None
    samples = actual.get('n_samples')
    if type(samples) is int and samples > 0:
        metrics['n_samples'] = samples

    def text(key):
        value = metadata.get(key)
        return value if isinstance(value, str) else None

    def seasons(key):
        value = metadata.get(key)
        return value if isinstance(value, list) and all(isinstance(item, str) for item in value) else None

    return dict(model=model, operation=operation, source=source, run_id=run_id, metrics=metrics,
                version=text('version'), cutoff_date=text('cutoff_date'), created_at=text('created_at'),
                train_seasons=seasons('train_seasons'), val_season=seasons('val_season'))


def staged_training_result(private_root: Path, get_job: Callable[[str], Mapping[str, Any] | None],
                           layouts: Mapping[str, BundleLayout], run_id: str) -> dict | None:
    """Read evaluation from a succeeded legacy job and its complete private bundle.

    Pass the same server-owned layouts as Forecast activation. Unknown IDs,
    other operations, missing bundles and unavailable evaluation return None.
    Model/checkpoint paths in metadata are never followed; no model is loaded.
    """
    if not _is_run_id(run_id):
        return None
    job = get_job(run_id)
    if not job or job.get('run_id') != run_id or job.get('state') != 'succeeded':
        return None
    operation = job.get('operation')
    if not isinstance(operation, str) or operation not in _BY_OPERATION:
        return None
    model = _BY_OPERATION[operation]
    layout = layouts.get(operation)
    if layout is None or layout.model != model or 'metadata.json' not in layout.artifacts:
        return None
    try:
        root = _bundle_path(_private_root(private_root), run_id, layout)
    except ValueError:
        return None
    return _read_result(root / 'metadata.json', model, 'staged', run_id)


def legacy_training_result(models_root: Path, model: str) -> dict | None:
    """Read shipped/direct-training metadata (not an active-bundle claim)."""
    if model not in _TRAINABLE:
        return None
    folder = Path(models_root) / model
    try:
        _entry(folder, directory=True)
    except (OSError, ValueError):
        return None
    return _read_result(folder / 'metadata.json', model, 'legacy', None)
