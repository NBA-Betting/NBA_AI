import importlib
import json
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta

import pytest

from src.forecast_jobs.service import ForecastJobService, InvalidJob, Operation
from src.forecast_runtime.activation import BundleLayout
from src.forecast_runtime import training


@pytest.fixture
def workflow():
    return importlib.import_module('src.config_runtime.model_workflow')


@pytest.fixture
def history(tmp_path):
    source = tmp_path / 'history.sqlite'
    with closing(sqlite3.connect(source)) as db, db:
        db.executescript('''
            CREATE TABLE Games (game_id, date_time_utc, season, status, season_type);
            CREATE TABLE Features (game_id, feature_set);
            CREATE TABLE GameStates (game_id, home_score, away_score, is_final_state);
        ''')
        for game_id, when, season, status, kind, features, final in [
            ('train', '2025-03-30', '2024-2025', 3, 'Regular Season', '{"Home_PPG": 110}', 1),
            ('val', '2026-03-30', '2025-2026', 3, 'Post Season', '{"Home_PPG": null}', 1),
            ('cutoff', '2026-03-31 01:00', '2023-2024', 3, 'Regular Season', '{"Home_PPG": 100}', 1),
            ('missing', '2026-03-30', '2025-2026', 3, 'Regular Season', None, 1),
            ('empty', '2026-03-30', '2025-2026', 3, 'Regular Season', '{}', 1),
            ('not-final-state', '2026-03-30', '2025-2026', 3, 'Regular Season', '{"Home_PPG": 110}', 0),
            ('future', '2026-03-30', '2025-2026', 1, 'Regular Season', '{"Home_PPG": 110}', 1),
            ('preseason', '2026-03-30', '2025-2026', 3, 'Pre Season', '{"Home_PPG": 110}', 1),
        ]:
            db.execute('INSERT INTO Games VALUES (?, ?, ?, ?, ?)', (game_id, when, season, status, kind))
            if features is not None:
                db.execute('INSERT INTO Features VALUES (?, ?)', (game_id, features))
            db.execute('INSERT INTO GameStates VALUES (?, 113, 98, ?)', (game_id, final))
    return source


def test_readiness_uses_legacy_joins_season_type_and_strict_cutoff(workflow, history, capsys):
    before = history.read_bytes()
    assert workflow.data_readiness(history) == {
        'cutoff_date': '2026-03-31', 'val_season': '2025-2026', 'ready': True,
        'historical_rows': 6, 'incomplete_games': 3, 'duplicate_games': 0,
        'invalid_candidate_rows': 0, 'n_train': 1, 'n_val': 1,
        'candidate_seasons': ['2024-2025', '2025-2026'],
    }
    result = workflow.data_readiness(history, cutoff_date='2026-04-01')
    assert (result['ready'], result['n_train'], result['n_val']) == (True, 2, 1)
    assert result['candidate_seasons'] == ['2023-2024', '2024-2025', '2025-2026']
    result = workflow.data_readiness(history, cutoff_date='2026-03-30')
    assert (result['ready'], result['n_train'], result['n_val']) == (False, 1, 0)
    result = workflow.data_readiness(history, cutoff_date='2025-01-01')
    assert (result['ready'], result['n_train'], result['n_val']) == (False, 0, 0)
    assert result['candidate_seasons'] == []
    assert history.read_bytes() == before
    assert list(history.parent.iterdir()) == [history]
    assert capsys.readouterr() == ('', '')


def test_readiness_detects_duplicates_and_bad_trainer_inputs(workflow, history):
    with closing(sqlite3.connect(history)) as db, db:
        db.execute("INSERT INTO Features VALUES ('train', '{\"Home_PPG\": 112}')")
        db.execute("UPDATE Features SET feature_set = 'malformed' WHERE game_id = 'val'")
        db.execute("UPDATE GameStates SET home_score = ? WHERE game_id = 'train'", (float('inf'),))
    assert workflow.data_readiness(history) == {
        'cutoff_date': '2026-03-31', 'val_season': '2025-2026', 'ready': False,
        'historical_rows': 6, 'incomplete_games': 5, 'duplicate_games': 1,
        'invalid_candidate_rows': 3, 'n_train': 0, 'n_val': 0, 'candidate_seasons': [],
    }


def _wait_for_job(service, run_id):
    deadline = time.monotonic() + 5
    while True:
        job = service.get_job(run_id)
        if job['state'] not in {'queued', 'running'} or time.monotonic() >= deadline:
            return job
        time.sleep(0.01)


def test_prepare_job_reads_committed_wal_rows_while_writer_is_active(workflow, history, tmp_path):
    def insert_game(db, game_id, season):
        db.execute('INSERT INTO Games VALUES (?, ?, ?, 3, ?)',
                   (game_id, '2025-03-29', season, 'Regular Season'))
        db.execute('INSERT INTO Features VALUES (?, ?)', (game_id, '{"Home_PPG": 110}'))
        db.execute('INSERT INTO GameStates VALUES (?, 113, 98, 1)', (game_id,))

    wal = history.with_name(history.name + '-wal')
    root = tmp_path / 'jobs'
    with closing(sqlite3.connect(history)) as writer:
        assert writer.execute('PRAGMA journal_mode=WAL').fetchone() == ('wal',)
        writer.execute('PRAGMA wal_autocheckpoint=0')
        before = history.read_bytes()
        with writer:
            insert_game(writer, 'committed', '2022-2023')
            insert_game(writer, 'same-season', '2022-2023')
        assert history.read_bytes() == before
        assert wal.stat().st_size > 32
        writer.execute('BEGIN IMMEDIATE')
        insert_game(writer, 'uncommitted', '2021-2022')
        before_wal = wal.read_bytes()
        service = ForecastJobService(root, {'prepare_data': workflow.prepare_data_operation(history)})
        service.start()
        try:
            run_id = service.submit('prepare_data', {})
            job = _wait_for_job(service, run_id)
            assert (job['state'], job['error'], job['logs']) == ('succeeded', None, [])
        finally:
            service.close()
        result = workflow.prepared_data_result(root, service.get_job, run_id)
        assert (result['ready'], result['historical_rows'], result['n_train'], result['n_val']) == (True, 8, 3, 1)
        assert result['candidate_seasons'] == ['2022-2023', '2024-2025', '2025-2026']
        assert history.read_bytes() == before
        assert wal.read_bytes() == before_wal
        assert writer.in_transaction
        assert writer.execute("SELECT season FROM Games WHERE game_id = 'uncommitted'").fetchone() == ('2021-2022',)
        writer.rollback()


def test_readiness_rejects_symlink_source(workflow, history):
    link = history.with_name('alias.sqlite')
    try:
        link.symlink_to(history)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f'symlinks unavailable: {exc}')
    before = history.read_bytes()
    with pytest.raises(RuntimeError) as error:
        workflow.data_readiness(link)
    assert str(error.value) == 'Training data is unavailable or cannot be snapshotted safely.'
    assert history.read_bytes() == before


def test_prepare_job_persists_readiness_for_its_exact_split(workflow, history, tmp_path, monkeypatch):
    before = history.read_bytes()
    root = tmp_path / 'jobs'
    service = ForecastJobService(root, {'prepare_data': workflow.prepare_data_operation(history)})
    service.start()
    try:
        runs = [service.submit('prepare_data', {}), service.submit('prepare_data', {
            'cutoff_date': '2026-03-30', 'val_season': '2025-2026',
        })]
        for run_id in runs:
            job = _wait_for_job(service, run_id)
            assert (job['state'], job['error']) == ('succeeded', None)
    finally:
        service.close()

    def no_read(*args, **kwargs):
        pytest.fail('result reads must not reopen the historical database')

    monkeypatch.setattr(workflow, 'data_readiness', no_read)
    for run_id, expected in zip(runs, [('2026-03-31', True, 1), ('2026-03-30', False, 0)], strict=True):
        cutoff, ready, n_val = expected
        result = workflow.prepared_data_result(root, service.get_job, run_id)
        assert datetime.fromisoformat(result.pop('prepared_at')).utcoffset() == timedelta(0)
        assert result == {
            'run_id': run_id, 'cutoff_date': cutoff, 'val_season': '2025-2026', 'ready': ready,
            'historical_rows': 6, 'incomplete_games': 3, 'duplicate_games': 0,
            'invalid_candidate_rows': 0, 'n_train': 1, 'n_val': n_val,
            'candidate_seasons': ['2024-2025', '2025-2026'] if n_val else ['2024-2025'],
        }
        assert sorted(p.name for p in (root / 'runs' / run_id).iterdir()) == ['readiness.json']
    assert history.read_bytes() == before
    assert sorted(p.name for p in history.parent.iterdir()) == ['history.sqlite', 'jobs']
    assert workflow.prepared_data_result(root, service.get_job, '0' * 32) is None
    assert workflow.prepared_data_result(root, service.get_job, '../readiness.json') is None
    for state, operation in [('running', 'prepare_data'), ('failed', 'prepare_data'), ('succeeded', 'train_ridge')]:
        lookup = lambda _: dict(run_id=runs[0], state=state, operation=operation)
        assert workflow.prepared_data_result(root, lookup, runs[0]) is None
    artifact = root / 'runs' / runs[0] / 'readiness.json'
    legacy = json.loads(artifact.read_text(encoding='utf-8'))
    legacy.pop('candidate_seasons', None)
    artifact.write_text(json.dumps(legacy), encoding='utf-8')
    assert workflow.prepared_data_result(root, service.get_job, runs[0]) == legacy
    for bad_field in (None, '2025-2026', [1], [''], ['2025-2026', '2024-2025'], ['2025-2026'] * 2):
        artifact.write_text(json.dumps(legacy | {'candidate_seasons': bad_field}), encoding='utf-8')
        assert workflow.prepared_data_result(root, service.get_job, runs[0]) is None
    artifact.write_text('{"ready":true}', encoding='utf-8')
    assert workflow.prepared_data_result(root, service.get_job, runs[0]) is None


def test_prepare_job_rejects_unsupported_params_without_enqueuing(workflow, history, tmp_path, capsys):
    root = tmp_path / 'jobs'
    service = ForecastJobService(root, {'prepare_data': workflow.prepare_data_operation(history)})
    service.start()
    try:
        for params in ({'db_path': str(history)}, {'cutoff_date': '2026-02-29'},
                       {'val_season': '2025-2027'}, {'cutoff_date': None}, {'val_season': None}):
            with pytest.raises(InvalidJob, match='^invalid params$'):
                service.submit('prepare_data', params)
        assert service.list_jobs() == []
        assert list((root / 'runs').iterdir()) == []
        assert capsys.readouterr() == ('', '')
    finally:
        service.close()


def test_prepare_job_does_not_publish_results_when_source_is_unavailable(workflow, tmp_path):
    root = tmp_path / 'jobs'
    absent = tmp_path / 'absent.sqlite'
    service = ForecastJobService(root, {'prepare_data': workflow.prepare_data_operation(absent)})
    service.start()
    try:
        run_id = service.submit('prepare_data', {})
        job = _wait_for_job(service, run_id)
        assert (job['state'], job['error'], job['logs']) == (
            'failed', 'operation_failed', ['Training data is unavailable or cannot be snapshotted safely.'],
        )
        assert list((root / 'runs' / run_id).iterdir()) == []
        assert workflow.prepared_data_result(root, service.get_job, run_id) is None
        assert not absent.exists()
    finally:
        service.close()


@pytest.mark.parametrize('models,expected,skipped', [
    (['tree'], [('tree', 'train_xgboost')], []),
    (['mlp', 'baseline', 'linear'], [('mlp', 'train_mlp'), ('linear', 'train_ridge')], ['baseline']),
    ('all', [('linear', 'train_ridge'), ('tree', 'train_xgboost'), ('mlp', 'train_mlp')], []),
    (['baseline'], [], ['baseline']),
])
def test_selection_submits_only_real_jobs(workflow, tmp_path, models, expected, skipped):
    operations = {
        name: Operation(op.validate, lambda context, params: None)
        for name, op in training.training_operations().items()
    }
    service = ForecastJobService(tmp_path, operations)
    service.start()
    submitted = []

    def submit(operation, params):
        submitted.append((operation, params))
        return service.submit(operation, params)

    try:
        result = workflow.enqueue_training(submit, models, cutoff_date='2026-03-30')
        assert result['skipped_formula_models'] == skipped
        assert [(job['model'], job['operation']) for job in result['jobs']] == expected
        assert submitted == [(operation, {'cutoff_date': '2026-03-30', 'val_season': '2025-2026'})
                             for _, operation in expected]
        assert {job['run_id'] for job in result['jobs']} == {job['run_id'] for job in service.list_jobs()}
        for job in result['jobs']:
            assert service.get_job(job['run_id'])['operation'] == job['operation']
    finally:
        service.close()


@pytest.mark.parametrize('models,cutoff,message', [
    ([], '2026-03-31', 'Select at least one Config model.'),
    (['linear', 'phase3'], '2026-03-31', 'Unknown Config model.'),
    (['linear', ['tree']], '2026-03-31', 'Unknown Config model.'),
    (['tree', 'tree'], '2026-03-31', 'Select each Config model only once.'),
    (['linear', 'tree'], '--output-dir', 'invalid training parameter: cutoff_date'),
])
def test_selection_rejects_before_any_submit(workflow, capsys, models, cutoff, message):
    submitted = []
    with pytest.raises(ValueError) as error:
        workflow.enqueue_training(lambda *args: submitted.append(args), models, cutoff_date=cutoff)
    assert str(error.value) == message
    assert submitted == []
    assert capsys.readouterr() == ('', '')


def test_staged_results_require_a_trusted_successful_run_and_real_metrics(workflow, tmp_path):
    layout = BundleLayout('linear', 'linear', ('model.joblib', 'scaler.json', 'metadata.json'))
    layouts = {'train_ridge': layout}
    metadata = dict(model_type='Linear', version='0.5', cutoff_date='2026-03-31',
                    created_at='2026-04-01T12:00:00', train_seasons=['2024-2025'],
                    val_season=['2025-2026'], model_file='not-a-trusted-path', metrics={
                        'avg_score_mae': 9.5, 'win_accuracy': 0.65, 'n_samples': 30,
                        'spread_mae': float('nan'), 'away_mae': True, 'rmse': 12.5,
                    })

    def stage(context, params):
        path = context.root / 'linear'
        path.mkdir()
        (path / 'model.joblib').write_bytes(b'fixture checkpoint')
        (path / 'scaler.json').write_text('{}', encoding='utf-8')
        (path / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')

    service = ForecastJobService(tmp_path, {'train_ridge': Operation(lambda params: params, stage)})
    service.start()
    try:
        run_id = service.submit('train_ridge', {})
        assert _wait_for_job(service, run_id)['state'] == 'succeeded'
    finally:
        service.close()

    assert workflow.staged_training_result(tmp_path, service.get_job, layouts, run_id) == {
        'run_id': run_id, 'operation': 'train_ridge', 'model': 'linear', 'source': 'staged',
        'version': '0.5', 'cutoff_date': '2026-03-31', 'created_at': '2026-04-01T12:00:00',
        'train_seasons': ['2024-2025'], 'val_season': ['2025-2026'],
        'metrics': {'avg_score_mae': 9.5, 'win_accuracy': 0.65, 'n_samples': 30},
    }
    assert workflow.staged_training_result(tmp_path, service.get_job, layouts, '0' * 32) is None
    assert workflow.staged_training_result(tmp_path, service.get_job, layouts, '../linear') is None
    for state, operation in [('failed', 'train_ridge'), ('running', 'train_ridge'), ('succeeded', 'train_phase3')]:
        get_job = lambda _: dict(run_id=run_id, state=state, operation=operation)
        assert workflow.staged_training_result(tmp_path, get_job, layouts, run_id) is None
    (tmp_path / 'runs' / run_id / 'linear' / 'scaler.json').write_bytes(b'')
    assert workflow.staged_training_result(tmp_path, service.get_job, layouts, run_id) is None


def test_legacy_result_and_formula_catalog(workflow, tmp_path, monkeypatch):
    monkeypatch.setattr(training, 'find_spec', lambda name: object() if name != 'optuna' else None)
    monkeypatch.setattr(training, '_cuda_available', lambda: False)
    catalog = workflow.model_catalog()
    assert [(r['model'], r['label'], r['trainable'], r['operation'], r['available']) for r in catalog] == [
        ('baseline', 'Baseline', False, None, True), ('linear', 'Linear', True, 'train_ridge', True),
        ('tree', 'Tree', True, 'train_xgboost', False), ('mlp', 'MLP', True, 'train_mlp', True),
        ('rouse', 'Rouse Adapted (experimental)', True, 'train_rouse', True),
    ]
    assert workflow.legacy_training_result(tmp_path, 'baseline') is None
    folder = tmp_path / 'tree'
    folder.mkdir()
    metadata = folder / 'metadata.json'
    metadata.write_text('{"model_type":"Tree","metrics":{"win_accuracy":0.625,"n_samples":16}}', encoding='utf-8')
    result = workflow.legacy_training_result(tmp_path, 'tree')
    assert (result['source'], result['run_id'], result['metrics']) == ('legacy', None, {'win_accuracy': 0.625, 'n_samples': 16})
    metadata.write_text('{"model_type":"Linear","metrics":{"win_accuracy":0.625}}', encoding='utf-8')
    assert workflow.legacy_training_result(tmp_path, 'tree') is None


def test_readiness_logs_sanitized_sqlite_cause(workflow, tmp_path, caplog):
    path = tmp_path / "bad-schema.sqlite"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE Other (value TEXT)")
    with pytest.raises(RuntimeError, match="cannot be snapshotted safely"):
        workflow.data_readiness(path)
    assert "Readiness failed during read: OperationalError (SQLITE_ERROR)" in caplog.text
    assert str(path) not in caplog.text
