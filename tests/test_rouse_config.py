from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace

import pytest

from src.config_runtime import draft_child, drafts, model_workflow, runtime
from src.forecast_jobs.service import Operation
from src.forecast_runtime import training


@pytest.fixture
def catalog(monkeypatch):
    operations = training.training_operations()
    monkeypatch.setattr(training, 'training_operations', lambda: operations | {
        'train_rouse': Operation(lambda params: {} if not params else pytest.fail('Rouse received legacy parameters'),
                                 lambda *_: None),
    })
    rows = training.training_catalog()
    monkeypatch.setattr(training, 'training_catalog', lambda: [row for row in rows if row['id'] != 'train_rouse'] + [
        dict(id='train_rouse', enabled=True, unavailable_reason=None, fields=[]),
    ])


def test_config_lists_rouse_as_explicit_experimental_option(catalog):
    row, = [row for row in model_workflow.model_catalog() if row['model'] == 'rouse']
    assert (row['label'], row['operation'], row['available'], row['settings']) == (
        'Rouse Adapted (experimental)', 'train_rouse', True, [],
    )
    assert [item['model'] for item in model_workflow.training_requests('all')['requests']] == ['linear', 'tree', 'mlp']


@pytest.mark.parametrize('models,legacy_ready,rouse_ready,expected', [
    (['rouse'], True, None, None),
    (['rouse'], False, True, [('train_rouse', {})]),
    (['rouse', 'linear'], False, True, None),
    (['linear', 'rouse'], True, False, None),
    (['linear', 'rouse'], True, True, [('train_ridge', {'cutoff_date': '2026-03-31', 'val_season': '2025-2026'}),
                                      ('train_rouse', {})]),
])
def test_training_requires_readiness_for_each_selected_profile(catalog, monkeypatch, tmp_path, capsys,
                                                              models, legacy_ready, rouse_ready, expected):
    submissions = []

    def submit(operation, params):
        submissions.append((operation, params))
        return str(len(submissions))

    prepared = dict(ready=legacy_ready, cutoff_date='2026-03-31', val_season='2025-2026')
    if rouse_ready is not None:
        prepared['rouse'] = {'ready': rouse_ready}
    monkeypatch.setattr(model_workflow, 'prepared_data_result', lambda *_: prepared)
    config = runtime.ConfigRuntime(SimpleNamespace(get_job=lambda _: None, submit=submit), tmp_path,
                                   tmp_path / 'db.sqlite', {})
    params = dict(models=models, prepared_run_id='a' * 32)
    if expected is None:
        with pytest.raises(ValueError, match='ready data check is required'):
            config.enqueue_training(params)
        assert submissions == []
    else:
        result = config.enqueue_training(params)
        assert submissions == expected
        assert result == dict(jobs=[dict(model=model, operation=op, run_id=str(i))
                                   for i, (model, (op, _)) in enumerate(zip(models, expected), 1)],
                              skipped_formula_models=[])
    assert capsys.readouterr() == ('', '')


@pytest.mark.parametrize('outcomes,expected', [([True], False), ([True, False], True)])
def test_prepare_records_rouse_rows_independently_of_legacy(tmp_path, monkeypatch, outcomes, expected):
    from src.predictions import rouse_snapshot
    from src.predictions.rouse_model import EVALUATION, FEATURE_ORDER, TRAIN

    source = tmp_path / 'source.sqlite'
    with closing(sqlite3.connect(source)) as db:
        db.executescript('''
            CREATE TABLE Games (game_id, date_time_utc, season, status, season_type);
            CREATE TABLE Features (game_id, feature_set);
            CREATE TABLE GameStates (game_id, home_score, away_score, is_final_state);
        ''')
    def rows(connection, seasons):
        assert seasons == (TRAIN, EVALUATION)
        assert connection.execute('PRAGMA query_only').fetchone() == (1,)
        return [SimpleNamespace(game=SimpleNamespace(season=season, home_win=outcome, day=day),
                                features=(0.0,) * len(FEATURE_ORDER))
                for season, values, day in [(TRAIN, outcomes, 1), (EVALUATION, [True], 2)]
                for outcome in values]

    monkeypatch.setattr(rouse_snapshot, 'load_training_rows', rows)
    run_id = 'f' * 32
    root = tmp_path / 'jobs'
    run_root = root / 'runs' / run_id
    run_root.mkdir(parents=True)
    operation = model_workflow.prepare_data_operation(source)
    before = source.read_bytes()
    operation.run(SimpleNamespace(run_id=run_id, root=run_root), operation.validate({}))
    result = model_workflow.prepared_data_result(root, lambda _: dict(
        run_id=run_id, state='succeeded', operation='prepare_data'), run_id)
    assert result['ready'] is False
    assert result['rouse'] == dict(ready=expected, n_train=len(outcomes), n_val=1)
    assert source.read_bytes() == before


def test_rouse_staged_evaluation_reports_probability_metrics(tmp_path):
    from src.forecast_runtime.app import _LAYOUTS

    run_id = 'c' * 32
    bundle = tmp_path / 'runs' / run_id / 'rouse'
    bundle.mkdir(parents=True)
    (bundle / 'model.json').write_text('{}', encoding='utf-8')
    report = {'protocol': 'nba-rouse-adapted-v1', 'train_season': '2025-2026',
              'evaluation_season': '2026-2027', 'standalone': {'metrics': {
                  'log_loss': 0.65, 'brier': 0.22, 'accuracy': 0.61, 'n': 174}},
              'coverage': {'2026-2027': {'valid_finals': 355}}}
    (bundle / 'evaluation.json').write_text(json.dumps(report), encoding='utf-8')
    def job(_):
        return dict(run_id=run_id, state='succeeded', operation='train_rouse')
    result = model_workflow.staged_training_result(tmp_path, job, _LAYOUTS, run_id)
    assert result['model'] == 'rouse'
    assert result['metrics'] == {'log_loss': 0.65, 'brier': 0.22, 'win_accuracy': 0.61,
                                 'n_samples': 174, 'coverage': 174 / 355}


def test_rouse_draft_needs_explicit_matching_training_run(tmp_path):
    operation = drafts.draft_operations(tmp_path, tmp_path / 'db.sqlite', lambda _: None, {})[drafts.GENERATE_DRAFT]
    with pytest.raises(ValueError, match='valid training run ID'):
        operation.validate({'model': 'Rouse'})
    params = operation.validate({'model': 'Rouse', 'run_id': 'b' * 32})
    with pytest.raises(ValueError, match='succeeded training run'):
        operation.run(SimpleNamespace(root=tmp_path, run_id='c' * 32), params)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('model', ['Rouse', 'Baseline'])
def test_draft_uses_legacy_features_only_for_legacy_model(monkeypatch, tmp_path, model):
    from src import database
    from src.forecast_runtime import provisional, upcoming
    from src.predictions import prediction_manager

    snapshot = tmp_path / 'snapshot.sqlite'
    snapshot.touch()
    monkeypatch.setattr(database, 'DB_PATH', str(snapshot))
    monkeypatch.setattr(upcoming, 'read_upcoming', lambda *_: {'games': [dict(
        game_id='one', tipoff_utc='2027-01-01T00:00:00Z', home_team='BOS', away_team='NYK',
    )]})
    legacy_calls = []
    monkeypatch.setattr(provisional, 'prepare_feature_sets', lambda *args: legacy_calls.append(args[0]) or {})

    def predict(ids, selected, *, save, db_path=None):
        assert db_path == (snapshot if selected == 'Rouse' else None)
        assert (ids, selected, save) == (['one'], model, False)
        return {'one': {'predicted_home_win_pct': 0.6}}

    monkeypatch.setattr(prediction_manager, 'make_pre_game_predictions', predict)
    draft = draft_child.main(dict(snapshot=str(snapshot), season='2026-2027', model=model,
                                  model_version='test', draft_id='c' * 32, bundles={}))
    assert legacy_calls == ([] if model == 'Rouse' else [['one']])
    assert draft['predictions'][0]['prediction'] == {'predicted_home_win_pct': 0.6}
    assert snapshot.read_bytes() == b''
