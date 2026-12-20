import runpy
import shutil
import sqlite3
import subprocess
from contextlib import closing
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from src.forecast_jobs.service import ForecastJobService, InvalidJob
from src.forecast_runtime import training


LAYOUT = {
    'train_ridge': ('linear/model.joblib', 'linear/scaler.json', 'linear/metadata.json'),
    'train_xgboost': ('tree/home_model.json', 'tree/away_model.json', 'tree/scaler.json', 'tree/metadata.json'),
    'train_mlp': ('mlp/model.pth', 'mlp/metadata.json'),
    'train_phase3': ('model/best.pt', 'model/config.yaml', 'cache/game_features.pt',
                     'cache/season_index.pt', 'cache/gamestates_cache.pt', 'cache/team_mapping.json',
                     'cache/player_mapping.json', 'cache/player_experience.json', 'cache/projected_rosters.json'),
}


@pytest.fixture(autouse=True)
def local_environment(monkeypatch):
    monkeypatch.setattr(training, 'find_spec', lambda name: object())
    monkeypatch.setattr(training, '_cuda_available', lambda: True)


def test_catalog_fields_and_defaults(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('catalog launched a process')

    monkeypatch.setattr(subprocess, 'run', unexpected)
    catalog = training.training_catalog()
    assert [row['id'] for row in catalog] == list(LAYOUT) == list(training.training_operations())
    legacy = [('cutoff_date', 'date', '2026-03-31'), ('val_season', 'text', '2025-2026')]
    fields = [legacy, legacy + [('xgb_trials', 'integer', 50)],
              legacy + [('epochs', 'integer', 200), ('patience', 'integer', 25)],
              [('epochs', 'integer', 100), ('device', 'select', 'cuda')]]
    for row, expected in zip(catalog, fields, strict=True):
        assert set(row) == {'id', 'label', 'kind', 'enabled', 'unavailable_reason', 'fields'}
        assert row['label'] and row['kind'] == 'train' and row['enabled'] is True
        assert row['unavailable_reason'] is None
        assert [(f['name'], f['type'], f['default']) for f in row['fields']] == expected
        for field in row['fields']:
            assert set(field) == {'name', 'label', 'type', 'default', 'required', 'min', 'max', 'options'}
            if field['type'] == 'integer':
                assert field['min'] == 1 <= field['default'] <= field['max']
    assert catalog[-1]['fields'][-1]['options'] == ['cuda']


@pytest.mark.parametrize('operation,params', [
    ('train_ridge', {'epochs': 1}), ('train_ridge', {'model': 'mlp'}),
    ('train_ridge', {'command': 'train'}), ('train_ridge', {'output_dir': 'models'}),
    ('train_ridge', {'cutoff_date': '2026-02-29'}), ('train_ridge', {'cutoff_date': '20260331'}),
    ('train_ridge', {'cutoff_date': None}), ('train_ridge', {'val_season': '2025-2027'}),
    ('train_ridge', {'val_season': '--dry-run'}), ('train_ridge', {'val_season': 2025}),
    ('train_mlp', {'epochs': True}), ('train_mlp', {'epochs': '1'}),
    ('train_mlp', {'epochs': 1.0}), ('train_mlp', {'patience': 0}),
    ('train_mlp', {'patience': -1}), ('train_mlp', {'patience': 1001}),
    ('train_xgboost', {'xgb_trials': 501}), ('train_xgboost', {'patience': 1}),
    ('train_phase3', {'config': 'phase5.yaml'}), ('train_phase3', {'cache_dir': 'data'}),
    ('train_phase3', {'device': 'cpu'}), ('train_phase3', {'device': 'cuda:0'}),
    ('train_phase3', {'patience': 1}), ('train_phase3', {'epochs': 1001}),
    ('train_phase5', {}),
])
def test_rejected_params_are_not_enqueued(tmp_path, monkeypatch, capsys, operation, params):
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: pytest.fail('invalid job launched process'))
    worker = ForecastJobService(tmp_path, training.training_operations())
    worker.start()
    try:
        with pytest.raises(InvalidJob):
            worker.submit(operation, params)
        assert worker.list_jobs() == []
        assert list((tmp_path / 'runs').iterdir()) == []
        assert capsys.readouterr() == ('', '')
    finally:
        worker.close()


def context(root):
    logs, progress = [], []
    return SimpleNamespace(root=root, log=logs.append, progress=progress.append), logs, progress


@pytest.mark.parametrize('model,params,overrides', [
    ('ridge', {}, []), ('xgboost', {'xgb_trials': 500}, ['--xgb-trials', '500']),
    ('mlp', {'epochs': 1, 'patience': 1000}, ['--epochs', '1', '--patience', '1000']),
    ('phase3', {'epochs': 4}, ['--epochs', '4', '--device', 'cuda']),
])
def test_fixed_cli_and_staged_artifacts(tmp_path, monkeypatch, capsys, model, params, overrides):
    operation_id = f'train_{model}'
    job, logs, percent = context(tmp_path)
    project = Path(__file__).resolve().parents[1]
    if model == 'phase3':
        cli = [str(project / 'scripts/train_phase2.py'), '--config', str(project / 'configs/transformer/phase3.yaml'),
               '--output-dir', str(tmp_path / 'model'), '--cache-dir', str(tmp_path / 'cache'), *overrides]
    else:
        cli = [str(project / 'scripts/train_legacy_models.py'), '--models', model, '--output-dir', str(tmp_path),
               '--cutoff-date', '2026-03-31', '--val-season', '2025-2026', *overrides]

    def run(argv, **kwargs):
        assert argv[:4] == [sys.executable, '-I', '-B', '-c']
        assert argv[5:] == [str(project), *cli]
        assert kwargs == dict(cwd=project, shell=False, check=False, stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for name in LAYOUT[operation_id]:
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'staged')
        return subprocess.CompletedProcess(argv, 0, 'private stdout', 'private stderr')

    monkeypatch.setattr(subprocess, 'run', run)
    op = training.training_operations()[operation_id]
    assert op.run(job, op.validate(params)) is None
    assert logs == ['Running staged training.', 'Training artifacts staged for manual activation.']
    assert percent == [10, 95]
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob('*') if p.is_file()) == sorted(LAYOUT[operation_id])
    assert capsys.readouterr() == ('', '')


@pytest.mark.parametrize('failure,message', [
    ('launch', 'Training process could not start.'), ('exit', 'Training process failed (exit 7).'),
    ('empty', 'Training finished without a complete staged bundle.'),
    ('interrupted', 'Training was interrupted.'),
    ('unavailable', 'Phase 3 requires a CUDA GPU.'),
])
def test_failures_are_public_and_never_report_success(tmp_path, monkeypatch, capsys, failure, message):
    job, logs, percent = context(tmp_path)
    if failure == 'unavailable':
        monkeypatch.setattr(training, '_cuda_available', lambda: False)
        row = training.training_catalog()[-1]
        assert row['enabled'] is False and row['unavailable_reason'] == message

    def run(argv, **kwargs):
        assert failure != 'unavailable'
        if failure == 'launch':
            raise OSError('private path')
        if failure == 'interrupted':
            path = tmp_path / 'model' / 'interrupted.pt'
            path.parent.mkdir()
            path.touch()
        return subprocess.CompletedProcess(argv, 7 if failure == 'exit' else 0, 'secret', 'private')

    monkeypatch.setattr(subprocess, 'run', run)
    op = training.training_operations()['train_phase3']
    with pytest.raises(RuntimeError) as error:
        op.run(job, op.validate({}))
    assert str(error.value) == message
    assert logs == ([message] if failure == 'unavailable' else ['Running staged training.', message])
    assert percent == ([] if failure == 'unavailable' else [10])
    assert capsys.readouterr() == ('', '')


@pytest.fixture
def wal_source(tmp_path):
    source = tmp_path / 'shared'
    source.mkdir()
    path = source / 'source.sqlite'
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute('PRAGMA journal_mode=WAL').fetchone() == ('wal',)
        db.execute('CREATE TABLE games (id INTEGER)')
        db.execute('INSERT INTO games VALUES (1)')
    assert list(source.iterdir()) == [path]
    return path


def fake_child(monkeypatch, source, script):
    import src

    database = ModuleType('src.database')
    database.DB_PATH = str(source)
    monkeypatch.setitem(sys.modules, 'src.database', database)
    # The child entry point uses `from src import database`, which can reuse a
    # package attribute populated by another test before this fake child runs.
    monkeypatch.setattr(src, 'database', database, raising=False)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(sys, 'argv', list(sys.argv))
    monkeypatch.setattr(runpy, 'run_path', lambda *args, **kwargs: script(database, *args, **kwargs))

    def run(argv, **kwargs):
        sys.argv = ['-c', *argv[5:]]
        try:
            exec(argv[4], {})
        except SystemExit as exc:
            return subprocess.CompletedProcess(argv, exc.code)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, 'run', run)


@pytest.mark.parametrize('model', ['train_ridge', 'train_phase3'])
def test_child_reads_clean_wal_without_touching_source(tmp_path, monkeypatch, wal_source, model):
    before = wal_source.read_bytes()
    job, _, _ = context(tmp_path)
    copies = []
    real_copy = shutil.copyfileobj

    def copy(source, target, *args, **kwargs):
        copies.append(Path(target.name))
        return real_copy(source, target, *args, **kwargs)

    def script(database, path, *, run_name):
        assert path.endswith('train_legacy_models.py' if model == 'train_ridge' else 'train_phase2.py')
        assert run_name == '__main__'
        for db_path in (None, str(wal_source)):
            with database.get_db(db_path) as connection:
                assert connection.execute('SELECT id FROM games').fetchall() == [(1,)]
                assert list(wal_source.parent.iterdir()) == [wal_source]
                assert wal_source.read_bytes() == before
                with pytest.raises(sqlite3.OperationalError, match='readonly'):
                    connection.execute('DELETE FROM games')
        for name in LAYOUT[model]:
            file = tmp_path / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b'staged')

    fake_child(monkeypatch, wal_source, script)
    monkeypatch.setattr(shutil, 'copyfileobj', copy)
    op = training.training_operations()[model]
    op.run(job, op.validate({}))
    assert wal_source.read_bytes() == before
    assert list(wal_source.parent.iterdir()) == [wal_source]
    assert len(copies) == 1 and not copies[0].parent.exists()


def test_child_rejects_pending_wal_without_fallback(tmp_path, monkeypatch, wal_source):
    with closing(sqlite3.connect(wal_source)) as writer:
        writer.execute('INSERT INTO games VALUES (2)')
        writer.commit()
        assert wal_source.with_name(wal_source.name + '-wal').stat().st_size > 0
        before = {p.name: p.read_bytes() for p in wal_source.parent.iterdir()}
        assert_source_rejected(tmp_path, monkeypatch, wal_source)
        assert {p.name: p.read_bytes() for p in wal_source.parent.iterdir()} == before


def test_child_rejects_source_changed_during_copy(tmp_path, monkeypatch, wal_source):
    real_copy = shutil.copyfileobj
    copies = []

    def copy(source, target, *args, **kwargs):
        real_copy(source, target, *args, **kwargs)
        copies.append(Path(target.name))
        with closing(sqlite3.connect(wal_source)) as writer, writer:
            writer.execute('INSERT INTO games VALUES (2)')

    monkeypatch.setattr(shutil, 'copyfileobj', copy)
    assert_source_rejected(tmp_path, monkeypatch, wal_source)
    assert len(copies) == 1 and not copies[0].parent.exists()
    assert list(wal_source.parent.iterdir()) == [wal_source]


def assert_source_rejected(tmp_path, monkeypatch, source):
    def unexpected(*args, **kwargs):
        pytest.fail('unsafe source must be rejected before invoking the trainer')

    fake_child(monkeypatch, source, unexpected)
    job, logs, percent = context(tmp_path)
    op = training.training_operations()['train_ridge']
    message = 'Training source is busy or cannot be snapshotted safely.'
    with pytest.raises(RuntimeError) as error:
        op.run(job, op.validate({}))
    assert str(error.value) == message
    assert logs == ['Running staged training.', message]
    assert percent == [10]


def test_missing_dependency_disables_only_affected_model(monkeypatch):
    monkeypatch.setattr(training, 'find_spec', lambda name: None if name == 'optuna' else object())
    catalog = training.training_catalog()
    assert [row['enabled'] for row in catalog] == [True, False, True, True]
    assert catalog[1]['unavailable_reason'] == 'Training dependency is missing: optuna.'
