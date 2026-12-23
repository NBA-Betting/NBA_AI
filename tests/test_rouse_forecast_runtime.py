from contextlib import closing
from pathlib import Path
import runpy
import sqlite3
import sys

import pytest

from src.forecast_runtime import app, training


def test_rouse_training_is_an_explicit_private_operation():
    operation = training.training_operations()['train_rouse']
    assert operation.validate({}) == {}
    with pytest.raises(ValueError):
        operation.validate({'cutoff_date': '2026-03-31'})
    row = next(row for row in training.training_catalog() if row['id'] == 'train_rouse')
    assert row['label'] == 'Rouse Adapted (experimental)'
    assert row['fields'] == []
    assert app._LAYOUTS['train_rouse'].model == 'rouse'


def test_rouse_training_child_receives_private_database(tmp_path, monkeypatch):
    from src import database

    source = tmp_path / 'active.sqlite'
    with sqlite3.connect(source) as conn:
        conn.execute('CREATE TABLE fixture (n INTEGER)')
        conn.execute('INSERT INTO fixture VALUES (1)')
    monkeypatch.setattr(database, 'DB_PATH', str(source))
    monkeypatch.setattr(database, 'get_db', database.get_db)
    monkeypatch.setattr(sys, 'argv', sys.argv[:])
    before = source.read_bytes()
    model = tmp_path / 'run' / 'rouse' / 'model.json'
    paths = []

    def run_path(script, *, run_name):
        assert run_name == '__main__'
        args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
        assert args['--out'] == str(model)
        private = Path(args['--db'])
        paths.append(private)
        assert private.is_file() and private != source
        with closing(sqlite3.connect(private)) as db:
            assert db.execute('SELECT n FROM fixture').fetchall() == [(1,)]
        print('{"test_report": true}')

    monkeypatch.setattr(runpy, 'run_path', run_path)
    training._run_cli(str(training._PROJECT_ROOT / 'src/predictions/rouse_model.py'), '--out', str(model))
    assert paths and not paths[0].exists()
    assert model.with_name('evaluation.json').read_text(encoding='utf-8').strip() == '{"test_report": true}'
    assert source.read_bytes() == before
