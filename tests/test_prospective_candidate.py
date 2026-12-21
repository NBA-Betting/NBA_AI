from contextlib import closing
from datetime import date
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import pytest

from src.predictions import prospective_candidate as candidate
from src.predictions import team_player_mvp as historical
from tests.test_team_player_mvp import snapshot


@pytest.fixture
def copies():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        db = root / 'snapshot.sqlite'
        snapshot(db)
        yield db, root / 'model.json', root / 'slate.json'


def test_frozen_cli_model_matches_historical_fit_and_is_not_overwritten(copies, capsys):
    db, model, _ = copies
    before = db.read_bytes()
    args = ['freeze', '--db', str(db), '--out', str(model)]
    assert candidate.main(args) == 0
    assert capsys.readouterr() == ('', '')
    doc = json.loads(model.read_text(encoding='utf-8'))
    with closing(sqlite3.connect(db)) as conn:
        games, _ = historical.load_games(conn, historical.SEASONS)
        rows = historical.build_cohort(games, historical.load_team_metrics(conn, historical.SEASONS),
                                       historical.load_player_boxes(conn, historical.SEASONS))
    train, test = ([row for row in rows if row.base.game.season == season] for season in historical.SEASONS)

    def columns(row):
        return row.team_features + row.players.diff

    assert doc['train_game_ids'] == [row.base.game.game_id for row in train]
    assert doc['feature_order'][-7:] == [f'player_diff_{name}' for name in historical.PLAYER_FEATURES]
    frozen = candidate.load_model(model)
    assert [frozen.predict(columns(row)) for row in test] == pytest.approx(
        historical._fit_l1(train, test, columns), abs=1e-14)
    sealed = model.read_bytes()
    assert candidate.main(args) == 2
    assert capsys.readouterr() == ('', 'Prospective candidate: output already exists.\n')
    assert model.read_bytes() == sealed
    assert db.read_bytes() == before
    assert set(db.parent.iterdir()) == {db, model}


def add_slate(db):
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DELETE FROM Games WHERE season = '2026-2027' AND game_id NOT IN "
                     "('2026-0','2026-1','2026-2','2026-3','2026-4')")
        conn.execute("UPDATE Games SET date_time_utc = '2026-11-06T04:30:00Z' WHERE game_id = '2026-4'")
        conn.executemany("INSERT INTO Games VALUES (?, ?, '2026-2027', ?, ?, 1, 'Regular Season')", [
            ('early', '2026-11-06T08:00:00-05:00', 'C', 'D'),
            ('late', '2026-11-07T00:00:00Z', 'A', 'B'),
        ])


def test_earliest_unscored_target_controls_whole_slate_and_boxes_are_not_used(copies, capsys):
    db, model, output = copies
    add_slate(db)
    assert candidate.main(['freeze', '--db', str(db), '--out', str(model)]) == 0
    args = ['score', '--db', str(db), '--model', str(model), '--date', '2026-11-06', '--out', str(output)]
    before = db.read_bytes()
    assert candidate.main(args) == 0
    assert capsys.readouterr() == ('', '')
    assert db.read_bytes() == before
    report = json.loads(output.read_text(encoding='utf-8'))
    assert report == {
        'schema': 'nba-mvp-snapshot-score-v1', 'provenance': 'supplied_snapshot_only',
        'date_et': '2026-11-06', 'cutoff_utc': '2026-11-06T12:00:00+00:00',
        'targets': [
            {'game_id': 'early', 'tip_utc': '2026-11-06T13:00:00+00:00', 'home': 'C', 'away': 'D', 'p_home': None},
            {'game_id': 'late', 'tip_utc': '2026-11-07T00:00:00+00:00', 'home': 'A', 'away': 'B', 'p_home': None},
        ],
    }
    # Exactly eight hours from the common cutoff, on the preceding Eastern date.
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE Games SET date_time_utc = '2026-11-06T04:00:00Z' WHERE game_id = '2026-4'")
    expected = candidate.score_snapshot(db, candidate.load_model(model), date(2026, 11, 6))
    assert expected['targets'][0]['p_home'] is None
    assert 0 <= expected['targets'][1]['p_home'] <= 1
    # The scheduled rows carry IDs and tips only; even stray target finals and boxes cannot change a prediction.
    with closing(sqlite3.connect(db)) as conn, conn:
        for table in ('GameStates', 'TeamBox', 'PlayerBox'):
            conn.execute(f"UPDATE {table} SET game_id = 'late' WHERE game_id = '2026-5'")
    assert candidate.score_snapshot(db, candidate.load_model(model), date(2026, 11, 6)) == expected
    sealed = output.read_bytes()
    assert candidate.main(args) == 2
    assert capsys.readouterr() == ('', 'Prospective candidate: output already exists.\n')
    assert output.read_bytes() == sealed


@pytest.mark.parametrize(('column', 'value', 'message'), [
    ('date_time_utc', '2026-11-06T14:00:00', 'fixture tip must be timezone-aware'),
    ('status', 3, 'target date contains a non-scheduled regular-season fixture'),
])
def test_rejects_incomplete_slate(copies, capsys, column, value, message):
    db, model, output = copies
    add_slate(db)
    assert candidate.main(['freeze', '--db', str(db), '--out', str(model)]) == 0
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(f"UPDATE Games SET {column} = ? WHERE game_id = 'early'", (value,))
    before = db.read_bytes()
    assert candidate.main(['score', '--db', str(db), '--model', str(model), '--date', '2026-11-06',
                           '--out', str(output)]) == 2
    assert capsys.readouterr() == ('', f'Prospective candidate: {message}.\n')
    assert not output.exists()
    assert db.read_bytes() == before


@pytest.mark.parametrize('field', ['feature_order', 'scale', 'coefficients', 'train_game_ids', 'train_last_tip_utc'])
def test_load_rejects_invalid_frozen_models(copies, field):
    db, model, _ = copies
    assert candidate.main(['freeze', '--db', str(db), '--out', str(model)]) == 0
    doc = json.loads(model.read_text(encoding='utf-8'))
    doc[field] = {
        'feature_order': doc['feature_order'][::-1],
        'scale': [0] * len(doc['scale']),
        'coefficients': [True] * len(doc['coefficients']),
        'train_game_ids': ['duplicate', 'duplicate'],
        'train_last_tip_utc': '2025-01-01T00:00:00',
    }[field]
    model.write_text(json.dumps(doc), encoding='utf-8')
    with pytest.raises(ValueError):
        candidate.load_model(model)
