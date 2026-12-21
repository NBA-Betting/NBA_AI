from contextlib import closing
from datetime import datetime, timedelta, timezone
import sqlite3

import pytest

from src.predictions.team_ablation_inputs import (
    METRIC_NAMES,
    WINDOWS,
    load_team_metrics,
    team_windows,
)
from src.predictions.temporal_pilot import Game


@pytest.fixture
def db():
    with closing(sqlite3.connect(':memory:')) as connection:
        connection.executescript('''
            CREATE TABLE Games (game_id, home_team, away_team, season, status, season_type);
            CREATE TABLE GameStates (game_id, is_final_state, period, home_score, away_score);
            CREATE TABLE Teams (team_id, abbreviation);
            CREATE TABLE TeamBox (game_id, team_id, pts, fga, fgm, fg3m, fta, ftm, tov);
            CREATE TABLE PlayerBox (game_id, team_id, player_id, min, oreb, dreb,
                pts DEFAULT 0, fga DEFAULT 0, fta DEFAULT 0, tov DEFAULT 0,
                ast DEFAULT 0, stl DEFAULT 0, blk DEFAULT 0, pf DEFAULT 0);
            INSERT INTO Teams VALUES ('1', 'BOS'), ('2', 'NYK'), ('3', 'MIA');
        ''')
        yield connection


def add_game(db, gid='good', period=4):
    db.execute("INSERT INTO Games VALUES (?, 'BOS', 'NYK', 's', 3, 'Regular Season')", (gid,))
    db.execute('INSERT INTO GameStates VALUES (?, 1, ?, 101, 90)', (gid, period))
    db.execute('INSERT INTO GameStates VALUES (?, 0, 1, 20, 22)', (gid,))
    db.executemany('INSERT INTO TeamBox VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)', [
        (gid, '1', 101, 80, 37, 10, 20, 17, 13),
        (gid, '2', 90, 83, 35, 8, 16, 12, 11),
    ])
    length = 48 + 5 * (period - 4)
    db.executemany('INSERT INTO PlayerBox (game_id, team_id, player_id, min, oreb, dreb) VALUES (?, ?, ?, ?, ?, ?)', [
        (gid, '1', 11, 30, 6, 20), (gid, '1', 12, length - 30, 3, 11),
        (gid, '2', 21, length, 8, 28), (gid, '2', 22, None, 0, 0),
        *((gid, '1', 100 + index, length, 0, 0) for index in range(4)),
        *((gid, '2', 200 + index, length, 0, 0) for index in range(4)),
    ])


def test_paired_values_and_overtime(db):
    add_game(db)
    add_game(db, 'double_ot', period=6)
    assert METRIC_NAMES == ('ortg', 'drtg', 'net_rating', 'pace', 'efg', 'ts', 'tov_pct',
                            'orb_pct', 'drb_pct', 'ftr', 'opp_efg')
    assert load_team_metrics(db, ()) == load_team_metrics(db, ['other']) == {}
    metrics = load_team_metrics(db, ['s'])
    assert set(metrics) == {(gid, team) for gid in ('good', 'double_ot') for team in ('BOS', 'NYK')}
    poss = ((80 + .44 * 20 - 9 + 13) + (83 + .44 * 16 - 8 + 11)) / 2
    home = (10100 / poss, 9000 / poss, 1100 / poss, poss, 42 / 80, 101 / 177.6,
            13 / 101.8, 9 / 37, 31 / 39, .25, 39 / 83)
    away = (9000 / poss, 10100 / poss, -1100 / poss, poss, 39 / 83, 90 / 180.08,
            11 / 101.04, 8 / 39, 28 / 37, 16 / 83, 42 / 80)
    for team, expected in (('BOS', home), ('NYK', away)):
        assert metrics['good', team] == pytest.approx(expected)
        assert metrics['double_ot', team] == pytest.approx(
            (*expected[:3], poss * 48 / 58, *expected[4:])
        )


@pytest.mark.parametrize('invalid_sql', [
    "DELETE FROM TeamBox WHERE game_id = 'bad' AND team_id = '2'",
    "INSERT INTO TeamBox SELECT * FROM TeamBox WHERE game_id = 'bad' AND team_id = '1'",
    "UPDATE TeamBox SET team_id = '3' WHERE game_id = 'bad' AND team_id = '2'",
    "UPDATE TeamBox SET fga = NULL WHERE game_id = 'bad' AND team_id = '1'",
    "UPDATE TeamBox SET pts = 102 WHERE game_id = 'bad' AND team_id = '1'",
    "DELETE FROM PlayerBox WHERE game_id = 'bad' AND team_id = '2'",
    "INSERT INTO PlayerBox SELECT * FROM PlayerBox WHERE game_id = 'bad' AND player_id = 11",
    "UPDATE PlayerBox SET min = 0 WHERE game_id = 'bad' AND player_id = 21",
    "UPDATE PlayerBox SET pts = 1 WHERE game_id = 'bad' AND player_id = 22",
    "UPDATE PlayerBox SET min = min - 5 WHERE game_id = 'bad' AND player_id = 21",
    "UPDATE PlayerBox SET oreb = NULL WHERE game_id = 'bad' AND player_id = 11",
    "UPDATE PlayerBox SET oreb = 90 WHERE game_id = 'bad' AND player_id = 11",
    "UPDATE GameStates SET period = NULL WHERE game_id = 'bad' AND is_final_state = 1",
    "DELETE FROM GameStates WHERE game_id = 'bad' AND is_final_state = 1",
    "INSERT INTO GameStates SELECT * FROM GameStates WHERE game_id = 'bad' AND is_final_state = 1",
    "UPDATE Games SET status = 2 WHERE game_id = 'bad'",
    "UPDATE Games SET season_type = 'Playoffs' WHERE game_id = 'bad'",
])
def test_invalid_game_omits_both_teams(db, invalid_sql):
    add_game(db)
    add_game(db, 'bad')
    db.execute(invalid_sql)
    changes = db.total_changes
    assert set(load_team_metrics(db, ['s'])) == {('good', 'BOS'), ('good', 'NYK')}
    assert db.total_changes == changes


def test_window_warmup_cross_season_and_missing_released_box():
    tip = datetime(2025, 1, 1, tzinfo=timezone.utc)
    history = [Game(str(i), tip + timedelta(days=i), 'old' if i <= 6 else 's',
                    'BOS', 'NYK', 101, 90) for i in range(1, 14)]
    metrics = {(str(i), 'BOS'): tuple(float(i + j) for j in range(len(METRIC_NAMES)))
               for i in range(1, 15) if i != 8}
    assert WINDOWS == ('season', 'l5', 'l10', 'ewma')
    assert team_windows(history[:11], 'BOS', 's', metrics) is None
    first = team_windows(history[:12], 'BOS', 's', metrics)
    assert tuple(first) == WINDOWS
    assert first['season'] == first['l5']
    assert first['l10'][0] == pytest.approx(6.9)  # 2..12 except 8
    windows = team_windows(history, 'BOS', 's', metrics)
    for window, mean in zip(WINDOWS, (62 / 6, 11, 8, 10.474609375)):
        assert windows[window] == pytest.approx(tuple(mean + j for j in range(len(METRIC_NAMES))))
    assert team_windows(history, 'BOS', 'future', metrics) is None
    assert team_windows(history[6:], 'BOS', 's', metrics)['l10'] == windows['season']
