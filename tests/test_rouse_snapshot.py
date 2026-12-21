from datetime import date, datetime, timedelta, timezone
from math import isfinite
import sqlite3

import pytest

SEASONS = ('2025-2026', '2026-2027')
DAY = date(2026, 11, 20)
TIP = datetime(2026, 11, 20, 20, tzinfo=timezone.utc)
EVENTS = 'pts reb ast stl blk tov pf oreb dreb fga fgm fg3a fg3m fta ftm plus_minus'.split()


@pytest.fixture
def db():
    connection = sqlite3.connect(':memory:')
    connection.executescript('''
        CREATE TABLE Teams (team_id TEXT, abbreviation TEXT);
        INSERT INTO Teams VALUES ('1','H'), ('2','A'), ('3','X'), ('4','Y');
        CREATE TABLE Games (game_id TEXT, date_time_utc TEXT, home_team TEXT, away_team TEXT,
                            status INTEGER, season TEXT, season_type TEXT, boxscore_data_finalized INTEGER);
        CREATE TABLE GameStates (game_id TEXT, home TEXT, away TEXT, period INTEGER,
                                 home_score INTEGER, away_score INTEGER, is_final_state INTEGER);
        CREATE TABLE TeamBox (game_id TEXT, team_id TEXT, pts INTEGER, pts_allowed INTEGER,
                              fga INTEGER, fgm INTEGER, fg3a INTEGER, fg3m INTEGER, fta INTEGER, ftm INTEGER);
    ''')
    connection.execute('CREATE TABLE PlayerBox (game_id TEXT, team_id TEXT, player_id INTEGER, position TEXT, min REAL, '
                       + ', '.join(f'{field} INTEGER' for field in EVENTS) + ')')
    yield connection
    connection.close()


def insert(db, gid, tip, home='H', away='A', *, final=True, period=4, season=SEASONS[1],
           season_type='Regular Season'):
    db.execute('INSERT INTO Games VALUES (?,?,?,?,?,?,?,?)',
               (gid, tip.isoformat(), home, away, 3 if final else 1, season, season_type, int(final)))
    if not final:
        return
    db.execute('INSERT INTO GameStates VALUES (?,?,?,?,?,?,1)', (gid, home, away, period, 10, 5))
    for team, pts, allowed in ((home, 10, 5), (away, 5, 10)):
        tid = 'HAXY'.index(team) + 1
        db.execute('INSERT INTO TeamBox VALUES (?,?,?,?,?,?,?,?,?,?)', (gid, tid, pts, allowed, 5, 0, 0, 0, pts, pts))
        for i, position in enumerate(('C', 'F', 'F', 'G', 'G', '')):
            events = dict.fromkeys(EVENTS, 0)
            if i < 5:
                events.update(pts=pts // 5, fga=1, fta=pts // 5, ftm=pts // 5)
            db.execute('INSERT INTO PlayerBox VALUES (' + ','.join('?' for _ in range(5 + len(EVENTS))) + ')',
                       (gid, tid, tid * 10 + i, position, 48 + (period - 4) * 5 if i < 5 else None, *events.values()))


def history(db, *, include_tenth=True):
    for n in range(10 if include_tenth else 9):
        insert(db, str(n), TIP - timedelta(days=10-n), period=5 if n == 0 else 4)


def test_final_and_scheduled_share_identical_pre_game_vector(db):
    from src.predictions.rouse_snapshot import load_training_rows, score_features_for_day

    history(db)
    insert(db, 'target', TIP, final=False)
    cutoff, (fixture,) = score_features_for_day(db, day=DAY)
    assert cutoff == TIP - timedelta(hours=1)
    assert (fixture.game_id, fixture.tip, fixture.home, fixture.away) == ('target', TIP, 'H', 'A')
    assert len(fixture.features) == 15 and all(type(x) is float and isfinite(x) for x in fixture.features)
    assert fixture.features[:4] == pytest.approx((1, 0, 0, 1))
    assert load_training_rows(db, SEASONS) == []
    db.execute("DELETE FROM Games WHERE game_id='target'")
    insert(db, 'target', TIP)
    db.execute("UPDATE PlayerBox SET pts=NULL WHERE game_id='target'")
    (row,) = load_training_rows(db, SEASONS)
    assert (row.game.game_id, row.game.tip, row.game.home_win, row.features) == ('target', TIP, 1, fixture.features)


@pytest.mark.parametrize('earlier_by, ready', [(0, False), (1, True)])
def test_common_cutoff_and_strict_release_boundary(db, earlier_by, ready):
    from src.predictions.rouse_snapshot import score_features_for_day

    history(db, include_tenth=False)
    opening = TIP.replace(hour=10)
    insert(db, 'early', opening, 'X', 'Y', final=False)
    insert(db, 'boundary', opening - timedelta(hours=9, seconds=earlier_by))
    insert(db, 'same-date', opening - timedelta(hours=1), 'H', 'X')
    insert(db, 'late', TIP, final=False)
    cutoff, fixtures = score_features_for_day(db, day=DAY)
    assert cutoff == opening - timedelta(hours=2)  # same-date final belongs to the slate too
    assert [(f.game_id, f.features) for f in fixtures] == [('early', None), ('late', None)]
    # When the same-date game starts after the opener, it still contributes no history.
    db.execute("UPDATE Games SET date_time_utc=? WHERE game_id='same-date'", ((opening + timedelta(hours=1)).isoformat(),))
    cutoff, fixtures = score_features_for_day(db, day=DAY)
    assert cutoff == opening - timedelta(hours=1)
    assert [f.game_id for f in fixtures] == ['early', 'late']
    assert fixtures[0].features is None
    assert (fixtures[1].features is not None) is ready


@pytest.mark.parametrize('damage', [
    "UPDATE TeamBox SET fgm=1 WHERE game_id='9' AND team_id='2'",
    "UPDATE TeamBox SET pts_allowed=3 WHERE game_id='9' AND team_id='1'",
    "UPDATE PlayerBox SET pf=1 WHERE game_id='9' AND player_id=25",
    "UPDATE PlayerBox SET position=NULL WHERE game_id='9' AND player_id=25",
    "UPDATE PlayerBox SET position='' WHERE game_id='9' AND player_id=20",
    "UPDATE PlayerBox SET team_id='3' WHERE game_id='9' AND player_id=25",
    "DELETE FROM PlayerBox WHERE game_id='9' AND player_id=20",
    "UPDATE PlayerBox SET min=48 WHERE game_id='0' AND team_id='2' AND min IS NOT NULL",
    "DELETE FROM GameStates WHERE game_id='9'",
    "UPDATE Games SET season='2025-2026' WHERE game_id='9'",
])
def test_rejects_history_without_replacing_or_zero_filling(db, damage):
    from src.predictions.rouse_snapshot import score_features_for_day

    history(db)
    db.execute(damage)
    insert(db, 'target', TIP, final=False)
    changes = db.total_changes
    cutoff, (fixture,) = score_features_for_day(db, day=DAY)
    assert (cutoff, fixture.game_id, fixture.features) == (TIP - timedelta(hours=1), 'target', None)
    assert db.total_changes == changes


def test_nonregular_finals_are_not_history(db):
    from src.predictions.rouse_snapshot import score_features_for_day

    history(db, include_tenth=False)
    insert(db, 'cup', TIP - timedelta(days=1), season_type='NBA Cup Final')
    insert(db, 'target', TIP, final=False)
    assert score_features_for_day(db, day=DAY)[1][0].features is None
