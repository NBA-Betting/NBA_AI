"""Public cohort and feature contracts for the offline v2 pilot."""

from contextlib import closing
from datetime import datetime
import json
import sqlite3
import subprocess
import sys

from src.predictions.temporal_pilot import Game, released_slates, replay


def game(game_id, tip, home, away, hs, aws):
    return Game(game_id, datetime.fromisoformat(tip), '2025-2026', home, away, hs, aws)


def test_replay_uses_only_released_previous_eastern_dates():
    history = [game(str(day), f'2025-10-{day:02}T20:00:00+00:00', 'A', 'B', 110, 100)
               for day in range(1, 6)]
    morning = game('morning', '2025-10-06T14:00:00+00:00', 'A', 'B', 180, 70)
    # UTC midnight here is still on the same Eastern day as `morning`.
    evening = game('evening', '2025-10-07T02:00:00+00:00', 'A', 'B', 90, 110)
    # Much too recent for the next day's early cutoff, even across a date change.
    late = game('late', '2025-10-07T03:30:00+00:00', 'A', 'B', 200, 70)
    next_day = game('next', '2025-10-07T11:00:00+00:00', 'A', 'B', 100, 102)
    rows = {row.game.game_id: row for row in replay([*history, morning, late, evening, next_day])}
    assert set(rows) == {'morning', 'evening', 'late', 'next'}
    assert rows['morning'].features == rows['evening'].features == rows['late'].features
    assert rows['morning'].features[1] == 20.0  # home mean margin minus away mean margin
    without_late = {row.game.game_id: row for row in replay([*history, morning, evening, next_day])}
    assert rows['next'].features == without_late['next'].features
    assert rows['next'].features != rows['morning'].features
    assert rows['morning'].game.home_win == 1
    assert rows['evening'].game.home_win == 0


def test_shared_release_includes_boundary_but_not_the_next_second():
    ready = game('ready', '2025-11-08T23:00:00+00:00', 'A', 'B', 105, 100)
    late = game('late', '2025-11-08T23:00:01+00:00', 'C', 'D', 101, 99)
    first = game('first', '2025-11-09T08:00:00+00:00', 'A', 'B', 122, 112)
    second = game('second', '2025-11-09T20:00:00+00:00', 'C', 'D', 98, 102)
    _, (cutoff, slate, released) = list(released_slates([second, ready, first, late]))
    assert cutoff.isoformat() == '2025-11-09T07:00:00+00:00'
    assert slate == [first, second]
    assert released == [ready]


def fixture(path, *, overlap=False):
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript('''
            CREATE TABLE Games (game_id TEXT PRIMARY KEY, date_time_utc TEXT, season TEXT,
                season_type TEXT, status INTEGER, home_team TEXT, away_team TEXT);
            CREATE TABLE GameStates (game_id TEXT, is_final_state INTEGER, home_score INTEGER, away_score INTEGER);
        ''')
        for year, season, length in ((2025, '2025-2026', 12), (2026, '2026-2027', 3)):
            for index in range(1, length + 1):
                gid = f'{year}-{index}'
                actual_year = 2025 if overlap else year
                db.execute("INSERT INTO Games VALUES (?, ?, ?, 'Regular Season', 3, 'A', 'B')",
                           (gid, f'{actual_year}-10-{index:02}T20:00:00Z', season))
                db.execute('INSERT INTO GameStates VALUES(?, 1, ?, 105)', (gid, 109 if index % 2 else 99))
        for gid, status in [('missing', 3), ('duplicate', 3), ('tied', 3), ('scheduled', 1)]:
            db.execute("INSERT INTO Games VALUES (?, '2026-10-20T20:00:00Z', '2026-2027', 'Regular Season', ?, 'A', 'B')", (gid, status))
        db.executemany('INSERT INTO GameStates VALUES (?, 1, ?, ?)',
                       [('duplicate', 109, 100), ('duplicate', 109, 100), ('tied', 99, 99)])


def run(path):
    return subprocess.run([sys.executable, '-B', '-m', 'src.predictions.temporal_pilot', '--db', str(path)],
                          capture_output=True, text=True, timeout=15)


def test_cli_scores_one_cohort_and_leaves_database_unchanged(tmp_path):
    path = tmp_path / 'games.sqlite'
    fixture(path)
    before = path.read_bytes()
    result = run(path)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ''
    report = json.loads(result.stdout)
    assert report['coverage']['2025-2026'] == {
        'completed': 12, 'scheduled': 0, 'missing_final': 0, 'duplicate_final': 0,
        'invalid_final': 0, 'valid_finals': 12, 'insufficient_history': 5, 'scored': 7,
    }
    assert report['coverage']['2026-2027'] == {
        'completed': 6, 'scheduled': 1, 'missing_final': 1, 'duplicate_final': 1,
        'invalid_final': 1, 'valid_finals': 3, 'insufficient_history': 0, 'scored': 3,
    }
    assert report['training']['last_day'] < report['evaluation']['first_day']
    assert set(report['metrics']) == {'home_rate', 'legacy_score', 'elo', 'logistic_elo', 'logistic_full'}
    assert all(metric['n'] == 3 for metric in report['metrics'].values())
    assert sum(item['n'] for item in report['metrics']['logistic_full']['reliability']) == 3
    assert run(path).stdout == result.stdout
    assert list(tmp_path.iterdir()) == [path] and path.read_bytes() == before


def test_cli_declines_overlapping_partitions_without_artifacts(tmp_path):
    path = tmp_path / 'games.sqlite'
    fixture(path, overlap=True)
    before = path.read_bytes()
    result = run(path)
    assert (result.returncode, result.stdout, result.stderr) == (
        2, '', 'Temporal pilot: training dates must precede all evaluation dates.\n',
    )
    assert list(tmp_path.iterdir()) == [path] and path.read_bytes() == before
