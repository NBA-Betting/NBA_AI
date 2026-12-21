import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta

import pytest

from src.predictions.rotation_ablation_inputs import (
    ROTATION_NAMES,
    injury_coverage,
    load_player_boxes,
    rotation_vector,
)
from src.predictions.temporal_pilot import Game


def test_rotation_uses_only_released_team_boxes_and_ranks_by_minutes():
    with closing(sqlite3.connect(':memory:')) as db:
        db.executescript('''
            CREATE TABLE Teams (team_id INTEGER, abbreviation TEXT);
            INSERT INTO Teams VALUES (1, 'BOS'), (2, 'NYK');
            CREATE TABLE Games (game_id TEXT, season TEXT, home_team TEXT, away_team TEXT);
            CREATE TABLE PlayerBox (game_id TEXT, team_id INTEGER, player_id INTEGER,
                min REAL, pts INTEGER, reb INTEGER, ast INTEGER, tov INTEGER,
                fga INTEGER, fgm INTEGER, fg3m INTEGER);
        ''')
        tip = datetime.fromisoformat('2026-01-07T00:30:00+00:00')
        history = [Game(str(i), tip + timedelta(days=i), 'fit', 'BOS', 'NYK', 100, 99)
                   for i in range(11)]
        db.executemany('INSERT INTO Games VALUES (?, ?, ?, ?)',
                       [(g.game_id, g.season, g.home, g.away) for g in history]
                       + [('target', 'fit', 'BOS', 'NYK'), ('other', 'eval', 'BOS', 'NYK')])
        for g in history + [Game('target', tip, 'fit', 'BOS', 'NYK', 100, 99)]:
            db.executemany('INSERT INTO PlayerBox VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                           [(g.game_id, 1, p, 25, 10, 2, 3, 1, 8, 4, 2) for p in range(1, 9)]
                           + [(g.game_id, 1, 9, 40 if g.game_id == '0' else 25, 50, 0, 0, 0, 30, 20, 10),
                              (g.game_id, 1, 10, 5, 40, 0, 0, 0, 20, 15, 10),
                              (g.game_id, 2, 12, 40, 40, 0, 0, 0, 20, 15, 10),
                              (g.game_id, 999, 11, 48, 40, 0, 0, 0, 20, 15, 10)])
        db.execute("INSERT INTO PlayerBox VALUES ('other', 1, 1, 25, 10, 2, 3, 1, 8, 4, 2)")
        before = db.total_changes
        boxes = load_player_boxes(db, ['fit'])
        assert ('other', 'BOS') not in boxes
        assert load_player_boxes(db, []) == {}
        assert tuple(ROTATION_NAMES) == ('top8_minutes_share', 'top8_points_per36',
                                         'top8_rebounds_per36', 'top8_assists_per36',
                                         'top8_turnovers_per36', 'top8_efg')
        expected = (200 / 230, 14.4, 2.88, 4.32, 1.44, .625)
        assert rotation_vector(history, 'BOS', boxes) == pytest.approx(expected)
        assert rotation_vector(history[-4:], 'BOS', boxes) is None
        assert db.total_changes == before
        db.execute("UPDATE PlayerBox SET pts = 800 WHERE game_id = 'target'")
        before = db.total_changes
        assert rotation_vector(history, 'BOS', load_player_boxes(db, ['fit'])) == pytest.approx(expected)
        assert db.total_changes == before
        db.execute("UPDATE PlayerBox SET min = 'bad' WHERE game_id = '10' AND player_id = 1")
        before = db.total_changes
        assert rotation_vector(history, 'BOS', load_player_boxes(db, ['fit'])) is None
        assert db.total_changes == before


def test_official_cutoff_coverage_requires_both_timestamps_and_eastern_date():
    with closing(sqlite3.connect(':memory:')) as db:
        db.executescript('''
            CREATE TABLE InjuryReportSubmissions (game_date TEXT, team TEXT,
                report_time_utc TEXT, fetched_at TEXT);
            CREATE TABLE InjuryReportHistory (game_date TEXT, team TEXT,
                report_time_utc TEXT, nba_player_id INTEGER, player_name TEXT);
            CREATE TABLE InjuryReports (game_date TEXT, team TEXT);
            INSERT INTO InjuryReports VALUES ('2026-10-24', 'LAL');
        ''')
        tip = datetime.fromisoformat('2026-10-25T02:00:00+00:00')
        cutoff = datetime.fromisoformat('2026-10-25T00:30:00+00:00')
        games = [Game('a', tip, 'fit', 'BOS', 'NYK', 100, 99),
                 Game('b', tip, 'fit', 'CHI', 'LAL', 100, 99),
                 Game('c', tip, 'eval', 'DEN', 'PHX', 100, 99)]
        cutoffs = {g.game_id: cutoff for g in games}
        ontime = '2026-10-25T00:30:00Z'
        early = '2026-10-24T19:00:00-05:00'
        late = '2026-10-25T00:31:00Z'
        db.executemany('INSERT INTO InjuryReportSubmissions VALUES (?, ?, ?, ?)', [
            ('2026-10-24', 'BOS', early, early), ('2026-10-24', 'BOS', ontime, ontime),
            ('2026-10-24', 'BOS', late, late), ('2026-10-24', 'NYK', early, ontime),
            ('2026-10-24', 'CHI', early, ontime), ('2026-10-24', 'LAL', early, late),
            ('2026-10-25', 'DEN', early, ontime), ('2026-10-24', 'DEN', 'bad', ontime),
            ('2026-10-24', 'DEN', early, '2026-10-25T00:15:00'),
            ('2026-10-24', 'PHX', late, ontime), ('2026-10-24', 'PHX', early, None),
        ])
        db.executemany('INSERT INTO InjuryReportHistory VALUES (?, ?, ?, ?, ?)', [
            ('2026-10-24', 'BOS', early, None, 'old'),
            ('2026-10-24', 'BOS', ontime, None, 'unresolved'),
            ('2026-10-24', 'BOS', ontime, 1, 'resolved'),
            ('2026-10-24', 'BOS', late, None, 'future'),
            ('2026-10-24', 'LAL', early, None, 'late-fetch'),
            ('2026-10-24', 'PHX', ontime, None, 'orphan'),
        ])
        before = db.total_changes
        result = injury_coverage(db, games, cutoffs)
        assert json.loads(json.dumps(result)) == {
            'submissions_available': True, 'history_available': True,
            'as_of_roster_verified': False, 'injuries_modeled': False,
            'by_season': {
                'fit': {'total_games': 2, 'both_teams': 1, 'one_team': 1,
                        'neither_team': 0, 'selected_history_rows': 2, 'unresolved_ids': 1},
                'eval': {'total_games': 1, 'both_teams': 0, 'one_team': 0,
                         'neither_team': 1, 'selected_history_rows': 0, 'unresolved_ids': 0},
            },
        }
        assert db.total_changes == before
        with pytest.raises(ValueError, match='timezone-aware cutoff required for a'):
            injury_coverage(db, games, {**cutoffs, 'a': cutoff.replace(tzinfo=None)})
        db.execute('DROP TABLE InjuryReportSubmissions')
        assert injury_coverage(db, games[:1], cutoffs) == {
            'submissions_available': False, 'history_available': True,
            'as_of_roster_verified': False, 'injuries_modeled': False,
            'by_season': {'fit': {'total_games': 1, 'both_teams': 0, 'one_team': 0,
                                  'neither_team': 1, 'selected_history_rows': None,
                                  'unresolved_ids': None}},
        }
