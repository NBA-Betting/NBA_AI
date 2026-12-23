from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import pytest

from src.predictions import team_player_mvp as mvp
from src.predictions.team_ablation_inputs import METRIC_NAMES
from src.predictions.temporal_pilot import Game


SEASONS = ('2025-2026', '2026-2027')


def inputs(year=2025, count=13):
    start = datetime(year, 11, 1, 23, tzinfo=timezone.utc)
    games, team_boxes, players = [], {}, {}
    for i in range(count):
        gid = f'{year}-{i}'
        game = Game(gid, start + timedelta(days=i), f'{year}-{year+1}', 'A', 'B',
                    100 if i % 2 else 90, 90 if i % 2 else 100)
        games.append(game)
        team_boxes[gid, 'A'] = (float(i),) * len(METRIC_NAMES)
        team_boxes[gid, 'B'] = (1.0,) * len(METRIC_NAMES)
        players[gid, 'A'] = {1: (20, 10, 4, 2, 1, 10, 4, 2),
                             2 if i == 4 else 3: (30, 6, 3, 3, 2, 4, 2, 0),
                             **({2: (10, 8, 2, 1, 0, 2, 1, 0)} if i < 4 else {})}
        players[gid, 'B'] = {4: (50, 20, 5, 5, 5, 10, 5, 0)}
    return games, team_boxes, players


def by_id(games, boxes, players):
    return {row.base.game.game_id: row for row in mvp.build_cohort(games, boxes, players)}


def test_proxy_rates_use_released_history_and_last_game_membership():
    games, boxes, players = inputs()
    target = games[5].game_id
    first = by_id(games, boxes, players)[target]
    # The departed player had more historical minutes than the returning player.
    home = (88 / 170 * 36, 31 / 170 * 36, 17 / 170 * 36, 7 / 170 * 36,
            31 / 62, 170 / 290, (100 / 290)**2 + (70 / 290)**2)
    away = (14.4, 3.6, 3.6, 3.6, .5, 1., 1.)
    assert first.players.home == pytest.approx(home)
    assert first.players.away == pytest.approx(away)
    assert first.players.diff == pytest.approx([a - b for a, b in zip(home, away)])
    changed = {key: {} if key[0] in {g.game_id for g in games[5:]} else box
               for key, box in players.items()}
    assert by_id(games, boxes, changed)[target] == first


def test_same_slate_and_eight_hour_release_exclude_unavailable_boxes():
    games, boxes, players = inputs(count=7)
    target = Game(games[5].game_id, games[5].tip - timedelta(hours=16), games[5].season,
                  'A', 'B', 100, 90)
    # The later game is on the same Eastern slate.
    late = Game(games[6].game_id, target.tip + timedelta(hours=3), target.season, 'A', 'B', 90, 100)
    # Previous Eastern date, but the five-game minimum is not yet released.
    fifth = Game(games[4].game_id, target.tip - timedelta(hours=8), target.season, 'A', 'B', 90, 100)
    assert not by_id([*games[:4], fifth, target, late], boxes, players)
    fifth = Game(fifth.game_id, target.tip - timedelta(hours=9), target.season, 'A', 'B', 90, 100)
    rows = by_id([*games[:4], fifth, target, late], boxes, players)
    assert rows[target.game_id].players == rows[late.game_id].players


@pytest.mark.parametrize('gap', ['paired_team', 'player', 'no_attempts'])
def test_strict_window_does_not_backfill_gaps_or_use_a_previous_season(gap):
    games, boxes, players = inputs()
    newer, team, player = inputs(2026)
    games += newer
    boxes.update(team)
    players.update(player)
    gid = newer[1].game_id
    if gap == 'paired_team':
        del boxes[gid, 'B']
    elif gap == 'player':
        del players[gid, 'A']
    else:
        for game in newer[:12]:
            players[game.game_id, 'A'] = {1: (20, 0, 0, 0, 0, 0, 0, 0)}
    ids = set(by_id(games, boxes, players)) & {game.game_id for game in newer}
    assert ids == (set() if gap == 'no_attempts' else {newer[12].game_id})


def snapshot(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript('''
            CREATE TABLE Games (game_id, date_time_utc, season, home_team, away_team, status, season_type);
            CREATE TABLE GameStates (game_id, is_final_state, period, home_score, away_score);
            CREATE TABLE Teams (team_id, abbreviation);
            CREATE TABLE TeamBox (game_id, team_id, pts, fga, fgm, fg3m, fta, ftm, tov);
            CREATE TABLE PlayerBox (game_id, team_id, player_id, min, oreb, dreb,
                pts, reb, ast, tov, fga, fgm, fg3m, fta, stl, blk, pf);
            INSERT INTO Teams VALUES (1, 'A'), (2, 'B');
        ''')
        for year in (2025, 2026):
            for game in inputs(year)[0]:
                gid = game.game_id
                db.execute("INSERT INTO Games VALUES (?, ?, ?, 'A', 'B', 3, 'Regular Season')",
                           (gid, game.tip.isoformat(), game.season))
                db.execute('INSERT INTO GameStates VALUES (?, 1, 4, ?, ?)', (gid, game.home_score, game.away_score))
                for team, score in enumerate((game.home_score, game.away_score), 1):
                    db.execute('INSERT INTO TeamBox VALUES (?, ?, ?, 80, ?, 0, 0, 0, 10)', (gid, team, score, score // 2))
                    db.executemany('INSERT INTO PlayerBox VALUES (?, ?, ?, 48, 1, 4, ?, 5, 2, 2, 16, ?, 0, 0, 0, 0, 0)',
                                   [(gid, team, team * 10 + p, score // 5, score // 10) for p in range(5)])
        # Invalid player shooting box only in the last released game for the final target.
        db.execute("UPDATE PlayerBox SET fgm = 17 WHERE game_id = '2026-11' AND team_id = 2")


@pytest.fixture
def scratch():
    with TemporaryDirectory() as path:
        yield Path(path)


def test_offline_cli_reports_one_cohort_and_leaves_snapshot_unchanged(scratch, capsys, monkeypatch):
    from sklearn.pipeline import Pipeline

    fits = []
    original_fit = Pipeline.fit

    def record_fit(model, x, y):
        scaler, logistic = model.steps
        assert scaler[0] == 'standardscaler'
        fits.append((logistic[1].penalty, logistic[1].C, x.shape, tuple(y)))
        return original_fit(model, x, y)

    monkeypatch.setattr(Pipeline, 'fit', record_fit)
    path = scratch / 'snapshot.sqlite'
    snapshot(path)
    before = path.read_bytes()
    assert mvp.main(['--db', str(path)]) == 0
    width = 3 + 6 + len(METRIC_NAMES)
    train_outcomes = (1, 0) * 4
    assert sorted(fits) == [('l1', .1, (8, width), train_outcomes),
                            ('l1', .1, (8, width + 7), train_outcomes),
                            ('l2', .5, (8, width), train_outcomes)]
    output = capsys.readouterr()
    assert output.err == ''
    report = json.loads(output.out)
    assert report['cohort'] == {'train_game_ids': [f'2025-{i}' for i in range(5, 13)],
                                'evaluation_game_ids': [f'2026-{i}' for i in range(5, 12)]}
    assert [report['coverage'][s]['eligible'] for s in SEASONS] == [8, 7]
    assert [report['coverage'][s]['valid_finals'] for s in SEASONS] == [13, 13]
    assert set(report['metrics']) == {'legacy_score', 'team_l2', 'team_l1', 'team_player_l1'}
    for metric in report['metrics'].values():
        assert metric['n'] == sum(b['n'] for b in metric['reliability']) == 7
        assert {'log_loss', 'brier', 'accuracy'} <= metric.keys()
    paired = report['paired_log_loss']
    assert paired['week_blocks'] == 2
    delta = paired['comparisons']['players_vs_team_l1']
    assert delta['delta_log_loss'] == pytest.approx(report['metrics']['team_player_l1']['log_loss'] -
                                                   report['metrics']['team_l1']['log_loss'])
    assert len(delta['interval_95']) == 2
    assert path.read_bytes() == before
    assert list(scratch.iterdir()) == [path]


def test_cli_does_not_create_a_missing_snapshot(scratch, capsys):
    path = scratch / 'missing.sqlite'
    assert mvp.main(['--db', str(path)]) == 2
    assert capsys.readouterr() == ('', 'Team + player MVP: snapshot file does not exist.\n')
    assert not list(scratch.iterdir())
