"""Ablation comparison contracts and known-history calendar checks."""

from datetime import datetime

from src.predictions.feature_ablations import Inputs, Matchup, calendar_vector, compare
from src.predictions.team_ablation_inputs import METRIC_NAMES
from src.predictions.temporal_pilot import Game, ReplayRow


def game(key, when, home, away, *, season='2025-2026', win=True):
    return Game(key, datetime.fromisoformat(when), season, home, away, 110 if win else 90, 100)


def test_calendar_distinguishes_rest_games_last_week_and_away_streak():
    current = game('next', '2025-11-10T22:00:00+00:00', 'A', 'B')
    home_history = [game('old', '2025-11-02T22:00:00+00:00', 'C', 'A'),
                    game('recent', '2025-11-07T22:00:00+00:00', 'C', 'A'),
                    game('yesterday', '2025-11-09T22:00:00+00:00', 'C', 'A')]
    away_history = [game('previous-season', '2025-04-12T22:00:00+00:00', 'C', 'B', season='2024-2025'),
                    game('home', '2025-11-06T22:00:00+00:00', 'B', 'C'),
                    game('away', '2025-11-08T22:00:00+00:00', 'C', 'B')]
    assert calendar_vector(current, home_history, away_history) == (1, 0, 2, 2, 3, 1)


def test_comparisons_use_identical_season_rows_within_each_cohort():
    rows = []
    for year, season in ((2025, '2025-2026'), (2026, '2026-2027')):
        for index in range(1, 11):
            g = game(f'{year}-{index}', f'{year}-11-{index:02}T21:00:00+00:00', 'A', 'B', season=season, win=index % 2)
            base = ReplayRow(g, (index * 4., index / 2, index % 3), .55, .6)
            vector = (float(index),) * len(METRIC_NAMES)
            teams = {window: Matchup.of(vector, (1.,) * len(vector)) for window in ('season', 'l5', 'l10', 'ewma')}
            players = Matchup.of((1., float(index)), (2., float(index % 3)))
            rows.append(Inputs(base, (1, 0, 2, 2, 3, 1), teams if index >= 3 else {}, players if index >= 5 else None))
    report = compare(rows, '2025-2026', '2026-2027')
    for label, expected, weeks in [('basic', 10, 3), ('team', 8, 2), ('rotation', 6, 2)]:
        group = report[label]
        assert group['train_n'] == group['test_n'] == expected
        assert all(metric['n'] == expected for metric in group['metrics'].values())
        assert group['week_blocks'] == weeks
    assert 'legacy_score' in report['rotation']['metrics']
    assert report['team']['metrics']['team_l10']['n'] != report['rotation']['metrics']['team_l10']['n']
    assert 'rotation_vs_team_l10' in report['rotation']['paired_log_loss']
    assert {'ratings_pace', 'shooting', 'possession_factors'} <= report['team']['metrics'].keys()
    sparse = compare([row for row in rows if row.base.game.season == '2025-2026'] + rows[-1:],
                     '2025-2026', '2026-2027')
    assert all('metrics' not in group and group['test_n'] == 1 for group in sparse.values())
