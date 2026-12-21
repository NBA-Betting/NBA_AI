"""Offline exploratory feature comparisons on a copied NBA database."""

import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sqlite3
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.predictions.temporal_pilot import (
    ReplayRow, _losses, _metrics, load_games, paired_log_loss, released_slates, replay,
)


WINDOWS = ('season', 'l5', 'l10', 'ewma')
L10_FAMILIES = {
    'ratings_pace': ('ortg', 'drtg', 'pace'),
    'shooting': ('efg', 'ts', 'opp_efg'),
    'possession_factors': ('tov_pct', 'orb_pct', 'drb_pct', 'ftr'),
}


@dataclass(frozen=True)
class Matchup:
    home: tuple[float, ...]
    away: tuple[float, ...]
    diff: tuple[float, ...]

    @classmethod
    def of(cls, home, away):
        return cls(tuple(home), tuple(away), tuple(h - a for h, a in zip(home, away, strict=True)))


@dataclass(frozen=True)
class Inputs:
    base: ReplayRow
    calendar: tuple[int, ...]
    team: dict[str, Matchup]
    rotation: Matchup | None


def calendar_vector(game, home_history, away_history):
    """B2B, games in last seven dates and current-season away streak, per side."""
    def side(team, history):
        recent = sum(1 <= (game.day - prior.day).days <= 7 for prior in history)
        b2b = int(bool(history) and (game.day - history[-1].day).days == 1)
        streak = 0
        for prior in reversed(history):
            if prior.season != game.season or prior.away != team:
                break
            streak += 1
        return b2b, recent, streak

    h, a = side(game.home, home_history), side(game.away, away_history)
    return tuple(value for pair in zip(h, a, strict=True) for value in pair)


def assemble(games, team_metrics, player_boxes):
    from src.predictions.rotation_ablation_inputs import rotation_vector
    from src.predictions.team_ablation_inputs import team_windows

    base = {row.game.game_id: row for row in replay(games)}
    history = defaultdict(list)
    rows, cutoffs = [], {}
    for cutoff, slate, released in released_slates(games):
        for prior in released:
            history[prior.home].append(prior)
            history[prior.away].append(prior)
        for game in slate:
            cutoffs[game.game_id] = cutoff
            if game.game_id not in base:
                continue
            home_history, away_history = history[game.home], history[game.away]
            home = team_windows(home_history, game.home, game.season, team_metrics)
            away = team_windows(away_history, game.away, game.season, team_metrics)
            team = {key: Matchup.of(home[key], away[key]) for key in WINDOWS} if home and away else {}
            players_home = rotation_vector(home_history, game.home, player_boxes)
            players_away = rotation_vector(away_history, game.away, player_boxes)
            rotation = Matchup.of(players_home, players_away) if players_home is not None and players_away is not None else None
            rows.append(Inputs(base[game.game_id], calendar_vector(game, home_history, away_history), team, rotation))
    return rows, cutoffs


def _basic(row):
    return row.base.features


def _calendar(row):
    return _basic(row) + row.calendar


def _team(row, window):
    return _calendar(row) + row.team[window].diff


def _team_family(row, family):
    from src.predictions.team_ablation_inputs import METRIC_NAMES

    differentials = dict(zip(METRIC_NAMES, row.team['l10'].diff, strict=True))
    return _calendar(row) + tuple(differentials[key] for key in L10_FAMILIES[family])


def _fit(train, test, columns):
    x, y = (np.asarray([columns(row) for row in rows], dtype=float) for rows in (train, test))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.5, max_iter=2000, solver='lbfgs'))
    model.fit(x, [row.base.game.home_win for row in train])
    return model.predict_proba(y)[:, 1]


def _group(rows, train_season, test_season, features, comparisons):
    train = [row for row in rows if row.base.game.season == train_season]
    test = [row for row in rows if row.base.game.season == test_season]
    report = {'train_n': len(train), 'test_n': len(test)}
    if (not train or not test or len({row.base.game.home_win for row in train}) < 2
            or len({row.base.game.home_win for row in test}) < 2
            or len({row.base.game.day.isocalendar()[:2] for row in test}) < 2):
        return report | {'skipped': 'need both outcomes in each split and at least two evaluation weeks'}
    if max(row.base.game.day for row in train) >= min(row.base.game.day for row in test):
        raise ValueError('training dates must precede evaluation dates')
    y = np.array([row.base.game.home_win for row in test])
    estimates = {'fixed_elo': np.array([row.base.elo for row in test]),
                 'legacy_score': np.array([row.base.legacy_score for row in test])}
    estimates.update({name: _fit(train, test, columns) for name, columns in features.items()})
    losses = {name: _losses(p, y) for name, p in estimates.items()}
    paired = paired_log_loss([row.base.game.day for row in test], losses, comparisons)
    return report | {'metrics': {name: _metrics(p, y, losses[name]) for name, p in estimates.items()},
                     'week_blocks': paired['week_blocks'], 'paired_log_loss': paired['comparisons']}


def compare(rows, train_season, test_season):
    """Compare nested feature families only on matched games within each group."""
    basic_fits = {'logistic_elo': lambda row: _basic(row)[:1],
                  'elo_form': lambda row: _basic(row)[:2],
                  'elo_rest': lambda row: (_basic(row)[0], _basic(row)[2]), 'basic': _basic}
    available = [row for row in rows if all(window in row.team for window in WINDOWS)]
    with_rotation = [row for row in available if row.rotation is not None]
    return {
        'basic': _group(rows, train_season, test_season, basic_fits, {
            'form_vs_logistic_elo': ('elo_form', 'logistic_elo'),
            'rest_vs_logistic_elo': ('elo_rest', 'logistic_elo'),
            'both_vs_form': ('basic', 'elo_form'), 'both_vs_rest': ('basic', 'elo_rest'),
            'both_vs_legacy': ('basic', 'legacy_score'),
        }),
        'team': _group(available, train_season, test_season, {
            'basic': _basic, 'calendar': _calendar,
            **{f'team_{window}': (lambda row, key=window: _team(row, key)) for window in WINDOWS},
            **{name: (lambda row, key=name: _team_family(row, key)) for name in L10_FAMILIES},
        }, {
            'calendar_vs_basic': ('calendar', 'basic'),
            **{f'{window}_vs_calendar': (f'team_{window}', 'calendar') for window in WINDOWS},
            **{f'{name}_vs_calendar': (name, 'calendar') for name in L10_FAMILIES},
            'l10_vs_legacy': ('team_l10', 'legacy_score'),
        }),
        'rotation': _group(with_rotation, train_season, test_season, {
            'team_l10': lambda row: _team(row, 'l10'),
            'team_l10_rotation': lambda row: _team(row, 'l10') + row.rotation.diff,
        }, {'rotation_vs_team_l10': ('team_l10_rotation', 'team_l10'),
            'rotation_vs_legacy': ('team_l10_rotation', 'legacy_score')}),
    }


def main():
    from src.predictions.rotation_ablation_inputs import ROTATION_NAMES, injury_coverage, load_player_boxes
    from src.predictions.team_ablation_inputs import METRIC_NAMES, load_team_metrics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', required=True, type=Path, help='path to a disposable SQLite snapshot')
    parser.add_argument('--train-season', default='2025-2026', help='earlier regular season')
    parser.add_argument('--test-season', default='2026-2027', help='later regular season; exploratory if already viewed')
    args = parser.parse_args()
    seasons = args.train_season, args.test_season
    try:
        if (any(re.fullmatch(r'[0-9]{4}-[0-9]{4}', season) is None or
                int(season[:4]) + 1 != int(season[5:]) for season in seasons) or seasons[0] >= seasons[1]):
            raise ValueError('choose two consecutive-year season labels in chronological order')
        with closing(sqlite3.connect(args.db.resolve(strict=True).as_uri() + '?mode=ro', uri=True)) as db:
            db.execute('BEGIN')
            games, coverage = load_games(db, seasons)
            fit = [game for game in games if game.season == seasons[0]]
            test = [game for game in games if game.season == seasons[1]]
            if not fit or not test or max(game.day for game in fit) >= min(game.day for game in test):
                raise ValueError('training dates must precede evaluation dates and both seasons need valid finals')
            boxes, players = load_team_metrics(db, seasons), load_player_boxes(db, seasons)
            rows, cutoffs = assemble(games, boxes, players)
            injuries = injury_coverage(db, games, cutoffs)
        for game in games:
            stats = coverage[game.season]
            for key, source in (('paired_team_boxes', boxes), ('paired_player_boxes', players)):
                stats[key] = stats.get(key, 0) + int(all((game.game_id, team) in source for team in (game.home, game.away)))
        for row in rows:
            stats = coverage[row.base.game.season]
            stats['scored'] += 1
        for stats in coverage.values():
            stats['insufficient_history'] = stats['valid_finals'] - stats['scored']
        result = {'protocol': 'exploratory-feature-ablations-t60-v1', 'seasons': list(seasons), 'coverage': coverage,
                  'team_metrics': list(METRIC_NAMES), 'rotation_metrics': list(ROTATION_NAMES),
                  'injury_coverage': injuries, 'injury_model': 'not fit: independently timestamped roster not established',
                  'cohorts': compare(rows, *seasons)}
    except (OSError, sqlite3.Error, ValueError) as error:
        print(f'Feature ablations: {str(error).rstrip(".")}.', file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
