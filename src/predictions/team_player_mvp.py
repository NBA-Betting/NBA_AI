"""Compare team and historical player features on a disposable SQLite snapshot."""

import argparse
from collections import defaultdict, deque
from contextlib import closing
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import sqlite3
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.predictions.feature_ablations import Matchup, _fit, _team, assemble
from src.predictions.rotation_ablation_inputs import load_player_boxes
from src.predictions.team_ablation_inputs import load_team_metrics
from src.predictions.temporal_pilot import (
    ReplayRow, _losses, _metrics, load_games, paired_log_loss, released_slates,
)


SEASONS = ('2025-2026', '2026-2027')
PLAYER_FEATURES = ('points_per36', 'rebounds_per36', 'assists_per36', 'turnovers_per36',
                   'efg', 'proxy_minutes_share', 'proxy_minutes_concentration')


@dataclass(frozen=True)
class CohortRow:
    base: ReplayRow
    team_features: tuple[float, ...]
    players: Matchup


def _player_vector(window, team, team_metrics, player_boxes):
    if len(window) < 5:
        return None
    totals = defaultdict(lambda: [0.] * 8)
    for prior in window:
        if any((prior.game_id, side) not in team_metrics for side in (prior.home, prior.away)):
            return None
        box = player_boxes.get((prior.game_id, team))
        if not box:
            return None
        for player, values in box.items():
            for i, value in enumerate(values):
                totals[player][i] += value

    # Player boxes contain positive-minute rows only. Use last-game members,
    # not the window's minute leaders, and pool their full-window production.
    selected = [totals[player] for player in box]
    minutes, pts, reb, ast, tov, fga, fgm, fg3m = map(sum, zip(*selected))
    if not fga:
        return None
    all_minutes = sum(row[0] for row in totals.values())
    vector = (*(36 * (value / minutes) for value in (pts, reb, ast, tov)),
              (fgm + .5 * fg3m) / fga, minutes / all_minutes,
              sum((row[0] / all_minutes) ** 2 for row in selected))
    return vector if all(isfinite(value) for value in vector) else None


def build_cohort(games, team_metrics, player_boxes):
    """Join historical player differences to the unchanged season team inputs.

    Box mappings must come from the quality-checked loaders. The last ten
    released games (minimum five) are fixed before inspecting quality; gaps
    cannot be skipped. Only the current season contributes to player inputs.
    """
    rows, _ = assemble(games, team_metrics, {})
    season_rows = {row.base.game.game_id: row for row in rows if 'season' in row.team}
    windows = defaultdict(lambda: deque(maxlen=10))
    cohort = []
    for _, slate, released in released_slates(games):
        for prior in released:
            for side in (prior.home, prior.away):
                windows[prior.season, side].append(prior)
        for game in slate:
            row = season_rows.get(game.game_id)
            if row is None:
                continue
            home, away = (_player_vector(windows[game.season, side], side, team_metrics, player_boxes)
                          for side in (game.home, game.away))
            if home is not None and away is not None:
                cohort.append(CohortRow(row.base, _team(row, 'season'), Matchup.of(home, away)))
    return cohort


def _fit_l1(train, evaluation, columns):
    x, y = (np.asarray([columns(row) for row in split], dtype=float) for split in (train, evaluation))
    model = make_pipeline(StandardScaler(), LogisticRegression(
        penalty='l1', C=.1, solver='liblinear', max_iter=2000, random_state=42,
    ))
    model.fit(x, [row.base.game.home_win for row in train])
    return model.predict_proba(y)[:, 1]


def evaluate_snapshot(path):
    """Evaluate the fixed protocol without writing to the SQLite source."""
    if not path.is_file():
        raise ValueError('snapshot file does not exist')
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        games, coverage = load_games(db, SEASONS)
        train_days, evaluation_days = ([g.day for g in games if g.season == season] for season in SEASONS)
        if not train_days or not evaluation_days or max(train_days) >= min(evaluation_days):
            raise ValueError('training dates must precede evaluation dates and both seasons need valid finals')
        rows = build_cohort(games, load_team_metrics(db, SEASONS), load_player_boxes(db, SEASONS))

    train, evaluation = ([row for row in rows if row.base.game.season == season] for season in SEASONS)
    for season, split in zip(SEASONS, (train, evaluation), strict=True):
        stats = coverage[season]
        stats['scored'] = stats['eligible'] = len(split)
        stats['ineligible'] = stats['valid_finals'] - len(split)
        # The common eligibility gate includes more than history sufficiency.
        del stats['insufficient_history']

    result = {'protocol': 'rouse-inspired-team-player-mvp-v1',
              'train_season': SEASONS[0], 'evaluation_season': SEASONS[1],
              'scope': 'Exploratory, already-seen evaluation dates; no deployment verdict. '
                       'Release is a timing proxy; observed minutes do not establish an as-of roster.',
              'player_features': PLAYER_FEATURES, 'coverage': coverage,
              'cohort': {'train_game_ids': [row.base.game.game_id for row in train],
                         'evaluation_game_ids': [row.base.game.game_id for row in evaluation]}}
    if not evaluation or len({row.base.game.home_win for row in train}) < 2:
        return result | {'skipped': 'need two training outcomes and at least one evaluation game'}

    def team_columns(row):
        return row.team_features

    def player_columns(row):
        return team_columns(row) + row.players.diff

    y = np.array([row.base.game.home_win for row in evaluation])
    estimates = {'legacy_score': np.array([row.base.legacy_score for row in evaluation]),
                 'team_l2': _fit(train, evaluation, team_columns),
                 'team_l1': _fit_l1(train, evaluation, team_columns),
                 'team_player_l1': _fit_l1(train, evaluation, player_columns)}
    losses = {name: _losses(probabilities, y) for name, probabilities in estimates.items()}
    paired = paired_log_loss([row.base.game.day for row in evaluation], losses, {
        'players_vs_team_l1': ('team_player_l1', 'team_l1'),
        'players_vs_team_l2': ('team_player_l1', 'team_l2'),
        'players_vs_legacy': ('team_player_l1', 'legacy_score'),
    })
    return result | {'metrics': {name: _metrics(p, y, losses[name]) for name, p in estimates.items()},
                     'paired_log_loss': paired}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog='Fixed 2025–26 training, partial 2026–27 evaluation; exploratory only.')
    parser.add_argument('--db', required=True, type=Path, help='path to a disposable SQLite snapshot (read-only)')
    args = parser.parse_args(argv)
    try:
        print(json.dumps(evaluate_snapshot(args.db), indent=2, allow_nan=False, sort_keys=True))
    except (OSError, sqlite3.Error, ValueError) as error:
        print(f'Team + player MVP: {str(error).rstrip(".")}.', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
