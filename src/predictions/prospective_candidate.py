"""Freeze and score the NBA player-history MVP from disposable SQLite snapshots only."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
from math import isfinite
from pathlib import Path
import sqlite3
import sys

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.predictions.team_ablation_inputs import METRIC_NAMES
from src.predictions.team_player_mvp import (
    PLAYER_FEATURES, SEASONS, build_cohort, load_games, load_player_boxes, load_team_metrics,
)
from src.predictions.temporal_pilot import EASTERN, released_slates

TRAIN, EVALUATION = SEASONS
MODEL_SCHEMA = 'nba-mvp-frozen-v1'
FIT = {'penalty': 'l1', 'C': .1, 'solver': 'liblinear', 'max_iter': 2000, 'random_state': 42}
FEATURE_ORDER = (
    'elo_gap_with_home_advantage', 'margin_gap', 'rest_gap',
    'home_b2b', 'away_b2b', 'home_games_last_7_dates', 'away_games_last_7_dates',
    'home_away_streak', 'away_away_streak',
    *(f'season_diff_{name}' for name in METRIC_NAMES),
    *(f'player_diff_{name}' for name in PLAYER_FEATURES),
)


def _columns(row):
    return row.team_features + row.players.diff


def _tip(value):
    try:
        stamp = datetime.fromisoformat(value)
        if stamp.utcoffset() is not None:
            return stamp.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError('fixture tip must be timezone-aware')


def _identity(value):
    return isinstance(value, str) and bool(value.strip())


def _connect(path):
    return sqlite3.connect(path.resolve(strict=True).as_uri() + '?mode=ro', uri=True)


def freeze_snapshot(path):
    """Fit only the exact historical 2025–26 common MVP cohort."""
    seasons = (TRAIN, TRAIN)  # load_games uses two placeholders, not two required distinct seasons.
    with closing(_connect(path)) as db:
        db.execute('BEGIN')
        games, _ = load_games(db, seasons)
        train = build_cohort(games, load_team_metrics(db, seasons), load_player_boxes(db, seasons))
    y = [row.base.game.home_win for row in train]
    if len(set(y)) != 2:
        raise ValueError('need both outcomes in the 2025–26 eligible training cohort')
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(**FIT))
    pipeline.fit(np.asarray([_columns(row) for row in train], dtype=float), y)
    scaler, logistic = pipeline.steps[0][1], pipeline.steps[1][1]
    return {
        'schema': MODEL_SCHEMA, 'train_season': TRAIN, 'feature_order': list(FEATURE_ORDER),
        'fit': FIT.copy(), 'train_game_ids': [row.base.game.game_id for row in train],
        'train_last_tip_utc': max(row.base.game.tip for row in train).isoformat(),
        'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
        'coefficients': logistic.coef_[0].tolist(), 'intercept': float(logistic.intercept_[0]),
    }


@dataclass(frozen=True)
class FrozenModel:
    last_tip: datetime
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float

    def predict(self, features):
        scaled = (np.asarray(features, dtype=float) - self.mean) / self.scale
        logit = scaled @ self.coefficients + self.intercept
        if not isfinite(logit):
            raise ValueError('non-finite frozen model score')
        return float(expit(logit))


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate frozen model JSON field')
    return result


def _number(value):
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def load_model(path):
    """Read only the versioned numeric model format; reject incompatible artifacts."""
    with path.open(encoding='utf-8') as stream:
        doc = json.load(stream, object_pairs_hook=_unique_keys)
    if not isinstance(doc, dict) or doc.keys() != {
        'schema', 'train_season', 'feature_order', 'fit', 'train_game_ids', 'train_last_tip_utc',
        'mean', 'scale', 'coefficients', 'intercept',
    }:
        raise ValueError('invalid frozen model fields')
    if (doc['schema'] != MODEL_SCHEMA or doc['train_season'] != TRAIN
            or doc['feature_order'] != list(FEATURE_ORDER) or doc['fit'] != FIT):
        raise ValueError('incompatible frozen model protocol')
    ids = doc['train_game_ids']
    if (not isinstance(ids, list) or len(ids) < 2 or not all(map(_identity, ids))
            or len(set(ids)) != len(ids)):
        raise ValueError('invalid frozen training game IDs')
    last_tip = _tip(doc['train_last_tip_utc'])
    if last_tip.isoformat() != doc['train_last_tip_utc']:
        raise ValueError('frozen training tip must use canonical UTC')

    def vector(key):
        values = doc[key]
        if (not isinstance(values, list) or len(values) != len(FEATURE_ORDER)
                or not all(map(_number, values))):
            raise ValueError(f'invalid frozen model {key}')
        return tuple(map(float, values))

    mean, scale, coefficients = map(vector, ('mean', 'scale', 'coefficients'))
    if min(scale) <= 0 or not _number(doc['intercept']):
        raise ValueError('invalid frozen model scale or intercept')
    return FrozenModel(last_tip, mean, scale, coefficients, float(doc['intercept']))


@dataclass(frozen=True)
class ScheduledFixture:
    game_id: str
    tip: datetime
    season: str
    home: str
    away: str

    @property
    def day(self):
        return self.tip.astimezone(EASTERN).date()


def _slate(db, day):
    slate = []
    ids = Counter(gid for gid, in db.execute('SELECT game_id FROM Games'))
    for gid, raw_tip, home, away, status in db.execute('''
        SELECT game_id, date_time_utc, home_team, away_team, status FROM Games
        WHERE season = ? AND season_type = 'Regular Season'
    ''', (EVALUATION,)):
        fixture = ScheduledFixture(gid, _tip(raw_tip), EVALUATION, home, away)
        if fixture.day != day:
            continue
        if status != 1:
            raise ValueError('target date contains a non-scheduled regular-season fixture')
        if not all(map(_identity, (gid, home, away))) or home == away or ids[gid] != 1:
            raise ValueError('invalid or duplicate scheduled fixture identity')
        slate.append(fixture)
    if not slate:
        raise ValueError('no scheduled regular-season fixtures on target Eastern date')
    return sorted(slate, key=lambda game: (game.tip, game.game_id))


def score_snapshot(path, model, day):
    """Score one full Eastern slate without reading its outcomes or feature boxes."""
    with closing(_connect(path)) as db:
        # Shadow Games for the historical loaders only. The source stays read-only;
        # the in-memory view excludes the target date and all future fixtures.
        db.execute('PRAGMA temp_store = MEMORY')
        db.execute('BEGIN')
        slate = _slate(db, day)
        cutoff, _, _ = next(released_slates(slate))
        if model.last_tip.astimezone(EASTERN).date() >= day or model.last_tip > cutoff - timedelta(hours=8):
            raise ValueError('frozen training must be released before the target slate')

        def earlier(raw_tip):
            try:
                return _tip(raw_tip).astimezone(EASTERN).date() < day
            except ValueError:
                return False  # Historical loader also rejects invalid tips.

        db.create_function('earlier_date', 1, earlier, deterministic=True)
        db.execute('''CREATE TEMP VIEW Games AS
                      SELECT rowid, * FROM main.Games WHERE earlier_date(date_time_utc)''')
        games, _ = load_games(db, SEASONS)
        # Scheduled fixtures are all on the last date, so released_slates cannot
        # release one as history. They have no score or outcome properties.
        rows = build_cohort([*games, *slate], load_team_metrics(db, SEASONS), load_player_boxes(db, SEASONS))

    targets = {fixture.game_id for fixture in slate}
    probabilities = {row.base.game.game_id: model.predict(_columns(row)) for row in rows
                     if row.base.game.game_id in targets}
    return {
        'schema': 'nba-mvp-snapshot-score-v1', 'provenance': 'supplied_snapshot_only',
        'date_et': day.isoformat(), 'cutoff_utc': cutoff.isoformat(),
        'targets': [{'game_id': g.game_id, 'tip_utc': g.tip.isoformat(), 'home': g.home,
                     'away': g.away, 'p_home': probabilities.get(g.game_id)} for g in slate],
    }


def _seal(path, doc):
    payload = json.dumps(doc, indent=2, allow_nan=False) + '\n'
    try:
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(payload)
    except FileExistsError:
        raise ValueError('output already exists') from None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    freeze = commands.add_parser('freeze', help='fit and freeze the fixed 2025–26 historical MVP')
    score = commands.add_parser('score', help='score a scheduled Eastern slate without refitting',
                                description='Produces supplied-snapshot predictions, not a verified prospective receipt.')
    for command in (freeze, score):
        command.add_argument('--db', required=True, type=Path, help='disposable SQLite snapshot (read-only)')
        command.add_argument('--out', required=True, type=Path, help='new JSON file; never overwritten')
    score.add_argument('--model', required=True, type=Path, help='frozen candidate JSON file')
    score.add_argument('--date', required=True, type=date.fromisoformat, help='Eastern slate date (YYYY-MM-DD)')
    args = parser.parse_args(argv)
    try:
        document = (freeze_snapshot(args.db) if args.command == 'freeze'
                    else score_snapshot(args.db, load_model(args.model), args.date))
        _seal(args.out, document)
    except (OSError, sqlite3.Error, ValueError) as error:
        print(f'Prospective candidate: {str(error).rstrip(".")}.', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
