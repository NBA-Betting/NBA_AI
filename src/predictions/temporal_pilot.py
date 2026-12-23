"""Offline, reconstructed regular-season winner backtest on a SQLite snapshot."""

import argparse
from collections import defaultdict, deque
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import groupby
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
from zoneinfo import ZoneInfo

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


EASTERN = ZoneInfo('America/New_York')
MODELS = ('home_rate', 'legacy_score', 'elo', 'logistic_elo', 'logistic_full')
MIN_HISTORY = 5
WINDOW = 10
HOME_ELO = 65
ELO_K = 20
BOOTSTRAPS = 2000
SEED = 42
COVERAGE = ('completed', 'scheduled', 'missing_final', 'duplicate_final', 'invalid_final',
            'valid_finals', 'insufficient_history', 'scored')


@dataclass(frozen=True)
class Game:
    game_id: str
    tip: datetime
    season: str
    home: str
    away: str
    home_score: float
    away_score: float

    @property
    def day(self):
        return self.tip.astimezone(EASTERN).date()

    @property
    def home_win(self):
        return int(self.home_score > self.away_score)


@dataclass(frozen=True)
class ReplayRow:
    game: Game
    features: tuple[float, float, float]
    legacy_score: float
    elo: float


def load_games(connection, seasons):
    """Count and reject unusable finals without multiplying fixture rows."""
    coverage = {season: dict.fromkeys(COVERAGE, 0) for season in seasons}
    for season, count in connection.execute('''
        SELECT season, count(*) FROM Games WHERE season IN (?, ?) AND status = 1
        AND season_type = 'Regular Season' GROUP BY season
    ''', seasons):
        coverage[season]['scheduled'] = count
    games = []
    seen = set()
    for gid, tip, season, home, away, finals, hs, aws in connection.execute('''
        SELECT g.game_id, g.date_time_utc, g.season, g.home_team, g.away_team,
               count(s.game_id), min(s.home_score), min(s.away_score)
        FROM Games g LEFT JOIN GameStates s ON s.game_id = g.game_id AND s.is_final_state = 1
        WHERE g.season IN (?, ?) AND g.status = 3 AND g.season_type = 'Regular Season'
        GROUP BY g.rowid
    ''', seasons):
        counter = coverage[season]
        counter['completed'] += 1
        if gid and gid in seen:
            raise ValueError('duplicate completed game ID in Games')
        seen.add(gid)
        if finals != 1:
            counter['missing_final' if finals == 0 else 'duplicate_final'] += 1
            continue
        try:
            stamp = datetime.fromisoformat(tip)
            scores = float(hs), float(aws)
            if (stamp.utcoffset() is None or not all(isinstance(x, str) and x.strip() for x in (gid, home, away))
                    or home == away or scores[0] == scores[1]
                    or not all(math.isfinite(score) and score >= 0 for score in scores)):
                raise ValueError('invalid final')
        except (ValueError, TypeError, OverflowError):
            counter['invalid_final'] += 1
            continue
        counter['valid_finals'] += 1
        games.append(Game(gid, stamp.astimezone(timezone.utc), season, home, away, *scores))
    return games, coverage


def _sigmoid(value):
    # Clipping here only avoids overflow outside the range with meaningful log loss.
    return 1 / (1 + math.exp(-max(-50.0, min(50.0, value))))


def released_slates(games):
    """Yield a shared pregame cutoff, its slate, and newly released previous games.

    The cutoff is earliest T−60 on an Eastern date. Earlier tips must also
    have had eight hours to finish. This is an availability proxy, not proof.
    """
    ordered = sorted(games, key=lambda game: (game.tip, game.game_id))
    release = 0
    for day, slate_iter in groupby(ordered, key=lambda game: game.day):
        slate = list(slate_iter)
        cutoff = slate[0].tip - timedelta(hours=1)
        known_limit = cutoff - timedelta(hours=8)
        start = release
        while release < len(ordered) and ordered[release].day < day and ordered[release].tip <= known_limit:
            release += 1
        yield cutoff, slate, ordered[start:release]


def replay(games):
    """Build pregame rows and fixed Elo using only released previous results."""
    form = defaultdict(lambda: deque(maxlen=WINDOW))
    ratings = defaultdict(lambda: 1500.0)
    for _, slate, released in released_slates(games):
        for previous in released:
            form[previous.home].append((previous.day, previous.home_score - previous.away_score))
            form[previous.away].append((previous.day, previous.away_score - previous.home_score))
            expected = _sigmoid(math.log(10) * (ratings[previous.home] - ratings[previous.away] + HOME_ELO) / 400)
            delta = ELO_K * (previous.home_win - expected)
            ratings[previous.home] += delta
            ratings[previous.away] -= delta
        day = slate[0].day
        for game in slate:
            home, away = form[game.home], form[game.away]
            if min(len(home), len(away)) < MIN_HISTORY:
                continue
            margin_gap = sum(m for _, m in home) / len(home) - sum(m for _, m in away) / len(away)
            rest = lambda recent: min(14, (day - recent[-1][0]).days - 1)
            gap = ratings[game.home] - ratings[game.away] + HOME_ELO
            yield ReplayRow(game, (gap, margin_gap, rest(home) - rest(away)),
                            _sigmoid(.0769 + .1505 * margin_gap / 2), _sigmoid(math.log(10) * gap / 400))


def _record_dates(rows):
    return {'n': len(rows), 'first_day': rows[0].game.day.isoformat(), 'last_day': rows[-1].game.day.isoformat()}


def _losses(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def _metrics(p, y, loss):
    bins = np.minimum((p * 10).astype(int), 9)
    reliability = []
    for i in range(10):
        group = bins == i
        if group.any():
            reliability.append({'bin': i, 'n': int(group.sum()), 'mean_probability': float(p[group].mean()),
                                'home_win_rate': float(y[group].mean())})
    return {'n': len(y), 'log_loss': float(loss.mean()), 'brier': float(np.mean((p - y) ** 2)),
            'accuracy': float(np.mean((p >= .5) == y)), 'reliability': reliability}


def paired_log_loss(days, losses, comparisons):
    """Compute paired deltas on the same games with calendar-week resampling."""
    weeks = defaultdict(list)
    for index, day in enumerate(days):
        weeks[day - timedelta(days=day.weekday())].append(index)
    blocks = list(weeks.values())
    summary = {'week_blocks': len(blocks), 'comparisons': {}}
    if len(blocks) > 1:
        rng = np.random.default_rng(SEED)
        draws = rng.integers(0, len(blocks), (BOOTSTRAPS, len(blocks)))
        sizes = np.array([len(block) for block in blocks])[draws].sum(axis=1)
    for name, (challenger, baseline) in comparisons.items():
        deltas = losses[challenger] - losses[baseline]
        interval = None
        if len(blocks) > 1:
            sums = np.array([deltas[block].sum() for block in blocks])[draws].sum(axis=1)
            interval = np.quantile(sums / sizes, [.025, .975]).tolist()
        summary['comparisons'][name] = {'delta_log_loss': float(deltas.mean()), 'interval_95': interval}
    return summary


def evaluate(games, coverage, train_season, test_season):
    train_days = [game.day for game in games if game.season == train_season]
    test_days = [game.day for game in games if game.season == test_season]
    if not train_days or not test_days:
        raise ValueError('both seasons must have valid finals')
    if max(train_days) >= min(test_days):
        raise ValueError('training dates must precede all evaluation dates')
    partitions = {train_season: [], test_season: []}
    for row in replay(games):
        partitions[row.game.season].append(row)
    for season, rows in partitions.items():
        coverage[season]['scored'] = len(rows)
        coverage[season]['insufficient_history'] = coverage[season]['valid_finals'] - len(rows)
    train, test = partitions[train_season], partitions[test_season]
    if not train or not test or len({row.game.home_win for row in train}) < 2:
        raise ValueError('insufficient common-cohort rows or outcome classes')
    x_train, x_test = (np.array([row.features for row in rows]) for rows in (train, test))
    y_train, y_test = (np.array([row.game.home_win for row in rows]) for rows in (train, test))
    estimates = {'home_rate': np.full(len(test), y_train.mean()),
                 'legacy_score': np.array([row.legacy_score for row in test]),
                 'elo': np.array([row.elo for row in test])}
    for name, width in (('logistic_elo', 1), ('logistic_full', 3)):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.5, max_iter=2000, solver='lbfgs'))
        model.fit(x_train[:, :width], y_train)
        estimates[name] = model.predict_proba(x_test[:, :width])[:, 1]
    losses = {name: _losses(p, y_test) for name, p in estimates.items()}
    canonical = [(g.game_id, g.tip.isoformat(), g.season, g.home, g.away, g.home_score, g.away_score)
                 for g in sorted(games, key=lambda item: (item.tip, item.game_id))]
    return {'protocol': 'reconstructed-east-day-t60-v1',
            'dataset_sha256': sha256(json.dumps(canonical).encode()).hexdigest(),
            'versions': {'numpy': np.__version__, 'scikit_learn': sklearn.__version__},
            'train_season': train_season, 'evaluation_season': test_season, 'coverage': coverage,
            'training': _record_dates(train), 'evaluation': _record_dates(test),
            'metrics': {name: _metrics(estimates[name], y_test, losses[name]) for name in MODELS},
            'paired_log_loss': paired_log_loss([row.game.day for row in test], losses, {
                name: ('logistic_full', name) for name in ('elo', 'legacy_score', 'logistic_elo')
            })}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', required=True, type=Path, help='path to a disposable SQLite snapshot')
    parser.add_argument('--train-season', default='2025-2026', help='earlier regular season (YYYY-YYYY)')
    parser.add_argument('--test-season', default='2026-2027', help='later regular season (YYYY-YYYY)')
    args = parser.parse_args()
    seasons = args.train_season, args.test_season
    try:
        if (any(re.fullmatch(r'[0-9]{4}-[0-9]{4}', season) is None or
                int(season[:4]) + 1 != int(season[5:]) for season in seasons)
                or seasons[0] >= seasons[1]):
            raise ValueError('choose two consecutive-year season labels in chronological order')
        with closing(sqlite3.connect(args.db.resolve(strict=True).as_uri() + '?mode=ro', uri=True)) as db:
            db.execute('BEGIN')
            games, coverage = load_games(db, seasons)
        report = evaluate(games, coverage, *seasons)
    except (OSError, sqlite3.Error, ValueError) as error:
        print(f'Temporal pilot: {str(error).rstrip(".")}.', file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
