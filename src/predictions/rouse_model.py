"""Fit and compare the fixed Rouse adaptation on a disposable, read-only snapshot."""

import argparse
from contextlib import closing
from dataclasses import dataclass
import json
from math import isfinite
from numbers import Real
from pathlib import Path
import sqlite3
import sys

import numpy as np
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


MODEL_SCHEMA = 'nba-rouse-adapted-v1'
TRAIN, EVALUATION = '2025-2026', '2026-2027'
# Freeze the artifact's ABI independently of the adapter; check for drift at the CLI boundary.
FEATURE_ORDER = (
    'win_pct_diff', 'efg_diff', 'opp_efg_diff', 'ft_rate_diff', 'rest_days_diff',
    'back_to_back_diff', 'games_last7_diff', 'top5_share_diff', 'top7_share_diff',
    'rotation_size_diff', 'minute_continuity_diff', 'starter_continuity_diff',
    'rotation_volatility_diff', 'scoring_concentration_diff', 'weighted_participation_diff',
)
_FIT = {'penalty': 'l1', 'C': .1, 'solver': 'liblinear', 'max_iter': 3000, 'random_state': 78}
_PROTOCOL = _FIT | {'imputation': 'median', 'scaling': 'standard', 'positive_class': 'home_win'}


def _check_order(feature_order):
    if not isinstance(feature_order, (tuple, list)) or tuple(feature_order) != FEATURE_ORDER:
        raise ValueError('incompatible feature order')


def _matrix(features):
    raw = np.asarray(features, dtype=object)
    if raw.ndim != 2 or len(raw) == 0 or raw.shape[1] != len(FEATURE_ORDER):
        raise ValueError(f'expected a nonempty matrix with {len(FEATURE_ORDER)} features')
    error = 'features must be finite or explicit NaN'
    if any(not isinstance(v, Real) or isinstance(v, (bool, np.bool_)) for v in raw.flat):
        raise ValueError(error)
    try:
        x = raw.astype(float)
    except (OverflowError, ValueError):
        raise ValueError(error) from None
    if np.isinf(x).any():
        raise ValueError(error)
    return x


def fit_model(features, y, *, feature_order=FEATURE_ORDER):
    """Return a JSON-ready artifact; callers must supply only the fixed training season."""
    _check_order(feature_order)
    x = _matrix(features)
    labels = np.asarray(y, dtype=object)
    if (labels.shape != (len(x),) or any(not isinstance(v, (Real, np.bool_)) or v not in (0, 1)
                                         for v in labels) or len(set(labels)) != 2):
        raise ValueError('expected both binary outcomes and one per training row')
    missing = np.isnan(x).sum(axis=0)
    for name, count in zip(FEATURE_ORDER, missing, strict=True):
        if count == len(x):
            raise ValueError(f'no training median for {name}')
    # Store learned medians even on complete training input for explicit future NaNs.
    pipeline = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(**_FIT))
    pipeline.fit(x, labels.astype(int))
    imputer, scaler, classifier = (step[1] for step in pipeline.steps)
    doc = {
        'schema': MODEL_SCHEMA, 'train_season': TRAIN, 'feature_order': list(FEATURE_ORDER), 'fit': _PROTOCOL.copy(),
        'training': {'n': len(x), 'missing_by_feature': dict(zip(FEATURE_ORDER, missing.tolist(), strict=True))},
        'median': imputer.statistics_.tolist(), 'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
        'coefficients': classifier.coef_[0].tolist(), 'intercept': float(classifier.intercept_[0]),
    }
    model_from_document(doc)
    return doc


@dataclass(frozen=True)
class FrozenModel:
    median: tuple[float, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float

    def predict_proba(self, features, *, feature_order):
        """Return a one-dimensional array of home-win probabilities in input row order."""
        _check_order(feature_order)
        x = _matrix(features)
        with np.errstate(over='ignore', invalid='ignore'):
            logits = ((np.where(np.isnan(x), self.median, x) - self.mean) / self.scale) @ self.coefficients
            logits += self.intercept
        if not np.isfinite(logits).all():
            raise ValueError('non-finite frozen model score')
        return expit(logits)

    def predict_one(self, features, *, feature_order):
        """Return a scalar home-win probability for one ordered feature vector."""
        return float(self.predict_proba([features], feature_order=feature_order)[0])


def _number(value):
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def model_from_document(doc):
    """Validate a JSON-ready artifact and return a predictor without filesystem access."""
    if not isinstance(doc, dict) or doc.keys() != {
        'schema', 'train_season', 'feature_order', 'fit', 'training', 'median', 'mean', 'scale',
        'coefficients', 'intercept',
    }:
        raise ValueError('invalid Rouse model fields')
    fit = doc['fit']
    if (doc['schema'] != MODEL_SCHEMA or doc['train_season'] != TRAIN
            or doc['feature_order'] != list(FEATURE_ORDER)
            or not isinstance(fit, dict) or fit != _PROTOCOL
            or any(type(fit[k]) is not type(v) for k, v in _PROTOCOL.items())):
        raise ValueError('incompatible Rouse model protocol')
    training = doc['training']
    if not isinstance(training, dict) or training.keys() != {'n', 'missing_by_feature'}:
        raise ValueError('invalid Rouse training metadata')
    count, missing = training['n'], training['missing_by_feature']
    if (type(count) is not int or count < 2 or not isinstance(missing, dict) or missing.keys() != set(FEATURE_ORDER)
            or any(type(value) is not int or not 0 <= value < count for value in missing.values())):
        raise ValueError('invalid Rouse training coverage')

    def vector(key):
        values = doc[key]
        if (not isinstance(values, list) or len(values) != len(FEATURE_ORDER)
                or not all(map(_number, values))):
            raise ValueError(f'invalid Rouse model {key}')
        return tuple(map(float, values))

    median, mean, scale, coefficients = map(vector, ('median', 'mean', 'scale', 'coefficients'))
    if min(scale) <= 0 or not _number(doc['intercept']):
        raise ValueError('invalid Rouse model scale or intercept')
    return FrozenModel(median, mean, scale, coefficients, float(doc['intercept']))


def load_model(path):
    """Read a validated numeric artifact without executing serialized code."""
    from src.predictions.prospective_candidate import _unique_keys

    with Path(path).open(encoding='utf-8') as stream:
        return model_from_document(json.load(stream, object_pairs_hook=_unique_keys))


def save_model(path, document):
    """Validate and create a new artifact, never replacing an existing path."""
    from src.predictions.prospective_candidate import _seal

    model_from_document(document)
    _seal(Path(path), document)


def _by_game(rows, game_of):
    partitions = {season: {} for season in (TRAIN, EVALUATION)}
    seen = set()
    for row in sorted(rows, key=lambda item: (game_of(item).tip, game_of(item).game_id)):
        game = game_of(row)
        if game.game_id in seen or game.season not in partitions:
            raise ValueError('duplicate game ID or unexpected comparison season')
        seen.add(game.game_id)
        partitions[game.season][game.game_id] = row
    return partitions


def compare_rows(adapted_rows, mvp_rows, final_coverage):
    """Return the standalone artifact and exploratory, same-game comparison report."""
    from src.predictions.team_player_mvp import _fit_l1
    from src.predictions.temporal_pilot import _losses, _metrics, paired_log_loss

    adapted = _by_game(adapted_rows, lambda row: row.game)
    mvp = _by_game(mvp_rows, lambda row: row.base.game)
    common, coverage = {}, {}
    for season in (TRAIN, EVALUATION):
        common[season] = [gid for gid in adapted[season] if gid in mvp[season]]
        if any(adapted[season][gid].game != mvp[season][gid].base.game for gid in common[season]):
            raise ValueError('comparison game metadata disagree')
        coverage[season] = final_coverage[season] | {
            'rouse_adapted': len(adapted[season]), 'team_player_mvp': len(mvp[season]),
            'common': len(common[season]),
        }
    train, evaluation = (list(adapted[season].values()) for season in (TRAIN, EVALUATION))
    if not train or not evaluation or max(row.game.day for row in train) >= min(row.game.day for row in evaluation):
        raise ValueError('training dates must precede evaluation dates and both seasons need eligible rows')
    if not common[TRAIN] or not common[EVALUATION]:
        raise ValueError('both seasons need common comparison rows')

    def labels(rows):
        return np.array([row.game.home_win for row in rows])

    def fit(rows):
        return fit_model([row.features for row in rows], labels(rows))

    def probabilities(document, rows):
        return model_from_document(document).predict_proba([row.features for row in rows], feature_order=FEATURE_ORDER)

    doc = fit(train)
    p_full, y_full = probabilities(doc, evaluation), labels(evaluation)
    matched_train, matched_test = ([adapted[season][gid] for gid in common[season]] for season in (TRAIN, EVALUATION))
    mvp_train, mvp_test = ([mvp[season][gid] for gid in common[season]] for season in (TRAIN, EVALUATION))
    y = labels(matched_test)
    estimates = {
        'rouse_adapted': probabilities(fit(matched_train), matched_test),
        'team_player_l1': _fit_l1(mvp_train, mvp_test, lambda row: row.team_features + row.players.diff),
        'legacy_score': np.array([row.base.legacy_score for row in mvp_test]),
    }
    losses = {name: _losses(p, y) for name, p in estimates.items()}
    return doc, {
        'protocol': MODEL_SCHEMA, 'train_season': TRAIN, 'evaluation_season': EVALUATION,
        'scope': 'Exploratory regular-season results on already-seen partial evaluation data; no deployment verdict.',
        'coverage': coverage,
        'standalone': {
            'train_game_ids': list(adapted[TRAIN]), 'evaluation_game_ids': list(adapted[EVALUATION]),
            'metrics': _metrics(p_full, y_full, _losses(p_full, y_full)),
        },
        'comparison': {
            'train_game_ids': common[TRAIN], 'evaluation_game_ids': common[EVALUATION],
            'metrics': {name: _metrics(p, y, losses[name]) for name, p in estimates.items()},
            'paired_log_loss': paired_log_loss([row.game.day for row in matched_test], losses, {
                'rouse_vs_legacy': ('rouse_adapted', 'legacy_score'),
                'rouse_vs_team_player_mvp': ('rouse_adapted', 'team_player_l1'),
            }),
        },
    }


def evaluate_snapshot(path):
    """Read both cohorts in one transaction; no final or box data are written."""
    path = Path(path)
    if not path.is_file():
        raise ValueError('snapshot file does not exist')
    from src.predictions.rouse_features import ADAPTED_FEATURE_NAMES
    from src.predictions.rouse_snapshot import load_training_rows
    from src.predictions.team_player_mvp import build_cohort, load_games, load_player_boxes, load_team_metrics

    _check_order(ADAPTED_FEATURE_NAMES)
    seasons = TRAIN, EVALUATION
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        games, status = load_games(db, seasons)
        coverage = {season: {key: n for key, n in counts.items() if key not in ('scored', 'insufficient_history')}
                    for season, counts in status.items()}
        adapted = list(load_training_rows(db, seasons))
        by_id = {game.game_id: game for game in games}
        if any(by_id.get(row.game.game_id) != row.game for row in adapted):
            raise ValueError('Rouse row does not match a valid regular-season final')
        mvp = build_cohort(games, load_team_metrics(db, seasons), load_player_boxes(db, seasons))
    return compare_rows(adapted, mvp, coverage)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', required=True, type=Path, help='path to a disposable SQLite snapshot (read-only)')
    parser.add_argument('--out', type=Path, help='optionally create a new standalone numeric JSON artifact')
    args = parser.parse_args(argv)
    try:
        doc, report = evaluate_snapshot(args.db)
        payload = json.dumps(report, indent=2, allow_nan=False)
        if args.out is not None:
            save_model(args.out, doc)
    except (OSError, sqlite3.Error, ValueError) as error:
        print(f'Rouse adapted: {str(error).rstrip(".")}.', file=sys.stderr)
        return 2
    print(payload)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
