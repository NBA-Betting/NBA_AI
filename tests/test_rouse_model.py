import json
from datetime import datetime, timedelta, timezone
import sqlite3
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.predictions import rouse_model as rouse


ORDER = (
    'win_pct_diff', 'efg_diff', 'opp_efg_diff', 'ft_rate_diff', 'rest_days_diff',
    'back_to_back_diff', 'games_last7_diff', 'top5_share_diff', 'top7_share_diff',
    'rotation_size_diff', 'minute_continuity_diff', 'starter_continuity_diff',
    'rotation_volatility_diff', 'scoring_concentration_diff', 'weighted_participation_diff',
)


@pytest.fixture
def examples():
    rng = np.random.default_rng(54)
    x = rng.normal(size=(400, len(ORDER)))
    y = (x[:, 0] + .6 * x[:, 2] > .35).astype(int)
    x[::7, 0] = np.nan
    x[:, -1] = 8
    target = x[:11].copy()
    target[:, 2] += 8
    return x, y, target


def test_frozen_model_matches_reference_and_uses_training_medians(tmp_path, examples):
    x, y, target = examples
    reference = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(
        penalty='l1', C=.1, solver='liblinear', max_iter=3000, random_state=78,
    )).fit(x, y)
    doc = rouse.fit_model(x, y, feature_order=ORDER)
    assert doc['schema'] == 'nba-rouse-adapted-v1'
    assert doc['feature_order'] == list(ORDER)
    assert doc['training'] == {'n': len(x), 'missing_by_feature': dict(zip(
        ORDER, np.isnan(x).sum(axis=0).tolist(), strict=True,
    ))}
    assert doc == rouse.fit_model(x, y)
    path = tmp_path / 'candidate.json'
    rouse.save_model(path, doc)
    model = rouse.load_model(path)
    assert model == rouse.model_from_document(doc)
    assert json.loads(path.read_text(encoding='utf-8')) == doc
    np.testing.assert_allclose(model.predict_proba(target, feature_order=ORDER),
                               reference.predict_proba(target)[:, 1], rtol=0, atol=1e-14)
    assert model.predict_one(target[0], feature_order=ORDER) == pytest.approx(
        reference.predict_proba(target[:1])[0, 1], abs=1e-14,
    )
    with pytest.raises(ValueError, match='^output already exists$'):
        rouse.save_model(path, doc)
    assert json.loads(path.read_text(encoding='utf-8')) == doc
    assert list(tmp_path.iterdir()) == [path]


def test_feature_order_and_missing_fields_are_never_inferred(examples, tmp_path):
    x, y, target = examples
    with pytest.raises(ValueError, match='^incompatible feature order$'):
        rouse.fit_model(x, y, feature_order=ORDER[::-1])
    path = tmp_path / 'candidate.json'
    rouse.save_model(path, rouse.fit_model(x, y))
    model = rouse.load_model(path)
    for features, order, error in (
        (target, ORDER[::-1], 'incompatible feature order'),
        (target[:, :-1], ORDER, 'expected a nonempty matrix with 15 features'),
        (np.full_like(target, np.inf), ORDER, 'features must be finite or explicit NaN'),
        (np.full(target.shape, None), ORDER, 'features must be finite or explicit NaN'),
        (target.astype(str), ORDER, 'features must be finite or explicit NaN'),
    ):
        with pytest.raises(ValueError, match=f'^{error}$'):
            model.predict_proba(features, feature_order=order)


def test_fit_rejects_unlearnable_median_or_outcomes(examples):
    x, y, _ = examples
    x[:, 2] = np.nan
    with pytest.raises(ValueError, match='^no training median for opp_efg_diff$'):
        rouse.fit_model(x, y)
    x[:, 2] = 0
    for labels in (np.ones_like(y), y[:-1], list(map(str, y)), np.where(y, 2, 0)):
        with pytest.raises(ValueError, match='^expected both binary outcomes and one per training row$'):
            rouse.fit_model(x, labels)


@pytest.mark.parametrize('change', [
    {'schema': 'other'}, {'train_season': '2026-2027'}, {'feature_order': list(ORDER[::-1])},
    {'mean': [0] * 14}, {'scale': [1] * 14 + [0]}, {'coefficients': [0] * 14 + [True]},
    {'intercept': '1'}, {'intercept': float('inf')}, {'intercept': 10**500},
    {'training': {'n': 400, 'missing_by_feature': {}}}, {'extra': 0},
])
def test_load_rejects_artifact_mutations(change, tmp_path, examples):
    x, y, _ = examples
    path = tmp_path / 'invalid.json'
    payload = json.dumps(rouse.fit_model(x, y) | change)
    path.write_text(payload, encoding='utf-8')
    with pytest.raises(ValueError):
        rouse.load_model(path)
    assert path.read_text(encoding='utf-8') == payload


def test_duplicate_keys_and_invalid_save(tmp_path, examples):
    x, y, _ = examples
    doc = rouse.fit_model(x, y)
    protocol = {'penalty': 'l1', 'C': .1, 'solver': 'liblinear', 'max_iter': 3000, 'random_state': 78,
                'imputation': 'median', 'scaling': 'standard', 'positive_class': 'home_win'}
    assert doc['fit'] == protocol
    wrong_fit = tmp_path / 'wrong-fit.json'
    wrong_fit.write_text(json.dumps(doc | {'fit': protocol | {'max_iter': 3000.0}}), encoding='utf-8')
    with pytest.raises(ValueError, match='^incompatible Rouse model protocol$'):
        rouse.load_model(wrong_fit)
    invalid = tmp_path / 'invalid.json'
    with pytest.raises(ValueError):
        rouse.save_model(invalid, doc | {'scale': [False] * len(ORDER)})
    assert not invalid.exists()
    duplicate = tmp_path / 'duplicate.json'
    duplicate.write_text('{"intercept": 0, ' + json.dumps(doc)[1:], encoding='utf-8')
    with pytest.raises(ValueError, match='^duplicate frozen model JSON field$'):
        rouse.load_model(duplicate)


def test_comparison_refits_on_identical_train_rows_and_scores_identical_eval_rows(monkeypatch):
    from src.predictions import team_player_mvp as mvp, temporal_pilot as temporal

    def game(index, season):
        year = int(season[:4])
        tip = datetime(year, 11, 1, 12, tzinfo=timezone.utc) + timedelta(days=8 * index)
        return temporal.Game(f'{year}-{index}', tip, season, 'H', 'A', 100 + index % 2, 101 - index % 2)

    games = [game(i, s) for s in mvp.SEASONS for i in range(6)]
    adapted = [SimpleNamespace(game=g, features=(float(i),) * len(ORDER))
               for i, g in enumerate(games) if i % 6 != 5]
    original = [SimpleNamespace(base=SimpleNamespace(game=g, legacy_score=.4),
                                team_features=(1.,), players=SimpleNamespace(diff=(2.,)))
                for i, g in enumerate(games) if i % 6 != 4]
    calls = []
    original_fit = rouse.fit_model

    def capture_rouse(x, y, **kwargs):
        calls.append(('rouse', list(y), [row[0] for row in x]))
        return original_fit(x, y, **kwargs)

    def capture_mvp(train, evaluation, columns):
        assert all(columns(row) == (1., 2.) for row in train + evaluation)
        calls.append(('mvp', [row.base.game.game_id for row in train],
                      [row.base.game.game_id for row in evaluation]))
        return np.full(len(evaluation), .6)

    monkeypatch.setattr(rouse, 'fit_model', capture_rouse)
    monkeypatch.setattr(mvp, '_fit_l1', capture_mvp)
    coverage = {season: {'valid_finals': 6} for season in mvp.SEASONS}
    doc, report = rouse.compare_rows(adapted, original, coverage)
    train_ids = [g.game_id for g in games[:4]]
    eval_ids = [g.game_id for g in games[6:10]]
    assert calls == [('rouse', [0, 1, 0, 1, 0], [0., 1., 2., 3., 4.]),
                     ('rouse', [0, 1, 0, 1], [0., 1., 2., 3.]), ('mvp', train_ids, eval_ids)]
    assert doc['training']['n'] == report['standalone']['metrics']['n'] == 5
    assert report['comparison']['train_game_ids'] == train_ids
    assert report['comparison']['evaluation_game_ids'] == eval_ids
    assert set(report['comparison']['metrics']) == {'rouse_adapted', 'team_player_l1', 'legacy_score'}
    assert all(m['n'] == 4 for m in report['comparison']['metrics'].values())
    assert report['comparison']['paired_log_loss']['week_blocks'] == 4
    for season in mvp.SEASONS:
        assert report['coverage'][season] == {'valid_finals': 6, 'rouse_adapted': 5,
                                               'team_player_mvp': 5, 'common': 4}


def test_cli_rejects_missing_db_without_creating_output(tmp_path, capsys):
    out = tmp_path / 'candidate.json'
    db = tmp_path / 'missing.sqlite'
    assert rouse.main(['--db', str(db), '--out', str(out)]) == 2
    assert capsys.readouterr() == ('', 'Rouse adapted: snapshot file does not exist.\n')
    assert list(tmp_path.iterdir()) == []


def test_cli_uses_read_only_transaction_and_never_replaces_output(monkeypatch, capsys, tmp_path):
    from src.predictions import team_player_mvp as mvp, temporal_pilot as temporal

    db = tmp_path / 'snapshot.sqlite'
    with sqlite3.connect(db) as connection:
        connection.execute('CREATE TABLE fixture (id TEXT)')
    connection.close()
    before = db.read_bytes()
    games = [temporal.Game(f'{season}-{i}', datetime(int(season[:4]), 11, 1+i, 12, tzinfo=timezone.utc),
                           season, 'H', 'A', 100+i, 101-i)
             for season in mvp.SEASONS for i in range(2)]
    adapter = ModuleType('src.predictions.rouse_snapshot')

    def adapted(connection, seasons):
        assert connection.in_transaction and seasons == mvp.SEASONS
        with pytest.raises(sqlite3.OperationalError, match='readonly'):
            connection.execute("INSERT INTO fixture VALUES ('not allowed')")
        return [SimpleNamespace(game=g, features=(float(i),) * len(ORDER)) for i, g in enumerate(games)]

    adapter.load_training_rows = adapted
    monkeypatch.setitem(sys.modules, adapter.__name__, adapter)
    monkeypatch.setattr(mvp, 'load_games', lambda connection, seasons: (
        games, {season: {'valid_finals': 2} for season in seasons},
    ))
    monkeypatch.setattr(mvp, 'load_team_metrics', lambda *args: {})
    monkeypatch.setattr(mvp, 'load_player_boxes', lambda *args: {})
    monkeypatch.setattr(mvp, 'build_cohort', lambda *args: [
        SimpleNamespace(base=SimpleNamespace(game=g, legacy_score=.4),
                        team_features=(float(i),), players=SimpleNamespace(diff=(2.,)))
        for i, g in enumerate(games)
    ])
    out = tmp_path / 'candidate.json'
    args = ['--db', str(db), '--out', str(out)]
    assert rouse.main(args) == 0
    result = capsys.readouterr()
    assert result.err == ''
    assert json.loads(result.out)['comparison']['metrics']['rouse_adapted']['n'] == 2
    payload = out.read_bytes()
    assert rouse.load_model(out).predict_one([0.] * len(ORDER), feature_order=ORDER) == .5
    assert rouse.main(args) == 2
    assert capsys.readouterr() == ('', 'Rouse adapted: output already exists.\n')
    assert out.read_bytes() == payload
    assert db.read_bytes() == before
    assert set(tmp_path.iterdir()) == {out, db}
