from datetime import date, datetime, timezone
import sqlite3

import pytest

from src.predictions.prediction_engines import rouse_predictor
from src.predictions.rouse_model import FEATURE_ORDER, fit_model, save_model
from src.predictions.rouse_snapshot import RouseFixture


def test_predictions_are_probability_only_and_source_is_read_only(tmp_path, monkeypatch):
    db = tmp_path / 'snapshot.sqlite'
    stamp = '2099-01-03T02:00:00+00:00'
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE Games (game_id TEXT PRIMARY KEY, date_time_utc TEXT)')
        conn.executemany('INSERT INTO Games VALUES (?, ?)', [('yes', stamp), ('skip', stamp)])
    model = tmp_path / 'model.json'
    x = [tuple(float(n) + i for i in range(len(FEATURE_ORDER))) for n in range(20)]
    save_model(model, fit_model(x, [0] * 10 + [1] * 10))
    tip = datetime.fromisoformat(stamp)
    calls = []

    def score(connection, *, day):
        calls.append(day)
        with pytest.raises(sqlite3.OperationalError, match='readonly'):
            connection.execute('DELETE FROM Games')
        return tip, [RouseFixture('yes', tip, 'BOS', 'NYK', x[11]),
                     RouseFixture('skip', tip, 'CLE', 'ATL', None)]

    monkeypatch.setattr(rouse_predictor, 'score_features_for_day', score)
    predictor = rouse_predictor.RousePredictor([model], db_path=db)
    before = db.read_bytes()
    output = predictor.make_pre_game_predictions(['yes', 'skip', 'unknown'])
    assert calls == [date(2099, 1, 2)]
    assert set(output) == {'yes'}
    assert set(output['yes']) == {'pred_home_win_pct'}
    assert 0 <= output['yes']['pred_home_win_pct'] <= 1
    assert set(predictor.skipped) == {'skip', 'unknown'}
    assert db.read_bytes() == before


def test_rouse_is_registered_without_replacing_default(tmp_path):
    from src.forecast_runtime.inference import selected_predictor_overlay
    from src.predictions import prediction_manager as manager

    assert manager.determine_predictor_class(None)[1] == 'Tree'
    assert manager.determine_predictor_class('Rouse') == (rouse_predictor.RousePredictor, 'Rouse')
    original = manager.PREDICTORS_CONFIG
    with selected_predictor_overlay({'rouse': tmp_path}):
        assert manager.PREDICTORS_CONFIG['Rouse']['model_paths'] == [str(tmp_path / 'model.json')]
        assert manager.PREDICTORS_CONFIG['Tree'] == original['Tree']
    assert manager.PREDICTORS_CONFIG is original


def test_predictor_refuses_missing_artifact(tmp_path):
    with pytest.raises(ValueError, match='one frozen model'):
        rouse_predictor.RousePredictor([], db_path=tmp_path / 'absent.sqlite')
    with pytest.raises(FileNotFoundError):
        rouse_predictor.RousePredictor([tmp_path / 'missing.json'], db_path=tmp_path / 'absent.sqlite')
