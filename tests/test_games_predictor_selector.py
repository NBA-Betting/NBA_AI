"""Games page model selector: /get-game-data?predictor= and /predictors."""

import json
import sqlite3
from contextlib import closing
from datetime import timedelta

import pytest

from tests.test_game_results_browser_e2e import GAME, PLAYERS, SCHEMA


def seed(db_path, predictions):
    from src.utils import determine_current_season, get_utc_now

    tip = get_utc_now().replace(hour=0, minute=30, second=0, microsecond=0) - timedelta(days=2)
    predicted = (tip - timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S")
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript(SCHEMA)
        db.execute(
            "INSERT INTO Games VALUES (?, ?, 'BOS', 'NYK', 3, 'Final', ?, 'Regular Season', 1, 1, 1)",
            (GAME, tip.strftime("%Y-%m-%dT%H:%M:%SZ"), determine_current_season()),
        )
        db.execute(
            "INSERT INTO GameStates VALUES (?, 500, ?, 'BOS', 'NYK', 'PT00M00.00S', 4, 120, 99, 219, 21, 1, ?)",
            (GAME, tip.date().isoformat(), json.dumps(PLAYERS)),
        )
        for predictor, prediction_set in predictions.items():
            db.execute("INSERT INTO Predictions VALUES (?, ?, ?, ?)",
                       (GAME, predictor, predicted, json.dumps(prediction_set)))
    return tip


PREDICTIONS = {
    "Tree": {"pred_home_score": 114.0, "pred_away_score": 106.0, "pred_home_win_pct": 0.68},
    "Rouse": {"pred_home_win_pct": 0.73},
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    from src import database, utils
    from src.utils import utc_to_user_tz
    from src.web_app import app as web

    db_path = tmp_path / "games.sqlite"
    tip = seed(db_path, PREDICTIONS)
    monkeypatch.setattr(database, "DB_PATH", str(db_path))
    monkeypatch.setattr(web, "DB_PATH", str(db_path))
    monkeypatch.setattr(utils.NBATeamConverter, "absolute_db_path", str(db_path))
    test_client = web.create_app("Tree").test_client()
    test_client.tip_date = utc_to_user_tz(tip, None).strftime("%Y-%m-%d")
    test_client.db_path = db_path
    return test_client


def games(client, **params):
    response = client.get("/get-game-data", query_string={"date": client.tip_date, **params})
    assert response.status_code == 200
    return response.get_json()


def test_default_predictor_used_when_absent(client):
    game = games(client)[0]
    assert game["pred_win_pct"] == "68%"
    assert game["pred_spread"] != ""


def test_probability_only_predictor_has_win_pct_and_no_spread(client):
    game = games(client, predictor="Rouse")[0]
    assert (game["pred_winner"], game["pred_win_pct"]) == ("BOS", "73%")
    assert game["pred_spread"] == ""
    assert game["pred_home_score"] == game["pred_away_score"] == ""


def test_predictor_applies_to_game_id_detail(client):
    response = client.get("/get-game-data", query_string={"game_id": GAME, "predictor": "Rouse"})
    assert response.get_json()[0]["pred_win_pct"] == "73%"


def test_unknown_predictor_is_rejected_and_changes_nothing(client):
    with closing(sqlite3.connect(client.db_path)) as db:
        before = db.execute("SELECT * FROM Predictions ORDER BY predictor").fetchall()
    for bad in ["Nope", "x'; DROP TABLE Predictions;--", "tree", ""]:
        response = client.get("/get-game-data", query_string={"date": client.tip_date, "predictor": bad})
        assert response.status_code == 400, bad
        assert "predictor" in response.get_json()["error"].lower()
    with closing(sqlite3.connect(client.db_path)) as db:
        assert db.execute("SELECT * FROM Predictions ORDER BY predictor").fetchall() == before


def test_predictors_lists_only_published_models_plus_default(client, tmp_path):
    assert client.get("/predictors").get_json() == {"default": "Tree", "predictors": ["Rouse", "Tree"]}
    with closing(sqlite3.connect(client.db_path)) as db, db:
        db.execute("DELETE FROM Predictions WHERE predictor = 'Rouse'")
        db.execute("DELETE FROM Predictions WHERE predictor = 'Tree'")
    # Default is always offered even without rows
    assert client.get("/predictors").get_json() == {"default": "Tree", "predictors": ["Tree"]}


def test_home_date_links_keep_predictor(client):
    html = client.get("/", query_string={"date": client.tip_date, "predictor": "Rouse"}).get_data(as_text=True)
    assert html.count("predictor=Rouse") >= 2  # prev and next arrows
    assert 'data-query-predictor="Rouse"' in html
    bad = client.get("/", query_string={"predictor": "Nope"}).get_data(as_text=True)
    assert "predictor=Nope" not in bad
