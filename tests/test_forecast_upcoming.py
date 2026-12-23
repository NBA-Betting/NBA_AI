"""Upcoming forecasts through Flask, with a disposable database and registry."""

from contextlib import closing
from datetime import datetime, timezone
import json
import sqlite3
from types import SimpleNamespace

import pytest

from src.forecast_jobs.service import ForecastJobService
from src.forecast_runtime.app import create_forecast_runtime
from src.web_app import app as web_app
from src import utils


URL = "/api/forecast/upcoming"
SEASON = "2025-2026"
LINEAR_RUN = "a" * 32
TREE_RUN = "b" * 32


@pytest.fixture
def upcoming(tmp_path, monkeypatch):
    path = tmp_path / "schedule.sqlite"
    root = tmp_path / "forecast"
    monkeypatch.setattr(web_app, "DB_PATH", str(path))
    # Saturday night in ET; the window crosses the spring DST transition.
    now = datetime(2026, 3, 8, 3, tzinfo=timezone.utc)
    monkeypatch.setattr(utils, "get_utc_now", lambda: now)
    monkeypatch.setattr(utils, "get_current_eastern_datetime", lambda: now.astimezone(utils.get_eastern_tz()))
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE Games (game_id TEXT PRIMARY KEY, date_time_utc TEXT,
                away_team TEXT, home_team TEXT, status INTEGER, status_text TEXT,
                season TEXT, season_type TEXT);
            CREATE TABLE Predictions (game_id TEXT, predictor TEXT,
                prediction_set TEXT, PRIMARY KEY (game_id, predictor));
        """)
        for game, tipoff, status, text, season, kind in [
            ("tomorrow", "08T23:00:00Z", 1, None, SEASON, "Post Season"),
            ("today", "08T04:00:00Z", 1, "Scheduled", SEASON, "Regular Season"),
            ("aaa-today", "08T04:00:00Z", 1, "Scheduled", SEASON, "Regular Season"),
            ("last-day", "14T03:59:59Z", 1, "Scheduled", SEASON, "Regular Season"),
            ("outside", "14T04:00:00Z", 1, "Scheduled", SEASON, "Regular Season"),
            ("past", "08T02:59:59Z", 1, "Scheduled", SEASON, "Regular Season"),
            ("at-tipoff", "08T03:00:00Z", 1, "Scheduled", SEASON, "Regular Season"),
            ("started", "08T23:00:00Z", 2, "Live", SEASON, "Regular Season"),
            ("postponed", "08T23:00:00Z", 1, "PPD", SEASON, "Regular Season"),
            ("preseason", "08T23:00:00Z", 1, "Scheduled", SEASON, "Pre Season"),
            ("other-season", "08T23:00:00Z", 1, "Scheduled", "2024-2025", "Regular Season"),
        ]:
            db.execute("INSERT INTO Games VALUES (?, ?, 'BOS', 'NYK', ?, ?, ?, ?)",
                       (game, f"2026-03-{tipoff}", status, text, season, kind))
        for game, predictor, payload in [
            ("today", "Linear", {"pred_home_win_pct": 0.66}),
            ("tomorrow", "Linear", {"_forecast_run_id": LINEAR_RUN, "pred_home_win_pct": 0.75}),
            ("tomorrow", "Tree", {"_forecast_run_id": "c" * 32, "pred_home_win_pct": 0.2}),
            ("tomorrow", "Baseline", {"_forecast_run_id": LINEAR_RUN, "pred_home_win_pct": 0.8}),
            ("aaa-today", "Linear", {"_forecast_run_id": LINEAR_RUN, "pred_home_win_pct": True}),
            ("last-day", "Linear", {"_forecast_run_id": LINEAR_RUN, "pred_home_win_pct": 1.1}),
        ]:
            db.execute("INSERT INTO Predictions VALUES (?, ?, ?)", (game, predictor, json.dumps(payload)))
        db.execute("INSERT INTO Predictions VALUES ('last-day', 'Tree', '{broken')")
    runtime = create_forecast_runtime(root)
    client = web_app.create_app("Baseline", forecast_runtime=runtime).test_client()
    return client, root, path


def publish(root):
    for model, run_id, names in [
        ("linear", LINEAR_RUN, ("scaler.json", "metadata.json", "model.joblib")),
        ("tree", TREE_RUN, ("scaler.json", "metadata.json", "home_model.json", "away_model.json")),
    ]:
        path = root / "runs" / run_id / model
        path.mkdir(parents=True)
        for name in names:
            (path / name).write_text("fixture", encoding="utf-8")
    manifest = root / "active-bundles.json"
    manifest.write_text(json.dumps({"linear": {"run_id": LINEAR_RUN, "operation": "train_ridge"},
                                    "tree": {"run_id": TREE_RUN, "operation": "train_xgboost"}}), encoding="utf-8")
    return manifest


def game(game_id, short_tipoff, predictions=()):
    return {"game_id": game_id, "tipoff_utc": f"2026-03-{short_tipoff}", "away_team": "BOS",
            "home_team": "NYK", "predictions": list(predictions)}


def check(response, status, body):
    assert response.status_code == status
    assert response.headers["Cache-Control"] == "no-store"
    assert response.is_json
    assert response.json == body


def test_published_predictions_match_the_active_run_and_seven_eastern_days(upcoming):
    client, root, path = upcoming
    manifest = publish(root)
    before = path.read_bytes(), manifest.read_bytes()
    check(client.get(URL + "?season=Current", headers={"Origin": "https://other.test"}), 200, {
        "season": SEASON, "days": 7, "published_models": ["Linear", "Tree"], "games": [
            game("aaa-today", "08T04:00:00Z"), game("today", "08T04:00:00Z"),
            game("tomorrow", "08T23:00:00Z", [{"predictor": "Linear", "home_win_probability": 0.75}]),
            game("last-day", "14T03:59:59Z"),
        ],
    })
    assert (path.read_bytes(), manifest.read_bytes()) == before
    assert not (root / "owner.lock").exists()


def test_unpublished_schedule_and_missing_predictions_table(upcoming):
    client, root, path = upcoming
    check(client.get(URL + "?season=2024-2025"), 200, {
        "season": "2024-2025", "days": 7, "published_models": [],
        "games": [game("other-season", "08T23:00:00Z")],
    })
    assert not root.exists()
    publish(root)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TABLE Predictions")
    check(client.get(URL), 200, {"season": SEASON, "days": 7, "published_models": ["Linear", "Tree"],
        "games": [game("aaa-today", "08T04:00:00Z"), game("today", "08T04:00:00Z"),
                  game("tomorrow", "08T23:00:00Z"), game("last-day", "14T03:59:59Z")]})


@pytest.mark.parametrize("suffix,host,peer,status,error", [
    ("", "remote.test", "127.0.0.1", 403, "unsafe_request"),
    ("", "localhost", "192.0.2.1", 403, "unsafe_request"),
    ("?season=2020-2022", "localhost", "127.0.0.1", 400, "invalid_season"),
    ("", "localhost", "127.0.0.1", 503, "unavailable"),
])
def test_rejected_requests_do_not_change_storage(upcoming, suffix, host, peer, status, error):
    client, root, path = upcoming
    manifest = publish(root)
    manifest.write_text("{invalid", encoding="utf-8")
    before = path.read_bytes(), manifest.read_bytes()
    check(client.get(URL + suffix, headers={"Host": host, "X-Forwarded-Host": "localhost",
                                           "X-Forwarded-For": "127.0.0.1"},
                     environ_overrides={"REMOTE_ADDR": peer}), status, {"error": error})
    assert (path.read_bytes(), manifest.read_bytes()) == before


def test_legacy_injected_runtime_keeps_catalog_and_jobs(upcoming):
    _, root, _ = upcoming
    runtime = SimpleNamespace(service=ForecastJobService(root, {}), catalog=lambda: [])
    client = web_app.create_app("Baseline", forecast_runtime=runtime).test_client()
    check(client.get("/api/forecast/catalog"), 200, {"operations": []})
    check(client.get("/api/forecast/jobs"), 200, {"jobs": []})
    check(client.get(URL), 200, {"season": SEASON, "days": 7, "published_models": [],
        "games": [game("aaa-today", "08T04:00:00Z"), game("today", "08T04:00:00Z"),
                  game("tomorrow", "08T23:00:00Z"), game("last-day", "14T03:59:59Z")]})
    assert not root.exists()


def test_published_forecast_survives_daily_refresh_in_the_same_second(upcoming, tmp_path, monkeypatch):
    from datetime import timedelta
    from src.database_updater import database_update_manager
    from src.pipeline import orchestrator
    from src.predictions import prediction_manager as manager

    client, root, path = upcoming
    publish(root)
    now = datetime.now(timezone.utc).replace(microsecond=123456)
    stamp = manager.pd.Timestamp(now)
    monkeypatch.setattr(manager, "pd", SimpleNamespace(
        Timestamp=SimpleNamespace(now=lambda **_: stamp), to_datetime=manager.pd.to_datetime,
    ))
    monkeypatch.setattr(utils, "get_utc_now", lambda: now)
    monkeypatch.setattr(orchestrator, "get_utc_now", lambda: now)
    monkeypatch.setattr(orchestrator, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(database_update_manager, "update_pre_game_data", lambda *_: None)
    model = tmp_path / "models/linear/model.joblib"
    model.parent.mkdir(parents=True)
    model.touch()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "UPDATE Games SET date_time_utc=?, status_text=\x27Scheduled\x27 WHERE game_id=\x27tomorrow\x27",
            ((now + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ"),),
        )
        db.execute("ALTER TABLE Predictions ADD COLUMN prediction_datetime TEXT")
        db.execute("UPDATE Predictions SET prediction_datetime=?", (now.isoformat(),))
        db.execute("CREATE TABLE Betting (game_id TEXT, espn_current_spread REAL, espn_current_total REAL)")

    def published_predictions():
        response = client.get(URL + "?season=" + SEASON)
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-store"
        return next(g["predictions"] for g in response.json["games"] if g["game_id"] == "tomorrow")

    monkeypatch.setattr(manager, "make_pre_game_predictions",
                        lambda ids, *a, **k: {gid: {"pred_home_win_pct": 0.25} for gid in ids})
    daily = orchestrator.PipelineOrchestrator(SEASON, str(path))
    assert daily._stage_generate_predictions(["tomorrow"], False)["status"] == "ok"
    tagged = {"pred_home_win_pct": 0.75, "_forecast_run_id": LINEAR_RUN}
    manager.save_predictions({"tomorrow": tagged}, "Linear", db_path=str(path))
    expected = [{"predictor": "Linear", "home_win_probability": 0.75}]
    assert published_predictions() == expected
    assert daily._stage_generate_predictions(["tomorrow"], False)["status"] == "ok"
    with closing(sqlite3.connect(path)) as db:
        payload, = db.execute(
            "SELECT prediction_set FROM Predictions WHERE game_id=\x27tomorrow\x27 AND predictor=\x27Linear\x27"
        ).fetchone()
        assert json.loads(payload) == {"pred_home_win_pct": 0.25}
    assert published_predictions() == expected
