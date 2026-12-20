"""Regression tests for prediction failures and coverage reporting."""

import json
import sqlite3
from datetime import datetime, timezone

import pytest

from src.pipeline import orchestrator
from src.predictions import prediction_manager
from src.database_updater import database_update_manager


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    db_path = tmp_path / "pipeline.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.execute("""CREATE TABLE Predictions (
            game_id TEXT, predictor TEXT, prediction_datetime TEXT,
            prediction_set TEXT, PRIMARY KEY (game_id, predictor))""")
        conn.execute("""CREATE TABLE Games (
            game_id TEXT, status INTEGER, date_time_utc TEXT,
            season TEXT DEFAULT '2026-2027', season_type TEXT DEFAULT 'Regular Season',
            status_text TEXT DEFAULT 'Scheduled')""")
        conn.execute("CREATE TABLE Betting (game_id TEXT, espn_current_spread REAL, espn_current_total REAL)")
        conn.execute("CREATE TABLE Features (game_id TEXT PRIMARY KEY, feature_set TEXT)")
        conn.executemany(
            "INSERT INTO Games (game_id, status, date_time_utc) VALUES (?, 1, '2099-10-20T23:00:00Z')",
            [("0022600001",), ("0022600002",)],
        )
    # Baseline needs no files, so exercise failures without loading ML runtimes.
    monkeypatch.setattr(orchestrator, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(database_update_manager, "update_pre_game_data", lambda *args: None)
    return orchestrator.PipelineOrchestrator("2026-2027", str(db_path))


@pytest.mark.parametrize("raises", [True, False])
def test_zero_predictions_cannot_report_success(pipeline, monkeypatch, raises):
    def predict(*args, **kwargs):
        if raises:
            raise ValueError("missing features")
        return {}

    monkeypatch.setattr(prediction_manager, "make_pre_game_predictions", predict)
    monkeypatch.setattr(pipeline, "_stage_refresh_injuries", lambda _: {"status": "ok"})
    monkeypatch.setattr(pipeline, "_stage_refresh_betting", lambda _: {"status": "ok"})
    monkeypatch.setattr(
        pipeline, "_stage_find_todays_games",
        lambda: {"status": "ok", "game_ids": ["0022600001"]},
    )

    result = pipeline.run_pre_game()

    assert result["status"] != "success"
    assert result["predictions_generated"] == 0
    assert result["errors"]
    with sqlite3.connect(pipeline.db_path) as conn:
        status, errors = conn.execute("SELECT status, errors FROM PipelineRuns").fetchone()
    assert status != "success"
    assert json.loads(errors)


def test_partial_prediction_coverage_is_reported(pipeline, monkeypatch):
    """A game a predictor fails to predict without saying why is an error."""
    monkeypatch.setattr(
        prediction_manager, "make_pre_game_predictions",
        lambda *args, **kwargs: {"0022600001": {}},
    )
    result = pipeline._stage_generate_predictions(["0022600001", "0022600002"], False)
    assert result["status"] == "partial"
    assert "0022600002" in result["error"]


def test_deliberately_skipped_games_are_warnings(pipeline, monkeypatch):
    """A game the predictor skips with a reason (e.g. Phase3 before a team
    has 3 games this season) is a warning, not an error."""

    def predict(game_ids, name, save=True, skipped=None):
        skipped["0022600002"] = "fewer than 3 games this season"
        return {"0022600001": {}}

    monkeypatch.setattr(prediction_manager, "make_pre_game_predictions", predict)
    result = pipeline._stage_generate_predictions(["0022600001", "0022600002"], False)
    assert result["status"] == "ok"
    assert result["error"] is None
    assert "0022600002" in result["warning"]


@pytest.mark.parametrize("mode", ["pre-game", "full"])
def test_cli_returns_failure_for_pipeline_errors(pipeline, monkeypatch, mode, capsys):
    run = {"errors": ["Tree: missing features"], "warnings": [], "total_time": 0}
    monkeypatch.setattr(orchestrator, "PipelineOrchestrator", lambda **_: pipeline)
    monkeypatch.setattr(pipeline, "run_pre_game", lambda **_: run)
    monkeypatch.setattr(
        pipeline, "run_full",
        lambda **_: {"post_game": run, "pre_game": run, "total_time": 0},
    )
    monkeypatch.setattr(orchestrator.sys, "argv", ["orchestrator", "--mode", mode])
    assert orchestrator.main() == 1
    assert "ERROR: Tree: missing features" in capsys.readouterr().out


def test_existing_forecasts_refresh_and_started_games_are_preserved(pipeline, monkeypatch):
    old = {"pred_home_score": 100, "pred_away_score": 90}
    new = {"pred_home_score": 110, "pred_away_score": 105}
    with sqlite3.connect(pipeline.db_path) as conn:
        conn.execute("UPDATE Games SET status = 2 WHERE game_id = '0022600002'")
        conn.execute("INSERT INTO Games (game_id, status, date_time_utc) VALUES ('0022600003', 1, '2020-10-20T23:00:00Z')")
        conn.executemany(
            "INSERT INTO Predictions VALUES (?, 'Baseline', '2020-01-01', ?)",
            [(gid, json.dumps(old)) for gid in ["0022600001", "0022600002", "0022600003"]],
        )
    calls = []

    def predict(ids, name, save, skipped=None):
        calls.append((ids, name))
        return {gid: new for gid in ids}

    monkeypatch.setattr(prediction_manager, "make_pre_game_predictions", predict)
    result = pipeline._stage_generate_predictions(
        ["0022600001", "0022600002", "0022600003"], False,
    )

    assert result["status"] == "ok"
    assert calls == [(["0022600001"], "Baseline")]
    with sqlite3.connect(pipeline.db_path) as conn:
        rows = conn.execute("SELECT game_id, prediction_set FROM Predictions").fetchall()
    assert dict((gid, json.loads(pred)) for gid, pred in rows) == {
        "0022600001": new, "0022600002": old, "0022600003": old,
    }


def test_preseason_is_never_predicted(pipeline, monkeypatch):
    with sqlite3.connect(pipeline.db_path) as conn:
        conn.execute("UPDATE Games SET season_type = 'Pre Season'")
    def predict(*args, **kwargs):
        pytest.fail("Preseason predictions must not run")
    monkeypatch.setattr(prediction_manager, "make_pre_game_predictions", predict)
    result = pipeline._stage_generate_predictions(["0022600001"], False)
    assert result["status"] == "skipped"


@pytest.mark.parametrize("day, offset", [("2026-10-20", 4), ("2026-11-01", 4), ("2027-03-14", 5)])
def test_today_uses_eastern_dates_and_supported_season(pipeline, monkeypatch, day, offset):
    now = datetime.fromisoformat(f"{day}T{offset:02}:05:00+00:00")
    monkeypatch.setattr(orchestrator, "get_utc_now", lambda: now)
    monkeypatch.setattr(orchestrator, "get_current_eastern_datetime", lambda: now.astimezone(orchestrator.get_eastern_tz()))
    with sqlite3.connect(pipeline.db_path) as conn:
        conn.execute("DELETE FROM Games")
        conn.executemany("INSERT INTO Games VALUES (?, 1, ?, ?, ?, ?)", [
            ("regular", f"{day}T{offset:02}:30:00Z", "2026-2027", "Regular Season", "Scheduled"),
            ("preseason", f"{day}T23:00:00Z", "2026-2027", "Pre Season", "Scheduled"),
            ("other-season", f"{day}T23:00:00Z", "2025-2026", "Regular Season", "Scheduled"),
            ("postponed", f"{day}T23:00:00Z", "2026-2027", "Regular Season", "PPD"),
            ("started", f"{day}T{offset:02}:00:00Z", "2026-2027", "Regular Season", "Scheduled"),
        ])
    assert pipeline._stage_find_todays_games()["game_ids"] == ["regular"]


@pytest.mark.parametrize("today, last_tipoff, exclusive_end", [
    ("2026-10-29", "2026-11-05T04:59:59Z", "2026-11-05T05:00:00Z"),
    ("2027-03-11", "2027-03-18T03:59:59Z", "2027-03-18T04:00:00Z"),
])
def test_seven_eastern_dates_only_predict_eligible_games(
    pipeline, monkeypatch, today, last_tipoff, exclusive_end,
):
    now = datetime.fromisoformat(f"{today}T18:00:00+00:00")
    monkeypatch.setattr(orchestrator, "get_utc_now", lambda: now)
    monkeypatch.setattr(orchestrator, "get_current_eastern_datetime", lambda: now.astimezone(orchestrator.get_eastern_tz()))
    with sqlite3.connect(pipeline.db_path) as conn:
        conn.execute("DELETE FROM Games")
        conn.executemany("INSERT INTO Games VALUES (?, ?, ?, ?, ?, ?)", [
            ("last-date", 1, last_tipoff, "2026-2027", "Post Season", "Scheduled"),
            ("today", 1, f"{today}T18:00:01Z", "2026-2027", "Regular Season", "Scheduled"),
            ("no-status-text", 1, f"{today}T18:00:02Z", "2026-2027", "Regular Season", None),
            ("started", 1, f"{today}T18:00:00Z", "2026-2027", "Regular Season", "Scheduled"),
            ("in-progress", 2, last_tipoff, "2026-2027", "Regular Season", "Scheduled"),
            ("preseason", 1, last_tipoff, "2026-2027", "Pre Season", "Scheduled"),
            ("postponed", 1, last_tipoff, "2026-2027", "Regular Season", "PPD"),
            ("other-season", 1, last_tipoff, "2025-2026", "Regular Season", "Scheduled"),
            ("next-window", 1, exclusive_end, "2026-2027", "Regular Season", "Scheduled"),
        ])
    assert pipeline._stage_find_todays_games()["game_ids"] == ["today"]
    with sqlite3.connect(pipeline.db_path) as conn:
        conn.executemany("INSERT INTO Features VALUES (?, ?)", [
            (gid, '{"Home_PPG": 110}') for gid in ("today", "no-status-text", "last-date")
        ])

    forecast = orchestrator.PipelineOrchestrator("2026-2027", pipeline.db_path, forecast_days=7)
    monkeypatch.setattr(forecast, "_stage_refresh_injuries", lambda _: {"status": "ok"})
    monkeypatch.setattr(forecast, "_stage_refresh_betting", lambda _: {"status": "ok"})
    monkeypatch.setattr(
        prediction_manager, "make_pre_game_predictions",
        lambda ids, name, **kwargs: {gid: {"pred_home_score": 110} for gid in ids},
    )
    result = forecast.run_pre_game()
    assert result["status"] == "success"
    assert result["errors"] == result["warnings"] == []
    assert result["stages"]["find_games"]["game_ids"] == ["today", "no-status-text", "last-date"]
    assert result["predictions_generated"] == 3
    with sqlite3.connect(pipeline.db_path) as conn:
        assert conn.execute("SELECT game_id, predictor FROM Predictions ORDER BY game_id").fetchall() == [
            ("last-date", "Baseline"), ("no-status-text", "Baseline"), ("today", "Baseline"),
        ]


def test_data_update_runs_full_data_stages_without_prediction_writes(pipeline, monkeypatch):
    checkpoint = orchestrator.PROJECT_ROOT / "models" / "phase5" / "l1.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    calls = []
    monkeypatch.setattr(database_update_manager, "update_database", lambda **kw: calls.append(kw))
    for stage in ("pbp_enrichment", "l1_update", "refresh_injuries", "refresh_betting"):
        def run(dry_run, name=stage):
            calls.append((name, dry_run))
            return {"status": "ok"}
        monkeypatch.setattr(pipeline, f"_stage_{stage}", run)
    monkeypatch.setattr(pipeline, "_stage_find_todays_games", lambda: pytest.fail("prediction lookup ran"))
    monkeypatch.setattr(pipeline, "_stage_generate_predictions", lambda *_: pytest.fail("prediction writer ran"))
    with sqlite3.connect(pipeline.db_path) as conn:
        conn.execute("INSERT INTO Predictions VALUES ('existing', 'Baseline', '2020-01-01', '{}')")
    result = pipeline.run_data_update()
    assert result["errors"] == result["warnings"] == []
    assert calls == [
        {"season": "2026-2027", "predictor": None, "db_path": pipeline.db_path},
        ("pbp_enrichment", False), ("l1_update", False),
        ("refresh_injuries", False), ("refresh_betting", False),
    ]
    with sqlite3.connect(pipeline.db_path) as conn:
        assert conn.execute("SELECT * FROM Predictions").fetchall() == [('existing', 'Baseline', '2020-01-01', '{}')]
        assert conn.execute("SELECT status FROM PipelineRuns").fetchall() == [("success",), ("success",)]


def test_missing_season_schedule_is_an_error(pipeline):
    with sqlite3.connect(pipeline.db_path) as conn:
        conn.execute("DELETE FROM Games")
    with pytest.raises(RuntimeError, match="No schedule loaded for 2026-2027"):
        pipeline._stage_find_todays_games()
