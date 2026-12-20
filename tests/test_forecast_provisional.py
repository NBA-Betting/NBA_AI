"""Forecast-only feature preparation against an isolated schedule and history."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime

import joblib
import numpy as np
import pytest
from sklearn.linear_model import Ridge

from src.database_updater import database_update_manager
from src.forecast_runtime.inference import FORECAST_DAYS
from src.pipeline import orchestrator
from src.predictions import features, prediction_manager
from src.predictions.prediction_engines import base_predictor


SEASON = "2026-2027"
NOW = datetime.fromisoformat("2026-10-20T18:00:00+00:00")
LATER, PRECOMPUTED, NO_HISTORY = (f"00226000{i:02d}" for i in (10, 11, 12))


@pytest.fixture
def slate(tmp_path, monkeypatch):
    db = tmp_path / "slate.sqlite"
    stored = dict.fromkeys(features.FEATURE_NAMES, 0)
    stored.update(Home_PPG=116, Home_OPP_PPG=100, Away_PPG=100, Away_OPP_PPG=116)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executescript("""
            CREATE TABLE Games (game_id TEXT PRIMARY KEY, status INTEGER,
                date_time_utc TEXT, season TEXT, season_type TEXT, status_text TEXT,
                home_team TEXT, away_team TEXT, pre_game_data_finalized INTEGER DEFAULT 0);
            CREATE TABLE GameStates (game_id TEXT, is_final_state INTEGER,
                game_date TEXT, home TEXT, away TEXT, home_score INTEGER, away_score INTEGER);
            CREATE TABLE Features (game_id TEXT PRIMARY KEY, feature_set TEXT);
            CREATE TABLE Betting (game_id TEXT, espn_current_spread REAL, espn_current_total REAL);
            CREATE TABLE Predictions (game_id TEXT, predictor TEXT,
                prediction_datetime TEXT, prediction_set TEXT, PRIMARY KEY (game_id, predictor));
        """)
        for number, day, status, home, away, scores in [
            (1, 17, 3, "BOS", "NYK", (120, 92)),
            (2, 18, 3, "NYK", "LAL", (96, 108)),
            (3, 19, 3, "BOS", "NYK", None),  # Completed but its final state is unavailable.
            (4, 20, 2, "BOS", "LAL", (185, 166)),  # Not completed despite a final-state row.
            (5, 21, 1, "BOS", "LAL", None),  # Earlier still-future fixture.
            (6, 22, 3, "BOS", "LAL", (180, 160)),  # Future tipoff despite status 3 and a state.
            (10, 23, 1, "BOS", "LAL", None),
            (11, 24, 1, "BOS", "LAL", None),
            (12, 25, 1, "BOS", "MIA", None),
        ]:
            gid = f"00226000{number:02d}"
            day = f"2026-10-{day}"
            conn.execute("INSERT INTO Games VALUES (?, ?, ?, ?, 'Regular Season', 'Scheduled', ?, ?, 0)",
                         (gid, status, f"{day}T17:00:00Z", SEASON, home, away))
            if scores:
                conn.execute("INSERT INTO GameStates VALUES (?, 1, ?, ?, ?, ?, ?)",
                             (gid, day, home, away, *scores))
        conn.execute("INSERT INTO Features VALUES (?, ?)", (PRECOMPUTED, json.dumps(stored)))

    # The ordinary loader reads the isolated database even before the fix.
    monkeypatch.setattr(base_predictor, "load_feature_sets", lambda ids: features.load_feature_sets(ids, db))
    monkeypatch.setattr(orchestrator, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(orchestrator, "get_utc_now", lambda: NOW)
    return db, stored


@pytest.mark.parametrize("predictor, expected", [("Baseline", (108, 100)), ("Linear", (120, 108))])
def test_forecast_predicts_from_completed_states_without_persisting_provisional_inputs(
    slate, tmp_path, monkeypatch, predictor, expected,
):
    db, stored = slate
    updates = []
    monkeypatch.setattr(database_update_manager, "update_pre_game_data", lambda *args: updates.append(args))
    run_ids = None
    if predictor == "Linear":
        # Real legacy inference that emits the input home/away scoring averages.
        cols = [features.FEATURE_NAMES.index(name) for name in ("Home_PPG", "Away_PPG")]
        x = np.zeros((3, len(features.FEATURE_NAMES)))
        x[1, cols[0]] = 1
        x[2, cols[1]] = 1
        model_path = tmp_path / "model.joblib"
        joblib.dump(Ridge(alpha=0, solver="lsqr").fit(x, x[:, cols]), model_path)
        monkeypatch.setattr(prediction_manager, "PREDICTORS_CONFIG", {"Linear": {"model_paths": [str(model_path)]}})
        run_ids = {"Linear": "1" * 32}
    pipeline = orchestrator.PipelineOrchestrator(SEASON, str(db), forecast_days=FORECAST_DAYS,
                                                 forecast_run_ids=run_ids)
    normal_loader = base_predictor.load_feature_sets
    result = pipeline._stage_generate_predictions([LATER, PRECOMPUTED, NO_HISTORY], False)

    assert result == {
        "status": "partial", "error": f"{predictor}: missing predictions for {NO_HISTORY}",
        "warning": None, "predictions_generated": 2,
        "game_ids": [LATER, PRECOMPUTED, NO_HISTORY], "by_predictor": {predictor: 2},
    }
    assert updates == []
    assert base_predictor.load_feature_sets is normal_loader
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT * FROM Features").fetchall() == [(PRECOMPUTED, json.dumps(stored))]
        assert conn.execute("SELECT DISTINCT pre_game_data_finalized FROM Games").fetchall() == [(0,)]
        saved = {(gid, name): json.loads(data) for gid, name, data in conn.execute(
            "SELECT game_id, predictor, prediction_set FROM Predictions"
        )}
    assert set(saved) == {(LATER, predictor), (PRECOMPUTED, predictor)}
    row = saved[LATER, predictor]
    assert (row["pred_home_score"], row["pred_away_score"]) == pytest.approx(expected)
    assert saved[PRECOMPUTED, predictor]["pred_home_score"] == pytest.approx(116)
    if run_ids:
        assert row["_forecast_run_id"] == run_ids[predictor]


def test_daily_pipeline_still_calls_shared_feature_updater_and_requires_stored_features(slate, monkeypatch):
    db, _ = slate
    updates = []
    monkeypatch.setattr(database_update_manager, "update_pre_game_data", lambda *args: updates.append(args))
    pipeline = orchestrator.PipelineOrchestrator(SEASON, str(db))
    result = pipeline._stage_generate_predictions([LATER, PRECOMPUTED], False)
    assert result["error"] == f"Baseline: missing predictions for {LATER}"
    assert result["predictions_generated"] == 1
    assert updates == [(SEASON, str(db))]
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT game_id FROM Predictions").fetchall() == [(PRECOMPUTED,)]
