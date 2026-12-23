"""NBA Cup Final games: PBP + GameStates for display only, never stats/dashboard. No network."""

import importlib.util
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from src.database_updater import database_update_manager as dum
from src.web_app import dashboard

SEASON = "2026-2027"
OLD = (datetime.now(timezone.utc) - timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_parse_script():
    spec = importlib.util.spec_from_file_location("parse_pbp_stats_v2", "scripts/parse_pbp_stats_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "t.sqlite")
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE Games (game_id TEXT PRIMARY KEY, season TEXT, season_type TEXT,
            date_time_utc TEXT, status INTEGER, home_team TEXT, away_team TEXT,
            game_data_finalized INTEGER DEFAULT 0, boxscore_data_finalized INTEGER DEFAULT 0,
            pre_game_data_finalized INTEGER DEFAULT 0,
            pbp_last_fetched_at TEXT, gamestates_last_created_at TEXT);
        CREATE TABLE PbP_Logs (game_id TEXT, play_id INTEGER, log_data TEXT);
        CREATE TABLE GameStates (game_id TEXT, play_id INTEGER, is_final_state INTEGER, home_score INTEGER, away_score INTEGER);
        CREATE TABLE PlayerBox (game_id TEXT);
        CREATE TABLE TeamBox (game_id TEXT);
        CREATE TABLE Predictions (game_id TEXT, predictor TEXT, prediction_set TEXT, prediction_datetime TEXT);
        CREATE TABLE Betting (game_id TEXT, espn_closing_spread REAL, covers_closing_spread REAL);
        """
    )
    for gid, st in [("0062600001", "NBA Cup Final"), ("0022600001", "Regular Season")]:
        conn.execute(
            "INSERT INTO Games (game_id, season, season_type, date_time_utc, status, home_team, away_team)"
            " VALUES (?,?,?,?,3,'BOS','NYK')",
            (gid, SEASON, st, OLD),
        )
    conn.commit()
    conn.close()
    return path


def _add_pbp_final_state(path, gid):
    with sqlite3.connect(path) as c:
        c.execute("INSERT INTO PbP_Logs VALUES (?,1,'{}')", (gid,))
        c.execute("INSERT INTO GameStates VALUES (?,1,1,100,90)", (gid,))


def test_cup_final_selected_for_pbp_and_gamestates(db):
    assert "0062600001" in dum.get_games_needing_pbp_update(SEASON, db)
    _add_pbp_final_state(db, "0062600001")
    with sqlite3.connect(db) as c:
        c.execute("UPDATE Games SET pbp_last_fetched_at='2000-01-01 00:00:00'")
    # PBP present, not finalized: GameStates stage must pick it up
    assert "0062600001" in dum.get_games_needing_game_state_update(SEASON, db)


def test_cup_final_not_selected_for_boxscores(db):
    _add_pbp_final_state(db, "0062600001")
    _add_pbp_final_state(db, "0022600001")
    with sqlite3.connect(db) as c:
        c.execute("UPDATE Games SET game_data_finalized=1")
    assert "0062600001" not in dum.get_games_needing_boxscores_only(SEASON, db)
    assert "0062600001" not in dum.get_games_needing_boxscores(SEASON, db)
    assert "0022600001" in dum.get_games_needing_boxscores(SEASON, db)


def test_cup_final_excluded_from_pbp_stats_ids(db):
    mod = _load_parse_script()
    _add_pbp_final_state(db, "0062600001")
    _add_pbp_final_state(db, "0022600001")
    with sqlite3.connect(db) as c:
        c.execute("UPDATE Games SET game_data_finalized=1, boxscore_data_finalized=1")
        assert mod.get_all_game_ids(c) == ["0022600001"]
        assert mod.get_game_ids_for_season(c, SEASON) == ["0022600001"]


def test_cup_final_does_not_make_stage_report_problems(db, caplog):
    _add_pbp_final_state(db, "0062600001")
    with caplog.at_level("WARNING"):
        dum._mark_pbp_games_finalized(["0062600001"], db)
        dum._validate_game_states(["0062600001"], db)
    with sqlite3.connect(db) as c:
        row = c.execute("SELECT game_data_finalized, boxscore_data_finalized FROM Games WHERE game_id='0062600001'").fetchone()
    assert row == (1, 0)  # finalized by PBP + final state, no boxscore needed
    assert not [r for r in caplog.records if "box" in r.getMessage().lower()]
    assert "0062600001" not in dum.get_games_needing_game_state_update(SEASON, db)


def test_dashboard_live_record_ignores_cup_final(db, monkeypatch):
    import contextlib

    for gid in ("0062600001", "0022600001"):
        _add_pbp_final_state(db, gid)
    monkeypatch.setattr(dashboard, "LIVE_PREDICTIONS_START", "2000-01-01")
    monkeypatch.setattr(
        dashboard, "get_db", lambda: contextlib.closing(sqlite3.connect(db))
    )
    with sqlite3.connect(db) as c:
        for gid in ("0062600001", "0022600001"):
            c.execute("INSERT INTO Predictions VALUES (?,?,?,?)", (gid, "X", '{"pred_spread": 3.0}', "2000-01-01 00:00:00"))
            c.execute("INSERT INTO Betting VALUES (?,?,NULL)", (gid, -4.5))
    games, predictions = dashboard.load_live_record(SEASON)
    assert set(games) == {"0022600001"}
    assert set(predictions["X"]) == {"0022600001"}
