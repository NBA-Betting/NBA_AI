"""Catch-up of stale game status (past tip-off but still status 1/2). No network."""

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from src.database_updater import schedule
from src.database_updater.database_update_manager import (
    get_games_needing_pbp_update,
    update_database,
)

SEASON = "2026-2027"


def _ts(hours_ago):
    t = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "t.sqlite")
    conn = sqlite3.connect(path)
    conn.execute(
        """CREATE TABLE Games (game_id TEXT PRIMARY KEY, season TEXT, season_type TEXT,
        date_time_utc TEXT, status INTEGER, status_text TEXT,
        game_data_finalized INTEGER DEFAULT 0, pbp_last_fetched_at TEXT)"""
    )
    conn.execute("CREATE TABLE PbP_Logs (game_id TEXT)")
    rows = [
        ("past", "Regular Season", _ts(30), 1),
        ("recent", "Regular Season", _ts(1), 1),
        ("future", "Regular Season", _ts(-30), 1),
        ("pre", "Pre Season", _ts(30), 1),
        ("final", "Regular Season", _ts(30), 3),
    ]
    for gid, st, dt, status in rows:
        conn.execute(
            "INSERT INTO Games (game_id, season, season_type, date_time_utc, status, status_text)"
            " VALUES (?,?,?,?,?,?)",
            (gid, SEASON, st, dt, status, "orig"),
        )
    conn.commit()
    conn.close()
    return path


def _status(path, gid):
    with sqlite3.connect(path) as c:
        return c.execute("SELECT status, status_text FROM Games WHERE game_id=?", (gid,)).fetchone()


def _run(db, fetch, **kw):
    return schedule.resolve_stale_game_status(
        SEASON, db_path=db, pause_seconds=0, fetch_status=fetch, **kw
    )


def test_past_game_resolved_and_collected(db):
    assert "past" not in get_games_needing_pbp_update(SEASON, db)
    assert _run(db, lambda gid: (3, "Final")) == 1
    assert _status(db, "past") == (3, "Final")
    assert "past" in get_games_needing_pbp_update(SEASON, db)


def test_only_past_margin_regular_games_queried(db):
    asked = []
    _run(db, lambda gid: asked.append(gid) or (3, "Final"))
    assert asked == ["past"]
    assert _status(db, "future")[0] == 1
    assert _status(db, "recent")[0] == 1


def test_source_error_or_unknown_leaves_status(db):
    def boom(gid):
        raise RuntimeError("network down")

    assert _run(db, boom) == 0
    assert _status(db, "past") == (1, "orig")
    assert _run(db, lambda gid: (None, "")) == 0
    assert _run(db, lambda gid: (1, "7:00 pm ET")) == 0
    assert _run(db, lambda gid: (3, "PPD")) == 0
    assert _status(db, "past") == (1, "orig")


def test_status_never_decreases(db):
    with sqlite3.connect(db) as c:
        c.execute("UPDATE Games SET status=3 WHERE game_id='past'")
    assert _run(db, lambda gid: (2, "Q3")) == 0
    assert _status(db, "past") == (3, "orig")


def test_cap_limits_queries(db):
    asked = []
    _run(db, lambda gid: asked.append(gid) or (3, "Final"), max_games=0)
    assert asked == []


def test_update_database_runs_catch_up_before_collection(monkeypatch, db):
    from src.database_updater import database_update_manager as m

    order = []
    for name in ("update_schedule", "update_players", "update_coaches",
                 "update_player_attributes", "update_injury_data",
                 "update_betting_lines", "update_pbp_data",
                 "update_game_state_data", "update_boxscore_data",
                 "update_pre_game_data"):
        monkeypatch.setattr(m, name, lambda *a, _n=name, **k: order.append(_n))
    monkeypatch.setattr(
        m, "resolve_stale_game_status", lambda *a, **k: order.append("stale")
    )
    update_database(SEASON, db_path=db)
    assert order.index("update_schedule") < order.index("stale") < order.index("update_pbp_data")
