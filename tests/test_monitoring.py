"""Daily alerting (scripts/daily_health_alert.py)."""

import importlib.util
import os
import sqlite3
import time

import pytest


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


alert = load_script("daily_health_alert")


# ---------------------------------------------------------------------------
# Health-check warnings: alert when still there on the next run, or when the
# shortfall changes
# ---------------------------------------------------------------------------


def coverage_warning(expected, actual):
    return {
        "stage": "Predictions",
        "check_name": "predictions_Phase3",
        "status": "warn",
        "message": "m",
        "expected": expected,
        "actual": actual,
    }


KEY = "Predictions/predictions_Phase3"
ALERTED = "2026-10-01T07:00:00"


@pytest.mark.parametrize(
    "prev, result, alerts",
    [
        # First sighting: the next run may fix it
        ({}, coverage_warning(200, 150), []),
        (
            {KEY: {"status": "warn", "value": 50.0, "alerted_at": None}},
            coverage_warning(200, 150),
            ["NEW WARNING"],
        ),
        # Known gap, more games played: shortfall unchanged, stay quiet
        (
            {KEY: {"status": "warn", "value": 45.0, "alerted_at": ALERTED}},
            coverage_warning(300, 255),
            [],
        ),
        # Gap grew: a predictor is failing
        (
            {KEY: {"status": "warn", "value": 45.0, "alerted_at": ALERTED}},
            coverage_warning(300, 250),
            ["CHANGED"],
        ),
        # State saved before shortfalls were tracked: no false alarm
        (
            {KEY: {"status": "warn", "actual": 100, "alerted_at": ALERTED}},
            coverage_warning(300, 250),
            [],
        ),
    ],
)
def test_warnings_alert_on_new_or_changed_shortfall(prev, result, alerts):
    lines, _ = alert.find_new_issues({"results": [result]}, {"issues": prev})
    assert [line.split("]")[0].lstrip("[") for line in lines] == alerts


# ---------------------------------------------------------------------------
# Pipeline runs and backups
# ---------------------------------------------------------------------------


@pytest.fixture
def runs_db(tmp_path, monkeypatch):
    path = tmp_path / "runs.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TABLE PipelineRuns (run_id TEXT, run_type TEXT,
            started_at TEXT, status TEXT, errors TEXT)""")
    monkeypatch.setattr(alert, "DB_PATH", str(path))
    return path


def add_run(path, started_at, status, errors="[]"):
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO PipelineRuns VALUES (?, 'post_game', ?, ?, ?)",
            (started_at, started_at, status, errors),
        )


def test_failed_run_fixed_by_the_next_one_stays_quiet(runs_db):
    seen = "2026-10-08 00:00:00"
    add_run(runs_db, "2026-10-09 14:00:00", "partial", '["database_update: boom"]')
    # No later run yet: neither reported nor marked as checked
    assert alert.pipeline_run_alerts(seen) == ([], seen)
    add_run(runs_db, "2026-10-09 22:00:00", "success")
    assert alert.pipeline_run_alerts(seen) == ([], "2026-10-09 22:00:00")


def test_failure_streak_alerts_once(runs_db):
    seen = "2026-10-08 00:00:00"
    add_run(runs_db, "2026-10-09 14:00:00", "partial", '["database_update: boom"]')
    add_run(runs_db, "2026-10-09 22:00:00", "partial", '["database_update: boom"]')
    lines, seen = alert.pipeline_run_alerts(seen)
    assert len(lines) == 1 and "database_update: boom" in lines[0]
    add_run(runs_db, "2026-10-10 14:00:00", "running")  # died
    add_run(runs_db, "2026-10-10 22:00:00", "success")
    assert alert.pipeline_run_alerts(seen) == ([], "2026-10-10 22:00:00")


def test_run_still_in_progress_is_checked_again_later(runs_db):
    now = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    add_run(runs_db, now, "running")
    assert alert.pipeline_run_alerts("2026-01-01 00:00:00") == (
        [],
        "2026-01-01 00:00:00",
    )


def test_stale_or_missing_backups_alert(tmp_path, monkeypatch):
    monkeypatch.setattr(alert, "BACKUP_DIR", tmp_path)
    assert "no full-DB backup" in alert.backup_alerts()[0]

    latest = tmp_path / "NBA_AI_full_backup_20261001.sqlite"
    latest.write_bytes(b"")
    assert alert.backup_alerts() == []
    old = time.time() - 36 * 86400
    os.utime(latest, (old, old))
    assert "days old" in alert.backup_alerts()[0]
