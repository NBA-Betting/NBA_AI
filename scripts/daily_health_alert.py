#!/usr/bin/env python3
"""
Run the health check and alert only on issues that did not fix themselves.

The May 2026 finalization bug went unnoticed for a month because the pipeline
logged the same warning every day into a log nobody reads, while reporting
overall success. This wrapper keeps logs/ALERTS.log to what needs a person:

- Runs `src.health_check --skip-pipeline --json` for the given season.
- Compares against the previous run's state (data/collection_state/health_state.json).
- An issue alerts once it is still there on the following run. After that,
  criticals repeat weekly, and any issue alerts again when its value changes
  (for completeness checks, the shortfall: expected - actual).
- A pipeline run (PipelineRuns) that ended with errors or never finished is
  reported when the next run of its type didn't succeed either, once per
  streak. A monthly backup older than 35 days always alerts.
- Once a day, scripts/parity_check.py re-predicts yesterday's games through
  the backtest path and flags engines whose live spreads drifted from it.
- Alerts append to logs/ALERTS.log AND print to stdout (so they land in the
  cron log too). A desktop notification is attempted best-effort.

Exit codes: 0 = no new issues, 1 = new/changed issues, 2 = health check
itself failed to run (also alerts — silence must never look like success).

Usage:
    python scripts/daily_health_alert.py [--season Current]
"""

import argparse
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.database import DB_PATH  # noqa: E402
STATE_PATH = PROJECT_ROOT / "data" / "collection_state" / "health_state.json"
ALERTS_LOG = PROJECT_ROOT / "logs" / "ALERTS.log"
PYTHON = PROJECT_ROOT / "venv" / "bin" / "python"


def run_health_check(season: str) -> dict | None:
    cmd = [
        str(PYTHON),
        "-m",
        "src.health_check",
        f"--season={season}",
        "--skip-pipeline",
        "--json",
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=1800
        )
    except subprocess.TimeoutExpired:
        return None
    # stdout has a human preamble before the JSON object
    out = proc.stdout
    brace = out.find("{")
    if brace == -1:
        return None
    try:
        return json.loads(out[brace:])
    except json.JSONDecodeError:
        return None


def issue_key(result: dict) -> str:
    return f"{result['stage']}/{result['check_name']}"


CRITICAL_REMINDER_DAYS = 7


def find_new_issues(report: dict, prev_state: dict) -> tuple[list[str], dict]:
    """
    Return (alert lines, alert timestamps to carry into saved state).

    A new issue gets one more run to fix itself, then alerts. After that,
    warnings alert when their value changes; criticals also remind weekly
    while unresolved — daily repeats of a known issue train the reader to
    ignore alerts, but a stuck critical must not go permanently silent either.
    """
    prev_issues = prev_state.get("issues", {})
    now = datetime.now()
    alerts = []
    alerted_at = {}
    for r in report.get("results", []):
        status = r.get("status")
        if status not in ("warn", "critical"):
            continue
        key = issue_key(r)
        prev = prev_issues.get(key)
        if prev is None:
            continue  # first sighting: the next run may fix it
        # State saved before "value" existed: treat as unchanged, not new
        changed = "value" in prev and _changed(prev["value"], _tracked_value(r))
        prev_alert = _parse_dt(prev.get("alerted_at"))
        if status == "critical" and (prev_alert is None or changed):
            tag = "CRITICAL"
        elif status == "critical" and (now - prev_alert).days >= CRITICAL_REMINDER_DAYS:
            tag = "CRITICAL (still unresolved)"
        elif prev_alert is None:
            tag = "NEW WARNING"
        elif status == "warn" and changed:
            tag = "CHANGED"
        else:
            alerted_at[key] = prev.get("alerted_at")
            continue  # known and stable — stay quiet
        alerts.append(f"[{tag}] {key}: {r.get('message')}")
        alerted_at[key] = now.isoformat()
    return alerts, alerted_at


def _parse_dt(value):
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _tracked_value(result: dict):
    """What a warning is re-alerted on when it changes: for completeness
    checks the shortfall (expected - actual), which stays put while known
    gaps (e.g. Phase3 skipping each team's first games) don't grow, rather
    than the count itself, which rises every day."""
    try:
        return float(result["expected"]) - float(result["actual"])
    except (KeyError, TypeError, ValueError):
        return result.get("actual")


def _changed(prev_actual, curr_actual) -> bool:
    try:
        return float(curr_actual) != float(prev_actual)
    except (TypeError, ValueError):
        return str(curr_actual) != str(prev_actual)


# The full-DB backup (scripts/backup_full_db.py, monthly)
BACKUP_DIR = PROJECT_ROOT / "data" / "backups"
BACKUP_MAX_AGE = timedelta(days=35)


def backup_alerts() -> list[str]:
    """Alert if the monthly full-DB backup has stopped."""
    backups = sorted(BACKUP_DIR.glob("NBA_AI_full_backup_*.sqlite"))
    if not backups:
        return ["[CRITICAL] backups: no full-DB backup found"]
    age = datetime.now() - datetime.fromtimestamp(backups[-1].stat().st_mtime)
    if age > BACKUP_MAX_AGE:
        return [f"[CRITICAL] backups: newest is {backups[-1].name}, {age.days} days old"]
    return []


def pipeline_run_alerts(last_seen: str | None) -> tuple[list[str], str | None]:
    """
    Alerts for pipeline runs started after `last_seen` (PipelineRuns
    started_at, UTC) that ended with errors or never finished, if the next run
    of the same type didn't succeed either: one alert per streak. A failure
    with no later run yet is left for the next check. Returns (alert lines,
    newest started_at checked).
    """
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT run_type, started_at, status, errors FROM PipelineRuns"
            " ORDER BY started_at"
        ).fetchall()
    alerts, newest = [], last_seen
    for i, (run_type, started_at, status, errors) in enumerate(rows):
        if started_at <= (last_seen or ""):
            continue
        if status != "success":
            later = [r[2] for r in rows[i + 1 :] if r[0] == run_type]
            if later in ([], ["running"]):
                break  # the next run hasn't had its chance: check again next time
            earlier = [r[2] for r in rows[:i] if r[0] == run_type]
            in_streak = earlier and earlier[-1] != "success"
            if later[0] != "success" and not in_streak:
                detail = "; ".join(json.loads(errors or "[]")) or "no error recorded"
                if status == "running":
                    detail = "never finished"
                alerts.append(
                    f"[CRITICAL] pipeline/{run_type} {status} ({started_at} UTC),"
                    f" and the next run failed too: {detail}"
                )
        newest = started_at
    return alerts, newest


PARITY_TIMEOUT = 1800  # seconds


def parity_alerts(last_date: str | None) -> tuple[list[str], str | None]:
    """Run the live-vs-backtest parity check for yesterday (Eastern), once a
    day. Returns (alert lines, date checked)."""
    yesterday = (datetime.now(ZoneInfo("America/New_York")) - timedelta(days=1)).strftime(
        "%Y-%m-%d"
    )
    if last_date == yesterday:
        return [], last_date
    cmd = [str(PYTHON), str(PROJECT_ROOT / "scripts" / "parity_check.py"), "--date", yesterday]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=PARITY_TIMEOUT
        )
    except subprocess.TimeoutExpired:
        return [f"[WARN] parity: check for {yesterday} timed out"], yesterday
    # The check's own summary line, so the cron log shows it ran
    print(proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "Parity: no output")
    if proc.returncode not in (0, 1):
        return [f"[WARN] parity: check for {yesterday} failed to run (exit {proc.returncode})"], yesterday
    return [line for line in proc.stdout.splitlines() if line.startswith("[WARN]")], yesterday


def save_state(
    report: dict, alerted_at: dict, last_run: str | None, last_parity: str | None = None
):
    issues = {
        issue_key(r): {
            "status": r["status"],
            "actual": r.get("actual"),
            "value": _tracked_value(r),
            "alerted_at": alerted_at.get(issue_key(r)),
        }
        for r in report.get("results", [])
        if r.get("status") in ("warn", "critical")
    }
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(
        json.dumps(
            {
                "updated": datetime.now().isoformat(),
                "last_pipeline_run": last_run,
                "last_parity_date": last_parity,
                "issues": issues,
            },
            indent=2,
        )
    )


def emit_alerts(lines: list[str]):
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ALERTS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(ALERTS_LOG, "a") as f:
        for line in lines:
            f.write(f"{stamp} {line}\n")
    for line in lines:
        print(f"ALERT: {line}")
    # Best-effort desktop notification; cron usually has no display
    try:
        subprocess.run(
            ["notify-send", "NBA_AI health alert", "\n".join(lines[:5])],
            timeout=5,
            capture_output=True,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", default="Current")
    args = parser.parse_args()

    report = run_health_check(args.season)
    if report is None:
        emit_alerts(["[CRITICAL] health_check failed to run or produced no JSON"])
        sys.exit(2)

    prev_state = {}
    if STATE_PATH.exists():
        try:
            prev_state = json.loads(STATE_PATH.read_text())
        except json.JSONDecodeError:
            pass

    alerts, alerted_at = find_new_issues(report, prev_state)
    # First run with this check: start from now rather than replaying history
    last_seen = prev_state.get("last_pipeline_run") or (
        datetime.now(timezone.utc) - timedelta(days=1)
    ).strftime("%Y-%m-%d %H:%M:%S")
    run_alerts, last_run = pipeline_run_alerts(last_seen)
    parity, last_parity = parity_alerts(prev_state.get("last_parity_date"))
    alerts = run_alerts + backup_alerts() + parity + alerts
    save_state(report, alerted_at, last_run, last_parity)

    summary = report.get("summary", {})
    print(
        f"Health check: {summary.get('passed', '?')} passed, "
        f"{summary.get('warnings', '?')} warnings, "
        f"{summary.get('critical', '?')} critical — "
        f"{len(alerts)} new/changed"
    )
    if alerts:
        emit_alerts(alerts)
        sys.exit(1)


if __name__ == "__main__":
    main()
