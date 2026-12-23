"""Persistent Eastern Time schedules; tick from the backend runtime owner."""

from __future__ import annotations

from calendar import monthrange
from datetime import date, datetime, time, timedelta, timezone
import re
from uuid import uuid4

from pytz import AmbiguousTimeError, NonExistentTimeError

from src.config_runtime.updates import UPDATE_OPERATION, UPDATE_PAYLOAD
from src.forecast_jobs.service import ForecastJobService
from src.utils import get_eastern_tz

EASTERN_LABEL = "Eastern Time"
FREQUENCIES = frozenset({"once", "daily", "weekly", "monthly"})


def _occurrence(day: date, clock: time) -> datetime:
    wall = datetime.combine(day, clock)
    eastern = get_eastern_tz()
    try:
        return eastern.localize(wall, is_dst=None).astimezone(timezone.utc)
    except AmbiguousTimeError:
        choose = min  # The earlier instant in a fall fold.
    except NonExistentTimeError:
        choose = max  # Move forward by the offset jump, preserving the minute.
    return choose(eastern.localize(wall, is_dst=flag).astimezone(timezone.utc)
                  for flag in (True, False))


def _settings(day, clock, frequency):
    if (not isinstance(frequency, str) or frequency not in FREQUENCIES
            or not isinstance(day, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", day)
            or not isinstance(clock, str) or not re.fullmatch(r"[0-9]{2}:[0-9]{2}", clock)):
        raise ValueError("Use an Eastern date (YYYY-MM-DD), time (HH:MM), and valid frequency")
    try:
        _occurrence(date.fromisoformat(day), time.fromisoformat(clock))
    except (ValueError, OverflowError) as exc:
        raise ValueError("Invalid Eastern date or time") from exc
    return day, clock, frequency


def _latest_due(row, now):
    anchor = date.fromisoformat(row["date"])
    clock = time.fromisoformat(row["time"])
    today = now.astimezone(get_eastern_tz()).date()
    if today < anchor:
        return None
    frequency = row["frequency"]
    if frequency == "once":
        due = _occurrence(anchor, clock)
        return due if due <= now else None
    if frequency == "monthly":
        def in_month(year, month):
            return date(year, month, min(anchor.day, monthrange(year, month)[1]))

        day = in_month(today.year, today.month)
        due = _occurrence(day, clock)
        if due > now:
            if (today.year, today.month) == (anchor.year, anchor.month):
                return None
            year, month = (today.year, today.month - 1) if today.month > 1 else (today.year - 1, 12)
            day = in_month(year, month)
    else:
        step = 1 if frequency == "daily" else 7
        elapsed = (today - anchor).days
        day = anchor + timedelta(days=elapsed // step * step)
        if _occurrence(day, clock) > now:
            if day == anchor:
                return None
            day -= timedelta(days=step)
    return _occurrence(day, clock) if day >= anchor else None


class UpdateSchedules:
    """Construct after starting the worker with the exclusive update operation.

    Call tick periodically (and at startup) on the server, not from requests.
    A busy worker's *active update* defers a claim; a later tick recomputes
    the latest due occurrence rather than queuing a backlog.
    """

    _SELECT = """SELECT schedules.*, jobs.state AS last_job_state
                 FROM schedules LEFT JOIN jobs ON jobs.run_id=schedules.last_run_id"""

    def __init__(self, jobs: ForecastJobService):
        self._jobs = jobs
        operation = jobs._operations.get(UPDATE_OPERATION)
        if operation is None or not operation.exclusive:
            raise ValueError("Register the exclusive Update Data operation before scheduling")
        with jobs._write_transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS schedules (
                id TEXT PRIMARY KEY, date TEXT NOT NULL, time TEXT NOT NULL,
                frequency TEXT NOT NULL, paused INTEGER NOT NULL DEFAULT 0,
                deleted INTEGER NOT NULL DEFAULT 0, last_due_at TEXT, last_run_id TEXT
            )""")

    @staticmethod
    def _snapshot(row):
        if row is None:
            return None
        state = "active"
        if row["paused"]:
            state = "paused"
        elif row["last_job_state"] in {"failed", "interrupted"}:
            state = "error"
        elif row["frequency"] == "once" and row["last_job_state"] == "succeeded":
            state = "completed"
        snapshot = {key: row[key] for key in (
            "id", "date", "time", "frequency", "last_due_at", "last_run_id", "last_job_state",
        )}
        return snapshot | {"state": state, "timezone": EASTERN_LABEL}

    @staticmethod
    def next_due_at(schedule: dict, now: datetime | None = None) -> str | None:
        if schedule['state'] in {'paused', 'completed'}:
            return None
        now = now if now is not None else datetime.now(timezone.utc)
        due = _latest_due(schedule, now)
        last = schedule['last_due_at']
        if due is not None and (last is None or due > datetime.fromisoformat(last)):
            return due.isoformat()
        if schedule['frequency'] == 'once' and last is not None:
            return None
        anchor = date.fromisoformat(schedule['date'])
        clock = time.fromisoformat(schedule['time'])
        previous = max((stamp for stamp in (due, datetime.fromisoformat(last) if last else None)
                        if stamp is not None), default=None)
        if previous is None:
            return _occurrence(anchor, clock).isoformat()
        day = previous.astimezone(get_eastern_tz()).date()
        try:
            if schedule['frequency'] == 'monthly':
                year, month = (day.year + 1, 1) if day.month == 12 else (day.year, day.month + 1)
                day = date(year, month, min(anchor.day, monthrange(year, month)[1]))
            else:
                day += timedelta(days=1 if schedule['frequency'] == 'daily' else 7)
            return _occurrence(day, clock).isoformat()
        except (OverflowError, ValueError):
            return None

    def list(self) -> list[dict]:
        with self._jobs._db("ro") as db:
            return [self._snapshot(row) for row in db.execute(
                self._SELECT + " WHERE deleted=0 ORDER BY schedules.rowid"
            )]

    def _get(self, db, schedule_id):
        return self._snapshot(db.execute(
            self._SELECT + " WHERE schedules.id=? AND deleted=0", (schedule_id,)
        ).fetchone())

    def get(self, schedule_id: str) -> dict | None:
        with self._jobs._db("ro") as db:
            return self._get(db, schedule_id)

    def create(self, day: str, clock: str, frequency: str) -> dict:
        settings = _settings(day, clock, frequency)
        schedule_id = uuid4().hex
        with self._jobs._write_transaction() as db:
            db.execute("INSERT INTO schedules (id, date, time, frequency) VALUES (?, ?, ?, ?)",
                       (schedule_id, *settings))
            return self._get(db, schedule_id)

    def edit(self, schedule_id: str, day: str, clock: str, frequency: str) -> dict:
        settings = _settings(day, clock, frequency)
        with self._jobs._write_transaction() as db:
            current = self._get(db, schedule_id)
            if current is None:
                raise KeyError(schedule_id)
            if settings != (current["date"], current["time"], current["frequency"]):
                db.execute("""UPDATE schedules SET date=?, time=?, frequency=?, last_due_at=NULL,
                              last_run_id=NULL WHERE id=?""", (*settings, schedule_id))
            return self._get(db, schedule_id)

    def _pause(self, schedule_id, paused):
        with self._jobs._write_transaction() as db:
            if not db.execute("UPDATE schedules SET paused=? WHERE id=? AND deleted=0",
                              (paused, schedule_id)).rowcount:
                raise KeyError(schedule_id)
            return self._get(db, schedule_id)

    def pause(self, schedule_id: str) -> dict:
        return self._pause(schedule_id, True)

    def resume(self, schedule_id: str) -> dict:
        return self._pause(schedule_id, False)

    def delete(self, schedule_id: str) -> None:
        with self._jobs._write_transaction() as db:
            if not db.execute("UPDATE schedules SET deleted=1 WHERE id=? AND deleted=0",
                              (schedule_id,)).rowcount:
                raise KeyError(schedule_id)

    def history(self, schedule_id: str) -> list[dict]:
        return self._jobs._public_rows(
            "WHERE operation=? AND schedule_id=? ORDER BY rowid DESC LIMIT 100",
            (UPDATE_OPERATION, schedule_id),
        )

    def tick(self, now: datetime | None = None) -> list[str]:
        """Atomically claim at most one due occurrence and return its new run ID, if any."""
        if now is None:
            now = datetime.now(timezone.utc)
        elif now.utcoffset() is None:
            raise ValueError("Scheduler time must be timezone-aware")
        now = now.astimezone(timezone.utc)
        with self._jobs._write_transaction() as db:
            due = []
            for row in db.execute("SELECT * FROM schedules WHERE deleted=0 AND paused=0 ORDER BY rowid"):
                occurrence = _latest_due(row, now)
                if occurrence is not None:
                    stamp = occurrence.isoformat()
                    if row["last_due_at"] is None or stamp > row["last_due_at"]:
                        due.append((stamp, row["id"]))
            if not due:
                return []
            stamp, schedule_id = min(due, key=lambda item: item[0])
            run_id, created = self._jobs._enqueue(
                db, UPDATE_OPERATION, UPDATE_PAYLOAD, schedule_id=schedule_id, due_at=stamp,
            )
            if not created:
                return []
            db.execute("UPDATE schedules SET last_due_at=?, last_run_id=? WHERE id=?",
                       (stamp, run_id, schedule_id))
            return [run_id]
