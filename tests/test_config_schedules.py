from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Barrier, Event

import pytest

from src.forecast_jobs.service import ForecastJobService, Operation


def instant(value):
    return datetime.fromisoformat(value + "+00:00")


@pytest.fixture
def runtime(tmp_path):
    from src.config_runtime.schedules import UpdateSchedules
    from src.config_runtime.updates import UPDATE_OPERATION

    entered, release = Event(), Event()

    def run(ctx, params):
        entered.set()
        assert release.wait(5)

    jobs = ForecastJobService(tmp_path, {UPDATE_OPERATION: Operation(lambda p: p, run, exclusive=True)})
    jobs.start()
    try:
        yield jobs, UpdateSchedules(jobs), entered, release
    finally:
        release.set()
        jobs.close()


@pytest.mark.parametrize("frequency,date,time,when,due", [
    ("once", "2026-11-01", "01:30", "2026-11-01T06:45", "2026-11-01T05:30"),
    ("daily", "2027-03-01", "02:30", "2027-03-14T08:00", "2027-03-14T07:30"),
    ("weekly", "2026-10-25", "09:00", "2026-11-10T16:00", "2026-11-08T14:00"),
    ("monthly", "2026-01-31", "09:00", "2026-02-28T15:00", "2026-02-28T14:00"),
    ("monthly", "2026-01-31", "09:00", "2026-03-31T15:00", "2026-03-31T13:00"),
])
def test_tick_claims_only_latest_due(runtime, frequency, date, time, when, due):
    from src.config_runtime.updates import UpdateData

    jobs, schedules, entered, release = runtime
    schedule = schedules.create(date, time, frequency)
    assert schedule["timezone"] == "Eastern Time"
    assert schedules.next_due_at(schedule, instant("2025-01-01T00:00")) is not None
    assert schedules.next_due_at(schedule, instant(when)) == instant(due).isoformat()
    assert schedules.tick(instant("2025-01-01T00:00")) == []
    jobs.close()
    jobs.start()
    barrier = Barrier(2)

    def tick():
        barrier.wait(timeout=5)
        return schedules.tick(instant(when))

    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = executor.submit(tick), executor.submit(tick)
        run, = first.result(timeout=5) + second.result(timeout=5)
    assert entered.wait(5)
    assert schedules.tick(instant(when)) == []
    occurrence, = schedules.history(schedule["id"])
    assert occurrence["run_id"] == run
    assert occurrence["due_at"] == instant(due).isoformat()
    assert occurrence["state"] == "running"
    updates = UpdateData(jobs)
    assert updates.submit() == run
    try:
        assert len(updates.history()) == 1
    finally:
        release.set()
        jobs.close()
    assert schedules.history(schedule["id"])[0]["state"] == "succeeded"
    assert schedules.get(schedule["id"])["state"] == ("completed" if frequency == "once" else "active")
    jobs.start()
    assert schedules.tick(instant(when)) == []
    next_due = schedules.next_due_at(schedules.get(schedule["id"]), instant(when))
    if frequency == "once":
        assert next_due is None
    elif frequency == "monthly" and due.startswith("2026-02"):
        assert next_due == instant("2026-03-31T13:00").isoformat()
    else:
        assert datetime.fromisoformat(next_due) > instant(when)
    if frequency == "monthly" and due.startswith("2026-02"):
        march, = schedules.tick(instant("2026-03-31T15:00"))
        newest, february = schedules.history(schedule["id"])
        assert newest["run_id"] == march
        assert newest["due_at"] == instant("2026-03-31T13:00").isoformat()
        assert february["run_id"] == run


def test_schedule_lifecycle_and_busy_manual_job(runtime):
    from src.config_runtime.updates import UpdateData

    jobs, schedules, entered, release = runtime
    schedule_id = schedules.create("2026-10-01", "09:00", "daily")["id"]
    schedules.pause(schedule_id)
    now = instant("2026-10-10T20:00")
    assert schedules.tick(now) == []
    with pytest.raises(ValueError):
        schedules.edit(schedule_id, "2026-02-30", "09:00", "daily")
    assert schedules.get(schedule_id)["date"] == "2026-10-01"
    schedules.edit(schedule_id, "2026-10-10", "10:00", "once")
    assert schedules.get(schedule_id)["state"] == "paused"
    schedules.resume(schedule_id)
    manual = UpdateData(jobs).submit()
    assert entered.wait(5)
    assert schedules.tick(now) == []
    assert schedules.history(schedule_id) == []
    release.set()
    jobs.close()
    jobs.start()
    scheduled, = schedules.tick(now)
    assert scheduled != manual
    schedules.delete(schedule_id)
    assert schedules.get(schedule_id) is None
    assert schedules.list() == []
    assert schedules.history(schedule_id)[0]["run_id"] == scheduled
