from datetime import datetime
from threading import Event

from src.forecast_jobs.service import ForecastJobService, InvalidJob
from src.pipeline.orchestrator import PipelineOrchestrator

import pytest


def test_background_update_is_fixed_and_unique(tmp_path, monkeypatch):
    from src.config_runtime.updates import UPDATE_OPERATION, UpdateData, update_operation

    entered, release = Event(), Event()
    calls = []

    def refresh(self):
        calls.append((self.season, self.db_path))
        entered.set()
        assert release.wait(5)
        return {"errors": [], "warnings": []}

    monkeypatch.setattr(PipelineOrchestrator, "run_data_update", refresh)
    monkeypatch.setattr("src.pipeline.orchestrator.DB_PATH", str(tmp_path / "data.sqlite"))
    service = ForecastJobService(tmp_path / "private", {UPDATE_OPERATION: update_operation()})
    updates = UpdateData(service)
    service.start()
    try:
        run = updates.submit()
        assert entered.wait(5)
        assert updates.submit() == run
        with pytest.raises(InvalidJob, match="invalid params"):
            service.submit(UPDATE_OPERATION, {"command": "ignored"})
        job = updates.history()[0]
        assert job["run_id"] == run
        assert job["state"] == "running"
        assert "progress" not in job
        assert job["started_at"] and not job["finished_at"]
        assert job["elapsed_seconds"] >= 0
        assert job["source"] == "manual"
        assert updates.last_success_at() is None
    finally:
        release.set()
        service.close()

    job, = updates.history()
    assert job["state"] == "succeeded"
    assert datetime.fromisoformat(job["queued_at"]) <= datetime.fromisoformat(job["started_at"])
    assert job["started_at"] <= job["finished_at"] == updates.last_success_at()
    assert calls == [("Current", str(tmp_path / "data.sqlite"))]


def test_update_failure_is_not_a_success(tmp_path, monkeypatch):
    from src.config_runtime.updates import UPDATE_OPERATION, UpdateData, update_operation

    done = Event()

    def fail(self):
        done.set()
        return {"errors": ["private error details"], "warnings": []}

    monkeypatch.setattr(PipelineOrchestrator, "run_data_update", fail)
    service = ForecastJobService(tmp_path, {UPDATE_OPERATION: update_operation()})
    updates = UpdateData(service)
    service.start()
    try:
        updates.submit()
        assert done.wait(5)
    finally:
        service.close()
    job, = updates.history()
    assert job["state"] == "failed"
    assert job["finished_at"]
    assert job["error"] == "operation_failed"
    assert "private error details" not in str(job)
    assert updates.last_success_at() is None
