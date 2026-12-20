import builtins
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import ModuleType

import pytest

from src.forecast_jobs.predictions import prediction_operation
from src.forecast_jobs.service import ForecastJobService, InvalidJob


@pytest.fixture
def service():
    with TemporaryDirectory() as root:
        worker = ForecastJobService(Path(root), {"generate_predictions": prediction_operation()})
        worker.start()
        try:
            yield worker
        finally:
            worker.close()


@pytest.mark.parametrize("params", [
    {"command": "pre-game"}, {"path": "model.pt"}, {"season": None},
    {"bundle_paths": {"linear": "untrusted"}},
    {"season": True}, {"season": 2025}, {"season": "current"},
    {"season": "2025-26"}, {"season": "2025-2027"}, {"season": "1899-1900"},
    {"season": "2100-2101"}, {"season": "2025-2026\n"},
    {"season": "--mode=full"}, {"season": "２０２５-２０２６"},
])
def test_invalid_params_are_not_enqueued(service, monkeypatch, params, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid input must not launch a process")

    monkeypatch.setattr(subprocess, "run", unexpected)
    with pytest.raises(InvalidJob, match="^invalid params$"):
        service.submit("generate_predictions", params)
    assert service.list_jobs() == []
    assert capsys.readouterr() == ("", "")


def wait_for_job(service, params):
    run_id = service.submit("generate_predictions", params)
    deadline = monotonic() + 5
    while monotonic() < deadline:
        job = service.get_job(run_id)
        if job["state"] not in {"queued", "running"}:
            return job
        sleep(0.01)
    pytest.fail("forecast job did not finish")


def fake_process(monkeypatch, *, result, expected_season, selected=None):
    calls = []
    orchestrator = ModuleType("src.pipeline.orchestrator")

    class Pipeline:
        def __init__(self, *, season, forecast_days=1):
            assert selected is None
            calls.append((season, forecast_days))

        def run_pre_game(self, *, dry_run):
            assert dry_run is False
            if isinstance(result, Exception):
                raise result
            return result

    orchestrator.PipelineOrchestrator = Pipeline
    inference = ModuleType("src.forecast_runtime.inference")

    def run_selected(season, payload, *, forecast_days=1):
        assert json.loads(payload) == selected
        calls.append((season, forecast_days))
        return result

    inference.run_selected_pre_game = run_selected

    def run(argv, *, cwd, shell, stdin, stdout, stderr, check):
        assert argv[0] == sys.executable
        assert argv[1:4] == ["-I", "-B", "-c"]
        assert argv[5:7] == [str(cwd), expected_season]
        assert len(argv) == (8 if selected else 7)
        assert cwd == Path(__file__).resolve().parents[1]
        assert shell is check is False
        assert stdin == stdout == stderr == subprocess.DEVNULL
        # Execute the fixed bootstrap against the fake public pipeline in a
        # fresh namespace without launching a process or changing sys.path.
        child_sys = ModuleType("sys")
        child_sys.argv = ["-c", *argv[5:]]
        child_sys.path = []
        child_sys.exit = sys.exit
        def child_import(name, *args, **kwargs):
            if name == "sys":
                return child_sys
            return {orchestrator.__name__: orchestrator, inference.__name__: inference}[name]

        with pytest.raises(SystemExit) as exit_info:
            exec(argv[4], {"__builtins__": vars(builtins) | {"__import__": child_import}})
        assert child_sys.path[0] == str(cwd)
        return subprocess.CompletedProcess(argv, exit_info.value.code)

    monkeypatch.setattr(subprocess, "run", run)
    return calls


@pytest.mark.parametrize("params, expected_season, count, message", [
    ({}, "Current", 3, "Pre-game predictions generated."),
    ({"season": "Current"}, "Current", 0, "No upcoming games to predict."),
    ({"season": "1900-1901"}, "1900-1901", 1, "Pre-game predictions generated."),
    ({"season": "2099-2100"}, "2099-2100", 0, "No upcoming games to predict."),
])
def test_success_dispatches_pre_game_only(service, monkeypatch, params, expected_season, count, message, capsys):
    calls = fake_process(monkeypatch, result={"status": "success", "errors": [], "predictions_generated": count},
                         expected_season=expected_season)
    job = wait_for_job(service, params)
    assert calls == [(expected_season, 7)]
    assert job == {"run_id": job["run_id"], "operation": "generate_predictions", "state": "succeeded",
                   "progress": 100, "error": None, "logs": ["Running pre-game predictions.", message]}
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("result, message", [
    ({"status": "partial", "errors": ["private/path"], "predictions_generated": 3},
     "Pre-game pipeline completed only partially; some updates may have been saved."),
    ({"status": "failed", "errors": ["private/path"], "predictions_generated": 0},
     "Pre-game pipeline failed."),
    ({"status": "success", "errors": ["private/path"], "predictions_generated": 1},
     "Pre-game pipeline failed."),
    (RuntimeError("private/path"), "Pre-game pipeline failed."),
])
def test_unsuccessful_runs_are_not_reported_as_success(service, monkeypatch, result, message, capsys, caplog):
    calls = fake_process(monkeypatch, result=result, expected_season="Current")
    job = wait_for_job(service, {})
    assert calls == [("Current", 7)]
    assert job == {"run_id": job["run_id"], "operation": "generate_predictions", "state": "failed",
                   "progress": 10, "error": "operation_failed", "logs": ["Running pre-game predictions.", message]}
    assert "private/path" not in caplog.text
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("has_selection", [False, True])
def test_forecast_api_uses_server_selection_without_mutating_parent(monkeypatch, capsys, has_selection):
    from flask import Flask
    from src.forecast_jobs.api import create_forecast_api

    before = dict(os.environ)
    with TemporaryDirectory() as root:
        selected = {"linear": Path(root) / "selected model"} if has_selection else {}
        calls = fake_process(monkeypatch, expected_season="Current", selected={
            key: str(path) for key, path in selected.items()
        } or None, result={"status": "success", "errors": [], "predictions_generated": 1})
        worker = ForecastJobService(Path(root), {
            "generate_predictions": prediction_operation(resolve_bundles=lambda: selected)
        })
        app = Flask(__name__)
        app.register_blueprint(create_forecast_api(worker))
        config_before = dict(app.config)
        worker.start()
        try:
            client = app.test_client()
            response = client.post("/api/forecast/jobs", headers={"Origin": "http://localhost"},
                                   json={"operation": "generate_predictions", "params": {}})
            assert response.status_code == 202
            url = "/api/forecast/jobs/" + response.json["run_id"]
            deadline = monotonic() + 5
            while monotonic() < deadline:
                job = client.get(url).json
                if job["state"] not in {"queued", "running"}:
                    break
                sleep(0.01)
            assert job["state"] == "succeeded"
            assert job["logs"] == ["Running pre-game predictions.", "Pre-game predictions generated."]
            assert calls == [("Current", 7)]
        finally:
            worker.close()
        assert dict(app.config) == config_before
    assert dict(os.environ) == before
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("selection", [None, {"baseline": Path.cwd()}, {"linear": Path("relative")}])
def test_invalid_server_selection_fails_without_launch(monkeypatch, selection, caplog, capsys):
    def resolve():
        if selection is None:
            raise ValueError("private/path")
        return selection

    def unexpected(*args, **kwargs):
        pytest.fail("invalid selection must not launch a process")

    monkeypatch.setattr(subprocess, "run", unexpected)
    with TemporaryDirectory() as root:
        worker = ForecastJobService(Path(root), {"generate_predictions": prediction_operation(resolve_bundles=resolve)})
        worker.start()
        try:
            job = wait_for_job(worker, {})
        finally:
            worker.close()
    assert job == {"run_id": job["run_id"], "operation": "generate_predictions", "state": "failed",
                   "progress": 10, "error": "operation_failed",
                   "logs": ["Running pre-game predictions.", "Active model selection could not be loaded."]}
    assert "private/path" not in caplog.text
    assert capsys.readouterr() == ("", "")


def test_process_launch_failure_is_sanitized(service, monkeypatch, caplog, capsys):
    def fail(*args, **kwargs):
        raise OSError("private/path")

    monkeypatch.setattr(subprocess, "run", fail)
    job = wait_for_job(service, {})
    assert job == {"run_id": job["run_id"], "operation": "generate_predictions", "state": "failed",
                   "progress": 10, "error": "operation_failed",
                   "logs": ["Running pre-game predictions.", "Pre-game pipeline could not start."]}
    assert "private/path" not in caplog.text
    assert capsys.readouterr() == ("", "")
