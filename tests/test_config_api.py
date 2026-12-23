"""Config HTTP integration with a disposable worker and stubbed heavy operations."""

from pathlib import Path
from threading import Event

import pytest

from src.config_runtime import drafts, model_workflow, updates
from src.forecast_runtime.app import create_forecast_runtime
from src.web_app.app import create_app


@pytest.fixture
def app(tmp_path, monkeypatch):
    root = tmp_path / "jobs"
    monkeypatch.setattr("src.forecast_runtime.app._PRIVATE_ROOT", root)
    runtime = create_forecast_runtime()
    client = create_app("Baseline", forecast_runtime=runtime).test_client()
    try:
        yield client, runtime, root
    finally:
        runtime.close()


def action(client, name, **params):
    return client.post("/api/config/actions", headers={"Origin": "http://localhost"},
                       json={"action": name, "params": params})


def test_disabled_reads_and_request_guards(app):
    client, _, root = app
    response = client.get("/api/config/state")
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json | {"models": []} == dict(enabled=False, models=[], jobs=[], schedules=[],
                                                 updates=dict(history=[], last_success_at=None))
    assert [row["label"] for row in response.json["models"]] == [
        "Baseline", "Linear", "Tree", "MLP", "Rouse Adapted (experimental)",
    ]
    assert client.get("/api/config/results/" + "a" * 32).json == dict(
        prepared=None, training=None, draft=None, publication=None)
    assert client.get("/api/config/schedules/" + "a" * 32 + "/history").json == {"history": []}
    assert action(client, "update").status_code == 503
    assert action(client, [], ).json == {"error": "invalid_action"}
    for url in ("/api/config/state", "/api/config/results/" + "a" * 32,
                "/api/config/schedules/" + "a" * 32 + "/history"):
        response = client.get(url, headers={"Host": "example.test"})
        assert response.status_code == 403
        assert response.json == {"error": "unsafe_request"}
        assert response.headers["Cache-Control"] == "no-store"
    post = lambda **kwargs: client.post("/api/config/actions", **kwargs)
    assert post(json={}).status_code == 403
    headers = {"Origin": "http://localhost"}
    assert post(data="{}", headers=headers).status_code == 415
    assert post(data=" " * 16385, content_type="application/json", headers=headers).status_code == 413
    assert post(data='{"action":"update","action":"update","params":{}}',
                content_type="application/json", headers=headers).status_code == 400
    assert not root.exists()


def test_schedule_actions_and_training_gate(app, monkeypatch):
    client, runtime, root = app
    release = Event()
    runtime.start()
    assert client.get("/api/config/state").json["enabled"] is True
    response = action(client, "schedule-create", date="2099-01-31", time="09:00", frequency="monthly")
    assert response.status_code == 200
    schedule = response.json["schedule"]
    assert schedule["next_due_at"] == "2099-01-31T14:00:00+00:00"
    assert schedule["timezone"] == "Eastern Time"
    key = {"id": schedule["id"]}
    edited = action(client, "schedule-edit", **key, date="2099-02-28", time="10:00", frequency="once")
    assert edited.json["schedule"]["next_due_at"] == "2099-02-28T15:00:00+00:00"
    assert action(client, "schedule-pause", **key).json["schedule"]["next_due_at"] is None
    assert action(client, "schedule-resume", **key).json["schedule"]["state"] == "active"
    assert action(client, "schedule-delete", **key).json == {"schedule": None}
    assert client.get("/api/config/state").json["schedules"] == []

    split = dict(cutoff_date="2026-03-31", val_season="2025-2026")
    result = dict(**split, ready=False)
    monkeypatch.setattr(model_workflow, "prepared_data_result",
                        lambda _root, _get, run_id: result if run_id == "a" * 32 else None)
    params = dict(models=["baseline"], prepared_run_id="a" * 32, **split)
    for name, fields in [
        ("train", params), ("train", dict(params, prepared_run_id="b" * 32)),
        ("train", dict(params, prepared_run_id=[])), ("train", dict(params, models=[{}])),
        ("prepare", dict(split, cutoff_date=[])), ("prepare", dict(split, db_path="outside")),
        ("generate", {"model": []}), ("publish", {"draft_id": {}}),
        ("schedule-delete", key), ("update", {"shell": "invalid"}),
    ]:
        response = action(client, name, **fields)
        assert (response.status_code, response.json) == (400, {"error": "invalid_action"})
    result["ready"] = True
    assert action(client, "train", **dict(params, val_season="2024-2025")).status_code == 400
    assert client.get("/api/config/state").json["jobs"] == []
    response = action(client, "train", **params)
    assert (response.status_code, response.json) == (202, {"jobs": [], "skipped_formula_models": ["baseline"]})


def test_update_is_queued_and_deduplicated(app, monkeypatch):
    client, runtime, _ = app
    entered, release = Event(), Event()

    def update(_self):
        entered.set()
        assert release.wait(5)
        return {"errors": [], "warnings": []}

    monkeypatch.setattr(updates.PipelineOrchestrator, "run_data_update", update)
    response = client.post("/api/forecast/jobs", headers={"Origin": "http://localhost"},
                           json={"operation": updates.UPDATE_OPERATION, "params": {}})
    assert (response.status_code, response.json) == (400, {"error": "invalid_job"})
    runtime.start()
    try:
        response = action(client, "update")
        assert response.status_code == 202
        assert entered.wait(5)
        assert action(client, "update").json == response.json
        state = client.get("/api/config/state").json
        job, = state["jobs"]
        entry, = state["updates"]["history"]
        assert job["state"] == "running" and "progress" not in job
        assert entry["run_id"] == response.json["run_id"]
        assert entry["started_at"] and entry["elapsed_seconds"] >= 0
        assert state["updates"]["last_success_at"] is None
    finally:
        release.set()
        runtime.close()


def test_selected_model_settings_are_validated_before_enqueue(app, monkeypatch):
    client, runtime, _ = app
    runtime.start()
    split = dict(cutoff_date="2026-03-31", val_season="2025-2026")
    monkeypatch.setattr(model_workflow, "prepared_data_result", lambda *_: dict(ready=True, **split))
    submitted = []
    monkeypatch.setattr(runtime.service, "submit",
                        lambda operation, params: (submitted.append((operation, params)) or "a" * 32))
    base = dict(prepared_run_id="a" * 32, models=["tree", "mlp"], **split)
    for settings in ({"tree": {"xgb_trials": 0}}, {"mlp": {"epochs": True}},
                     {"tree": {"epochs": 5}}, {"linear": {"epochs": 3}},
                     {"mlp": {"output_dir": "somewhere"}}, {"mlp": []}):
        rejected = action(client, "train", **base, settings=settings)
        assert (rejected.status_code, rejected.json, submitted) == (400, {"error": "invalid_action"}, [])
    trained = action(client, "train", **base, settings={"tree": {"xgb_trials": 4}, "mlp": {"epochs": 5, "patience": 2}})
    assert trained.status_code == 202
    assert [job["model"] for job in trained.json["jobs"]] == ["tree", "mlp"]
    assert submitted == [("train_xgboost", dict(**split, xgb_trials=4)),
                         ("train_mlp", dict(**split, epochs=5, patience=2))]


def test_rouse_only_training_rejects_explicit_legacy_split(app, monkeypatch):
    client, runtime, _ = app
    runtime.start()
    monkeypatch.setattr(
        model_workflow, "prepared_data_result",
        lambda *_: dict(ready=False, rouse=dict(ready=True, n_train=2, n_val=1)),
    )
    submitted = []

    def submit(operation, params):
        submitted.append((operation, params))
        return "b" * 32

    monkeypatch.setattr(runtime.service, "submit", submit)
    base = dict(prepared_run_id="a" * 32, models=["rouse"])
    for fields in (
        {"cutoff_date": "not-a-date"},
        {"cutoff_date": "2026-03-31"},
        {"val_season": "2092-2093"},
    ):
        response = action(client, "train", **base, **fields)
        assert (response.status_code, response.json, submitted) == (
            400, {"error": "invalid_action"}, [],
        )

    assert action(client, "train", **base).status_code == 202
    assert submitted == [("train_rouse", {})]
