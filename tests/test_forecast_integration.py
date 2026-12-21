"""Public Forecast wiring tests: no production worker, databases, or network."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.forecast_jobs.service import ForecastJobService, Operation
from src.web_app.app import create_app


@pytest.fixture
def forecast_app(tmp_path):
    def never_run(*_args):
        pytest.fail("the factory must not start the worker")

    root = tmp_path / "forecast"
    training = {
        "id": "train_mlp", "label": "MLP", "kind": "train", "enabled": True,
        "unavailable_reason": None,
        "fields": [{"name": "epochs", "label": "Epochs", "type": "integer",
                    "default": 200, "min": 1, "max": 1000}],
    }
    prediction = {
        "id": "generate_predictions", "label": "Generate predictions", "kind": "predict",
        "enabled": False, "unavailable_reason": "Dependencies unavailable.", "fields": [],
    }
    runtime = SimpleNamespace(
        service=ForecastJobService(root, {"train_mlp": Operation(validate=dict, run=never_run)}),
        catalog=lambda: [training, prediction],
    )
    app = create_app("Baseline", forecast_runtime=runtime)
    return app.test_client(), root, [training, prediction]


def test_forecast_is_registered_beside_legacy_pages(forecast_app):
    client, root, _rows = forecast_app
    for path in ("/config", "/config?section=scheduled"):
        page = client.get(path)
        assert page.status_code == 200
        assert b'/api/config/state' in page.data
    page = client.get('/forecast')
    assert page.status_code == 200
    assert b'data-catalog-url="/api/forecast/catalog"' in page.data
    assert b'data-jobs-url="/api/forecast/jobs"' in page.data
    for path in ("/", "/dashboard"):
        existing = client.get(path)
        assert existing.status_code == 200
        assert b'href="/config">Config</a>' in existing.data
        assert b'href="/forecast">Forecast</a>' not in existing.data
    assert client.get("/game-dates?month=invalid").json == {
        "error": "Invalid month. Expected YYYY-MM."
    }
    assert client.application.config["PREDICTOR"] == "Baseline"
    assert not root.exists()


def test_games_table_explains_schedule_and_forecast_columns(forecast_app):
    client, _root, _rows = forecast_app
    response = client.get('/')
    assert response.status_code == 200
    for label in (b'Time / status', b'Home team', b'Away team', b'Betting line',
                  b'Game score', b'Forecast', b'Predicted margin', b'Likely winner'):
        assert label + b'</th>' in response.data


def test_catalog_and_jobs_reads_do_not_start_or_initialize_the_store(forecast_app):
    client, root, rows = forecast_app
    catalog = client.get("/api/forecast/catalog", headers={"Origin": "https://other.test"})
    assert catalog.status_code == 200
    assert catalog.json == {"operations": rows}
    assert catalog.headers["Cache-Control"] == "no-store"
    assert client.get("/api/forecast/jobs").json == {"jobs": []}
    assert client.get("/api/forecast/jobs/unknown").json == {"error": "not_found"}
    response = client.post("/api/forecast/catalog", json={})
    assert response.status_code == 405
    response = client.post("/api/forecast/jobs", headers={"Origin": "http://localhost"},
                           json={"operation": "train_mlp", "params": {"epochs": 2}})
    assert response.status_code == 503
    assert response.json == {"error": "unavailable"}
    assert not root.exists()


@pytest.mark.parametrize("host,peer", [("evil.test", "127.0.0.1"),
                                      ("localhost", "192.0.2.1"),
                                      ("localhost:0", "127.0.0.1")])
def test_catalog_guard_matches_jobs_and_ignores_forwarding(forecast_app, host, peer):
    client, root, _rows = forecast_app
    for url in ("/api/forecast/catalog", "/api/forecast/jobs"):
        response = client.get(url, headers={"Host": host, "X-Forwarded-Host": "localhost",
                                           "X-Forwarded-For": "127.0.0.1"},
                              environ_overrides={"REMOTE_ADDR": peer})
        assert response.status_code == 403
        assert response.json == {"error": "unsafe_request"}
        assert response.headers["Cache-Control"] == "no-store"
    assert not root.exists()


@pytest.mark.parametrize("debug,serving,expected", [(False, False, True), (True, False, False),
                                                    (True, True, True)])
def test_launcher_owns_worker_only_in_serving_process(monkeypatch, debug, serving, expected):
    import start_app

    events = []
    app = Mock()
    runtime = Mock()
    app.extensions = {"forecast": runtime}
    runtime.start.side_effect = lambda: events.append("start")
    runtime.close.side_effect = lambda: events.append("close")
    app.run.side_effect = lambda **_kwargs: events.append("run")
    create = Mock(return_value=app)
    monkeypatch.setattr(start_app, "create_app", create)
    monkeypatch.setattr(start_app, "setup_logging", lambda log_level: None)
    if serving:
        monkeypatch.setenv("WERKZEUG_RUN_MAIN", "true")
    else:
        monkeypatch.delenv("WERKZEUG_RUN_MAIN", raising=False)
    argv = ["start_app.py", "--predictor", "Baseline", "--port", "5001"]
    monkeypatch.setattr(sys, "argv", argv + (["--debug"] if debug else []))

    start_app.main()

    create.assert_called_once_with(predictor="Baseline")
    app.run.assert_called_once_with(debug=debug, port=5001)
    assert events == (["start", "run", "close"] if expected else ["run"])


def test_normal_launcher_locks_root_and_closes_service_on_exit(tmp_path, monkeypatch):
    from flask import Flask
    import start_app
    from src.forecast_runtime import app as composition, phase5, training
    from src.config_runtime.runtime import ConfigRuntime

    root = tmp_path / "forecast"
    monkeypatch.setattr(composition, "_PRIVATE_ROOT", root)
    monkeypatch.setattr(training, "_unavailable_reason", lambda _trainer: None)
    monkeypatch.setattr(phase5, "_unavailable_reason", lambda: None)
    # This launcher test substitutes the entire job-service startup below.
    monkeypatch.setattr(ConfigRuntime, 'start', lambda _runtime: None)
    monkeypatch.setattr(ConfigRuntime, 'close', lambda _runtime: None)
    monkeypatch.setattr(start_app, "setup_logging", lambda log_level: None)
    monkeypatch.setattr(sys, "argv", ["start_app.py", "--predictor", "Baseline"])
    events = []
    monkeypatch.setattr(ForecastJobService, "start", lambda _service: events.append("start"))
    monkeypatch.setattr(ForecastJobService, "close", lambda _service: events.append("close"))

    def serve(app, *, debug, port):
        assert (debug, port) == (False, 5000)
        events.append("serve")
        assert (root / "owner.lock").is_file()
        response = app.test_client().get("/api/forecast/catalog")
        assert response.status_code == 200
        assert all(row["enabled"] for row in response.json["operations"])
        contender.start()
        assert not any(row["enabled"] for row in contender.catalog())
        raise RuntimeError("server stopped")

    monkeypatch.setattr(Flask, "run", serve)
    contender = composition.create_forecast_runtime(root)
    assert not root.exists()
    with pytest.raises(RuntimeError, match="server stopped"):
        start_app.main()
    assert events == ["start", "serve", "close"]
    try:
        contender.start()
        assert events == ["start", "serve", "close", "start"]
    finally:
        contender.close()


def test_normal_composition_activates_phase5_and_resolves_selected_predictions(tmp_path, monkeypatch):
    from src.forecast_jobs import predictions
    from src.forecast_runtime import app as composition, phase5, training

    root = tmp_path / "forecast"
    monkeypatch.setattr(composition, "_PRIVATE_ROOT", root)
    monkeypatch.setattr(training, "_unavailable_reason", lambda _trainer: None)
    monkeypatch.setattr(phase5, "_unavailable_reason", lambda: "Phase 5 L1 cache is unavailable.")
    service_builder = Mock(wraps=ForecastJobService)
    monkeypatch.setattr(composition, "ForecastJobService", service_builder)
    run_pipeline = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(predictions.subprocess, "run", run_pipeline)

    app = create_app("Baseline")
    runtime = app.extensions["forecast"]
    client = app.test_client()
    response = client.get("/api/forecast/catalog")
    assert response.status_code == 200
    rows = {row["id"]: row for row in response.json["operations"]}
    assert list(rows) == ["train_ridge", "train_xgboost", "train_mlp", "train_rouse", "train_phase3",
                          "train_phase5", "generate_predictions", "activate"]
    assert rows["train_phase5"]["unavailable_reason"] == "Phase 5 L1 cache is unavailable."
    assert not any(row["enabled"] for row in rows.values())
    assert not root.exists()
    service_root, operations = service_builder.call_args.args
    assert service_root == root
    from src.config_runtime.runtime import PRIVATE_OPERATIONS

    assert set(operations) == set(rows) | set(PRIVATE_OPERATIONS)

    run_id = "a" * 32
    bundle = root / "runs" / run_id / "artifacts" / "phase5"
    vectors = bundle / "l1_vectors"
    vectors.mkdir(parents=True)
    for name in ("l1.pt", "l2.pt", "l3l4.pt", "metadata.json", "profiles.npz", "archetypes.npz"):
        (bundle / name).write_bytes(b"staged")
    summary = {"n_errors": 0, "n_skipped": 0, "n_players": 1, "n_processed": 1}
    (vectors / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    monkeypatch.setattr(runtime.service, "get_job", lambda job_id: {
        "run_id": job_id, "operation": "train_phase5", "state": "succeeded",
    } if job_id == run_id else None)
    prediction = operations["generate_predictions"]
    activation = operations["activate"]
    context = Mock()
    params = prediction.validate({"season": "2025-2026"})
    prediction.run(context, params)
    assert run_pipeline.call_args.args[0][-1] == "2025-2026"
    assert not (root / "active-bundles.json").exists()

    activation_params = activation.validate({"run_id": run_id})
    with pytest.raises(ValueError):
        activation.run(context, activation_params)
    assert not (root / "active-bundles.json").exists()
    (vectors / "7.npz").write_bytes(b"vector")
    activation.run(context, activation_params)
    prediction.run(context, params)
    argv = run_pipeline.call_args.args[0]
    assert argv[-2] == "2025-2026"
    assert json.loads(argv[-1]) == {"phase5": str(bundle)}

    (vectors / "summary.json").write_text(json.dumps({**summary, "n_processed": 0}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Active model selection could not be loaded"):
        prediction.run(context, params)
    assert run_pipeline.call_count == 2
