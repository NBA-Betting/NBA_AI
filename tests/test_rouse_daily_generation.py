import json
import logging

import pytest

from src.forecast_runtime import app
from tests.test_forecast_selected_predictors import fixture_file, pipeline, stub  # noqa: F401

RUN_ID = "b" * 32


@pytest.fixture
def daily(pipeline, monkeypatch, tmp_path):  # noqa: F811
    module, config = pipeline
    private = tmp_path / ".forecast_jobs"
    private.mkdir()
    monkeypatch.setattr(app, "_PRIVATE_ROOT", private)
    models = tmp_path / "models"
    fixture_file(models / "linear/model.joblib")
    fixture_file(models / "tree/home_model.json")
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    calls, saved = [], {}

    def predict(ids, name, *, save, skipped, **kw):
        from src.predictions import prediction_manager as manager

        calls.append((name, kw, manager.PREDICTORS_CONFIG.get(name, {}).get("model_paths")))
        return {"game": {"pred_home_win_pct": 0.6}}

    manager = stub(monkeypatch, "src.predictions.prediction_manager", PREDICTORS_CONFIG=config["predictors"],
                   make_pre_game_predictions=predict,
                   save_predictions=lambda values, name, **kw: saved.__setitem__(name, (values, kw)))
    from src import predictions as package

    monkeypatch.setattr(package, "prediction_manager", manager, raising=False)
    return module, private, calls, saved


def publish(private, *, manifest=True):
    bundle = private / "runs" / RUN_ID / "rouse"
    fixture_file(bundle / "model.json")
    fixture_file(bundle / "evaluation.json")
    if manifest:
        (private / "active-bundles.json").write_text(
            json.dumps({"rouse": {"operation": "train_rouse", "run_id": RUN_ID}}), encoding="utf-8")
    return bundle


def run(module):
    return module.PipelineOrchestrator("2025-2026", db_path="stub", forecast_days=1)._stage_generate_predictions(["game"], False)


def test_published_rouse_runs_in_default_daily_generation(daily):
    module, private, calls, saved = daily
    bundle = publish(private)
    result = run(module)
    assert result["status"] == "ok" and result["by_predictor"]["Rouse"] == 1
    rouse = [c for c in calls if c[0] == "Rouse"]
    assert rouse == [("Rouse", {"db_path": "stub"}, [str(bundle / "model.json")])]
    assert saved["Rouse"][0] == {"game": {"pred_home_win_pct": 0.6, "_forecast_run_id": RUN_ID}}


def test_without_published_rouse_it_is_skipped_with_a_log(daily, caplog):
    module, _private, calls, saved = daily
    with caplog.at_level(logging.INFO):
        result = run(module)
    assert result["status"] == "ok" and result["error"] is None
    assert "Rouse" not in saved and all(c[0] != "Rouse" for c in calls)
    assert "Rouse skipped: no published Rouse model" in caplog.text


def test_ensemble_components_are_unchanged_and_exclude_rouse(daily):
    module, private, calls, _saved = daily
    before = [c[0] for c in calls] or None
    run(module)
    baseline_order = [c[0] for c in calls]
    calls.clear()
    publish(private)
    run(module)
    order = [c[0] for c in calls]
    assert before is None
    assert baseline_order == ["Baseline", "Linear", "Tree", "Ensemble"]
    assert order == ["Baseline", "Linear", "Tree", "Ensemble", "Rouse"]


def test_unpublished_or_unverified_model_json_is_not_used(daily, caplog):
    module, private, calls, saved = daily
    publish(private, manifest=False)  # model.json on disk, never activated
    run(module)
    assert "Rouse" not in saved
    # Activated but the bundle lost an artifact: warn, skip, not an error.
    publish(private)
    (private / "runs" / RUN_ID / "rouse" / "evaluation.json").write_bytes(b"")
    with caplog.at_level(logging.WARNING):
        result = run(module)
    assert result["status"] == "ok" and "Rouse" not in saved
    assert "Rouse skipped: published model could not be verified" in caplog.text
