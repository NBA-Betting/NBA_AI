"""Config drafts through the controlled job handlers and disposable SQLite."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import sqlite3
from types import SimpleNamespace

import pytest

from src import utils
from src.forecast_runtime.activation import BundleLayout


SEASON = "2025-2026"
DRAFT = "a" * 32
TRAIN = "b" * 32


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    from src.config_runtime.drafts import GENERATE_DRAFT, draft_operations

    now = datetime.now(timezone.utc).replace(microsecond=0)
    tip = (now + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    path = tmp_path / "games.sqlite"
    root = tmp_path / "jobs"
    run = root / "runs" / DRAFT
    run.mkdir(parents=True)
    logs = []
    jobs = {DRAFT: dict(run_id=DRAFT, state="succeeded", operation=GENERATE_DRAFT)}
    context = SimpleNamespace(run_id=DRAFT, root=run, log=logs.append)
    layouts = {"train_ridge": BundleLayout("linear", "linear", ("model.joblib", "scaler.json"))}
    operations = draft_operations(root, path, jobs.get, layouts)
    monkeypatch.setattr(utils, "get_utc_now", lambda: now)
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE Games(game_id TEXT PRIMARY KEY, date_time_utc TEXT, away_team TEXT,
                home_team TEXT, status INTEGER, status_text TEXT, season TEXT, season_type TEXT);
            CREATE TABLE Features(game_id TEXT PRIMARY KEY, feature_set TEXT);
            CREATE TABLE Predictions(game_id TEXT, predictor TEXT, prediction_datetime TEXT,
                prediction_set TEXT, PRIMARY KEY (game_id, predictor));
            CREATE TABLE Betting(game_id TEXT PRIMARY KEY, espn_current_spread REAL, espn_current_total REAL);
            INSERT INTO Betting VALUES ('game', -3, 220);
        """)
        db.execute("INSERT INTO Games VALUES ('game', ?, 'BOS', 'NYK', 1, NULL, ?, 'Regular Season')", (tip, SEASON))
        db.execute("INSERT INTO Features VALUES ('game', ?)", (json.dumps({
            "Home_PPG": 110, "Home_OPP_PPG": 100, "Away_PPG": 102, "Away_OPP_PPG": 108,
        }),))
    return SimpleNamespace(root=root, path=path, jobs=jobs, context=context, ops=operations, tip=tip, now=now, logs=logs)


def invoke(runtime, name, params):
    operation = runtime.ops[name]
    operation.run(runtime.context, operation.validate(params))


def rows(runtime, sql):
    with closing(sqlite3.connect(runtime.path)) as db:
        return db.execute(sql).fetchall()


def generate(runtime, **params):
    from src.config_runtime.drafts import GENERATE_DRAFT, read_draft

    invoke(runtime, GENERATE_DRAFT, {"season": SEASON, **params})
    return read_draft(runtime.root, runtime.jobs.get, DRAFT)


def publish(runtime, draft_id=DRAFT):
    from src.config_runtime.drafts import PUBLISH_DRAFT

    invoke(runtime, PUBLISH_DRAFT, {"draft_id": draft_id})


def test_baseline_draft_is_private_and_publish_versions_once(runtime, capsys):
    from src.config_runtime.drafts import GENERATE_DRAFT, read_publication
    from src.predictions.prediction_manager import save_predictions

    save_predictions({"game": {"pred_home_win_pct": 0.5}}, "Baseline", runtime.path,
                     publication_time=runtime.now - timedelta(seconds=1))
    before = runtime.path.read_bytes()
    draft = generate(runtime, model="Baseline")
    assert runtime.path.read_bytes() == before
    assert draft["draft_id"] == DRAFT and draft["season"] == SEASON
    assert draft["model"] == "Baseline" and draft["model_version"] == "formula-v1"
    assert datetime.fromisoformat(draft["generated_at"]).tzinfo is not None
    row, = draft["predictions"]
    assert (row["game_id"], row["tipoff_utc"], row["away_team"], row["home_team"]) == (
        "game", runtime.tip, "BOS", "NYK")
    assert row["prediction"]["pred_home_score"] == 109
    assert row["prediction"]["pred_away_score"] == 101
    assert read_publication(runtime.path, DRAFT) is None
    with pytest.raises(ValueError, match="^Draft already exists\\.$"):
        invoke(runtime, GENERATE_DRAFT, {"season": SEASON, "model": "Baseline"})

    publish(runtime)
    current, = rows(runtime, "SELECT prediction_set FROM Predictions")
    assert json.loads(current[0])["pred_home_score"] == 109
    assert json.loads(current[0])["_forecast_draft_id"] == DRAFT
    history = rows(runtime, "SELECT prediction_set, line_spread, line_total FROM PredictionLog ORDER BY prediction_datetime")
    assert len(history) == 2
    assert json.loads(history[0][0]) == {"pred_home_win_pct": 0.5}
    assert history[1] == (current[0], -3, 220)
    assert read_publication(runtime.path, DRAFT)["published_count"] == 1
    after = runtime.path.read_bytes()
    publish(runtime)
    assert runtime.path.read_bytes() == after
    assert not (runtime.root / "active-bundles.json").exists()
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")


@pytest.mark.parametrize("change", ["tipoff", "rescheduled", "postponed", "started", "deleted"])
def test_publish_rejects_unavailable_fixture_without_writes(runtime, monkeypatch, change):
    from src.config_runtime.drafts import read_publication

    generate(runtime, model="Baseline")
    with closing(sqlite3.connect(runtime.path)) as db, db:
        if change == "tipoff":
            monkeypatch.setattr(utils, "get_utc_now", lambda: datetime.fromisoformat(runtime.tip))
        elif change == "rescheduled":
            db.execute("UPDATE Games SET date_time_utc='2099-12-01T03:00:00Z'")
        elif change == "postponed":
            db.execute("UPDATE Games SET status_text='PPD'")
        elif change == "started":
            db.execute("UPDATE Games SET status=2")
        else:
            db.execute("DELETE FROM Games")
    before = runtime.path.read_bytes()
    with pytest.raises(ValueError, match="^No draft predictions are still eligible for publication\\.$"):
        publish(runtime)
    assert runtime.path.read_bytes() == before
    assert read_publication(runtime.path, DRAFT) is None


def test_candidate_uses_trusted_legacy_bundle_and_never_activates_it(runtime):
    import joblib
    import numpy as np
    from sklearn.dummy import DummyRegressor
    from src.predictions.features import FEATURE_NAMES

    bundle = runtime.root / "runs" / TRAIN / "linear"
    bundle.mkdir(parents=True)
    model = DummyRegressor().fit(np.zeros((1, len(FEATURE_NAMES))), [[120, 110]])
    joblib.dump(model, bundle / "model.joblib")
    (bundle / "scaler.json").write_text(json.dumps({"mean": [0] * len(FEATURE_NAMES),
                                                   "std": [1] * len(FEATURE_NAMES)}), encoding="utf-8")
    runtime.jobs[TRAIN] = dict(run_id=TRAIN, state="succeeded", operation="train_ridge")
    manifest = runtime.root / "active-bundles.json"
    manifest.write_text("{}\n", encoding="utf-8")
    with closing(sqlite3.connect(runtime.path)) as db, db:
        db.execute("UPDATE Features SET feature_set=?", (json.dumps(dict.fromkeys(FEATURE_NAMES, 100)),))
    before = runtime.path.read_bytes(), manifest.read_bytes()
    draft = generate(runtime, model="Linear", run_id=TRAIN)
    assert draft["model_version"] == TRAIN
    assert draft["predictions"][0]["prediction"]["pred_home_score"] == 120
    assert (runtime.path.read_bytes(), manifest.read_bytes()) == before
    with closing(sqlite3.connect(runtime.path)) as db, db:
        db.execute("DELETE FROM Features")
    publish(runtime)
    current, = rows(runtime, "SELECT predictor, prediction_set FROM Predictions")
    assert current[0] == "Linear"
    assert json.loads(current[1])["pred_home_score"] == 120
    assert json.loads(current[1])["_forecast_run_id"] == TRAIN
    assert manifest.read_bytes() == before[1]


def test_same_instant_distinct_drafts_both_append_history(runtime):
    from src.config_runtime.drafts import GENERATE_DRAFT

    generate(runtime, model="Baseline")
    publish(runtime)
    another = "c" * 32
    runtime.context = SimpleNamespace(run_id=another, root=runtime.root / "runs" / another, log=runtime.logs.append)
    runtime.context.root.mkdir()
    runtime.jobs[another] = dict(run_id=another, state="succeeded", operation=GENERATE_DRAFT)
    invoke(runtime, GENERATE_DRAFT, {"season": SEASON, "model": "Baseline"})
    publish(runtime, another)
    history = rows(runtime, "SELECT prediction_set FROM PredictionLog ORDER BY prediction_datetime")
    assert [json.loads(row[0])["_forecast_draft_id"] for row in history] == [DRAFT, another]


def test_invalid_job_or_missing_output_never_publishes(runtime):
    before = runtime.path.read_bytes()
    with pytest.raises(ValueError, match="^A succeeded training run is required\\.$"):
        generate(runtime, model="Linear", run_id=TRAIN)
    runtime.jobs[TRAIN] = dict(run_id=TRAIN, state="succeeded", operation="train_ridge")
    with pytest.raises(ValueError, match="training bundle is unavailable"):
        generate(runtime, model="Linear", run_id=TRAIN)
    with pytest.raises(ValueError, match="^No generated draft is available\\.$"):
        publish(runtime)
    with pytest.raises(ValueError):
        publish(runtime, "../fake")
    with pytest.raises(ValueError):
        generate(runtime, model="Baseline", path="arbitrary")
    assert runtime.path.read_bytes() == before
