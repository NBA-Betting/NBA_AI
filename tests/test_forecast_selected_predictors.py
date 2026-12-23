import importlib.util
import json
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace

import pytest


def stub(monkeypatch, name, **attributes):
    module = ModuleType(name)
    vars(module).update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture
def pipeline(monkeypatch):
    from src import pipeline as package

    config = {"predictors": {"Tree": {"model_paths": ["configured tree"]}}}
    stub(monkeypatch, "src.config", config=config)
    conn = SimpleNamespace(execute=lambda *_: [("game",)])
    stub(monkeypatch, "src.database", DB_PATH="stub", get_db=lambda *_: nullcontext(conn))
    stub(monkeypatch, "src.logging_config", setup_logging=lambda **_: None)
    stub(monkeypatch, "src.utils", determine_current_season=None, get_current_eastern_datetime=None,
         get_eastern_tz=None, get_utc_now=lambda: SimpleNamespace(strftime=lambda _: "now"))
    stub(monkeypatch, "src.database_updater.database_update_manager", update_pre_game_data=lambda *_: None)
    path = Path(__file__).resolve().parents[1] / "src/pipeline/orchestrator.py"
    spec = importlib.util.spec_from_file_location("src.pipeline.orchestrator", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    monkeypatch.setattr(package, "orchestrator", module, raising=False)
    spec.loader.exec_module(module)
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: True if name == "torch" else find_spec(name))
    return module, config


def manager_stub(monkeypatch, config, record):
    from src import predictions as package

    def predict(game_ids, name, *, save, skipped):
        assert game_ids == ["game"]
        assert save is False
        record(name, manager.PREDICTORS_CONFIG.get(name, {}).get("model_paths", []))
        return {"game": {}}

    manager = stub(monkeypatch, "src.predictions.prediction_manager", PREDICTORS_CONFIG=config["predictors"],
                   make_pre_game_predictions=predict, save_predictions=lambda *_, **__: None)
    monkeypatch.setattr(package, "prediction_manager", manager, raising=False)
    return manager


def fixture_file(path, contents=b"fixture"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)


@pytest.mark.parametrize("forecast_days", [1, 7])
@pytest.mark.parametrize("select_tree", [False, True])
def test_selected_pipeline_uses_bundle_paths_and_an_isolated_phase3_cache(
    pipeline, monkeypatch, select_tree, forecast_days,
):
    from src.forecast_runtime import provisional
    from src.forecast_runtime.inference import run_selected_pre_game

    module, config = pipeline
    calls = {}
    preparations = []
    scoped = False

    def prepare(*args):
        preparations.append(args)
        return {"game": {}}

    @contextmanager
    def scope(inputs):
        nonlocal scoped
        assert inputs == {"game": {}}
        scoped = True
        try:
            yield
        finally:
            scoped = False

    monkeypatch.setattr(provisional, "prepare_feature_sets", prepare)
    monkeypatch.setattr(provisional, "provisional_feature_inputs", scope)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        monkeypatch.setattr(module, "PROJECT_ROOT", root / "live")
        layouts = {"Linear": "linear", "MLP": "mlp", "Phase3": ".", "Phase5": "artifacts/phase5"}
        if select_tree:
            layouts["Tree"] = "tree"
        run_ids = {name: f"{index:032x}" for index, name in enumerate(layouts, 1)}
        bundles = {
            name.lower(): root / "private" / "runs" / run_ids[name] / layout
            if forecast_days == 7 else root / "bundle" / name.lower()
            for name, layout in layouts.items()
        }
        if select_tree:
            for filename in ("home_model.json", "away_model.json", "scaler.json"):
                fixture_file(bundles["tree"] / filename)
        else:
            fixture_file(root / "live/models/tree/home_model.json")
        phase3 = bundles["phase3"]
        for filename in ("game_features.pt", "season_index.pt", "gamestates_cache.pt", "team_mapping.json",
                         "player_mapping.json", "player_experience.json", "projected_rosters.json"):
            fixture_file(phase3 / "cache" / filename)
        for name, filename in (("linear", "model.joblib"), ("mlp", "model.pth"), ("phase3", "model/best.pt"),
                               ("phase3", "model/config.yaml"), ("phase5", "l3l4.pt"), ("phase5", "l2.pt"),
                               ("phase5", "l1.pt"), ("phase5", "metadata.json"), ("phase5", "profiles.npz"),
                               ("phase5", "archetypes.npz"), ("phase5", "l1_vectors/123.npz")):
            fixture_file(bundles[name] / filename)
        fixture_file(bundles["phase5"] / "l1_vectors/summary.json", json.dumps({
            "n_players": 1, "n_processed": 1, "n_errors": 0, "n_skipped": 0,
        }).encode())

        def record(name, paths):
            assert scoped == (forecast_days == 7 and name in {"Linear", "Tree", "MLP"})
            calls[name] = paths
            if name == "Phase3":
                cache = Path(paths["cache_dir"])
                assert cache != phase3 / "cache"
                assert (cache / "game_features.pt").read_bytes() == b"fixture"
                (cache / "game_features.pt").write_bytes(b"updated")
            if name == "Phase5":
                vectors = Path(paths["vectors_dir"])
                assert vectors != bundles["phase5"] / "l1_vectors"
                assert (vectors / "123.npz").read_bytes() == b"fixture"
                (vectors / "123.npz").write_bytes(b"updated")

        manager = manager_stub(monkeypatch, config, record)
        native_predict = manager.make_pre_game_predictions
        original_prediction = {"home_win_probability": 0.55}
        saved = {}

        def predict(ids, name, **kwargs):
            native_predict(ids, name, **kwargs)
            if forecast_days == 7 and name not in layouts:
                raise RuntimeError("unrelated model failed")
            return {"game": original_prediction}

        def save(predictions, name, *, db_path):
            assert db_path == "stub"
            saved[name] = predictions["game"]

        def stub_live_stages(self, *, dry_run):
            assert dry_run is False
            assert self._forecast_days == forecast_days
            return self._stage_generate_predictions(["game"], dry_run)

        monkeypatch.setattr(manager, "make_pre_game_predictions", predict)
        monkeypatch.setattr(manager, "save_predictions", save)
        monkeypatch.setattr(module.PipelineOrchestrator, "run_pre_game", stub_live_stages)
        payload = json.dumps({k: str(v) for k, v in bundles.items()})
        result = run_selected_pre_game("2025-2026", payload, **({"forecast_days": 7} if forecast_days == 7 else {}))
        expected = ["Baseline", "Linear", "Tree", "MLP", "Phase5", "Phase3", "Ensemble"]
        if forecast_days == 7:
            expected = [name for name in expected if name in layouts]
        assert result["status"] == "ok"
        assert result["error"] is result["warning"] is None
        assert result["predictions_generated"] == len(expected)
        assert list(calls) == list(saved) == expected
        assert preparations == ([(["game"], "stub", "2025-2026", "now")] if forecast_days == 7 else [])
        assert not scoped
        assert original_prediction == {"home_win_probability": 0.55}
        if forecast_days == 7:
            assert saved == {name: {**original_prediction, "_forecast_run_id": run_ids[name]} for name in expected}
            assert all(prediction is not original_prediction for prediction in saved.values())
        else:
            assert saved == dict.fromkeys(expected, original_prediction)
        assert calls["Linear"] == [str(bundles["linear"] / "model.joblib")]
        assert calls["MLP"] == [str(bundles["mlp"] / "model.pth")]
        if select_tree:
            assert calls["Tree"] == [str(bundles["tree"] / name) for name in ("home_model.json", "away_model.json")]
        elif forecast_days == 1:
            assert calls["Tree"] == ["configured tree"]
        assert Path(calls["Phase3"]["checkpoint"]) == phase3 / "model/best.pt"
        assert Path(calls["Phase3"]["config"]) == phase3 / "model/config.yaml"
        assert not Path(calls["Phase3"]["cache_dir"]).exists()
        assert (phase3 / "cache/game_features.pt").read_bytes() == b"fixture"
        assert Path(calls["Phase5"]["bundle_root"]) == bundles["phase5"]
        assert not Path(calls["Phase5"]["vectors_dir"]).exists()
        assert (bundles["phase5"] / "l1_vectors/123.npz").read_bytes() == b"fixture"
        assert config == {"predictors": {"Tree": {"model_paths": ["configured tree"]}}}
        assert manager.PREDICTORS_CONFIG is config["predictors"]


def test_rouse_explicit_run_only_has_probability_and_no_legacy_inputs(pipeline, monkeypatch, tmp_path):
    from src.forecast_runtime import provisional
    from src.forecast_runtime.inference import run_selected_pre_game

    module, config = pipeline
    run_id = 'a' * 32
    bundle = tmp_path / 'runs' / run_id / 'rouse'
    fixture_file(bundle / 'model.json')
    manager = manager_stub(monkeypatch, config, lambda *_: pytest.fail('unexpected legacy predictor'))
    saved = []

    def predict(ids, name, *, save, skipped, db_path):
        assert (ids, name, save, skipped, db_path) == (['game'], 'Rouse', False, {}, 'stub')
        assert manager.PREDICTORS_CONFIG['Rouse']['model_paths'] == [str(bundle / 'model.json')]
        return {'game': {'pred_home_win_pct': 0.6}}

    monkeypatch.setattr(manager, 'make_pre_game_predictions', predict)
    monkeypatch.setattr(manager, 'save_predictions', lambda values, model, **kw: saved.append((values, model, kw)))
    monkeypatch.setattr(provisional, 'prepare_feature_sets', lambda *_: pytest.fail('unexpected legacy features'))
    monkeypatch.setattr(module.PipelineOrchestrator, 'run_pre_game',
                        lambda self, *, dry_run: self._stage_generate_predictions(['game'], dry_run))
    result = run_selected_pre_game('2025-2026', json.dumps({'rouse': str(bundle)}), forecast_days=7)
    assert result['status'] == 'ok' and result['predictions_generated'] == 1
    assert saved == [({'game': {'pred_home_win_pct': 0.6, '_forecast_run_id': run_id}}, 'Rouse', {'db_path': 'stub'})]
    assert 'Rouse' not in manager.PREDICTORS_CONFIG


def test_manual_cli_discovery_uses_existing_defaults(pipeline, monkeypatch, capsys):
    module, config = pipeline
    calls = []
    manager_stub(monkeypatch, config, lambda name, paths: calls.append((name, paths)))
    with TemporaryDirectory() as directory:
        root = Path(directory)
        monkeypatch.setattr(module, "PROJECT_ROOT", root)
        fixture_file(root / "models/tree/home_model.json")
        fixture_file(root / "models/phase3/model_fallback.pt")  # Not a CLI discovery marker.
        fixture_file(root / "unselected/linear/model.joblib")

        def stub_live_stages(self, *, dry_run):
            return {"errors": [], **self._stage_generate_predictions(["game"], dry_run)}

        monkeypatch.setattr(module.PipelineOrchestrator, "run_pre_game", stub_live_stages)
        monkeypatch.setattr(sys, "argv", ["orchestrator", "--mode=pre-game", "--season=2025-2026"])
        assert module.main() == 0
    assert calls == [("Baseline", []), ("Tree", ["configured tree"])]
    assert capsys.readouterr() == ("\npre-game pipeline complete in 0s — 0 errors, 2 predictions\n", "")


@pytest.mark.parametrize("selected", [True, False])
def test_phase5_keeps_snapshot_read_only_and_default_live_updates(pipeline, monkeypatch, selected):
    checkpoint_loads, stores, updates = [], [], []
    norm = {key: [0.0] for key in ("l3_mean", "l3_std", "l4_mean", "l4_std",
                                  "roster_summary_mean", "roster_summary_std")}
    checkpoint = {"inference": {"normalization": norm, "player_to_idx": {"123": 1},
                                "coach_to_idx": {}, "max_roster": 11},
                  "l3_state_dict": {}, "l4_state_dict": {}}

    def load(path, **_):
        checkpoint_loads.append(Path(path))
        return checkpoint if Path(path).name == "l3l4.pt" else {"model_state_dict": {}}

    class Model:
        def __init__(self, _):
            pass

        def to(self, _):
            return self

        def load_state_dict(self, *_, **__):
            pass

        def eval(self):
            pass

        def parameters(self):
            return []

    stub(monkeypatch, "torch", load=load, cuda=SimpleNamespace(is_available=lambda: False), device=str)
    stub(monkeypatch, "numpy", array=lambda x, **_: x, float32=float)
    stub(monkeypatch, "src.phase5.l1_store", L1Store=lambda *_, **kw: stores.append(kw),
         load_game_dates=lambda _: {})
    stub(monkeypatch, "src.phase5.roster_summary", compute_roster_summary=None)
    for level, cls in ((2, "PlayerSynergyNetwork"), (3, "TeamModel"), (4, "GamePredictor")):
        stub(monkeypatch, f"src.phase5.l{level}_model", **{cls: Model})
        stub(monkeypatch, f"src.phase5.l{level}_config", **{f"L{level}Config": lambda: SimpleNamespace(n_players=2)})
    stub(monkeypatch, "src.pipeline.roster_assembler", RosterAssembler=lambda **_: SimpleNamespace(
        get_projected_rosters=lambda _: {}))
    stub(monkeypatch, "src.pipeline.team_features", TeamFeatureComputer=lambda: SimpleNamespace(
        compute_for_games=lambda *_: {}))
    stub(monkeypatch, "src.predictions.prediction_engines.base_predictor", BasePredictor=type(
        "BasePredictor", (), {"__init__": lambda self, paths: None}))

    def make_updater(**kwargs):
        updates.append(kwargs)
        return SimpleNamespace(update_all_new=lambda: {})

    stub(monkeypatch, "src.pipeline.l1_updater", L1IncrementalUpdater=make_updater)
    path = Path(__file__).resolve().parents[1] / "src/pipeline/phase5_predictor.py"
    spec = importlib.util.spec_from_file_location("src.pipeline.phase5_predictor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with TemporaryDirectory() as directory:
        root = Path(directory)
        candidate = root / "artifacts/phase5"
        fixture_file(candidate / "l1_vectors/123.npz")
        monkeypatch.setattr(module, "MODELS_DIR", root / "live")
        vectors = root / "runtime/l1_vectors"
        predictor = module.Phase5Predictor({"bundle_root": str(candidate), "vectors_dir": str(vectors)} if selected else [])
        assert predictor.make_pre_game_predictions([]) == {}
        expected = candidate if selected else module.MODELS_DIR
        assert checkpoint_loads == [expected / "l3l4.pt", expected / "l2.pt"]
        assert stores == ([{"vectors_dir": vectors}] if selected else [{}])
        assert updates == ([{"db_path": "stub", "device": "cpu", "checkpoint_path": candidate / "l1.pt",
                             "vectors_dir": vectors, "cache_dir": candidate}] if selected else
                           [{"db_path": "stub", "device": "cpu"}])
        assert (candidate / "l1_vectors/123.npz").read_bytes() == b"fixture"
