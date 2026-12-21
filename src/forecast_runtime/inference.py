"""Build the per-job predictor overlay inside the Forecast child process."""

from contextlib import contextmanager
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from src.forecast_runtime.upcoming import bundle_run_id


FORECAST_DAYS = 7
_MODEL_NAMES = {
    "linear": "Linear", "tree": "Tree", "mlp": "MLP", "phase3": "Phase3", "phase5": "Phase5",
    "rouse": "Rouse",
}
_LEGACY_FILES = {
    "linear": ("model.joblib",),
    "tree": ("home_model.json", "away_model.json"),
    "mlp": ("model.pth",),
}
_PHASE3_CACHE_FILES = (
    "game_features.pt", "season_index.pt", "gamestates_cache.pt",
    "team_mapping.json", "player_mapping.json", "player_experience.json",
)


def bundle_arguments(bundles: dict[str, Path]) -> dict[str, str]:
    """Check transport shape; the registry resolver validates the actual artifacts."""
    if not isinstance(bundles, dict) or bundles.keys() - _MODEL_NAMES.keys():
        raise ValueError("Invalid selected models")
    if any(not isinstance(path, Path) or not path.is_absolute() or ".." in path.parts
           for path in bundles.values()):
        raise ValueError("Invalid selected model path")
    return {key: str(path) for key, path in bundles.items()}


def _model_paths(model: str, root: Path, scratch: Path):
    if model in _LEGACY_FILES:
        # Linear and Tree load their sidecar scaler beside the native files;
        # MLP loads normalization from the checkpoint.
        return [str(root / name) for name in _LEGACY_FILES[model]]
    if model == "rouse":
        return [str(root / "model.json")]
    if model == "phase3":
        cache = scratch / "phase3-cache"
        cache.mkdir()
        # The live updater can extend the matching cache, but only in scratch.
        for name in _PHASE3_CACHE_FILES:
            copyfile(root / "cache" / name, cache / name)
        return {"checkpoint": str(root / "model/best.pt"), "config": str(root / "model/config.yaml"),
                "cache_dir": str(cache)}
    from src.forecast_runtime.phase5 import phase5_bundle_layout

    vectors = scratch / "l1_vectors"
    vectors.mkdir()
    for artifact in phase5_bundle_layout(root).artifacts:
        relative = Path(artifact)
        if relative.parent == Path("l1_vectors") and relative.suffix == ".npz":
            copyfile(root / relative, vectors / relative.name)
    return {"bundle_root": str(root), "vectors_dir": str(vectors)}


@contextmanager
def selected_predictor_overlay(bundles: dict[str, Path]):
    """Temporarily configure verified bundles, only in a dedicated child."""
    from src.predictions import prediction_manager

    bundles = bundle_arguments(bundles)
    original = prediction_manager.PREDICTORS_CONFIG
    with TemporaryDirectory(prefix="forecast-inference-") as scratch:
        overlay = dict(original)
        for key, root in bundles.items():
            name = _MODEL_NAMES[key]
            overlay[name] = {**original.get(name, {}), "model_paths": _model_paths(key, Path(root), Path(scratch))}
        # Reuse the existing factory/validation/save flow. Never change the
        # original config, individual predictor entries, or the environment.
        prediction_manager.PREDICTORS_CONFIG = overlay
        try:
            yield
        finally:
            prediction_manager.PREDICTORS_CONFIG = original


def run_selected_pre_game(season: str, payload: str, *, forecast_days: int = 1) -> dict:
    """Run only in the isolated child; payload comes from the server resolver."""
    from src.pipeline.orchestrator import PipelineOrchestrator

    bundles = {key: Path(value) for key, value in json.loads(payload).items()}
    bundle_arguments(bundles)
    selected = frozenset(_MODEL_NAMES[key] for key in bundles)
    run_ids = (
        {_MODEL_NAMES[key]: bundle_run_id(root) for key, root in bundles.items()}
        if forecast_days == FORECAST_DAYS else None
    )
    with selected_predictor_overlay(bundles):
        return PipelineOrchestrator(
            season=season, selected_predictors=selected, forecast_days=forecast_days,
            forecast_run_ids=run_ids,
        ).run_pre_game(dry_run=False)
