"""The web application's fixed Forecast job composition and launcher lifecycle."""

from collections.abc import Callable
import logging
import os
from pathlib import Path
import stat
import sqlite3

from src.forecast_jobs.service import ForecastJobService, JobServiceUnavailable
from src.forecast_runtime.activation import BundleLayout, activation_operation, active_bundle_paths


_PRIVATE_ROOT = Path(__file__).resolve().parents[2] / ".forecast_jobs"
_LAYOUTS = {
    "train_ridge": BundleLayout("linear", "linear", ("model.joblib", "scaler.json", "metadata.json")),
    "train_xgboost": BundleLayout("tree", "tree", (
        "home_model.json", "away_model.json", "scaler.json", "metadata.json",
    )),
    "train_mlp": BundleLayout("mlp", "mlp", ("model.pth", "metadata.json")),
    "train_rouse": BundleLayout("rouse", "rouse", ("model.json", "evaluation.json")),
    "train_phase3": BundleLayout("phase3", ".", (
        "model/best.pt", "model/config.yaml", "cache/game_features.pt", "cache/season_index.pt",
        "cache/gamestates_cache.pt", "cache/team_mapping.json", "cache/player_mapping.json",
        "cache/player_experience.json", "cache/projected_rosters.json",
    )),
}


def _take_owner_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    info = root.lstat()
    if (not stat.S_ISDIR(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise OSError("invalid Forecast job directory")
    handle = (root / "owner.lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        handle.close()
        raise
    return handle


class ForecastRuntime:
    def __init__(self, private_root: Path, service: ForecastJobService,
                 catalog: Callable[[], list[dict]],
                 *, resolve_bundles: Callable[[], dict[str, Path]] | None = None):
        self.service = service
        self._private_root = private_root
        self._catalog = catalog
        self._resolve_bundles = resolve_bundles
        self._owner = None
        self.config_runtime = None

    def selected_bundles(self) -> dict[str, Path]:
        """Resolve and validate the currently published bundles without starting the worker."""
        return self._resolve_bundles() if self._resolve_bundles is not None else {}

    def start(self) -> None:
        if self._owner is not None:
            return
        try:
            self._owner = _take_owner_lock(self._private_root)
            self.service.start()
            if self.config_runtime is not None:
                self.config_runtime.start()
        except (OSError, JobServiceUnavailable, sqlite3.Error, RuntimeError):
            self.close()
            logging.getLogger(__name__).warning("Forecast job worker is unavailable.")

    def close(self) -> None:
        if self._owner is not None:
            try:
                try:
                    if self.config_runtime is not None:
                        self.config_runtime.close()
                finally:
                    self.service.close()
            finally:
                self._owner.close()
                self._owner = None

    def catalog(self) -> list[dict]:
        rows = self._catalog()
        if self._owner is None:
            return [dict(row, enabled=False, unavailable_reason=(row["unavailable_reason"]
                         or "Forecast job worker is unavailable.")) for row in rows]
        return rows


def _all_layouts() -> dict[str, BundleLayout]:
    from src.forecast_runtime.phase5 import phase5_bundle_layout

    return {
        **_LAYOUTS,
        "train_phase5": BundleLayout("phase5", "artifacts/phase5", (
            "l1.pt", "l2.pt", "l3l4.pt", "metadata.json", "profiles.npz", "archetypes.npz",
            "l1_vectors/summary.json",
        ), expand=phase5_bundle_layout),
    }


def published_bundle(model: str, private_root: Path | None = None) -> Path | None:
    """Verified bundle of the activated run for `model` (e.g. "rouse"), or None.

    Reads active-bundles.json and revalidates the artifacts; raises ValueError
    if the manifest or the bundle is invalid. Never scans for loose files.
    """
    root = _PRIVATE_ROOT if private_root is None else Path(private_root).absolute()
    return active_bundle_paths(root, _all_layouts()).get(model)


def create_forecast_runtime(private_root: Path | None = None) -> ForecastRuntime:
    from src.config import config
    from src.config_runtime import runtime as settings
    from src.forecast_jobs.predictions import prediction_operation
    from src.forecast_runtime.phase5 import phase5_bundle_layout, phase5_catalog, phase5_operation
    from src.forecast_runtime.training import training_catalog, training_operations

    private_root = _PRIVATE_ROOT if private_root is None else Path(private_root).absolute()
    layouts = _all_layouts()

    def get_job(run_id):
        return service.get_job(run_id)

    def selected():
        return active_bundle_paths(private_root, layouts)

    db_path = config['database']['path']
    service = ForecastJobService(private_root, {
        **training_operations(),
        "train_phase5": phase5_operation(),
        "activate": activation_operation(private_root, get_job, layouts),
        "generate_predictions": prediction_operation(resolve_bundles=selected),
        **settings.operations(private_root, db_path, get_job, layouts),
    })

    def catalog():
        return [
            *training_catalog(), phase5_catalog(),
            {"id": "generate_predictions", "label": "Generate predictions", "kind": "predict",
             "enabled": True, "unavailable_reason": None,
             "fields": [{"name": "season", "label": "Season (Current or YYYY-YYYY)",
                         "type": "text", "default": "Current", "required": False}]},
            {"id": "activate", "label": "Activate training run", "kind": "activate",
             "enabled": True, "unavailable_reason": None, "fields": []},
        ]

    runtime = ForecastRuntime(private_root, service, catalog, resolve_bundles=selected)
    runtime.config_runtime = settings.ConfigRuntime(service, private_root, db_path, layouts)
    return runtime
