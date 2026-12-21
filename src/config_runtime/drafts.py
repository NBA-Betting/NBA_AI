"""Generate private Config drafts and explicitly publish their pinned output."""

from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

from src.forecast_jobs.predictions import _validate as validate_prediction_season
from src.forecast_jobs.service import JobContext, Operation
from src.forecast_runtime.activation import (
    BundleLayout, UnsuccessfulTrainingRun, _entry, _is_run_id, resolve_training_bundle,
)
from src.forecast_runtime.upcoming import PREDICTION_RUN_KEY


GENERATE_DRAFT = "config_generate_draft"
PUBLISH_DRAFT = "config_publish_draft"
_MODELS = {"Baseline": "baseline", "Linear": "linear", "Tree": "tree", "MLP": "mlp", "Rouse": "rouse"}
_BASELINE_VERSION = "formula-v1"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CHILD = "import runpy, sys; sys.path.insert(0, sys.argv[1]); runpy.run_module('src.config_runtime.draft_child', run_name='__main__')"


@dataclass(frozen=True)
class DraftParams:
    model: str
    season: str
    run_id: str | None


def _validate_generate(params: dict[str, Any]) -> DraftParams:
    if set(params) - {"model", "season", "run_id"}:
        raise ValueError("Unexpected draft parameter.")
    model = params.get("model")
    if not isinstance(model, str) or model not in _MODELS:
        raise ValueError("Select Baseline, Linear, Tree, MLP, or Rouse Adapted (experimental).")
    run_id = params.get("run_id")
    if (model == "Baseline" and "run_id" in params) or (model != "Baseline" and not _is_run_id(run_id)):
        raise ValueError("Only trained models require a valid training run ID.")
    season = validate_prediction_season({"season": params.get("season", "Current")}).season
    return DraftParams(model, season, run_id)


def _validate_publish(params: dict[str, Any]) -> str:
    if set(params) != {"draft_id"} or not _is_run_id(params["draft_id"]):
        raise ValueError("Publication requires only a valid draft ID.")
    return params["draft_id"]


def read_draft(private_root: Path, get_job: Callable[[str], Mapping[str, Any] | None], draft_id: str) -> dict | None:
    """Return a succeeded generation job's private artifact, never a pending draft."""
    if not _is_run_id(draft_id):
        raise ValueError("Invalid draft ID.")
    job = get_job(draft_id)
    if (job is None or job.get("run_id") != draft_id or job.get("operation") != GENERATE_DRAFT
            or job.get("state") != "succeeded"):
        return None
    root = Path(private_root).absolute()
    run = root / "runs" / draft_id
    artifact = run / "draft.json"
    try:
        for directory in (root, run.parent, run):
            _entry(directory, directory=True)
        _entry(artifact, directory=False)
        draft = json.loads(artifact.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if (not isinstance(draft, dict) or draft.get("draft_id") != draft_id
            or not isinstance(draft.get("predictions"), list) or not draft["predictions"]):
        raise ValueError("Invalid draft artifact.")
    return draft


def _snapshot_predictions(db_path: Path, context: JobContext, params: DraftParams,
                          bundles: dict[str, str], version: str) -> dict:
    # The database override is established before any application imports in
    # the child; even a future inference write cannot reach the active DB.
    with TemporaryDirectory(prefix="config-draft-") as scratch:
        snapshot = Path(scratch, "snapshot.sqlite")
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(snapshot)) as destination:
                source.backup(destination)
        child = subprocess.run(
            [sys.executable, "-I", "-B", "-c", _CHILD, str(_PROJECT_ROOT)],
            cwd=scratch, shell=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            input=json.dumps({"snapshot": str(snapshot), "season": params.season,
                              "model": params.model, "model_version": version,
                              "draft_id": context.run_id, "bundles": bundles}),
            env={**os.environ, "DATABASE_PATH": str(snapshot), "PYTHON_DOTENV_DISABLED": "1"},
            check=False,
        )
    if child.returncode != 0:
        raise RuntimeError("Draft inference failed.")
    return json.loads(child.stdout)


def _receipt(db, draft_id):
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='ConfigDraftPublications'").fetchone():
        return None
    row = db.execute("SELECT published_at, published_count FROM ConfigDraftPublications WHERE draft_id=?",
                     (draft_id,)).fetchone()
    return {"draft_id": draft_id, "published_at": row[0], "published_count": row[1]} if row else None


def read_publication(db_path: Path, draft_id: str) -> dict | None:
    """Read the durable receipt without initializing any storage."""
    if not _is_run_id(draft_id):
        raise ValueError("Invalid draft ID.")
    with closing(sqlite3.connect(Path(db_path).absolute().as_uri() + "?mode=ro", uri=True)) as db:
        return _receipt(db, draft_id)


def _publish(db_path: Path, draft: dict, check_model: Callable[[], None]) -> bool:
    from src import utils
    from src.predictions.prediction_manager import save_predictions

    draft_id = draft["draft_id"]
    model = draft["model"]
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=rw", uri=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if _receipt(db, draft_id) is not None:
            return False
        check_model()
        now = utils.get_utc_now()
        eligible = {}
        for row in draft["predictions"]:
            game_id = row["game_id"]
            fixture = db.execute(
                """SELECT date_time_utc, away_team, home_team FROM Games WHERE game_id=?
                    AND season=? AND status=1 AND (status_text IS NULL OR status_text != 'PPD')
                    AND season_type IN ('Regular Season', 'Post Season')""",
                (game_id, draft["season"]),
            ).fetchone()
            if (fixture == (row["tipoff_utc"], row["away_team"], row["home_team"])
                    and datetime.fromisoformat(fixture[0]) > now):
                prediction = {**row["prediction"], "_forecast_draft_id": draft_id,
                              PREDICTION_RUN_KEY: draft["model_version"]}
                eligible[game_id] = prediction
        if not eligible:
            raise ValueError("No draft predictions are still eligible for publication.")
        save_predictions(eligible, model, connection=db, publication_time=now)
        db.execute("""CREATE TABLE IF NOT EXISTS ConfigDraftPublications (
            draft_id TEXT PRIMARY KEY, published_at TEXT NOT NULL, published_count INTEGER NOT NULL)""")
        db.execute("INSERT INTO ConfigDraftPublications VALUES (?, ?, ?)",
                   (draft_id, now.isoformat(), len(eligible)))
    return True


def draft_operations(private_root: Path, db_path: Path,
                     get_job: Callable[[str], Mapping[str, Any] | None],
                     layouts: Mapping[str, BundleLayout]) -> dict[str, Operation]:
    """Build the fixed generation/publication handlers for the existing Forecast owner."""
    root = Path(private_root).absolute()
    db_path = Path(db_path).absolute()
    allowlist = {operation: layout for operation, layout in layouts.items()
                 if layout.model in set(_MODELS.values()) - {"baseline"}}

    def resolve(model: str, run_id: str) -> Path:
        try:
            _, layout, bundle = resolve_training_bundle(root, get_job, allowlist, run_id)
        except UnsuccessfulTrainingRun:
            raise ValueError("A succeeded training run is required.") from None
        if layout.model != _MODELS[model]:
            raise ValueError("Training run does not match the selected model.")
        return bundle

    def generate(context: JobContext, params: DraftParams) -> None:
        artifact = context.root / "draft.json"
        if artifact.exists() or artifact.is_symlink():
            raise ValueError("Draft already exists.")
        bundles = {}
        if params.run_id is not None:
            bundles[_MODELS[params.model]] = str(resolve(params.model, params.run_id))
        draft = _snapshot_predictions(db_path, context, params, bundles, params.run_id or _BASELINE_VERSION)
        if not draft["predictions"]:
            context.log("No draft predictions were generated.")
            raise ValueError("No draft predictions were generated.")
        with artifact.open("x", encoding="utf-8") as file:
            json.dump(draft, file, allow_nan=False)
        context.log("Draft predictions generated.")

    def publish(context: JobContext, draft_id: str) -> None:
        draft = read_draft(root, get_job, draft_id)
        if draft is None:
            context.log("No generated draft is available.")
            raise ValueError("No generated draft is available.")

        def check_model() -> None:
            if draft["model"] != "Baseline":
                resolve(draft["model"], draft["model_version"])

        if _publish(db_path, draft, check_model):
            context.log("Draft predictions published.")
        else:
            context.log("Draft predictions were already published.")

    return {GENERATE_DRAFT: Operation(_validate_generate, generate),
            PUBLISH_DRAFT: Operation(_validate_publish, publish)}
