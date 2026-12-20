"""Forecast job adapter for the production pipeline's pre-game entry point."""

import json
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from src.forecast_runtime.inference import FORECAST_DAYS, bundle_arguments

from .service import JobContext, Operation


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SEASON = re.compile(r"([0-9]{4})-([0-9]{4})")
_NO_UPCOMING = 10
_PARTIAL = 11

# The CLI prints pipeline details and collapses partial and failed runs into
# one exit status. Call the public method in an isolated interpreter instead,
# using only exit codes as IPC. The season is data, never part of this script.
_PRE_GAME = f"""
import sys

sys.path.insert(0, sys.argv[1])
try:
    if len(sys.argv) == 4:
        from src.forecast_runtime.inference import run_selected_pre_game

        result = run_selected_pre_game(sys.argv[2], sys.argv[3], forecast_days={FORECAST_DAYS})
    else:
        from src.pipeline.orchestrator import PipelineOrchestrator

        result = PipelineOrchestrator(season=sys.argv[2], forecast_days={FORECAST_DAYS}).run_pre_game(dry_run=False)
    if result["status"] == "partial":
        sys.exit({_PARTIAL})
    if result["status"] != "success" or result["errors"]:
        sys.exit(1)
    count = result["predictions_generated"]
    if type(count) is not int or count < 0:
        sys.exit(1)
    sys.exit(0 if count else {_NO_UPCOMING})
except Exception:
    sys.exit(1)
"""


@dataclass(frozen=True)
class PredictionParams:
    season: str


def _validate(params: dict[str, Any]) -> PredictionParams:
    if set(params) - {"season"}:
        raise ValueError("unexpected prediction parameter")
    season = params.get("season", "Current")
    if season == "Current":
        return PredictionParams(season)
    match = _SEASON.fullmatch(season) if isinstance(season, str) else None
    if match:
        start, end = map(int, match.groups())
        # Match the bounds of utils.validate_season_format without importing
        # application configuration (and requiring a DB) during validation.
        if 1900 <= start < end <= 2100 and end == start + 1:
            return PredictionParams(season)
    raise ValueError("invalid prediction season")


def _run(resolve_bundles: Callable[[], dict[str, Path]] | None,
         context: JobContext, params: PredictionParams) -> None:
    context.log("Running pre-game predictions.")
    context.progress(10)
    try:
        bundles = bundle_arguments(resolve_bundles()) if resolve_bundles is not None else {}
    except Exception:
        message = "Active model selection could not be loaded."
        context.log(message)
        raise RuntimeError(message) from None
    selection = [json.dumps(bundles)] if bundles else []
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", _PRE_GAME, str(_PROJECT_ROOT), params.season, *selection],
            cwd=_PROJECT_ROOT,
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        message = "Pre-game pipeline could not start."
        context.log(message)
        raise RuntimeError(message) from None

    if result.returncode == 0:
        context.log("Pre-game predictions generated.")
    elif result.returncode == _NO_UPCOMING:
        context.log("No upcoming games to predict.")
    else:
        message = (
            "Pre-game pipeline completed only partially; some updates may have been saved."
            if result.returncode == _PARTIAL
            else "Pre-game pipeline failed."
        )
        context.log(message)
        raise RuntimeError(message)


def prediction_operation(*, resolve_bundles: Callable[[], dict[str, Path]] | None = None) -> Operation[PredictionParams]:
    """Build the handler with an optional trusted, server-side bundle resolver.

    Inject a callable wrapping active_bundle_paths with the activation registry's
    private root and layouts. It runs once per job, not at registration time.
    The existing pipeline owns upcoming-game selection and forecast persistence.
    """
    return Operation(validate=_validate, run=partial(_run, resolve_bundles))
