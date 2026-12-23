"""Read published pre-game predictions without loading models or writing state."""

from contextlib import closing
from datetime import datetime, time, timedelta, timezone
import json
from pathlib import Path
import re
import sqlite3


_UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
PREDICTION_RUN_KEY = "_forecast_run_id"
_RUN_ID = re.compile(r"[0-9a-f]{32}")


def bundle_run_id(bundle: Path) -> str:
    """Get a run ID from a trusted, already validated active_bundle_paths() result.

    Activation constructs paths under <private root>/runs/<run ID>. The bundle
    can be that directory itself or a deeper model-specific directory.
    Never use this helper as validation for a client-supplied path.
    """
    for directory in (bundle, *bundle.parents):
        if directory.parent.name == "runs" and _RUN_ID.fullmatch(directory.name):
            return directory.name
    raise ValueError("Active bundle is not in a Forecast run directory")


def _prediction_probability(payload, run_id):
    try:
        data = json.loads(payload)
    except (TypeError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or data.get(PREDICTION_RUN_KEY) != run_id:
        return None
    probability = data.get("pred_home_win_pct")
    if type(probability) in (int, float) and 0 <= probability <= 1:
        return probability
    return None


def read_upcoming(season, db_path, selected_bundles):
    """Return the next seven Eastern dates and only predictions from active runs."""
    from src import utils
    from src.forecast_runtime.inference import FORECAST_DAYS, _MODEL_NAMES

    if season == "Current":
        season = utils.determine_current_season()
    now = utils.get_utc_now()
    eastern = utils.get_eastern_tz()
    end_date = now.astimezone(eastern).date() + timedelta(days=FORECAST_DAYS)
    end = eastern.localize(datetime.combine(end_date, time.min)).astimezone(timezone.utc)
    run_ids = {_MODEL_NAMES[model]: bundle_run_id(path) for model, path in selected_bundles.items()}
    models = sorted(run_ids)

    # The shared writer connection sets journal_mode and creates absent files.
    # Use SQLite's read-only mode here and take a consistent read snapshot.
    uri = Path(db_path).absolute().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        games = {
            game_id: {"game_id": game_id, "tipoff_utc": tipoff, "away_team": away,
                      "home_team": home, "predictions": []}
            for game_id, tipoff, away, home in db.execute(
                """
                SELECT game_id, date_time_utc, away_team, home_team FROM Games
                WHERE season = ? AND date_time_utc > ? AND date_time_utc < ?
                    AND status = 1 AND (status_text IS NULL OR status_text != 'PPD')
                    AND season_type IN ('Regular Season', 'Post Season')
                ORDER BY date_time_utc, game_id
                """, (season, now.strftime(_UTC_FORMAT), end.strftime(_UTC_FORMAT)),
            )
        }
        if games and models:
            game_slots = ",".join("?" for _ in games)
            model_slots = ",".join("?" for _ in models)
            tables = {name for (name,) in db.execute(
                "SELECT name FROM sqlite_schema WHERE type = 'table' "
                "AND name IN ('Predictions', 'PredictionLog')"
            )}
            probabilities = {}
            # The daily job can replace the latest row with an untagged
            # prediction. Recover the newest matching published output from
            # the existing pre-tip history without changing the Games view.
            for table, order in (("Predictions", ""), ("PredictionLog", "ORDER BY prediction_datetime DESC")):
                if table not in tables:
                    continue
                for game_id, predictor, payload in db.execute(
                    f"""SELECT game_id, predictor, prediction_set FROM {table}
                        WHERE game_id IN ({game_slots}) AND predictor IN ({model_slots}) {order}""",
                    (*games, *models),
                ):
                    key = game_id, predictor
                    if key in probabilities:
                        continue
                    probability = _prediction_probability(payload, run_ids[predictor])
                    if probability is not None:
                        probabilities[key] = probability
            for (game_id, predictor), probability in sorted(probabilities.items()):
                games[game_id]["predictions"].append(
                    {"predictor": predictor, "home_win_probability": probability}
                )

    return {"season": season, "days": FORECAST_DAYS, "games": list(games.values()), "published_models": models}
