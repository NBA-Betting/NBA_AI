"""Fixed inference entry point for a disposable Config database snapshot."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys


def main(payload):
    from src import utils
    from src.database import DB_PATH
    from src.forecast_runtime.inference import selected_predictor_overlay
    from src.forecast_runtime.provisional import prepare_feature_sets, provisional_feature_inputs
    from src.forecast_runtime.upcoming import read_upcoming
    from src.predictions.prediction_manager import make_pre_game_predictions

    snapshot = Path(DB_PATH).resolve(strict=True)
    if snapshot != Path(payload["snapshot"]).resolve(strict=True):
        raise ValueError("Draft database is not isolated.")
    season = payload["season"]
    if season == "Current":
        season = utils.determine_current_season()
    generated_at = utils.get_utc_now()
    fixtures = read_upcoming(season, snapshot, {})["games"]
    results = {}
    if fixtures:
        ids = [game["game_id"] for game in fixtures]
        bundles = {key: Path(path) for key, path in payload["bundles"].items()}
        provisional = nullcontext()
        if payload["model"] != "Rouse":
            features = prepare_feature_sets(ids, snapshot, season, generated_at.strftime("%Y-%m-%dT%H:%M:%SZ"))
            provisional = provisional_feature_inputs(features)
        source = {"db_path": snapshot} if payload["model"] == "Rouse" else {}
        with selected_predictor_overlay(bundles), provisional:
            results = make_pre_game_predictions(ids, payload["model"], save=False, **source)
    return {
        "draft_id": payload["draft_id"],
        "model": payload["model"],
        "model_version": payload["model_version"],
        "season": season,
        "generated_at": generated_at.isoformat(),
        "predictions": [
            {"game_id": game["game_id"], "tipoff_utc": game["tipoff_utc"],
             "away_team": game["away_team"], "home_team": game["home_team"],
             "prediction": results[game["game_id"]]}
            for game in fixtures if game["game_id"] in results
        ],
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(main(json.loads(sys.stdin.read())), allow_nan=False, ensure_ascii=True))
