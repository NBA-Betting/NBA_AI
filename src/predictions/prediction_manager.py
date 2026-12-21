"""
prediction_manager.py

This module orchestrates the prediction generation process.
It consists of functions to:
- Determine the proper predictor.
- Make pre-game predictions.

Functions:
- determine_predictor_class(predictor_name): Determines the predictor class based on the provided predictor name.
- create_predictor(predictor_name, historical=False): Instantiates a predictor with its configured model paths.
- make_pre_game_predictions(game_ids, predictor_name=None, save=True, skipped=None): Generates pre-game predictions for the given game IDs using the specified predictor.
- main(): Main function to handle command-line arguments and orchestrate the prediction process.

Usage:
- Typically run as part of a larger data processing pipeline.
- Script can be run directly from the command line (project root) to generate and optionally save predictions.
    Example: python -m src.predictions.prediction_manager --save --game_ids=0042300401,0022300649 --log_level=DEBUG --predictor=Linear
- Successful execution will display logs for prediction generation and optionally save pre-game predictions to the database.
"""

import argparse
from contextlib import nullcontext
import importlib
import inspect
import json
import logging

import numpy as np
import pandas as pd

from src.config import config
from src.database import get_db
from src.logging_config import setup_logging
from src.utils import log_execution_time

# Configuration
DB_PATH = config["database"]["path"]
DEFAULT_PREDICTOR = config["default_predictor"]
PREDICTORS_CONFIG = config["predictors"]

# Plausible bounds for a pre-game NBA team score prediction. Values outside
# this range signal degenerate inputs (e.g., empty feature rows during the
# first games of a season) rather than a real forecast, and saving them would
# pollute accuracy/ATS metrics downstream.
MIN_PLAUSIBLE_SCORE = 60
MAX_PLAUSIBLE_SCORE = 200


def _drop_implausible_predictions(predictions, predictor_name):
    """
    Filter out predictions with scores outside the plausible NBA range.

    Returns a dict containing only the predictions that pass the sanity check.
    Dropped games are logged; the model effectively abstains for them.
    """
    valid = {}
    for game_id, pred in predictions.items():
        home = pred.get("pred_home_score")
        away = pred.get("pred_away_score")
        # None scores are allowed: spread/win-pct-only models (e.g. Phase5
        # with w_total=0) legitimately omit team scores.
        if any(
            score is not None
            and not (MIN_PLAUSIBLE_SCORE <= score <= MAX_PLAUSIBLE_SCORE)
            for score in (home, away)
        ):
            logging.warning(
                f"{predictor_name}: dropping implausible prediction for game "
                f"{game_id} ({home}-{away}) — likely missing or degenerate features"
            )
            continue
        valid[game_id] = pred
    return valid


# Valid predictor names (for validation before lazy import)
VALID_PREDICTORS = {
    "Baseline",
    "Linear",
    "Tree",
    "MLP",
    "Phase5",
    "Phase3",
    "Ensemble",
    "Rouse",
}

PREDICTOR_IMPORTS = {
    "Baseline": ("src.predictions.prediction_engines.baseline_predictor", "BaselinePredictor"),
    "Linear": ("src.predictions.prediction_engines.linear_predictor", "LinearPredictor"),
    "Tree": ("src.predictions.prediction_engines.tree_predictor", "TreePredictor"),
    "MLP": ("src.predictions.prediction_engines.mlp_predictor", "MLPPredictor"),
    "Phase5": ("src.pipeline.phase5_predictor", "Phase5Predictor"),
    "Phase3": ("src.pipeline.phase3_predictor", "Phase3Predictor"),
    "Ensemble": ("src.pipeline.ensemble_predictor", "EnsemblePredictor"),
    "Rouse": ("src.predictions.prediction_engines.rouse_predictor", "RousePredictor"),
}


def _get_predictor_class(predictor_name):
    """Import only the selected predictor and avoid loading unrelated ML runtimes."""
    module_name, class_name = PREDICTOR_IMPORTS[predictor_name]
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def determine_predictor_class(predictor_name):
    if predictor_name is None:
        predictor_name = DEFAULT_PREDICTOR

    if predictor_name not in VALID_PREDICTORS:
        raise ValueError(
            f"Predictor '{predictor_name}' not found. Options: {VALID_PREDICTORS}"
        )

    return _get_predictor_class(predictor_name), predictor_name


def create_predictor(predictor_name, historical=False, *, db_path=None):
    """
    Instantiate a predictor with its configured model paths.

    historical=True predicts past games as of their tip-off (backtests), for
    the predictors that support it; the others use stored pre-game features
    either way.
    """
    predictor_class, predictor_name = determine_predictor_class(predictor_name)
    kwargs = {
        "model_paths": PREDICTORS_CONFIG.get(predictor_name, {}).get("model_paths", [])
    }
    if predictor_name == 'Rouse' and db_path is not None:
        kwargs['db_path'] = db_path
    if historical and "historical" in inspect.signature(predictor_class).parameters:
        kwargs["historical"] = True
    return predictor_class(**kwargs)


@log_execution_time(average_over="game_ids")
def make_pre_game_predictions(game_ids, predictor_name=None, save=True, skipped=None, *, db_path=None):
    """Predict the games with the named predictor (optionally saving them).
    If a dict is passed as `skipped`, it receives the games the predictor
    deliberately didn't predict, {game_id: reason}."""
    # Resolve the predictor name (None -> default)
    _, predictor_name = determine_predictor_class(predictor_name)

    logging.debug(
        f"Generating pre-game predictions for {len(game_ids)} games using predictor '{predictor_name}'."
    )

    predictor_instance = (create_predictor(predictor_name, db_path=db_path) if db_path is not None
                          else create_predictor(predictor_name))

    # Create the predictions
    pre_game_predictions = predictor_instance.make_pre_game_predictions(game_ids)
    if skipped is not None:
        skipped.update(predictor_instance.skipped)
    pre_game_predictions = _drop_implausible_predictions(
        pre_game_predictions, predictor_name
    )

    # Warn if some games didn't get predictions
    if len(pre_game_predictions) < len(game_ids):
        missing_count = len(game_ids) - len(pre_game_predictions)
        logging.warning(
            f"Predictions: {missing_count}/{len(game_ids)} games did not receive predictions "
            f"(missing features or model error)"
        )

    logging.debug(
        f"Pre-game predictions generated successfully for {len(pre_game_predictions)} games using predictor '{predictor_name}'."
    )
    logging.debug(f"Pre-Game Predictions: {pre_game_predictions}")

    # Optionally, save the predictions
    if save:
        save_predictions(pre_game_predictions, predictor_name)

    return pre_game_predictions


@log_execution_time(average_over="predictions")
def save_predictions(predictions, predictor_name, db_path=DB_PATH, *, connection=None,
                     publication_time=None):
    """
    Save predictions to the Predictions table.
    Predictions for games that have started are allowed (backtests), but never
    replace a stored prediction that was made before that game's tip-off.

    Parameters:
    predictions (dict): The predictions to save.
    predictor_name (str): The name of the predictor.
    db_path (str): The path to the SQLite database file. Defaults to DB_PATH from config.
    connection: Optional caller-owned transaction for explicit publication. The caller
        must check fixture eligibility while holding the writer lock.
    publication_time: UTC timestamp used by that eligibility check, if publishing.

    Returns:
    None
    """
    if not predictions:
        logging.debug("No predictions to save.")
        return

    logging.debug(
        f"Saving {len(predictions)} predictions for predictor '{predictor_name}'..."
    )
    prediction_datetime = (pd.Timestamp(publication_time) if publication_time is not None
                           else pd.Timestamp.now(tz="UTC"))
    prediction_datetime_str = prediction_datetime.strftime("%Y-%m-%d %H:%M:%S")

    with (get_db(db_path) if connection is None else nullcontext(connection)) as conn:
        cursor = conn.cursor()

        # Validate prediction times against game start times
        game_ids = list(predictions.keys())
        placeholders = ",".join("?" * len(game_ids))
        cursor.execute(
            f"SELECT game_id, date_time_utc FROM Games WHERE game_id IN ({placeholders})",
            game_ids,
        )
        game_times = {
            row[0]: pd.to_datetime(row[1], utc=True) for row in cursor.fetchall()
        }
        cursor.execute(
            f"SELECT game_id, prediction_datetime FROM Predictions "
            f"WHERE predictor = ? AND game_id IN ({placeholders})",
            [predictor_name, *game_ids],
        )
        saved_at = {
            row[0]: pd.to_datetime(row[1], utc=True) for row in cursor.fetchall()
        }

        # Check each game
        for game_id in game_ids:
            if game_id not in game_times:
                logging.warning(
                    f"Game {game_id} not found in database - skipping time validation"
                )
                continue

            game_time = game_times[game_id]
            time_until_game = (game_time - prediction_datetime).total_seconds() / 60

            if time_until_game < 0:
                if game_id in saved_at and saved_at[game_id] < game_time:
                    logging.warning(
                        f"Keeping the pre-game {predictor_name} prediction for "
                        f"{game_id}; not replacing it after tip-off ({game_time})."
                    )
                    predictions = {k: v for k, v in predictions.items() if k != game_id}
                    continue
                # Allow predictions for past games (for historical analysis)
                logging.debug(
                    f"Saving prediction for completed game {game_id}: prediction time "
                    f"({prediction_datetime_str}) is after game start time ({game_time})."
                )

        data = [
            (
                game_id,
                predictor_name,
                prediction_datetime_str,
                json.dumps(
                    {
                        k: (
                            float(v)
                            if isinstance(v, (np.float32, np.float64, np.int64))
                            else v
                        )
                        for k, v in predictions[game_id].items()
                    }
                ),
            )
            for game_id in predictions.keys()
        ]

        cursor.executemany(
            """
            INSERT OR REPLACE INTO Predictions (game_id, predictor, prediction_datetime, prediction_set)
            VALUES (?, ?, ?, ?)
            """,
            data,
        )

        # Predictions keeps one row per game and predictor; also append every
        # pre-tip prediction, with the line showing at that moment, so earlier
        # runs (10am vs 6pm) and the line each was made against are kept.
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS PredictionLog (
                game_id TEXT NOT NULL,
                predictor TEXT NOT NULL,
                prediction_datetime TEXT NOT NULL,
                prediction_set TEXT NOT NULL,
                line_spread REAL,
                line_total REAL,
                PRIMARY KEY (game_id, predictor, prediction_datetime)
            )
            """
        )
        from src.forecast_runtime.upcoming import PREDICTION_RUN_KEY

        # Keep the daily snapshot at its legacy precision. Published results
        # need a distinct history key even if both jobs run in the same second.
        published_history_time = prediction_datetime.strftime("%Y-%m-%d %H:%M:%S.%f")
        pre_tip = [
            (row[0], row[1], published_history_time, row[3])
            if publication_time is not None or PREDICTION_RUN_KEY in predictions[row[0]] else row
            for row in data
            if row[0] in game_times and game_times[row[0]] > prediction_datetime
        ]
        if publication_time is not None:
            # Use sub-microsecond slots for distinct drafts with the same
            # publication instant. Never silently discard explicit history.
            unique_pre_tip = []
            for game_id, predictor, stamp, payload in pre_tip:
                taken = {row[0] for row in cursor.execute(
                    """SELECT prediction_datetime FROM PredictionLog
                       WHERE game_id=? AND predictor=? AND prediction_datetime GLOB ?""",
                    (game_id, predictor, stamp + "*"),
                )}
                if stamp in taken:
                    base = stamp
                    for slot in range(1, 1000):
                        stamp = f"{base}{slot:03d}"
                        if stamp not in taken:
                            break
                    else:
                        raise ValueError("No available publication history timestamp.")
                unique_pre_tip.append((game_id, predictor, stamp, payload))
            pre_tip = unique_pre_tip
        insert = "INSERT" if publication_time is not None else "INSERT OR IGNORE"
        cursor.executemany(
            f"""
            {insert} INTO PredictionLog
            SELECT ?, ?, ?, ?, b.espn_current_spread, b.espn_current_total
            FROM (SELECT 1) LEFT JOIN Betting b ON b.game_id = ?
            """,
            [(*row, row[0]) for row in pre_tip],
        )

    logging.debug("Predictions saved successfully.")
    if data:
        logging.debug(f"Example record: {data[0]}")


def main():
    """
    Main function to handle command-line arguments and orchestrate the prediction process.
    """
    parser = argparse.ArgumentParser(
        description="Generate predictions for NBA games using various predictive models."
    )
    parser.add_argument(
        "--game_ids", type=str, help="Comma-separated list of game IDs to process"
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        help="The logging level. Default is INFO. DEBUG provides more details.",
    )
    parser.add_argument(
        "--save", action="store_true", help="Save pre-game predictions to database."
    )
    parser.add_argument(
        "--predictor",
        type=str,
        help="The predictor to use for predictions.",
    )

    args = parser.parse_args()
    log_level = args.log_level.upper()
    setup_logging(log_level=log_level)

    game_ids = args.game_ids.split(",") if args.game_ids else []

    # Generate predictions using the specified predictor
    pre_game_predictions = make_pre_game_predictions(
        game_ids, args.predictor, save=args.save  # Explicitly set save to args.save
    )


if __name__ == "__main__":
    main()
