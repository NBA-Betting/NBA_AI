"""In-memory legacy feature inputs, scoped to the isolated Forecast child."""

from contextlib import contextmanager


LEGACY_PREDICTORS = frozenset({"Baseline", "Linear", "Tree", "MLP"})


def prepare_feature_sets(game_ids, db_path, season, cutoff):
    """Use stored inputs when present; build missing ones from completed history."""
    from src.database import get_db
    from src.database_updater.prior_states import determine_prior_states_needed, load_prior_states
    from src.predictions.features import create_feature_sets, load_feature_sets

    features = load_feature_sets(game_ids, db_path)
    missing = [gid for gid in game_ids if not features.get(gid)]
    if not missing:
        return features

    year = int(season.split("-")[0])
    previous_season = f"{year - 1}-{year}"
    with get_db(db_path) as conn:
        completed = {gid for (gid,) in conn.execute(
            """
            SELECT game_id FROM Games
            WHERE season IN (?, ?) AND status = 3 AND date_time_utc < ?
              AND season_type IN ('Regular Season', 'Post Season')
              AND (status_text IS NULL OR status_text != 'PPD')
            """,
            (season, previous_season, cutoff),
        )}

    needed = determine_prior_states_needed(missing, db_path)
    for sides in needed.values():
        for side, ids in sides.items():
            sides[side] = [gid for gid in ids if gid in completed]
    states = load_prior_states(needed, db_path)
    for sides in states.values():
        # The shared loader can also seed from the previous season. Apply the
        # same cutoff to those fallback states, not just the current-season IDs.
        for key in ("home_prior_states", "away_prior_states"):
            sides[key] = [state for state in sides[key] if state["game_id"] in completed]

    features.update(create_feature_sets(states, db_path))
    return features


@contextmanager
def provisional_feature_inputs(features):
    """Let native legacy predictors validate and use prepared rows without saving them.

    Only used during a legacy predictor call in the dedicated Forecast process.
    Ordinary feature reads and advanced predictors keep their existing paths.
    """
    from src.predictions.prediction_engines import base_predictor

    original = base_predictor.load_feature_sets
    base_predictor.load_feature_sets = lambda ids: {gid: features[gid] for gid in ids if gid in features}
    try:
        yield
    finally:
        base_predictor.load_feature_sets = original
