"""Opt-in Rouse Adapted inference; produce winner probabilities, not scores."""

from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from src.predictions.prediction_engines.base_predictor import BasePredictor
from src.predictions.rouse_model import FEATURE_ORDER, load_model
from src.predictions.rouse_snapshot import score_features_for_day
from src.predictions.temporal_pilot import EASTERN


class RousePredictor(BasePredictor):
    """Score eligible future regular-season fixtures from historical observations."""

    def __init__(self, model_paths=None, *, db_path=None):
        super().__init__(model_paths)
        if not isinstance(self.model_paths, (tuple, list)) or len(self.model_paths) != 1:
            raise ValueError('Rouse Adapted requires one frozen model artifact.')
        self._model = load_model(Path(self.model_paths[0]))
        if db_path is None:
            from src.database import DB_PATH

            db_path = DB_PATH
        self._db = Path(db_path)

    def make_pre_game_predictions(self, game_ids):
        """Return probabilities for supported fixtures and reasons for exclusions."""
        requested = tuple(dict.fromkeys(game_ids))
        self.skipped = {}
        if not requested:
            return {}
        now = datetime.now(timezone.utc)
        result = {}
        with closing(sqlite3.connect(self._db.resolve(strict=True).as_uri() + '?mode=ro', uri=True)) as db:
            db.execute('BEGIN')
            dates = defaultdict(set)
            for offset in range(0, len(requested), 400):
                batch = requested[offset:offset + 400]
                placeholders = ','.join('?' for _ in batch)
                for game_id, stamp in db.execute(
                    f'SELECT game_id, date_time_utc FROM Games WHERE game_id IN ({placeholders})', batch
                ):
                    try:
                        tip = datetime.fromisoformat(stamp)
                    except (TypeError, ValueError):
                        continue
                    if tip.utcoffset() is not None and tip > now:
                        dates[tip.astimezone(EASTERN).date()].add(game_id)

            for day, ids in sorted(dates.items()):
                _, fixtures = score_features_for_day(db, day=day)
                for fixture in fixtures:
                    if fixture.game_id in ids and fixture.features is not None:
                        probability = self._model.predict_one(fixture.features, feature_order=FEATURE_ORDER)
                        result[fixture.game_id] = {'pred_home_win_pct': probability}
        self.skipped = {game_id: 'No eligible upcoming fixture or verified historical inputs.'
                        for game_id in requested if game_id not in result}
        return result
