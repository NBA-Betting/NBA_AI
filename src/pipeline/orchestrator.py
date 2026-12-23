"""
Pipeline Orchestrator: daily entry point for the NBA_AI production pipeline.

Two modes of operation, run back to back by --mode=full (cron: 10am and 6pm ET):
  - post-game: update DB with finished games' results, run L1 incremental updates
  - pre-game:  refresh injuries/betting, predict today's games that haven't
               started (the 6pm run re-predicts later games with fresher injuries)

Usage:
    python -m src.pipeline.orchestrator --mode=post-game --season=Current
    python -m src.pipeline.orchestrator --mode=pre-game --season=Current --dry-run
    python -m src.pipeline.orchestrator --mode=full
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
import time
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.config import config
from src.database import DB_PATH, get_db
from src.forecast_runtime.inference import FORECAST_DAYS
from src.forecast_runtime.upcoming import PREDICTION_RUN_KEY

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
from src.logging_config import setup_logging
from src.utils import (
    determine_current_season,
    get_current_eastern_datetime,
    get_eastern_tz,
    get_utc_now,
)

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    """Coordinates post-game and pre-game pipeline stages."""

    def __init__(self, season: str = "Current", db_path: str | None = None, *,
                 selected_predictors: frozenset[str] = frozenset(), forecast_days: int = 1,
                 forecast_run_ids: dict[str, str] | None = None):
        self.db_path = db_path or DB_PATH
        self.season = season
        self._forecast_days = forecast_days
        self._forecast_run_ids = dict(forecast_run_ids or {})
        self._selected_predictors = selected_predictors
        self._resolved_season: str | None = None

    @property
    def resolved_season(self) -> str:
        """Resolve 'Current' to actual season string, cached."""
        if self._resolved_season is None:
            if self.season == "Current":
                self._resolved_season = determine_current_season()
            else:
                self._resolved_season = self.season
        return self._resolved_season

    # ------------------------------------------------------------------
    # Post-Game Mode
    # ------------------------------------------------------------------

    def run_post_game(self, dry_run: bool = False) -> dict:
        """
        Post-game pipeline: update DB with completed game data, run L1 updates.

        Stages:
          1. Full database update (schedule, players, injuries, betting, PBP,
             GameStates, boxscores, prior states, feature sets)
          2. L1 incremental vector updates for players with new games

        Args:
            dry_run: If True, report what would happen without making changes.

        Returns:
            Summary dict with stages, timing, counts, errors.
        """
        from src.pipeline.monitoring import PipelineMonitor

        monitor = PipelineMonitor(db_path=self.db_path)
        run_id = monitor.start_run("post_game", self.resolved_season)

        summary = {
            "mode": "post_game",
            "season": self.resolved_season,
            "dry_run": dry_run,
            "stages": {},
            "errors": [],
            "warnings": [],
            "total_time": 0.0,
        }
        t_start = time.time()

        # Stage 1: Database update
        stage_result = self._run_stage(
            "database_update",
            lambda: self._stage_database_update(dry_run),
        )
        summary["stages"]["database_update"] = stage_result
        if stage_result.get("error"):
            summary["errors"].append(f"database_update: {stage_result['error']}")

        # Stage 2: PBP enrichment (parse raw PBP into player-level stats)
        # Only runs if the enrichment script/data is available
        stage_result = self._run_stage(
            "pbp_enrichment",
            lambda: self._stage_pbp_enrichment(dry_run),
        )
        summary["stages"]["pbp_enrichment"] = stage_result
        if stage_result.get("error"):
            summary["warnings"].append(f"pbp_enrichment: {stage_result['error']}")

        # Stage 3: L1 incremental updates (requires Phase 5 checkpoint)
        l1_checkpoint = PROJECT_ROOT / "models" / "phase5" / "l1.pt"
        if l1_checkpoint.exists():
            stage_result = self._run_stage(
                "l1_update",
                lambda: self._stage_l1_update(dry_run),
            )
            summary["stages"]["l1_update"] = stage_result
            if stage_result.get("error"):
                summary["errors"].append(f"l1_update: {stage_result['error']}")
        else:
            logger.debug("Skipping L1 update (no Phase 5 checkpoint)")

        summary["total_time"] = round(time.time() - t_start, 1)

        # Determine overall status
        status = self._determine_status(summary["errors"], summary["stages"])
        summary["status"] = status
        games_processed = sum(
            s.get("games_processed", 0) for s in summary["stages"].values()
        )

        monitor.complete_run(
            run_id,
            status=status,
            games=games_processed,
            predictions=0,
            errors=summary["errors"],
            warnings=summary["warnings"],
            metrics={"total_time": summary["total_time"]},
        )

        logger.info(
            f"Post-game pipeline {status}: "
            f"{summary['total_time']}s, {len(summary['errors'])} errors"
        )
        return summary

    # ------------------------------------------------------------------
    # Pre-Game Mode
    # ------------------------------------------------------------------

    def run_pre_game(self, dry_run: bool = False) -> dict:
        """
        Pre-game pipeline: refresh live data and predict games in the configured Eastern date window.

        Stages:
          1. Refresh injury reports
          2. Refresh betting lines
          3. Find upcoming games in the configured window
          4. Run predictors and save predictions

        Args:
            dry_run: If True, report what would happen without making changes.

        Returns:
            Summary dict with stages, timing, counts, errors.
        """
        return self._run_pre_game(dry_run, data_only=False)

    def _run_pre_game(self, dry_run: bool, *, data_only: bool) -> dict:
        from src.pipeline.monitoring import PipelineMonitor

        mode = "refresh_live_data" if data_only else "pre_game"
        monitor = PipelineMonitor(db_path=self.db_path)
        run_id = monitor.start_run(mode, self.resolved_season)

        summary = {
            "mode": mode,
            "season": self.resolved_season,
            "dry_run": dry_run,
            "stages": {},
            "errors": [],
            "warnings": [],
            "total_time": 0.0,
            "predictions_generated": 0,
        }
        t_start = time.time()

        # Stage 1: Refresh injuries
        stage_result = self._run_stage(
            "refresh_injuries",
            lambda: self._stage_refresh_injuries(dry_run),
        )
        summary["stages"]["refresh_injuries"] = stage_result
        if stage_result.get("error"):
            summary["errors"].append(f"refresh_injuries: {stage_result['error']}")

        # Stage 2: Refresh betting lines
        stage_result = self._run_stage(
            "refresh_betting",
            lambda: self._stage_refresh_betting(dry_run),
        )
        summary["stages"]["refresh_betting"] = stage_result
        if stage_result.get("error"):
            summary["errors"].append(f"refresh_betting: {stage_result['error']}")

        game_ids = []
        if not data_only:
            # Stage 3: Find upcoming games
            stage_result = self._run_stage(
                "find_games",
                lambda: self._stage_find_todays_games(),
            )
            summary["stages"]["find_games"] = stage_result
            if stage_result.get("error"):
                summary["errors"].append(f"find_games: {stage_result['error']}")

            game_ids = stage_result.get("game_ids", [])

            if not game_ids:
                window = "today" if self._forecast_days == 1 else f"the next {self._forecast_days} Eastern calendar dates"
                warning = f"No upcoming games found for {window}"
                summary["warnings"].append(warning)
                logger.info("%s — skipping prediction stage", warning)
            else:
                # Stage 4: Generate predictions
                stage_result = self._run_stage(
                    "predictions",
                    lambda: self._stage_generate_predictions(game_ids, dry_run),
                )
                summary["stages"]["predictions"] = stage_result
                summary["predictions_generated"] = stage_result.get(
                    "predictions_generated", 0
                )
                if stage_result.get("error"):
                    summary["errors"].append(f"predictions: {stage_result['error']}")
                if stage_result.get("warning"):
                    summary["warnings"].append(f"predictions: {stage_result['warning']}")

        summary["total_time"] = round(time.time() - t_start, 1)

        # Determine overall status
        status = self._determine_status(summary["errors"], summary["stages"])
        summary["status"] = status

        monitor.complete_run(
            run_id,
            status=status,
            games=len(game_ids),
            predictions=summary["predictions_generated"],
            errors=summary["errors"],
            warnings=summary["warnings"],
            metrics={"total_time": summary["total_time"]},
        )

        logger.info(
            f"Pre-game pipeline {status}: "
            f"{len(game_ids)} games, {summary['predictions_generated']} predictions, "
            f"{summary['total_time']}s, {len(summary['errors'])} errors"
        )
        return summary

    # ------------------------------------------------------------------
    # Full Mode
    # ------------------------------------------------------------------

    def run_data_update(self) -> dict:
        """Run the full pipeline's data stages, without generating predictions."""
        post = self.run_post_game()
        live = self._run_pre_game(False, data_only=True)
        return {
            "post_game": post,
            "live_data": live,
            "errors": post["errors"] + live["errors"],
            "warnings": post["warnings"] + live["warnings"],
        }

    def run_full(self, dry_run: bool = False) -> dict:
        """Run post-game then pre-game sequentially."""
        post = self.run_post_game(dry_run=dry_run)
        pre = self.run_pre_game(dry_run=dry_run)
        return {
            "mode": "full",
            "post_game": post,
            "pre_game": pre,
            "total_time": round(post["total_time"] + pre["total_time"], 1),
        }

    # ------------------------------------------------------------------
    # Individual stage implementations
    # ------------------------------------------------------------------

    def _stage_database_update(self, dry_run: bool) -> dict:
        """Stage: full database update via database_update_manager."""
        if dry_run:
            logger.info("[dry-run] Would run full database update")
            return {"status": "skipped", "dry_run": True}

        from src.database_updater.database_update_manager import update_database

        update_database(
            season=self.resolved_season, predictor=None, db_path=self.db_path
        )
        return {"status": "ok"}

    def _stage_pbp_enrichment(self, dry_run: bool) -> dict:
        """Stage: Parse raw PBP into per-player enriched stats (PBPPlayerGameStatsV2)."""
        if dry_run:
            logger.info("[dry-run] Would enrich PBP data")
            return {"status": "skipped", "dry_run": True}

        try:
            import sys

            sys.path.insert(
                0, str(Path(__file__).resolve().parent.parent.parent / "scripts")
            )
            from parse_pbp_stats_v2 import (
                get_all_game_ids,
                get_processed_game_ids,
                process_games,
            )

            from src.database import get_db

            with get_db(self.db_path) as conn:
                all_ids = get_all_game_ids(conn)
                already = get_processed_game_ids(conn)
                new_ids = [gid for gid in all_ids if gid not in already]

                if not new_ids:
                    return {
                        "status": "ok",
                        "games_processed": 0,
                        "message": "up to date",
                    }

                logger.info(f"Enriching PBP for {len(new_ids)} new games")
                n_done = process_games(new_ids, conn)

            if n_done < len(new_ids):
                # L1 holds games without PBP back for a while, then masks PBP
                return {
                    "status": "warning",
                    "error": f"{len(new_ids) - n_done} of {len(new_ids)} games failed",
                    "games_processed": n_done,
                }
            return {"status": "ok", "games_processed": n_done}

        except Exception as e:
            logger.warning(f"PBP enrichment failed (non-critical): {e}")
            return {"status": "warning", "error": str(e), "games_processed": 0}

    def _stage_l1_update(self, dry_run: bool) -> dict:
        """Stage: L1 incremental vector updates for players with new games."""
        from src.pipeline.l1_updater import L1IncrementalUpdater

        updater = L1IncrementalUpdater(db_path=str(self.db_path))
        results = updater.update_all_new(dry_run=dry_run)
        total_games = sum(results.values())
        failed = updater.failed
        return {
            "status": "warning" if failed else "ok",
            "error": (
                f"{len(failed)} player(s) failed to update: "
                + ", ".join(map(str, failed[:10]))
                if failed
                else None
            ),
            "players_updated": len(results),
            "games_processed": total_games,
        }

    def _stage_refresh_injuries(self, dry_run: bool) -> dict:
        """Stage: refresh injury reports from NBA official source."""
        if dry_run:
            logger.info("[dry-run] Would refresh injury data")
            return {"status": "skipped", "dry_run": True}

        from src.database_updater.database_update_manager import update_injury_data

        update_injury_data(season=self.resolved_season, db_path=self.db_path)
        return {"status": "ok"}

    def _stage_refresh_betting(self, dry_run: bool) -> dict:
        """Stage: refresh betting lines from ESPN/Covers."""
        if dry_run:
            logger.info("[dry-run] Would refresh betting lines")
            return {"status": "skipped", "dry_run": True}

        from src.database_updater.database_update_manager import update_betting_lines

        update_betting_lines(season=self.resolved_season, db_path=self.db_path)
        return {"status": "ok"}

    def _stage_find_todays_games(self) -> dict:
        """Stage: query upcoming games within the configured Eastern dates (status=1).

        Uses Eastern midnight boundaries, including daylight saving changes.
        Preseason games remain visible in the app but are not predicted.
        """
        now_et = get_current_eastern_datetime()
        today_str = now_et.strftime("%Y-%m-%d")

        midnight = datetime.strptime(today_str, "%Y-%m-%d")
        eastern = get_eastern_tz()
        utc_start = eastern.localize(midnight).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        end = eastern.localize(midnight + timedelta(days=self._forecast_days))
        utc_end = end.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        with get_db(self.db_path) as conn:
            cursor = conn.cursor()
            if not cursor.execute(
                "SELECT 1 FROM Games WHERE season = ? LIMIT 1", (self.resolved_season,)
            ).fetchone():
                raise RuntimeError(f"No schedule loaded for {self.resolved_season}")
            cursor.execute(
                """
                SELECT game_id FROM Games
                WHERE date_time_utc >= ? AND date_time_utc < ?
                AND status = 1
                AND season = ? AND season_type IN ('Regular Season', 'Post Season')
                AND (status_text != 'PPD' OR (? AND status_text IS NULL))
                AND date_time_utc > ?
                ORDER BY date_time_utc
                """,
                (utc_start, utc_end, self.resolved_season, self._forecast_days == FORECAST_DAYS,
                 get_utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")),
            )
            game_ids = [row[0] for row in cursor.fetchall()]

        if self._forecast_days == 1:
            logger.info("Found %s upcoming games for %s", len(game_ids), today_str)
        else:
            logger.info("Found %s upcoming games across %s Eastern dates starting %s",
                        len(game_ids), self._forecast_days, today_str)
        return {"status": "ok", "game_ids": game_ids, "date": today_str}

    @staticmethod
    def _published_rouse_bundle():
        """Latest activated Rouse bundle, or None (logged) when unavailable."""
        from src.forecast_runtime.app import published_bundle

        try:
            bundle = published_bundle("rouse")
        except (ValueError, OSError) as exc:
            logger.warning("Rouse skipped: published model could not be verified (%s)", exc)
            return None
        if bundle is None:
            logger.info("Rouse skipped: no published Rouse model")
        return bundle

    def _stage_generate_predictions(self, game_ids: list[str], dry_run: bool) -> dict:
        """Stage: run all configured predictors and save predictions."""
        if dry_run:
            logger.info(
                f"[dry-run] Would generate predictions for {len(game_ids)} games"
            )
            return {
                "status": "skipped",
                "dry_run": True,
                "game_ids": game_ids,
                "predictions_generated": 0,
            }

        from src.predictions.prediction_manager import (
            make_pre_game_predictions,
            save_predictions,
        )

        forecast_job = self._forecast_days == FORECAST_DAYS
        cutoff = get_utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")

        # Refresh only forecasts for games that have not started. Schedule
        # status can lag tipoff, so check the start time as well as status.
        if game_ids:
            with get_db(self.db_path) as conn:
                placeholders = ",".join("?" * len(game_ids))
                game_ids = [row[0] for row in conn.execute(
                    f"""
                    SELECT game_id FROM Games
                    WHERE game_id IN ({placeholders}) AND status = 1
                    AND date_time_utc > ?
                    AND season = ? AND season_type IN ('Regular Season', 'Post Season')
                    AND (status_text != 'PPD' OR (? AND status_text IS NULL))
                    """,
                    [*game_ids, cutoff, self.resolved_season, forecast_job],
                )]
        if not game_ids:
            return {"status": "skipped", "predictions_generated": 0, "game_ids": []}

        if forecast_job:
            from src.forecast_runtime.provisional import (
                LEGACY_PREDICTORS, prepare_feature_sets, provisional_feature_inputs,
            )
        else:
            from src.database_updater.database_update_manager import update_pre_game_data

            update_pre_game_data(self.resolved_season, self.db_path)

        # Published-model jobs run only the predictors from verified bundles.
        published_only = bool(self._forecast_run_ids)
        predictors_to_run = [] if published_only else ["Baseline"]

        has_torch = not published_only and importlib.util.find_spec("torch") is not None
        if not published_only and not has_torch:
            logger.info("PyTorch not installed: skipping %sMLP, Phase5 and Phase3",
                        "unselected " if self._selected_predictors else "")
        for name, folder, marker, needs_torch in (
            ("Linear", "linear", "model.joblib", False),
            ("Tree", "tree", "home_model.json", False),
            ("MLP", "mlp", "model.pth", True),
            ("Phase5", "phase5", "l3l4.pt", True),
            ("Phase3", "phase3", "model.pt", True),
        ):
            # A selected predictor must be tried even if the corresponding
            # default isn't installed. Loader errors surface in the job result.
            if published_only:
                available = name in self._forecast_run_ids
            else:
                available = name in self._selected_predictors or (
                    (has_torch or not needs_torch) and (PROJECT_ROOT / "models" / folder / marker).exists()
                )
            if available:
                predictors_to_run.append(name)

        # Ensemble (needs at least 2 component models to have predictions)
        if not published_only and len(predictors_to_run) >= 3:  # Baseline + at least 2 others
            predictors_to_run.append("Ensemble")

        # The probability model never contributes toward the threshold that
        # runs the existing ensemble. Daily generation adds it only when an
        # activated, verified Rouse bundle exists.
        rouse_bundle = None
        if "Rouse" in (self._forecast_run_ids if published_only else self._selected_predictors):
            predictors_to_run.append("Rouse")
        elif not published_only and not self._selected_predictors:
            rouse_bundle = self._published_rouse_bundle()
            if rouse_bundle is not None:
                predictors_to_run.append("Rouse")

        logger.info(f"Available predictors: {predictors_to_run}")
        total_preds = 0
        results_by_predictor = {}
        errors = []
        # Games a predictor deliberately skipped (e.g. Phase3 before a team
        # has 3 games this season) are warnings; any other missing game is
        # an error, as is producing no predictions at all
        skipped_msgs = []
        forecast_features = None

        for predictor_name in predictors_to_run:
            try:
                # Each pre-game run follows fresh injuries/betting; replace
                # earlier forecasts, with Ensemble recomputed last.
                skipped = {}
                inputs = nullcontext()
                if forecast_job and predictor_name in LEGACY_PREDICTORS:
                    if forecast_features is None:
                        forecast_features = prepare_feature_sets(game_ids, self.db_path, self.resolved_season, cutoff)
                    inputs = provisional_feature_inputs(forecast_features)
                source = {"db_path": self.db_path} if predictor_name == "Rouse" else {}
                overlay = nullcontext()
                run_id = self._forecast_run_ids.get(predictor_name)
                if predictor_name == "Rouse" and rouse_bundle is not None:
                    from src.forecast_runtime.inference import selected_predictor_overlay
                    from src.forecast_runtime.upcoming import bundle_run_id

                    overlay = selected_predictor_overlay({"rouse": rouse_bundle})
                    run_id = bundle_run_id(rouse_bundle)
                with inputs, overlay:
                    predictions = make_pre_game_predictions(
                        game_ids, predictor_name, save=False, skipped=skipped, **source
                    )
                if run_id and predictions:
                    predictions = {gid: {**values, PREDICTION_RUN_KEY: run_id} for gid, values in predictions.items()}
                save_predictions(predictions or {}, predictor_name, db_path=self.db_path)
                n = len(predictions) if predictions else 0
                total_preds += n
                results_by_predictor[predictor_name] = n
                logger.info(f"  {predictor_name}: {n} predictions generated")
                missing = set(game_ids) - set(predictions or {})
                failed = sorted(missing - skipped.keys())
                if failed:
                    errors.append(
                        f"{predictor_name}: missing predictions for {', '.join(failed)}"
                    )
                for gid in sorted(missing & skipped.keys()):
                    skipped_msgs.append(f"{predictor_name}: skipped {gid} ({skipped[gid]})")

            except Exception as e:
                logger.warning(f"  {predictor_name} failed: {e}")
                results_by_predictor[predictor_name] = 0
                errors.append(f"{predictor_name}: {e}")

        if not total_preds:
            errors.extend(skipped_msgs)
            skipped_msgs = []
        return {
            "status": ("partial" if total_preds else "error") if errors else "ok",
            "error": "; ".join(errors) if errors else None,
            "warning": "; ".join(skipped_msgs) if skipped_msgs else None,
            "predictions_generated": total_preds,
            "game_ids": game_ids,
            "by_predictor": results_by_predictor,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _run_stage(self, name: str, fn) -> dict:
        """
        Execute a pipeline stage, catching exceptions so one failure
        doesn't block subsequent stages.

        Returns the stage result dict, augmented with timing and error info.
        """
        t0 = time.time()
        try:
            result = fn()
            result["duration"] = round(time.time() - t0, 1)
            return result
        except Exception as e:
            logger.error(f"Stage '{name}' failed: {e}", exc_info=True)
            return {
                "status": "error",
                "error": str(e),
                "duration": round(time.time() - t0, 1),
            }

    @staticmethod
    def _determine_status(errors: list, stages: dict) -> str:
        """Determine overall run status from error list and stage results."""
        if not errors:
            return "success"
        # If all stages failed, it's a full failure
        stage_statuses = [s.get("status") for s in stages.values()]
        if all(s == "error" for s in stage_statuses):
            return "failed"
        return "partial"


def main():
    parser = argparse.ArgumentParser(
        description="NBA_AI Pipeline Orchestrator — daily prediction pipeline"
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["post-game", "pre-game", "full"],
        help="Pipeline mode: post-game (DB update + L1), pre-game (predictions), or full (both)",
    )
    parser.add_argument(
        "--season",
        type=str,
        default="Current",
        help="Season to process (e.g. '2025-2026' or 'Current'). Default: Current",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would happen without making changes",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level. Default: INFO",
    )
    args = parser.parse_args()

    setup_logging(log_level=args.log_level)

    orchestrator = PipelineOrchestrator(season=args.season)

    mode_map = {
        "post-game": orchestrator.run_post_game,
        "pre-game": orchestrator.run_pre_game,
        "full": orchestrator.run_full,
    }

    result = mode_map[args.mode](dry_run=args.dry_run)

    # Print summary
    if args.mode == "full":
        post_errors = len(result["post_game"]["errors"])
        pre_errors = len(result["pre_game"]["errors"])
        preds = result["pre_game"].get("predictions_generated", 0)
        print(
            f"\nFull pipeline complete in {result['total_time']}s "
            f"— {post_errors + pre_errors} errors, {preds} predictions"
        )
    else:
        errors = len(result.get("errors", []))
        preds = result.get("predictions_generated", 0)
        total = result.get("total_time", 0)
        print(
            f"\n{args.mode} pipeline complete in {total}s — {errors} errors, {preds} predictions"
        )

    runs = [result["post_game"], result["pre_game"]] if args.mode == "full" else [result]
    # Print any errors
    for err in (err for run in runs for err in run.get("errors", [])):
        print(f"  ERROR: {err}")

    # Print any warnings
    for warn in (warn for run in runs for warn in run.get("warnings", [])):
        print(f"  WARNING: {warn}")
    return int(any(run.get("errors") for run in runs))


if __name__ == "__main__":
    sys.exit(main())
