"""Fixed, parameterless background update on the locked Forecast worker."""

from datetime import datetime, timezone

from src.forecast_jobs.service import ForecastJobService, Operation
from src.pipeline.orchestrator import PipelineOrchestrator

UPDATE_OPERATION = "update-data"
UPDATE_PAYLOAD = "{}"


def update_operation() -> Operation:
    """Register once with the Forecast worker; use the configured NBA database."""
    def validate(params):
        if params:
            raise ValueError("Update Data does not accept parameters")

    def run(ctx, _):
        result = PipelineOrchestrator(season="Current").run_data_update()
        if result["warnings"]:
            ctx.log("The data pipeline reported warnings.")
        if result["errors"]:
            ctx.log("One or more data pipeline stages failed.")
            raise RuntimeError("Data update failed; see the pipeline run history")

    return Operation(validate, run, exclusive=True)


class UpdateData:
    def __init__(self, jobs: ForecastJobService):
        self._jobs = jobs

    def submit(self) -> str:
        """Queue an update immediately, or return the already active update ID."""
        return self._jobs.submit(UPDATE_OPERATION, {})

    def history(self) -> list[dict]:
        """Latest 100 updates, newest first, including real elapsed seconds."""
        jobs = self._jobs._public_rows("WHERE operation=? ORDER BY rowid DESC LIMIT 100", (UPDATE_OPERATION,))
        now = datetime.now(timezone.utc)
        for job in jobs:
            start, end = job["started_at"], job["finished_at"]
            job["elapsed_seconds"] = (
                max(0.0, ((datetime.fromisoformat(end) if end else now)
                          - datetime.fromisoformat(start)).total_seconds()) if start else None
            )
        return jobs

    def last_success_at(self) -> str | None:
        jobs = self._jobs._public_rows(
            "WHERE operation=? AND state='succeeded' ORDER BY rowid DESC LIMIT 1",
            (UPDATE_OPERATION,),
        )
        return jobs[0]["finished_at"] if jobs else None
