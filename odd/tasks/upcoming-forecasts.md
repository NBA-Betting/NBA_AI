# Upcoming NBA forecasts
Follow-up to the Forecast training and prediction jobs on `feat/forecast-jobs`.
Preserve pre-existing local model and database files.

## Specs
- S1 «necesito que el sistema haga los pronosticos de los proximos partidos en base al entrenaiento y publicacion satisfactorios, actualmente no es asi»
- S2 «me gusta el diseño actual»; «me gustaria que los nombres de las columnas sean mas auto explicativas y sencillas»
- S3 «realiza las correcciones para pronosticos de los proximos partidos, revisa que puede estar fallado y resuelvelo, realiza pruebas e2e para asegurar»

## Tasks
- T1 | S1, S3 | Reproduce and repair the published-model forecast flow | `88b2fa3`; isolated real-data run passed; follow-up `3e466b8` preserves published forecasts after the daily refresh; independent recheck passed; native review blocked by routing configuration
- T2 | S2 | Preserve the current layout and clarify column and forecast labels | `ebfefb0`; HTTP and browser checks passed
- T3 | S1–S3 | Verify the complete flow with isolated end-to-end coverage | browser `ebfefb0`; suite isolation `78b78ca`; follow-up suite 245 passed, 5 symlink permission skips

## Integration contract
- Forecast generation uses today and the next six Eastern calendar dates, excluding started, postponed, and preseason games. The separate daily CLI keeps its current default. Never replace missing data with made-up predictions.
- Preserve manual publication and the existing Generate action. When generating with published models, report and display their own predictions rather than treating the app-wide Games predictor as authoritative.
- Writers agree on GET `/api/forecast/upcoming?season=Current`: `{season, days, games, published_models}`; each game `{game_id, tipoff_utc, away_team, home_team, predictions}`; each prediction `{predictor, home_win_probability}` (fraction 0–1); `published_models` is a list of predictor display names. Errors use the existing forecast API conventions.

## Log
- L2 Read-only exploration identified a today-only generation filter, while the Forecast screen displays operations but not game results; the Games screen reads only the configured predictor. Staging, publication and generation are intentionally separate.
- L1 «1 necesito que el sistema haga los pronosticos de los proximos partidos en base al entrenaiento y publicacion satisfactorios, actualmente no es asi, por lo que te pido mejorar el re diseño de la parte de forecast, para que sea simple e intuittiva (utiliza patrones de diseño ux/ui pro, gestalt, best practices design y storytelling wit data) 2 realiza las correcciones para pronosticos de los proximos partidos, revisa que puede estar fallado y resuelvelo, realiza pruebas e2e para asegurar»

- L3 Canvas: design/upcoming-forecasts/01-upcoming-first.html matches production; 02-slate-comparison.html and 03-publish-workflow.html are alternatives. Playwright passed with real Ridge training, publication and inference.
- L4 Read-only diagnostic: 51 eligible fixtures and zero corresponding Features rows in the configured SQLite. Ordinary feature rebuilding waits for earlier scheduled games; Forecast needs provisional inputs from historically available states without inventing stats or finalizing shared history.
- L5 «me gusta el diseño actual, solo que no existen los pronosticos para los proximos partidos y tambien me gustaria que los nombres de las columnas sean mas auto explicativas y sencillas, asegurate de eso»
- L6 Games header test reproduced the missing labels, then passed in the 22-test HTTP group. Edge mobile browser test passed real Ridge training, publication via browser, generation via browser, provenance filtering, comparison labels and no horizontal page overflow.
- L7 Isolated copy of the configured database passed `PRAGMA quick_check`; the current published MLP and Tree models each produced predictions for all 51 eligible games without refreshing external feeds or writing the configured database. All three daily CLI dry-run modes matched the base's stdout, stderr and exit code after closing fixture SQLite handles.
- L8 The consolidated suite initially exposed a stale `src.database` package binding in the staged trainer's fake child (8 cascading failures); fixing test-module isolation passed all 114 combined focused checks. Re-running the consolidated suite.
- L9 Delivery slices on `feat/forecast-jobs`: forecast backend `88b2fa3` (716 changed lines, most of them coverage; over the 400-line guideline), interface and browser test `ebfefb0`, test isolation `78b78ca`. No push or PR authorized.
- L10 Consolidated isolated suite: 244 passed, 5 skipped because Windows denied symbolic-link creation. Included Edge E2E with published real Ridge inference for a future game with no saved Features, and verified no provisional feature row was persisted. The registry's broad scan needed a fake-child import binding fix, not a production trainer change.
- L11 Native review of exact backend commit `88b2fa3` in a registered detached worktree stopped before launching any reviewer: missing model routing for `review-risk`. Lineage `review-6cc063836c73cd82`; continuation requires configured routing, then fresh bound STATUS, no replay.
- L12 Independent verification found that daily refresh can replace the latest prediction for the same model/game. Reproduced against HTTP with a real daily save before and after published save in the same second (RED exit 1), then fixed in `3e466b8`: Forecast falls back to tagged pre-tip history; timestamp precision distinguishes tagged writes, leaving the daily row unchanged. Combined focused tests GREEN: 32 passed. The ordinary daily current row and history row, stdout, stderr and exit code stayed identical to the baseline. The consolidated rerun including the browser passed 245 tests with the same 5 Windows symlink-permission skips. Native assess/inspect marked the follow-up due and ready (partial one-step forecast: execute `fresh_target_ready`); awaiting reviewer routing instead of starting a second lineage that cannot collect.
- L13 Independent recheck on exact `3e466b8`: 32 passed; same-second RED reproduced on `78b78ca`. Independent differential confirmed unchanged ordinary history rows, timing, betting, and post-tip behavior. Suggested scratch-only history probe could not be copied: the file was unavailable at both supplied scratch paths. The durable same-second regression is committed.
