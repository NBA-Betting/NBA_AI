# NBA prospective head-to-head comparison

Prepare a parallel, read-only evaluation of the unchanged player-history MVP against the actual default Games API forecast.

## Specs

- S1: “Prepare the prospective NBA comparison” — “Run the frozen MVP in parallel against the live predictor on new games, without changing production.”
- S2: “Games API default (Tree in the repo config)” — “Use the probability actually served by the deployed Games API with no model override. Verify the deployed default before enrollment.”

Technical protocol: Prepare capture and settlement, not a historical proxy for a prospective result. Freeze the exact 2025–26 eligible fit (same StandardScaler, C=.1 L1 liblinear and MVP feature order; check parity with the historical evaluator); no calibration/refit on future games. Reuse earlier-date/8-hour release logic with scheduled targets that have identities and tips but no finals or target boxes. Establish cutoff from the entire eligible regular-season Eastern slate, even if an individual prediction is missing. Consume consistent disposable snapshots only. Capture the actual default Games API observations before cutoff with clear provenance and timestamps, no override parameter, and verify the deployed default identity separately if payload metadata cannot establish it. Local repo default is not deployed proof; no archived/formula fallback. Seal the capture before tip; keep receipts out of production and do not overwrite them. Keep missing predictions visible. Join outcomes later to the originally captured fixtures, reject identity/tip drift, show matched coverage, log loss, Brier, accuracy, reliability bins and paired Eastern-week intervals. Window dates must be declared before collecting results. Synthetic/local smoke evidence is not deployed evidence. Deployment and publishing are out of scope.

## Tasks

- T1 | S1 | Freeze and score the MVP for scheduled fixtures using a disposable snapshot | `bad32df`; 20 tests and training parity checked
- T2 | S1–S2 | Capture incumbent evidence, match and settle with a repeatable runbook | prepared and verified; live enrollment not started

## Log

- L1: go
- L2: Selected “Prepare the prospective NBA comparison”.
- L3: Selected “Games API default (Tree in the repo config)”.
- L4: T1 verified exact training IDs (1,151) and frozen probability parity to 2.22e−16 on 263 prior evaluation games; 20 tests passed. Candidate scores alone are marked supplied-snapshot-only and are not live receipts.
- L5: Frozen artifact smoke test on the disposable snapshot scored 8/8 scheduled fixtures for 2026-12-12 ET, cutoff 21:00 UTC; source digest unchanged. Historical snapshot only. Native assessed T1 medium/not due.
- L6: Offline preregistration/capture/settlement passed the synthetic end-to-end test and adjacent suite (60 tests). Red/green check pinned `/api/games?date=...` to match the deployed app route's `/api` blueprint prefix. Keep T2 as a separate review slice; tests and runbook travel with the CLI. No deployed default, live response, or timely live snapshot was certified.
