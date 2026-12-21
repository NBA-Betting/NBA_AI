# Prospective NBA comparison runbook

Compare the frozen 2025–26 player-history MVP with the forecast actually returned by the deployed Games API's **default**. This is an offline tool, not a deployment, scheduler, or historical backfill. It does not make requests or use network credentials. Run from the repository root with the project's Python environment. Keep evidence in a dedicated directory outside the worktree and production; paths below are examples relative to the repository.

## 1. Before the first Eastern date

1. Use a consistent, disposable training snapshot with the exact T1 training cohort. Run `python -m src.predictions.prospective_candidate freeze --db evidence/train.sqlite --out evidence/model.json`. Keep the training snapshot, the code revision, and the frozen model. Do not refit or calibrate during the comparison.
2. Verify the **deployed** no-override default before enrollment. For example, get a deployment owner's release/config attestation tying the public origin and an immutable release/config identity to the default predictor that serves `/api/games`, and retain the supporting deployment evidence in `evidence/deployment-proof.txt`. The stored API forecast may not identify its model. The local Tree config, a synthetic payload, a request with `predictor=tree`, and archived/formula forecasts are not evidence. If the deployment identity or default cannot be established, do not enroll. Record the actual identity; if it differs from the local Tree assumption, resolve that discrepancy before enrollment, not after seeing outcomes.
3. Create `evidence/verification.json`, with values copied from that verification (examples are placeholders):

   ```json
   {
     "origin": "https://nba.example",
     "deployment_id": "release-and-config-id",
     "default_model": "tree",
     "verified_at_utc": "2026-11-04T22:00:00Z"
   }
   ```

4. Seal the plan once, before midnight in America/New_York at the start of the window. For example:

   ```sh
   python -m src.predictions.prospective_comparison preregister --plan evidence/plan.json --start 2026-11-06 --end 2026-11-29 --model evidence/model.json --verification evidence/verification.json --proof evidence/deployment-proof.txt
   ```

   Both dates are inclusive. Record the plan's SHA-256 with an independent keeper or in append-only storage before enrollment. Use that plan and its evidence directory for the entire window. Do not replace the plan, switch directories, change deployments, or narrow/extend the window midrun. On an identity change, skip affected captures and document the gap. Exclusive creation prevents accidental replacement via the CLI; it does not prevent filesystem tampering or enforce one study across directories.

## 2. On each eligible Eastern slate

- Before the common cutoff (one hour before the earliest tip on the **entire** eligible regular-season Eastern slate), obtain a consistent scheduled SQLite snapshot as-of that time. Use an authorized offline copy/export procedure, not a copy of a changing DB file. Export a standalone rollback-mode file with no WAL, SHM, or journal sidecars; do not change production to make this copy. Record when the consistent snapshot was acquired, before the cutoff. T1 will score directly from that file read-only, using only earlier Eastern dates and its eight-hour release rule. Target dates must still have scheduled identities/tips, not finals or target boxes as inputs.
- Obtain the real default response from the same verified deployment at the planned sampling time, completing the GET by cutoff. For example, in a separate operator shell, on a trustworthy UTC-synchronized clock, run the following once with a new evidence filename; replace the example hostname and date. Use the deployed HTTPS endpoint directly without auth, cookies, overrides or redirects. Save the entity body as received; do not reserialize it or substitute a browser's derived view.

  ```sh
  curl -q --silent --show-error --proto '=https' --max-time 30 --output evidence/2026-11-06.raw.json --write-out 'HTTP %{http_code} %{url_effective}\n' 'https://nba.example/api/games?date=2026-11-06'
  date -u +%Y-%m-%dT%H:%M:%SZ
  ```

  Record the completion UTC immediately (the later timestamp is conservative), the effective URL and HTTP status, and keep the terminal log along with the raw response. Do not enroll downloads that timed out, redirected, failed, came from a cached substitute, or lack timely provenance. Confirm the release/config is still the registered one. Save `evidence/2026-11-06.attestation.json`, for example:

  ```json
  {
    "url": "https://nba.example/api/games?date=2026-11-06",
    "http_status": 200,
    "http_received_at_utc": "2026-11-06T12:00:00Z",
    "snapshot_at_utc": "2026-11-06T11:59:00Z",
    "deployment_id": "release-and-config-id"
  }
  ```

- Immediately seal the receipt **before the earliest tip**, leaving time for local scoring and filesystem writes:

  ```sh
  python -m src.predictions.prospective_comparison capture --plan evidence/plan.json --date 2026-11-06 --model evidence/model.json --snapshot evidence/2026-11-06.sqlite --response evidence/2026-11-06.raw.json --attestation evidence/2026-11-06.attestation.json
  ```

  `capture` uses the running machine's UTC clock, with no timestamp override and no backfill. Both observed inputs must be no later than cutoff or seal. The program checks shared target IDs, scheduled status, season/type, teams and tips; extra API game IDs do not enlarge the T1 slate. It reads `predictions.pre_game.prediction_set.pred_home_win_pct` as a 0–1 probability and requires `prediction_datetime` to be no later than HTTP completion (the app's naive timestamps are UTC). An absent game or missing forecast stays in the receipt; malformed, inconsistent or late evidence rejects the capture rather than silently repairing it.

  Each date has one `YYYY-MM-DD.receipt.json` beside the plan. Preserve it, all raw inputs, and their digests independently. A receipt records SHA-256 for the plan, model, snapshot, raw response, attestation, and the T1 score canonicalized as sorted-key compact UTF-8 JSON. A failed or missed capture stays a documented gap. There is no retry that replaces a sealed receipt.

## 3. After the last Eastern date

Build `evidence/finals.json` from an authorized final-results source independently of the forecasts. Keep the source and extraction record. Include only observed finals for already captured IDs; confirm teams and exact scheduled tip in UTC against the source. Do not join silently on date/team alone or rewrite a rescheduled tip to force a match. Leave unresolved, postponed, or drifted fixtures out of the finals list and document why. If supplied, changed identity/tip, unknown or duplicate ID, or a non-final/tied score rejects the report.

```json
[
  {"game_id":"0022600001","tip_utc":"2026-11-07T00:00:00Z","home":"BOS","away":"NYK","status":"final","home_score":110,"away_score":100}
]
```

```sh
python -m src.predictions.prospective_comparison settle --plan evidence/plan.json --finals evidence/finals.json --out evidence/settlement.json
```

Settlement reads the window receipts and finals without altering them. It reports unsealed calendar dates (including any off days; this is not proof that games were missed), missing forecast counts/IDs, unresolved IDs, matched forecast coverage, and paired-final coverage. Compare log loss, Brier score, threshold-0.5 accuracy and reliability deciles on the **same** finalized games with both forecasts. The paired log-loss difference is MVP minus API (negative favors MVP), with a nominal 95% bootstrap interval resampling Monday-start Eastern weeks; fewer than two paired weeks gives no interval and no paired finals gives no metrics. Coverage gaps, small numbers of weeks, and unresolved games limit interpretation. This report is separate from the historical benchmark.

## Trust boundary

Digests identify local bytes; this CLI cannot authenticate a saved HTTP response, prove a deployment's runtime config, independently establish snapshot/HTTP availability, certify the local clock or prove storage durability by tip. The recorded seal time is the clock check immediately before exclusive output creation, not a trusted timestamping service. Trust the operator's evidence and an independently pinned plan/receipt trail; protect these files against replacement. No live trial is established by the synthetic test. Do not start the live comparison until there is real deployment verification and a timely snapshot/response collection procedure.
