# NBA Predictor 2.0 temporal pilot
Test the winner-probability hypothesis next to the legacy scorer; do not change live generation, model publication, or source data.
Baseline commit: `18fb87c`.

## Specs
- S1 «vamos con el informe y el baktesting para validar la hipotesis»

## Tasks
- T1 | S1 | Audit historical coverage and pre-register the retrospective comparison | verified coverage; no source writes
- T2 | S1 | Implement and test the reproducible, strictly chronological pilot | `eb56b6c`; 3 targeted tests and 19 combined checks passed
- T3 | S1 | Run the frozen pilot on an isolated database copy; publish the local report with limitations | complete; `docs/predictor-v2-pilot.md` matches the saved output

## Pilot protocol (locked before seeing scores)
- Regular season only. Train on 2025-2026, then evaluate pre-existing completed 2026-2027 games. Neither tuning nor calibration uses the evaluation sample. Prediction cutoff is one hour before tipoff. Since reliable historical finals vintages have not been shown, permit only earlier Eastern dates and at least eight hours since the source tipoff; label this a reconstructed pilot, not an operational replay.
- One valid finite, untied final-score pair per game; no injuries, market, mutable Features, or future roster data. Compare historical home-win frequency, the legacy Baseline scoring formula reconstructed from the audited history (not a claim about deployed incumbents), fixed Elo, logistic on Elo only, and fixed regularized logistic combining Elo with completed-game scoring form and rest. Require the same eligible cohort for all models; report exclusions. Use at most last ten qualifying games per team and require at least five.
- Primary comparisons are paired test log-loss differences: combined logistic minus Elo, minus reconstructed legacy Baseline, and minus Elo-only logistic (incremental signal). Report Brier, winner accuracy, fixed reliability buckets with counts, and descriptive paired intervals via reproducibly resampled calendar-week blocks. An interval crossing zero is inconclusive, and partial single-season retrospective evidence never promotes a model. Do not switch model candidates or tune after test results.

## Log
- L1 «vamos con el informe y el baktesting para validar la hipotesis»
- L2 On a read-only private SQLite snapshot: 1,230 completed regular-season games in 2025-2026 and 355 in the partial 2026-2027 season; another 875 scheduled. Old mutable feature rows and unproven injury/report history cannot establish real historical vintages. No data files or production models modified.
- L3 RED: missing pilot module; GREEN: 3 tests. Combined pilot, feature repair and orchestrator checks: 19 passed. Native assessment of `eb56b6c`: medium, not due. No changes to the live Forecast workflow.
- L4 Frozen replay produced 1,151 fitting rows and 355 matched test predictions. Legacy formula log loss 0.62641, fixed Elo 0.66076, full logistic 0.66935. Paired difference against Elo-only logistic was −0.02941. No promotion. The initial combined wrapper hit a Windows console encoding error after the pilot JSON had been saved; the separate ASCII archive audit passed. Report fingerprint, coverage, metrics and intervals were checked against the measured JSON.
