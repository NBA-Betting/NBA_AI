# NBA Predictor 2.0: keep the legacy baseline after the first pilot

**Decision: do not promote the full logistic model.** On 355 matched regular-season games, it picked three more winners than the reconstructed legacy scoring baseline, but its probabilities were worse by both log loss and Brier score. It improved on logistic regression using Elo alone, but did not establish an improvement over fixed Elo or the legacy scoring baseline.

## Data coverage

| Regular season | Completed | Valid finals | Excluded: fewer than five prior games for either team | Scored | Scored dates (Eastern) |
|---|---:|---:|---:|---:|---|
| 2025–26 — fit | 1,230 | 1,230 | 79 | 1,151 | 2025-10-31 to 2026-04-12 |
| 2026–27 — evaluate | 355 | 355 | 0 | 355 | 2026-10-20 to 2026-12-10 |

There were no missing, invalid, or duplicate final rows among completed fixtures in these two seasons. Another 875 evaluation-season games were marked scheduled and were not scored. The local snapshot is partial; it does not establish coverage through the report date, or coverage of seasons before 2025–26.

The archive has a prediction timestamped at least 60 minutes before tipoff for **169 of 355** completed evaluation games from each of Baseline, Linear, Tree and MLP, and **172 of 355** from each of Ensemble, Phase3 and Phase5. These are timestamp-based coverage counts, not validated probabilities or proof of equal game sets. Archived predictions were not included in the frozen comparison. The legacy row below is the scoring formula reconstructed with the same pregame inputs and cohort as the other models, not a measurement of deployed predictions.

## Backtest results

All rows use the same 355 games. Lower log loss and Brier score are better. Accuracy uses a 0.50 cutoff.

| Model | Log loss ↓ | Brier ↓ | Accuracy ↑ |
|---|---:|---:|---:|
| Training-set home win rate | 0.69647 | 0.25165 | 50.99% |
| Reconstructed legacy scoring baseline | **0.62641** | **0.21911** | 63.66% |
| Fixed Elo | 0.66076 | 0.23261 | 63.66% |
| Logistic with Elo only | 0.69876 | 0.24276 | 61.97% |
| Logistic with Elo, recent scoring margin and rest | 0.66935 | 0.23417 | **64.51%** |

| Paired comparison (full logistic minus reference) | Δ log loss | Descriptive 95% interval |
|---|---:|---:|
| vs. reconstructed legacy scoring baseline | +0.04295 | [−0.00719, +0.09069] |
| vs. fixed Elo | +0.00860 | [−0.01312, +0.03166] |
| vs. logistic with Elo only | −0.02941 | [−0.05199, −0.01025] |

The intervals use 2,000 paired bootstrap draws by Eastern calendar week, seed 42, with **only eight weeks**. They are exploratory, not evidence of stability across seasons. Positive differences favor the reference. The new features improved the tested logistic specification versus using Elo alone; this experiment does not isolate which new feature helped. It also does not establish that full logistic is worse everywhere: the two intervals against the baselines include zero.

Accuracy alone would select the wrong model for this pilot's probability objective. One reliability example: among the full logistic model's 38 predictions giving the home team 70–79% win probability, the average forecast was **74.77%**, versus **52.63%** observed home wins. This describes a small sample, not a deployment-ready calibration correction. The CLI outputs the complete reliability bins.

## What was fixed before evaluation

- Finals use one untied score pair per completed regular-season game. Invalid, missing, and duplicate final states are counted rather than imputed. Train and evaluation dates cannot overlap.
- Freeze the model parameters after fitting on 2025–26. Within 2026–27, update rolling history and Elo only when earlier results are eligible to be known. Across each Eastern date, use the common earliest tipoff minus one hour; require the historical game to tip on an earlier Eastern date and at least eight hours before that cutoff. No same-date outcomes enter any features.
- Elo starts at 1,500 for each team and uses K=20 and 65 nominal home Elo points. The logistic variants are standardized on training rows only and use `C=0.5`. The full model adds the last-ten-game scoring-margin difference and a rest-days difference capped per team at 14 days. The legacy comparator uses that same last-ten history with its fixed score-to-probability conversion. No calibrator was fitted and no evaluation scores were used to tune thresholds or hyperparameters.
- The timestamp rule is a conservative **reconstruction**, not proof that the final result or later corrections had been ingested before the historical cutoff. The pilot uses completed final scores and schedule timestamps only: no cached mutable Features, injury reports, market lines, player forecasts, pace/possession metrics or neutral-site adjustments.

## Reproduce

Use a **disposable, consistent SQLite snapshot**, not the live app database. The observed run used the project's existing `_snapshot_legacy_database` helper to create such a copy and the CLI below to score it.

```bash
python -m src.predictions.temporal_pilot --db <snapshot.sqlite> \
  --train-season 2025-2026 --test-season 2026-2027 > pilot.json
```

The CLI writes aggregate JSON to stdout with coverage, metrics, reliability bins, paired comparisons, and a fingerprint for the canonical valid-game rows. It does not publish predictions or train model artifacts in the existing registry.

- NumPy `2.3.5`, scikit-learn `1.7.2`.
- Canonical game-row SHA-256: `0b3fd35bbb028ca9582fe2c90a540cf2f52479dbb527c66342bee6c1cb0f9f0a`.
- Checks: 19 tests passed across the pilot, feature repair, and orchestrator readiness. The pilot tests cover same-date and cutoff leakage, invalid finals, overlapping partitions, one common cohort, deterministic CLI output and unchanged fixture bytes.

**Next decision:** keep the existing predictor and lock a new prospective evaluation window. Compare the *unchanged* candidate with recorded legacy probability forecasts on the same games and cutoff, and report unmatched coverage. Use a separate chronological development block to evaluate a single feature-family ablation or calibration change; do not reuse these 355 games as a fresh final test after changing the model. Defer ensemble, injuries, and Monte Carlo until the simple baseline is beaten on probability quality.
