# NBA Predictor 2.0: season-to-date team stats are the strongest new signal

**Decision: keep the current predictor.** Recent scoring form added signal to logistic Elo; rest and the wider calendar block did not add clear value. Season-to-date box-score features improved the advanced model against its calendar control, but lost to the reconstructed legacy scoring baseline. The historical rotation proxy did not improve the fixed L10 team model. No injury-augmented model was fit because eligible reports and point-in-time rosters do not meet the data gate.

These are exploratory comparisons on the **same previously inspected 2026–27 period**, not a fresh holdout. See the [original pilot](predictor-v2-pilot.md) for the frozen release protocol and original result. No production forecasts, models, or data were changed.

## 1. Scoring form versus rest — 355 identical games

All fitted rows below use 1,151 games from 2025–26 for training. The comparison uses the same 355 evaluation games and eight Eastern calendar-week blocks. Lower log loss and Brier are better.

| Model | Log loss ↓ | Brier ↓ | Accuracy ↑ |
|---|---:|---:|---:|
| Reconstructed legacy scoring baseline | **0.62641** | **0.21911** | 63.66% |
| Fixed Elo | 0.66076 | 0.23261 | 63.66% |
| Logistic, Elo only | 0.69876 | 0.24276 | 61.97% |
| Logistic, Elo + recent scoring form | 0.66718 | 0.23325 | 64.51% |
| Logistic, Elo + rest | 0.70127 | 0.24378 | 61.41% |
| Logistic, Elo + form + rest | 0.66935 | 0.23417 | 64.51% |

Against logistic Elo alone, **form** changes log loss by **−0.03158** (descriptive paired 95% interval **[−0.05307, −0.01377]**). **Rest** changes it by **+0.00251** (interval **[−0.00205, +0.00826]**). Adding rest to Elo + form changes it by **+0.00218**, interval **[−0.00166, +0.00721]**. This study does not show a gain from rest in this configuration; it does not establish that rest never matters. Form still trails fixed Elo and the legacy scoring baseline on probability quality.

## 2. Team windows, metric families and calendar — 275 identical games

All models in this table are refit/re-scored on their shared advanced cohort (1,151 train, 275 evaluation, seven week blocks). The advanced cohort requires five valid **current-season** boxes for each team; this removes 80 evaluation matchups, primarily warm-up. Do not compare the advanced scores directly to models evaluated on all 355 games. Every team-family row uses the same basic+calendar controls.

| Model or added inputs | Log loss ↓ | Brier ↓ | Δ Log loss vs. basic + calendar |
|---|---:|---:|---:|
| Reconstructed legacy scoring baseline | **0.63664** | **0.22379** | — |
| Fixed Elo | 0.67301 | 0.23711 | — |
| Basic: Elo + score form + rest | 0.68453 | 0.23931 | — |
| Basic + calendar | 0.68429 | 0.23919 | Reference |
| Team metrics — season to date | **0.65211** | **0.22622** | **−0.03218** |
| Team metrics — last five | 0.68693 | 0.24121 | +0.00264 |
| Team metrics — last ten | 0.69162 | 0.24329 | +0.00733 |
| Team metrics — EWMA | 0.68462 | 0.24062 | +0.00033 |
| L10 ratings and pace only | 0.69040 | 0.24177 | +0.00610 |
| L10 shooting (eFG%, TS%, opponent eFG%) only | 0.68874 | 0.24122 | +0.00445 |
| L10 possession factors (TOV%, ORB%, DRB%, FTr) only | 0.68447 | 0.23973 | +0.00018 |

Calendar versus basic: paired Δ **−0.00024**, interval **[−0.00476, +0.00357]**. Season-to-date versus calendar: paired Δ **−0.03218**, interval **[−0.06624, −0.00972]**. Season-to-date led the new team variants, but its point log loss remains **0.01547 higher** than legacy on the same games. These intervals resample Eastern weeks and are descriptive, not corrected for comparing multiple families or seasons. The isolated L10 families do not tell us which ingredients of the season-to-date window matter.

### Feature definitions and intake checks

- Estimated game possessions are the average of each side's `FGA + 0.44 × FTA − ORB + TOV`. ORtg and DRtg use points for and against per 100 of those same possessions; net is the difference. Pace normalizes to 48 minutes using the final period (five minutes per overtime). These are consistent box-score estimates, not official play-by-play possessions.
- eFG = `(FGM + 0.5 × 3PM) / FGA`; TS = `PTS / [2 × (FGA + 0.44 × FTA)]`; TOV rate = `TOV / (FGA + 0.44 × FTA + TOV)`; FTr = `FTA / FGA`. Opponent eFG is the other side's eFG; ORB/DRB use player-credited rebounds against the opposing side's corresponding credited rebound total. Team rebounds not credited to a player are excluded.
- A row with missing minutes and explicit zero events can be treated as a non-participant. Require positive playing time and total minutes that reconcile to five times game duration within one minute per side, as well as valid paired boxes. The first loader rejected these legitimate zero-event rows and left only one matched evaluation game; those estimates were discarded. With the data check corrected, valid pairs number **1,230/1,230** and **354/355** respectively. The single invalid box pair is excluded as a historical input, not automatically an invalid final or erased from every evaluation cohort.
- Windows average released games; season-to-date and EWMA reset each season (EWMA alpha 0.25). Last ten can cross the season boundary during warm-up. The model gets home-minus-away team metrics; the helper retains each side separately. Calendar inputs include back-to-back, games in the preceding seven dates and current-season away streak. Nominal location is accounted for in Elo; a constant `is_home=1` would add nothing to one-row-per-home-game regression. No audited neutral venues, travel distances or timezone changes were available for this comparison.

## 3. Rotation and injuries

The rotation proxy ranks up to eight players by **observed historical minutes** in each team's last five to ten released games. It summarizes minute share, points, rebounds, assists, turnovers per 36 minutes, and effective field-goal percentage. It does **not** use season-end MVP awards, project today's minutes, or assert today's roster. True usage, BPM and impact over replacement were not modeled; no usable external impact vintages were available in this copy.

| Matched rotation cohort (275 evaluation games) | Log loss ↓ | Brier ↓ |
|---|---:|---:|
| Reconstructed legacy scoring baseline | 0.63664 | 0.22379 |
| Team L10 | 0.69162 | 0.24329 |
| Team L10 + historical rotation proxy | 0.69491 | 0.24410 |

Rotation versus team L10: paired Δ **+0.00329**, interval **[−0.01432, +0.02277]**. The proxy did not establish incremental value. This comparison was the prespecified L10 experiment, not a test of rotation on the post hoc leading season-to-date model.

| Official reports with both publication and fetch at or before the cutoff | Both teams | One team | Neither team |
|---|---:|---:|---:|
| 2025–26, 1,230 games | **0 (0%)** | 0 | 1,230 |
| 2026–27, 355 games | **132 (37.2%)** | 34 | 189 |

Neither season meets the 80% two-team gate, and an independently versioned pregame roster is not established. The audit uses the latest eligible official submission per team/date, without falling back to later or latest-only data. There was one unresolved player ID among the 1,445 selected history records in the evaluation season. Report absence is not good health. **Team + players + injuries remains untested**, not an observed negative result. To test it, accumulate immutable publication/ingestion snapshots and independently dated roster evidence, then compare both arms on the very same fully covered games. Never use actual target-game participation or minutes as a pregame input.

## Reproduce and decide

```bash
python -m src.predictions.feature_ablations --db <disposable-snapshot.sqlite> \
  --train-season 2025-2026 --test-season 2026-2027 > ablations.json
```

The program emits coverage, all model metrics and reliability bins, and paired log-loss intervals. Fit, preprocessing, and regularization are frozen (`C=0.5`); every slate reuses the pilot's earliest T−60 cutoff and eight-hour previous-date release rule. Per-season finals and box-score vintages are reconstructed retrospectively, not guaranteed to have been known then. There is no calibration fit on the evaluation sample. The original pilot output remained identical byte for byte. The regression suite passed **43 tests**, including cutoff boundaries, box validation, injury timestamp eligibility and matched cohorts.

**Next:** pre-register the legacy probability, logistic Elo + recent scoring form, and logistic season-to-date as candidates for a **new, prospective** matched window. Keep separate calibration and future evaluation periods. Do not promote these models, tune windows on these 355 games and call the same period a final test, or add injury variables from the mutable latest-state table.

Formula reference: [NBA Stats Glossary](https://www.nba.com/stats/help/glossary). Estimation differences are documented above.
