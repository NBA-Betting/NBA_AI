# NBA team and player-history MVP: keep the current predictor

**Decision: do not deploy.** Historical player roles improved both probability scores relative to the matched team-only L1 model, but the paired log-loss interval includes zero. The reconstructed historical formula still had the lowest point log loss and Brier score. Keep the player model as an offline challenger, not a replacement.

## Results

Train on **1,151** eligible 2025–26 games. Score every model on the exact same **263 of 355** completed 2026–27 games (74.1% coverage; seven Eastern week blocks). The remaining 92 completed games lacked common eligibility under the full team/player history requirements. They were not silently scored using a substitute model. This is the previously inspected partial season, not a new holdout.

| Model | Log loss ↓ | Brier ↓ | Accuracy ↑ |
|---|---:|---:|---:|
| Reconstructed historical formula | **0.63656** | **0.22390** | 62.36% |
| Season-to-date team inputs, L2 logistic | 0.65960 | 0.22960 | 65.02% |
| Same team inputs, L1 logistic | 0.65520 | 0.22933 | 65.40% |
| Same team inputs + historical player roles, L1 logistic | 0.64934 | 0.22460 | **66.16%** |

| Paired player-model comparison | Δ log loss | Descriptive 95% interval |
|---|---:|---:|
| vs. L1 team-only | −0.00587 | [−0.02462, +0.01383] |
| vs. L2 team-only | −0.01027 | [−0.03434, +0.01466] |
| vs. reconstructed historical formula | +0.01278 | [−0.01759, +0.04132] |

The player model got ten more winners right than the historical formula, but its forecasts assigned worse probabilities by log loss. The interval does not establish a stable gain from player inputs. The formula is a retrospective comparator, not the probabilities actually served by the deployed system. The public 2023–24 results for the Rouse model are not part of this cohort and should not be read as a result for this implementation.

## What the player features can tell us

The approach is inspired by the [Rouse model](https://github.com/kevinrouse/nba-game-predictor), not a port of its training set or weights. The proxy uses the positive-minute players from a team's last released game. Across the last 5–10 consecutive released current-season games, it measures their pooled production per 36 minutes, eFG, minute share and minute concentration. It uses no target-game participation, current roster claims, injuries, or awards. The matched L1 variants use the same feature standardization and fixed `C=0.1`; preprocessing and fitting use only training rows.

The replay cutoff is 60 minutes before the earliest tip on the Eastern date. History is limited to earlier Eastern dates whose tip preceded the cutoff by at least eight hours. This reconstructs availability from the snapshot rather than proving what was ingested in time. Further validation should freeze the candidate without retuning this cohort and record the incumbent's actual and challenger probabilities on new matched slates at the same cutoff. Compare coverage and calibration as well as paired log loss and Brier before any promotion.

## Reproduce

```bash
python -B -m src.predictions.team_player_mvp --db <disposable-snapshot.sqlite> > team-player-mvp.json
```

The CLI emits exact cohort IDs, coverage, probability scores, reliability bins and week-paired intervals. The isolated snapshot was unchanged, and two complete runs emitted identical JSON. All 50 focused and adjacent tests passed. No production model, forecast, or database was changed.
