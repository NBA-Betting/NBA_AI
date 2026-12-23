# Rouse Adapted: useful offline comparison, no evidence for promotion

**Verdict: keep Tree as the default.** On the shared retrospective cohort, Rouse Adapted did not beat the reconstructed historical scoring formula on probability quality or accuracy. Versus the earlier team+player MVP, it showed a small descriptive log-loss improvement but a worse Brier score and lower accuracy. This is not a live comparison with Tree.

## Matched results

Train both fitted candidates on the same **1,055 regular-season 2025–26 games** and compare on the same **174 partial 2026–27 games**. Lower log loss and Brier are better. No tuning on evaluation outcomes.

| Predictor | Log loss ↓ | Brier ↓ | Accuracy ↑ |
|---|---:|---:|---:|
| Reconstructed historical scoring formula | **0.64535** | **0.22730** | 63.22% |
| Team + player MVP, refit on the shared training cohort | 0.68444 | 0.23716 | **64.37%** |
| Rouse Adapted, 15 verified inputs | 0.67783 | 0.23916 | 61.49% |

Rouse minus historical: paired log-loss difference **+0.03248**, descriptive 95% interval **[−0.01251, +0.06626]**. Rouse minus team+player MVP: **−0.00660 [−0.04832, +0.03073]**. Only five Eastern-week blocks were available. Neither interval proves a stable directional effect. The formula is a reconstruction, not Tree or a recorded production forecast.

## Coverage and data limits

- Rouse Adapted: **1,055/1,230** training finals and **174/355** evaluation finals (**49.0%**). The evaluation exclusions were 156 early-season warm-up games and 25 games with uncertified historical player boxes. The earlier MVP covered 263 evaluation games before matching.
- The standalone candidate and matched candidate use the same game IDs in this snapshot. All evaluation finals and exact coverage IDs are emitted by the CLI. A historical-snapshot scheduled smoke slate scored eight of eight; that is not live proof or general coverage.
- The original 22-feature upstream implementation matched the published features across 1,075 reference games and produced refit probabilities within `5e-11` on the upstream published test set. Those results do not transfer to the 15-input retrained model. The adaptation deliberately excludes unavailable possession, shooting-foul, rebound-opportunity and historical injury/suspension inputs. It does not infer today's roster or player availability.
- Both candidates reuse the earlier Eastern-date / eight-hour release rule and earliest scheduled tip minus one hour. Availability is retrospectively reconstructed from a disposable snapshot, not a certified pre-tip ingestion log. The evaluation dates were previously inspected.

## Use as an experimental alternative

- **Config:** Prepare data, then select **Rouse Adapted (experimental)** explicitly. Its readiness uses the fixed 2025–26 fit and 2026–27 evaluation history, independently of legacy split controls. Standard bulk selection does not include Rouse. A completed training run shows log loss, Brier, winner accuracy, and evaluation coverage; a draft still needs an explicit model run and the regular publication confirmation.
- **Forecast:** the experimental training operation stages the numeric model and its report in a private run. Select that run through the existing activation flow only if you want it in Forecast. Running training alone does not activate it. Once a run is activated, every default daily pre-game generation (`run_pre_game`, `run_full`, cron `--mode=full`) also runs that verified bundle and stores its probabilities with the run ID; without an activated, valid Rouse bundle it is skipped with a log message, never an error. Rouse is never part of the Ensemble inputs or its threshold.
- **Games API:** `predictor=Rouse` requests the stored Rouse result when one has been published. Do not expect scores, spreads, or a substitute probability on ineligible games. Requests without a model override still use `Tree` in the project configuration.

## Reproduce

```bash
python -B -m src.predictions.rouse_model --db <disposable-snapshot.sqlite> \
  --out <new-output-directory>/rouse-adapted.json > rouse-evaluation.json
```

The artifact is numeric JSON, not a serialized executable object. The isolated run retained the source file byte for byte. The first repeat detected final-bit rounding differences from unordered player iteration; after ordering the rotation calculation, independent runs with different Python hash seeds produced byte-identical model and report files. All 58 focused and adjacent tests passed before that correction; all 45 targeted model and feature tests passed afterward. No production database, default, model activation, or publication changed.
