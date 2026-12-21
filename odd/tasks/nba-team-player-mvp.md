# NBA team + historical player roles MVP

Offline comparison only; existing data and forecast paths stay untouched.

## Specs

- S1: “hagamos la prueba al respecto, despues entregame un veredicto de los resultados, consideralo como mvp”

Protocol for S1 (technical decisions, fixed before seeing the result): use the same 2025–26 training, already-seen partial 2026–27 evaluation, same Eastern slate cutoff and eight-hour release as `feature_ablations`; never fit on evaluation games. This is a Rouse-inspired adaptation, not his fitted model. Fit standardized L1 logistic `C=0.1` to the existing season-to-date team vector with and without player features, on identical eligible games. Include reconstructed legacy and original L2 season-to-date (`C=0.5`) as descriptive references on that cohort. Per team, construct player features from 5–10 consecutive released games in the current season only; require valid player boxes and paired team-box quality on each. Candidate proxy is players with positive minutes in the last released team game; weights are each player's share of total observed minutes over the full rolling window. Aggregate weighted points, rebounds, assists and turnovers per 36 and eFG (pooled across the selected players' prior attempts), plus share of all window minutes accounted for by proxy players and the sum of squared full-window minute shares of proxy players. Use home-minus-away differences. No actual target lineup, injury inputs, roster claims, or MVP award. Report coverage, log loss, Brier, reliability bins, accuracy and paired week-block deltas, with no deployment verdict from reused dates. Read-only SQLite, no artifacts in production. No post-run feature/parameter changes.

## Tasks

- T1 | S1 | Read-only MVP evaluator and focused tests | `cc63997`; 50 focused and adjacent tests passed
- T2 | S1 | Reproduce on isolated snapshot and give verdict with report | complete; report committed in this slice

## Log

- L1: hagamos la prueba al respecto, despues entregame un veredicto de los resultados, consideralo como mvp
- L2: Seven focused tests went RED on unimplemented entry points, then passed. Parent ran 50 focused and adjacent tests using a disposable database; all passed.
- L3: Two isolated runs produced identical JSON and left the source bytes unchanged. 1,151 train/263 matched evaluation games. Loss: player L1 0.64934, team L1 0.65520, team L2 0.65960, legacy 0.63656. The paired incremental interval includes zero. Non-promotion verdict in `docs/nba-team-player-mvp.md`.
- L4: Native assessment of `fdf8618..cc63997` returned medium, review not due. No existing shared code changed. Review the MVP code as its own 331-line slice; this report/spec is separate from the accumulated branch.
