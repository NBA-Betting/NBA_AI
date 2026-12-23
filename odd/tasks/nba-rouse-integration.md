# Kevin Rouse predictor integration

Add a selectable Rouse adaptation while preserving the current deployed default. Development data preparation and parity checks use isolated snapshots.

## Specs

- S1: “agreguemos el modelo de Kevin Rouse a nuestro stask como alternativa”
- S2: “agregalo en las opciones de config y el resto de elementos”
- S3: “actualiza los datos de acuerdo a lo necesario”
- S4: Selected “Adaptar y reentrenar el método de Rouse (recomendado)”: “Portar sus variables y regresión L1, reconstruir los datos históricos que falten y entrenar con nuestros datos. Verificar el port contra las predicciones que publicó antes de habilitarlo.”
- S5: “vamos” after “reentrenaría **Rouse adaptado** con las variables verificadas y excluiría las que no podamos reproducir. Lo compararía contra nuestro modelo en los mismos partidos antes de habilitarlo en Config y Forecast.”

Technical scope: Upstream reference revision `f429b5e8b22d33162721a92d6e1280ed2baee6bf`; compare selected 22-feature model on upstream reference evidence, then identify project-side data transformations and record divergences honestly. Upstream code/analysis license is MIT; third-party source datasets are explicitly excluded. Do not redistribute the upstream datasets or load upstream serialized code/model artifacts. No secret reads, production data mutation, production activation, publishing or default change. Do not silently equate missing roster, starters, absence flags, shot attempts or possessions with zero. Historical and upcoming inference share the same feature/cutoff definitions. State regular-season coverage limits and avoid hidden fallback. Optional entry must not affect models not selecting it.

Reduced project profile fixed before fitting (Rouse Adapted, not the published 22-input model): retain `win_pct_diff`, `efg_diff`, `opp_efg_diff`, `ft_rate_diff`, `rest_days_diff`, `back_to_back_diff`, `games_last7_diff`, `top5_share_diff`, `top7_share_diff`, `rotation_size_diff`, `minute_continuity_diff`, `starter_continuity_diff`, `rotation_volatility_diff`, `scoring_concentration_diff`, and `weighted_participation_diff`, in upstream relative order. Exclude possession/net rating, shooting-foul turnover/opportunity/PPA/usage measures, rebound chances, and reason-coded absence. Starter labels have sampled ID parity across 3,170 sides; unknown rows remain unknown. Participation reflects recorded historical rows only. Require both teams' first ten released current-season games, strict earlier-Eastern-date and 8h release at common T−60; shared history for historical/train and scheduled/inference. Never use target-game lineup, stats or availability. Freeze L1 C=.1 (median imputer fit on train only if needed, standardization, liblinear, seed 78) and train on 2025–26; use already-seen 2026–27 only for exploratory comparison against reconstructed historical formula and prior team+player MVP on common rows. Before enablement, report coverage, probability metrics and uncertainty, not production promotion. Model bundle is numeric, versioned JSON; no downloaded model objects.

## Tasks

- T1 | S3–S5 | Audit, reconstruct and verify data and reference parity | complete for the reduced profile; full source parity was not available
- T2 | S1,S3–S5 | Train and score optional Rouse artifact with comparable inputs | `bce3a77`, `2ebc8cd`, `b9bf9a6`; run verified
- T3a | S1–S2,S5 | Wire experimental predictor, optional training job and Forecast runtime | `285e37b`; risk 3, isolated checks passed
- T3b | S1–S2,S5 | Expose experimental option in Config readiness, training and draft workflow | isolated checks passed; separate Config commit, risk 3
- T4 | S1–S5 | Verify end to end on isolated data, document result and outstanding operational prerequisites | functional checks complete; independent/native review pending

## Log

- L1: agreguemos el modelo de Kevin Rouse a nuestro stask como alternativa y agregalo en las opciones de config y el resto de elementos, actualiza los datos de acuerdo a lo necesario
- L2: Selected “Adaptar y reentrenar el método de Rouse (recomendado)”.
- L3: Isolated snapshot contains stored play-by-play and finalized boxes for 1,230/1,230 2025–26 and 355/355 partial 2026–27 regular-season finals. Table presence does not prove event semantics or full participant/starter coverage; inspect before adapting.
- L4: Pure upstream builder matched 22 features × 1,075 reference games within 4.99e-9; independent refit probabilities matched within 5e-11. 12 focused tests passed. Status archive confirmed starters across 3,170 local sides but not all historical absence reasons. A fixed 24-game pilot reconstructed shooting counts well (45/48 exact) and team shooting points (46/48); rebound opportunities and estimated possessions matched 0/48 exactly. Full-profile data parity is not established.
- L5: vamos
- L6: 58 focused/adjacent tests passed. Isolated fit used 1,055 prior games; evaluation used the same 174 games for all models (49.0% standalone coverage). Loss: historical 0.64535, Rouse Adapted 0.67783, previous MVP 0.68444. No improvement vs historical reference; no case for promotion. Optional experimental integration only; do not change default or auto-selection. Report `docs/nba-rouse-adapted.md`. Work units use separate pinned commits, each with its own tests and review assessment.
- L7: Fixed float accumulation order (`7b6eac8`) after last-bit drift; 45 tests passed and distinct Python hash seeds yielded identical evaluation/model bytes. Qualify the original data audit separately from the 15-feature model result.
- L8: Integration workers exhausted their quota; Config partial edits were preserved and the parent implemented and verified bounded slices. Work-tree tree/Config legacy behavior matched the previous commit on both stdout/stderr and exit code in the differential check (after fixing the scratch database path); the 154-test suite passed with two skips, isolated route tests passed, and the existing Config browser workflow passed with temporary Playwright tooling. Skips: symbolic-link privilege unavailable, Phase5 L1 artifact missing. The real private trainer staged a numeric model, scored 16/16 future fixtures from the projection, and the actual Config draft child generated 53 probability-only rows; the disposable projection stayed byte-identical and nothing was activated or published. Keep runtime and Config as separate review slices.
