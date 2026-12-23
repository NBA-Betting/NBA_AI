# NBA data access and dashboard visibility

Root-cause fixes so finished games show home/away data and newly published models
always appear in the dashboard, with E2E coverage.

## Specs
- S1: "ayudame a solucionar que los nuevos modelos simpre aparezcan en el dashboard una vez publicadas sus predicciones" — any predictor with published pre-tip-off predictions (including probability-only, e.g. Rouse) appears in /dashboard.
- S2: "no me esta mostrando la informacion una vez concluido el partido acerca de home y away y tampoco cuando hago clic para ver el detalle de un partido" — finished games show scores, players and play-by-play in the list and the detail modal.
- S3: "agregalo dentro de la funcion de actualizado para que sea considerada esta informacion" — the data update catches up past games stuck at status 1/2.
- S4: "soluciona el tema de raiz" / "resolvamos los problemas de raiz" — root cause: NBA (Akamai) rejects the outdated browser identities in config.yaml (Chrome 87 / Firefox 72 / Chrome 58) and nba_api's default stats headers: cdn.nba.com returns 403 HTML, stats.nba.com hangs. A modern Firefox UA with nba.com Referer/Origin returns 200 on every endpoint. All NBA requests must use the configured modern headers.
- S6: user chose "Mostrar solo el marcador final" for NBA Cup Final — collect PbP_Logs + GameStates for season_type 'NBA Cup Final' so the list/modal show score, players and PBP; it must never feed features, priors, training, caches, PBP enrichment or the dashboard. Boxscores (TeamBox/PlayerBox) stay Regular/Post only.
- S5: "hagamos las pruebas e2e necesarios" — browser E2E for dashboard (probability-only model visible) and home page/detail modal of a finished game.

- S7: "habilita todos los modelos por defecto: baseline, linear, tree, mlp y rouse ya que no esta disponible" + "por defecto el check para todos los modelos, pero el usuario puede elegir que modelos permite entrenar o no" — in /config all 5 model checkboxes start checked, select-all includes Rouse, each can be unchecked. MLP: torch CPU installed in venv.
- S8: Rouse: "tenemos que incorporarlo y que tengamos un proceso background que se ejecute y despues podamos publicarlo dentro de games y dahboard" + "debemos asegurarnos que este disponible para pmostrar" — train in the existing background job, publish, and show it in games and dashboard.
- S9: games page: "Selector de modelo global" — a model dropdown (default Tree) drives list and modal; probability-only models show win % only.
- S10: "Sí, en cada actualización diaria" — once published, the daily pre-game generation includes the latest published Rouse model; without one it is skipped with a warning.

## Tasks
- T1 S1 dashboard probability-only predictors — worker + verify — done, 326c7f6
- T2 S3 stale status catch-up step in update_database — worker — done, f548674
- T3 S4 modern NBA headers in config.yaml + pass headers to nba_api stats endpoints + clear 403 diagnostics + opt-in live smoke test — inline — done, f548674
- T4 S5 Playwright E2E (dashboard, home list, detail modal) — inline — done, 8a9ff09
- T5 S2,S3 real data update to backfill stale games, verify UI — inline — done (data only; backup /tmp/NBA_AI_starter.backup-pre-backfill.sqlite)
- T7 S6 collect NBA Cup Final PBP/GameStates for display only; close stats leaks (parse_pbp_stats_v2 get_all_game_ids/get_season_game_ids, dashboard LIVE_GAMES_SQL) — worker — done, b5a8839
- T8 S7 /config all models checked by default, select-all includes Rouse — inline — done, 3465207
- T9 S9 games page global predictor selector — worker — done, afef55e
- T10 S10 daily generation includes latest published Rouse — worker — done, e7575b8
- T11 S8 train + publish Rouse with the real background job, verify games + dashboard — inline — done (data/ops only)
- T6 commit work units — done: 326c7f6, f548674, 8a9ff09, b5a8839 (~890 authored lines; publish as 2 PRs if reviewers want ~400-line slices: dashboard+E2E, data access+Cup)

## Log
- L1 (user): "ayudame a solucionar que los nuevos modelos simpre aparezcan en el dashboard una vez publicadas sus predicciones, otro tema que necesito que soluciones es que no me esta mostrando la informacion una vez concluido el partido acerca de home y away y tampoco cuando hago clic para ver el detalle de un partido, soluciona el tema de raiz"
- L2 (user): "agregalo dentro de la funcion de actualizado para que sea considerada esta informacion"
- L3 (user): "resolvamos los problemas de raiz y hagamos las pruebas e2e necesarios"; on data source: "existira una fuente publica que no tenga restricciones, igual investiga en github si disponemos de alguna fuente alternativa"; on E2E: "tengo instalado el venv, si necesitas activalo"
- L4 (evidence): nba_api PR #716 (2026-10-22): cdn.nba.com 403s old Chrome UA; Firefox >=150 + Referer passes. Local probe: config pbp_live_headers 403 -> UA-only change 200; stats/schedule old headers ReadTimeout -> FF158 + www.nba.com Referer/Origin 200. ESPN public API also reachable (fallback not needed).
- L5 (evidence): first real update (job-4) caught up all 83 stale games (stale=0) and collected PBP/GameStates for 95/96 finals; boxscores failed on a transient stats.nba.com DNS outage (re-running boxscore stage). Real browser check on MIN-PHX 0022600415: list Final 113-119, modal result/players/50 PBP rows, no JS errors.
- L6 (user, on NBA Cup Final 0062600001 never collected by design): chose "Mostrar solo el marcador final" — collect PBP/GameStates for NBA Cup Final for display, but exclude it from features/training.
- L7 (evidence): boxscore re-run collected 82/82 missing; current season Regular/Post finals missing boxscore=0, final state=0.
- L8 (evidence, audit): collection selectors filter Regular/Post at database_update_manager.py:565-568 (pbp), :1166-1171 (game states), boxscores :1094-1129/:1227. Stats leaks if Cup rows exist: scripts/parse_pbp_stats_v2.py:163-188 (feeds PBPPlayerGameStatsV2 -> phase5 cache), dashboard LIVE_GAMES_SQL; PlayerBox-based leaks (rotation_ablation_inputs, collect_darko_dpm, export_starter_db) avoided by not widening boxscores. prior_states/features/l1/phase3/team_features/roster/rouse_snapshot/transformer filter already.
- L9 (evidence): Cup Final 0062600001 loaded via real PBP/GameStates stages: 577 plays, final 94-84, game_data_finalized=1, boxscore_data_finalized=0, 0 PBPPlayerGameStatsV2 rows. Real browser: list Final 94-84, modal BOS by 10, players both teams, 50 PBP rows, no JS errors.
- L10 (user): "habilita todos los modelos por defecto: baseline, linear, tree, mlp y rouse ya que no esta disponible"; answers: "por defecto el check para todos los modelos, pero el usuario puede elegir que modelos permite entrenar o no"; MLP "Sí, torch CPU"; Rouse "tenemos que incorporarlo y que tengamos un proceso background que se ejecute y despues podamos publicarlo dentro de games y dahboard"; games "Selector de modelo global"; daily "Sí, en cada actualización diaria"; readiness "debemos asegurarnos que este disponible para pmostrar".
- L11 (evidence): torch 2.16.0+cpu installed; MLP loads; fast suite 751 passed, 2 failed (optuna missing, train_legacy_models_cli). Rouse readiness on real DB: ready=True n_train=1055 n_val=256. Explorer: /config checkboxes have no `checked` (forecast_workflow.html:41), select-all excludes rouse (config.js:347-351,555); publication = Predictions rows 'Rouse' via drafts._publish (drafts.py:122-160); daily orchestrator includes Rouse only when selected/published job (orchestrator.py:497-530); games page uses single app.config PREDICTOR (app.py:66,181,196,214).
- L12 (evidence): Rouse trained/activated/generated through the running app's background worker (start_app.py PID 106887 owns .forecast_jobs): train_rouse fb942fd2…, activate c720110c…, generate beca33ab…; 53 Rouse predictions 2026-12-24..30. New-code browser check: games selector lists Baseline, Ensemble, Linear, MLP, Phase3, Phase5, Rouse, Tree; Rouse row 'ATL 56%', spread '-', modal 56%, URL keeps predictor, no JS errors. Daily run_pre_game with new code: Available predictors [Baseline, Linear, Tree, MLP, Ensemble, Rouse], status success, 15 upcoming predictions each for Baseline/Linear/Tree/MLP/Ensemble. Dashboard lists Rouse once its predicted games finish (graded only). Running app must be restarted to load afef55e/e7575b8.
- L13 (user): "en la opcion config tambien debes habilitar en la funcionalidad Train and validate el modelo tree" — Tree trainer (train_xgboost) was disabled: 'Training dependency is missing: optuna'. Installed optuna 5.1.0 in venv (requirements.txt already lists it as a training-only extra); catalog now baseline/linear/tree/mlp/rouse all available. Activating a real Rouse bundle exposed a test isolation bug (tests read the real .forecast_jobs); fixed with an autouse conftest fixture. Fast suite: 764 passed, 0 failed.
