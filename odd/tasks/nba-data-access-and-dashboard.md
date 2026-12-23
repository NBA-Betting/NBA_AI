# NBA data access and dashboard visibility

Root-cause fixes so finished games show home/away data and newly published models
always appear in the dashboard, with E2E coverage.

## Specs
- S1: "ayudame a solucionar que los nuevos modelos simpre aparezcan en el dashboard una vez publicadas sus predicciones" — any predictor with published pre-tip-off predictions (including probability-only, e.g. Rouse) appears in /dashboard.
- S2: "no me esta mostrando la informacion una vez concluido el partido acerca de home y away y tampoco cuando hago clic para ver el detalle de un partido" — finished games show scores, players and play-by-play in the list and the detail modal.
- S3: "agregalo dentro de la funcion de actualizado para que sea considerada esta informacion" — the data update catches up past games stuck at status 1/2.
- S4: "soluciona el tema de raiz" / "resolvamos los problemas de raiz" — root cause: NBA (Akamai) rejects the outdated browser identities in config.yaml (Chrome 87 / Firefox 72 / Chrome 58) and nba_api's default stats headers: cdn.nba.com returns 403 HTML, stats.nba.com hangs. A modern Firefox UA with nba.com Referer/Origin returns 200 on every endpoint. All NBA requests must use the configured modern headers.
- S5: "hagamos las pruebas e2e necesarios" — browser E2E for dashboard (probability-only model visible) and home page/detail modal of a finished game.

## Tasks
- T1 S1 dashboard probability-only predictors — worker + verify — done (uncommitted)
- T2 S3 stale status catch-up step in update_database — worker — done (uncommitted)
- T3 S4 modern NBA headers in config.yaml + pass headers to nba_api stats endpoints + clear 403 diagnostics + opt-in live smoke test — inline
- T4 S5 Playwright E2E (dashboard, home list, detail modal) — inline
- T5 S2,S3 real data update to backfill stale games, verify UI — inline, needs DB backup
- T6 commit work units

## Log
- L1 (user): "ayudame a solucionar que los nuevos modelos simpre aparezcan en el dashboard una vez publicadas sus predicciones, otro tema que necesito que soluciones es que no me esta mostrando la informacion una vez concluido el partido acerca de home y away y tampoco cuando hago clic para ver el detalle de un partido, soluciona el tema de raiz"
- L2 (user): "agregalo dentro de la funcion de actualizado para que sea considerada esta informacion"
- L3 (user): "resolvamos los problemas de raiz y hagamos las pruebas e2e necesarios"; on data source: "existira una fuente publica que no tenga restricciones, igual investiga en github si disponemos de alguna fuente alternativa"; on E2E: "tengo instalado el venv, si necesitas activalo"
- L4 (evidence): nba_api PR #716 (2026-10-22): cdn.nba.com 403s old Chrome UA; Firefox >=150 + Referer passes. Local probe: config pbp_live_headers 403 -> UA-only change 200; stats/schedule old headers ReadTimeout -> FF158 + www.nba.com Referer/Origin 200. ESPN public API also reachable (fallback not needed).
