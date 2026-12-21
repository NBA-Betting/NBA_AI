# NBA Predictor 2.0 — feature-family ablation study
Reuse the frozen pilot cohort and the same conservative Eastern replay policy.
Baseline `6a88346`; the already-inspected evaluation period is exploratory, not a new holdout.

## Specs
- S1 «vamos con las pruebas» «6.1 Estadísticas de equipo» «No mezclar métricas calculadas con denominadores distintos sin documentarlo.»
- S2 «Temporada a la fecha (season-to-date).» «Últimos 5 partidos.» «Últimos 10 partidos.» «Promedio móvil ponderado exponencialmente (EWMA).» «Se recomienda conservar tanto los valores individuales como sus diferencias.»
- S3 «6.4 Localía, descanso y calendario» «travel_distance`, si existe una fuente confiable» «timezone_change`, si existe información consistente»
- S4 «Modelo solo con variables de equipo.» «Modelo con equipo + jugadores.» «Modelo con equipo + jugadores + lesiones.» «Si el dato de lesiones tiene baja cobertura o timestamps poco confiables, es preferible excluirlo antes que introducir ruido o fuga de información.»
- S5 «y despues hagamos las comparaciones suficientes»

## Tasks
- T1 | S1–S4 | Audit historical availability and freeze reproducible comparisons | complete, protocol frozen before corresponding scores
- T2 | S1–S3 | Implement and verify audited team windows and matchup features | `e09e0d5`, 19 tests
- T3 | S4 | Implement historical rotation proxies and strict injury coverage audit | `ac140a4`, 2 tests; injury model gated off
- T4 | S1–S5 | Run matched temporal ablations and write the report | `e11c9bb`; local technical report checked; independent verification passed

## Locked comparison plan
- Use 2025-26 regular season for fitting and the same partial 2026-27 for exploratory feature development. Do not claim a fresh test or promote a model. Preserve raw Elo and reconstructed legacy score comparators; same pregame release rule as v1. Fix standard scaling and logistic C=0.5, no changes after seeing the scores.
- First compare Elo-only vs Elo+score-form vs Elo+rest vs both, on the original common cohort. Then compare, on a separate shared advanced cohort, the same basic logistic, basic+calendar, and each of the four team windows with basic+calendar. On the same advanced cohort also isolate three fixed L10 groups versus basic+calendar: ratings/pace (ORtg, DRtg, Pace; net is redundant here), shooting (eFG, TS, opponent eFG), and possession factors (TOV, ORB, DRB, FTr). Add historical rotation features to the fixed full team last-10 variant, not the winning window retrospectively. Quantify paired log loss/intervals and Brier, sample sizes, calibration bins and coverage; describe sample exclusions. No tuning and no treating overlapping intervals as superiority.
- Calendar tests use nominal home/away, days since prior released game, back-to-back, recent games and away streak. Do not invent venues/time zones. Full current-season mean, rolling 5/10 and EWMA (fixed alpha 0.25) need documented warm-up. Use one possession estimator and an explicit player-credited rebounding convention when required. Keep home, away and differences traceable.
- Top rotation means players with most historical minutes in the released games; no season-end MVP awards, hindsight minutes, or implied current availability. Audit official injury publication AND fetched timestamps at cutoff for both teams, distinguish uncertain/missing from available, and do not claim an injury model if historical availability/roster evidence is inadequate. Gate: at least 80% audited two-team coverage in fitting and evaluation and verified as-of roster; any shortcut must remain an explicitly unmodeled limitation.

## Worker integration contract
- T2: `src/predictions/team_ablation_inputs.py` exports `load_team_metrics(connection, seasons)` returning a `dict[(game_id, team_abbreviation), tuple[float, ...]]` of validated paired boxes, `METRIC_NAMES`, `WINDOWS = ('season','l5','l10','ewma')`, and `team_windows(history, team, season, metrics)` returning `dict[str, tuple[float,...]] | None`. `history` is the ascending list of released `temporal_pilot.Game` objects for that team only. Each window has all `METRIC_NAMES` in its stable order; keep the same cross-window cohort. Use at least 5 valid boxes in the target season; l10 can use up to 10 released games, l5 uses 5, and season/EWMA use only target season. Compute all 11 metrics when physically supported and document estimator/proxies. For modeling caller can use differentials by paired vector subtraction; underlying home and away are retained.
- T3: `src/predictions/rotation_ablation_inputs.py` exports `load_player_boxes(connection, seasons)`, `rotation_vector(history, team, player_boxes)` returning a stable exhausted-free `tuple[float, ...] | None`, `ROTATION_NAMES`, and `injury_coverage(connection, games, cutoffs)` returning JSON-ready counts by season of total pivot games, both teams cutoff-covered, one team, or neither. `games` is the validated active study games list, `cutoffs` is `{game_id: timezone-aware datetime}` anchored to earliest T−60 on each Eastern date; `history` contains only that team's previously released `Game`s. Historical rotation proxies must not use a current/target-game roster or claim a true usage rate/BPM. Official injury report presence after cutoff never counts. Do not model injuries without the locked gate.

## Log
- L1

vamos con las pruebas, tambien tengo la idea de que si por ejemplos los mvp, estudiemos estas variables: 6.1 Estadísticas de equipo
Se propone incluir, cuando estén disponibles y sean consistentes:
---
Variable                            Interpretación
---
Offensive Rating (ORtg)             Puntos anotados por 100 posesiones
Defensive Rating (DRtg)             Puntos recibidos por 100 posesiones
Net Rating                          Diferencia entre ORtg y DRtg
Pace                                Posesiones estimadas por partido
eFG%                                Porcentaje efectivo de tiros de
campo
TS%                                 Porcentaje verdadero de tiro
TOV%                                Porcentaje de pérdidas
ORB%                                Porcentaje de rebotes ofensivos
DRB%                                Porcentaje de rebotes defensivos
FTr                                 Relación de tiros libres respecto
de intentos de campo, según
definición de la fuente
Opponent eFG%                       Efectividad de tiro permitida al
rival
Fórmula conceptual:
[ NetRating = ORtg - DRtg ]
Las definiciones exactas deben alinearse con la fuente elegida. No
mezclar métricas calculadas con denominadores distintos sin
documentarlo.
6.2 Ventanas temporales
Para cada estadística importante se recomienda calcular:
Temporada a la fecha (season-to-date).
Últimos 5 partidos.
Últimos 10 partidos.
Promedio móvil ponderado exponencialmente (EWMA).
Las ventanas cortas reflejan forma reciente; las más largas reducen
sensibilidad a rachas pequeñas.
Fórmula de media móvil:
[ RollingMean_{t,n} =
`\frac{1}{n}`{=tex}`\sum`{=tex}{i=1}^{n}x{t-i} ]
Fórmula EWMA:
[ EWMA_t = `\alpha `{=tex}x_{t-1} + (1-`\alpha`{=tex})EWMA_{t-1} ]
Donde (0 < `\alpha `{=tex}`\leq 1`{=tex}), y (x_{t-1}) corresponde al
último dato disponible antes del partido.
6.3 Diferenciales local-visitante
Crear variables comparativas:
[ FeatureDiff = Feature_{home} - Feature_{away} ]
Ejemplos:
`net_rating_diff_l5`
`net_rating_diff_l10`
`ortg_diff_season`
`drtg_diff_l10`
`pace_diff_l10`
`efg_diff_l10`
`elo_diff`
Se recomienda conservar tanto los valores individuales como sus
diferencias. El modelo puede aprender efectos distintos según el nivel
absoluto y la brecha entre equipos.
6.4 Localía, descanso y calendario
Variables propuestas:
`is_home`
`rest_days`
`rest_days_diff`
`is_back_to_back`
`games_last_7_days`
`consecutive_road_games`
`travel_distance`, si existe una fuente confiable
`timezone_change`, si existe información consistente
No asumir que la ventaja de localía es constante: puede variar por
temporada y por equipo. El modelo debe aprenderla y su efecto debe
evaluarse en validación temporal.
---
7. Incorporación de jugadores y lesiones
Esta fase busca representar la calidad de la rotación realmente
disponible, no solo el rendimiento histórico agregado del equipo.
7.1 Variables individuales
Para cada jugador, según cobertura y calidad de los datos:
Minutos por partido y minutos recientes.
Usage Rate.
Puntos, rebotes y asistencias.
Eficiencia de tiro.
Pérdidas.
Métricas de impacto disponibles, por ejemplo BPM.
Participación reciente en la rotación.
7.2 Impacto de ausencias
No se recomienda sumar simplemente los puntos de los jugadores ausentes.
Esa aproximación ignora eficiencia, minutos, reemplazos y redistribución
de roles.
Una aproximación inicial es ponderar el impacto del jugador por sus
minutos esperados y su contribución sobre el reemplazo:
[ AbsenceImpact = `\sum`{=tex}_{p `\in `{=tex}unavailable}
ExpectedMinutes_p `\times `{=tex}(Impact_p - ReplacementImpact_p) ]
La fórmula es conceptual: las unidades de `Impact` deben definirse y
normalizarse antes de implementarla. El impacto puede estimarse mediante
métricas avanzadas, modelos propios o aproximaciones validadas.
Variables agregadas por equipo:
`unavailable_expected_minutes`
`questionable_expected_minutes`
`rotation_impact_available`
`top_players_availability`
`expected_rotation_strength`
`availability_uncertainty`
7.3 Flujo de actualización de lesiones
``` mermaid
flowchart TD
    A[Obtener Injury Report] --> B[Guardar snapshot con timestamp]
    B --> C[Normalizar jugador y equipo]
    C --> D[Relacionar con partido]
    D --> E[Determinar estado conocido al cutoff]
    E --> F[Estimar minutos esperados]
    F --> G[Calcular impacto de disponibilidad]
    G --> H[Incorporar features al dataset]
    H --> I[Comparar modelo con y sin lesiones]
```
7.4 Evaluación de valor incremental
Se deben comparar, en exactamente los mismos períodos de prueba:
Modelo solo con variables de equipo.
Modelo con equipo + jugadores.
Modelo con equipo + jugadores + lesiones.
La incorporación se mantiene solo si mejora de forma consistente las
métricas fuera de muestra y la calibración. Si el dato de lesiones tiene
baja cobertura o timestamps poco confiables, es preferible excluirlo
antes que introducir ruido o fuga de información.
 y despues hagamos las comparaciones suficientes

- L2 Snapshot inventory before scores: 1,230 completed training regular-season games and 355 evaluation regular-season games through 2026-12-10 ET, no new holdout. Each game has at least one TeamBox and PlayerBox row; completeness needed by individual features remains to be tested. There are 1,758 injury report submissions and 8,828 history rows; raw presence is not cutoff coverage. DARKO DPM and Databallr metrics tables are empty in this copy.
- L3 The first run found only 82/33 valid team-metric box pairs. Diagnosed 8,161 PlayerBox rows with NULL minutes and explicitly zero events (did not play), not observed play with missing minutes. Tightened the rule with two-side total-minute reconciliation, including overtime. Rejected one inconsistent evaluation box pair. No comparison was inferred from the discarded one-game overlap.
- L4 Final frozen run: 355 common evaluation games for basic/form/rest and 275 for advanced team/rotation; team season-to-date log loss 0.65211 versus 0.68429 calendar and 0.63664 reconstructed legacy on the same 275. Rotation L10 increment +0.00329, no gain shown. Both teams had eligible official reports for 0/1,230 fitting games and 132/355 evaluation games; no injury model fit. Report in `docs/predictor-v2-feature-ablations.md`.
- L5 RED on missing shared replay/evaluator and then on DNP fixture; GREEN 43 adjacent and study tests. Prior pilot output, stderr and exit status were checked against baseline and final JSON stayed identical. Report figures reproduced from generated JSON. Named native risk item 3: shared temporal helpers changed. Exact native inspection returned step 1 execute `fresh_target_ready` with partial horizon; no START while reviewer routing remains unavailable. Independent checks passed against exact `e11c9bb`: 27 targeted tests, three independent probes, and the complete reconciled JSON reproduced on the isolated copy. The separately reviewed report matched the results and non-promotion decision; native review remains pending.
