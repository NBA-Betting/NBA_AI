# Architecture

NBA AI predicts NBA game spreads and winners. Unlike the earlier [NBA Betting](https://github.com/NBA-Betting/NBA_Betting/tree/main) project, which relied on extensive data collection and hand-built features, this project builds models that learn from play-by-play data and box scores, keeping manual feature engineering to a minimum.

![Project flowchart: data collection feeds the SQLite database, prediction engines read it, and the web app displays predictions and results](images/project_flowchart.png)

## Layers

- **Data collection** (`src/database_updater/`): game schedules, box scores, play-by-play, game states, injury reports and betting lines from the NBA API, ESPN and Covers, stored in SQLite.
- **Prediction engines** (`src/predictions/`, `src/pipeline/`, `src/forecast_*`): pre-game spread and win-probability predictions, using only data available before tip-off.
- **Web app** (`src/web_app/`, `start_app.py`): games with predictions next to Vegas lines and results, a results dashboard, and the Config page that runs updates, training and publication.

## Prediction engines in detail

| Engine | Approach | Output |
|---|---|---|
| Baseline | Formula on team points per game and opponent points per game | Scores, spread, win % |
| Linear | Ridge regression on 43 rolling features from prior game states | Scores, spread, win % |
| Tree | XGBoost on the same 43 features, hyperparameters tuned with Optuna | Scores, spread, win % |
| MLP | PyTorch network (256→128→64) with batch normalization and Huber loss | Scores, spread, win % |
| Rouse | Rouse Adapted logistic model over verified historical inputs ([details](nba-rouse-adapted.md)) | Win % only |
| Ensemble | Equal-weight average of Phase5, Phase3, Linear, Tree and MLP, whichever have predictions (at least two). Spreads are averaged; win probabilities are averaged in log-odds. Rouse is never included. | Spread, win % |
| Phase5 | Four-level hierarchy: player ability (Kalman filter), player synergy (GATv2), team effects, game matchup | Spread, win % |
| Phase3 | Roster-conditioned temporal transformer over each team's season history | Spread, win % |

Phase5 and Phase3 are not shipped with the repository; see [Config and training](config-and-training.md#phase5-and-phase3).

## Guiding principles

![Guiding principles diagram](images/guiding_principles.png)

- **Time series data inclusive:** use the order and timing of events within games and across seasons.
- **Minimal data collection:** collect only the data with the most impact, to save time and resources.
- **Wider applicability:** aim at outcomes beyond standard point spreads and over/unders.
- **Advanced modeling system:** build a system that is a learning tool and possibly novel compared with odds setters' methods.
- **Minimal human decisions:** reduce reliance on human judgment and its errors.

## Evaluation

Models are scored against Vegas on the same games: spread MAE compared with the closing line's, and win-probability Brier score compared with the no-vig closing moneyline. Against-the-spread results are shown with a 95% range. The dashboard shows each model's live record (predictions saved before tip-off) and a 2025-26 backtest that replays the season through each model's live code with pre-game information only.

Regenerate the performance chart with `python scripts/generate_readme_chart.py`.
