<img src='docs/images/nba_ai_header_15x6.png' alt='NBA AI'/>

# NBA AI

## Table of Contents
* [Project Overview](#project-overview)
    * [Architecture](#architecture)
    * [Guiding Principles](#guiding-principles)
* [Web App & Dashboard](#web-app--dashboard)
* [Prediction Engines](#prediction-engines)
* [Quick Start](#quick-start)

## Project Overview

#### Using AI to predict the outcomes of NBA games.

This project predicts NBA game spreads and winners using a combination of deep learning models and traditional ML. Unlike my previous project, [NBA Betting](https://github.com/NBA-Betting/NBA_Betting/tree/main), which focused on extensive data collection and feature engineering, this project focuses on building advanced prediction models that learn directly from play-by-play data and box scores — minimizing manual feature engineering in favor of letting the models find the signal.

The system runs a fully automated daily pipeline that collects game data, updates player ability models, and generates pre-game predictions for all upcoming games using multiple prediction engines. A Flask web app displays predictions alongside Vegas lines, with a dashboard for tracking model performance over time.

### Architecture

The system has three main layers:

* **Data Collection** — Automatically collects game data, box scores, play-by-play, injury reports, and betting lines from the NBA API, ESPN and Covers into a SQLite database.

* **Prediction Models** — Multiple prediction engines analyze the data and generate pre-game spread and winner predictions. Includes custom deep learning models, traditional ML models, and an ensemble.

* **Web App & Dashboard** — Displays games with predictions alongside Vegas lines and actual results. A dashboard tracks each model's performance over time.

![Project Flowchart](docs/images/project_flowchart.png)

### Guiding Principles

![Project Guiding Principles](docs/images/guiding_principles.png)

- **Time Series Data Inclusive:** Incorporating the sequential nature of events in games and across seasons, recognizing the significance of order and timing in the NBA.
- **Minimal Data Collection:** Streamlining data sourcing to the essentials, aiming for maximum impact with minimal data, thereby reducing time and resource investment.
- **Wider Applicability:** Extending the scope to cover more comprehensive outcomes, moving beyond standard predictions like point spreads or over/unders.
- **Advanced Modeling System:** Developing a system that is not only a learning tool but also potentially novel compared to the methods used by odds setters.
- **Minimal Human Decisions:** Reducing the reliance on human decision-making to minimize errors and the limitations of individual expertise.

## Web App & Dashboard

![Web App Home Page](docs/images/web_app_homepage.png)
![Web App Game Details](docs/images/web_app_game_details.png)
![Web App Dashboard](docs/images/web_app_dashboard.png)

The games page has a model dropdown (default Tree). It lists only models with published predictions, applies to the games list and the detail modal, and stays in the URL as `?date=…&predictor=…`. Probability-only models such as Rouse show win % only.

## Prediction Engines

The system runs multiple prediction engines, each taking a different approach to predicting game spreads and winners. All engines generate pre-game predictions that are evaluated against Vegas closing lines.

### Deep Learning Models

- **Phase 5 (Hierarchical)**: A 4-level neural architecture that models basketball from the ground up — individual player abilities (L1, Kalman filter), player synergy (L2, GATv2), team effects (L3), and game-level matchup prediction (L4). ~1.4M parameters, trained on play-by-play and box score data.

- **Phase 3 (Transformer)**: A roster-conditioned temporal transformer that processes each team's full season history with player-level attention. ~25M parameters, captures game-to-game dynamics and roster interactions.

### Traditional ML Models

- **Baseline**: Formula-based predictor using team PPG and opponent PPG averages.
- **Linear**: Ridge Regression on 43 rolling features from prior game states.
- **Tree**: XGBoost on the same features, with Optuna-tuned hyperparameters.
- **MLP**: PyTorch neural network (256→128→64) with batch normalization and Huber loss.

### Ensemble

- **Ensemble**: Equal-weight combination of Phase5, Phase3, Linear, Tree, and MLP (whichever have predictions, at least two). Averages spreads arithmetically and win probabilities in log-odds space.

### Performance

Models are scored on accuracy against Vegas on the same games: spread MAE compared with the closing line's, and win-probability Brier score compared with the no-vig closing moneyline. No model beats the closing line, so the useful question is how close each gets. Against-the-spread results are shown with a 95% range; no model is reliably above 50%. The dashboard shows each model's live record (predictions made before tip-off) and a 2025-26 backtest that replays the season through each model's live code with pre-game information only.

<!-- Regenerate with: python scripts/generate_readme_chart.py -->
<!-- ![Prediction Engine Performance Metrics](docs/images/predictor_performance.png) -->

## Quick Start

### Requirements

- Python 3.11+
- PyTorch (needed for MLP, Phase5 and Phase3; optional otherwise)
- ~3GB disk space (starter database expands to ~2GB; the full training database needs ~30GB)

### 1. Install

```bash
git clone https://github.com/NBA-Betting/NBA_AI.git
cd NBA_AI

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
```

### 2. Download the Starter Database

Download `NBA_AI_starter.sqlite.gz` from [GitHub Releases](https://github.com/NBA-Betting/NBA_AI/releases) into the project root, then extract it:

```bash
python -c "import gzip, shutil; shutil.copyfileobj(gzip.open('NBA_AI_starter.sqlite.gz','rb'), open('data/NBA_AI_starter.sqlite','wb'))"
```

The starter database contains the current and previous seasons' games, box scores, play-by-play, betting lines, injury reports, and predictions from all models. The `.env` file is already configured to use it.

To train Phase5 or Phase3, download `NBA_AI_full.sqlite.gz` from the same release instead (~1.6GB; ~28GB extracted). It holds every season since 1999-2000 plus the training-only tables. Extract it and set `DATABASE_PATH=data/NBA_AI_full.sqlite` in `.env`:

```bash
python -c "import gzip, shutil; shutil.copyfileobj(gzip.open('NBA_AI_full.sqlite.gz','rb'), open('data/NBA_AI_full.sqlite','wb'))"
```

### 3. Run the Web App

```bash
python start_app.py
# If port 5000 is already in use (for example, by macOS AirPlay Receiver):
python start_app.py --port 5001
```

Visit `http://localhost:5000` to view games and predictions. The dashboard is at `/dashboard`.

### Config

Open **Config** at `/config` to manage three workflows:

- **Update Data** refreshes the information used by the predictors without publishing predictions. The page shows the last successful update, elapsed time, and execution history.
- **Scheduled** saves one-time, daily, weekly, or monthly updates in Eastern Time. The NBA AI backend must be running; the browser can be closed. When the backend returns after downtime it can run the most recent missed occurrence per schedule, not an entire backlog. Manual and scheduled updates share one active update slot.
- **Forecast** checks the selected training cutoff and validation season, trains the selected models, and shows their recorded validation metrics. Pick the latest season with completed games for validation and keep earlier seasons for training. The cutoff is exclusive. If either group is empty, prepare a different split or add historical games before training. Baseline uses scoring averages and needs no training. The model cards keep advanced options under **Technical details**, including Tree tuning trials and MLP training rounds and early-stop patience. The training activity panel shows recent messages from the actual job. Generate a private draft for the next seven Eastern dates (including today), then review it and explicitly choose **Publish predictions**. Started or postponed games and preseason games are excluded. Publication keeps pre-tip history and makes the results available to the app views configured for that predictor. Publishing a draft does not activate a model bundle for other workflows.

The previous `/forecast` tools remain available for legacy operations and advanced models. They use their existing model activation and generation behavior. The standalone daily pipeline also keeps its existing behavior.

Keep the web server on loopback. `start_app.py` owns the local worker and scheduler, including when using `--debug`; creating the Flask app alone does not start them. Jobs are durable and run serially. A shutdown waits for the running job and preserves queued jobs for the next launch.

The local Config HTTP interface provides `GET /api/config/state`, `GET /api/config/results/<run_id>`, `GET /api/config/schedules/<id>/history`, and `POST /api/config/actions`. Actions use a fixed allowlist and require a same-origin JSON request. The API does not accept commands, model paths, or database paths.

The web app shows whatever is in the database. With a fresh starter DB, you'll see the full season up to the date it was exported.

### 4. Update Data

To collect games that have occurred since the starter database was exported, use **Config → Update Data** for a data-only refresh, or run the standalone full pipeline (which also generates daily predictions):

```bash
python -m src.pipeline.orchestrator --mode=full --season=Current
```

> **Note:** On first run, the pipeline will backfill any missing games since the starter DB was exported. This involves many API calls with rate-limit pauses and **may take 10-30+ minutes** depending on the gap. Subsequent runs complete in 1-2 minutes.

To keep data current, run the pipeline manually whenever you want, or optionally set up a cron job (Linux/Mac):

```bash
# Automated (add via 'crontab -e')
# Note: cron schedules use your system's local timezone. Pick an hour that is
# morning US Eastern for you (e.g. 10am ET = "0 7" on a US Pacific machine),
# so the run lands after the previous night's games and before the day's games.
0 10 * * * cd /path/to/NBA_AI && venv/bin/python -m src.pipeline.orchestrator --mode=full --season=Current >> logs/cron_daily.log 2>&1
```

Each update also catches up games whose tip-off passed while no update ran: games still marked scheduled or in progress 4+ hours after tip-off get their real status from NBA (up to 40 per run), and then their scores, players and play-by-play are collected.

**NBA requests fail (403 / `JSONDecodeError` / timeouts)?** NBA's bot filter rejects outdated browser identities. The `User-Agent` values in `config.yaml` (`nba_api` section) must be a current Firefox (150+). Check access with:

```bash
NBA_LIVE_TESTS=1 pytest tests/test_nba_api_access.py
```

### Tests

```bash
pytest -m "not slow and not integration"     # fast suite
pip install playwright && python -m playwright install chromium  # once, for browser E2E
pytest tests/test_game_results_browser_e2e.py # games list, game details, dashboard
```

### Included Models

The repository includes trained models for four predictors that work out of the box:

| Model | Type | Description |
|-------|------|-------------|
| **Baseline** | Formula | Team PPG averages (no model file needed) |
| **Linear** | Ridge Regression | 43 rolling features from prior game states |
| **Tree** | XGBoost | Same features, Optuna-tuned hyperparameters |
| **MLP** | Neural Network | 256-128-64 architecture with Huber loss |

Linear, Tree, and MLP are combined by the **Ensemble** predictor (equal-weight average), along with Phase5 and Phase3 when their models are present.

The deep learning models (**Phase5** and **Phase3**) are not included due to size. To use them, train your own with the full database from step 2:

- **Phase5**: the `train_phase5_*`, `extract_l1_vectors` and `build_phase5_cache` scripts in `scripts/`, then `scripts/promote_phase5.py`.
- **Phase3**: `python scripts/train_phase2.py --config configs/transformer/phase3.yaml` (CUDA GPU; CPU is unsupported), then copy `best.pt` and `config.yaml` from its checkpoint directory to `models/phase3/model.pt` and `models/phase3/config.yaml`. Keep `data/phase3_cache/player_mapping.json` afterwards: the model's player embeddings follow it.

To retrain the legacy models on updated data:

```bash
python scripts/train_legacy_models.py --cutoff-date 2026-03-31
```

The legacy trainer writes to the active `models/` directory by default. To save
candidate models separately, use `--output-dir`:

```bash
python scripts/train_legacy_models.py --output-dir candidate-models --epochs 20 --patience 5 --xgb-trials 10
```

`--epochs` and `--patience` apply to MLP (defaults: 200 and 25).
`--xgb-trials` applies to XGBoost (default: 50). Saving to a separate directory
does not activate those models.

---

*This is a personal side project provided "as is" with no guarantees of quality, functionality, or ongoing maintenance. Nothing here is betting advice. The MIT license covers the code only; game and betting data come from NBA.com, ESPN and Covers, belong to them, and are shared for personal, non-commercial research.*
