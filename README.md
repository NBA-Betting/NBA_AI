![NBA AI](docs/images/nba_ai_header_15x6.png)

# NBA AI

Self-hosted NBA spread and win-probability predictions from six models (baseline, ridge, XGBoost, MLP, Rouse, ensemble), scored against the Vegas closing line in a local web app.

**Status: experimental.** A personal project. Models, data stages and the Config page change often and without notice. Licensed [MIT](LICENSE) (code only; see [Data and license](#data-and-license)).

![Games page: each game with the Vegas line, predicted spread, predicted winner and final score](docs/images/web_app_homepage.png)

## What it is, and what it is not

NBA AI collects schedules, box scores, play-by-play, injuries and betting lines into a local SQLite database, predicts every upcoming game before tip-off, and grades each model against Vegas once the game ends. It runs on your machine: a Python pipeline plus a Flask app on `127.0.0.1`.

It is **not**:

- **A way to beat Vegas.** No model here beats the closing line on spread error or win-probability Brier score. The dashboard shows how close each one gets.
- **Betting advice.**
- **A hosted service.** There is no demo site; you run it locally.
- **Complete out of the box.** The two deep learning models (Phase5, Phase3) are not shipped; training them needs the 28 GB database, and Phase3 needs a CUDA GPU.

## Why use it instead of the Vegas line or public ratings

- **Every model is graded the same way, game by game.** Spread MAE against the closing line's MAE, Brier score against the no-vig closing moneyline, and against-the-spread results with a 95% range, all on the same games. Public ratings such as Elo or BPI give you a number; this gives you the number, the line, and the error.
- **Point-in-time by construction.** Predictions use only data available before tip-off, and live records count only predictions saved before tip-off. Backtests replay a season through each model's live code with pre-game inputs (`tests/test_as_of.py` guards against leakage).
- **You can change it.** Train, compare and publish models from the Config page, or write your own predictor next to the existing six.

Use the closing line itself if you only want the market's best estimate: it is still the most accurate predictor in this project.

## Quick start

Requirements: Python 3.11+ and about 3 GB of disk for the starter database. The steps below install everything the six models need, including PyTorch (CPU) and Optuna.

```bash
git clone https://github.com/NBA-Betting/NBA_AI.git
cd NBA_AI
python -m venv venv
source venv/bin/activate                   # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install optuna                         # Tree training (XGBoost tuning)
pip install torch --index-url https://download.pytorch.org/whl/cpu   # MLP
cp .env.example .env
```

Download `NBA_AI_starter.sqlite.gz` from [GitHub Releases](https://github.com/NBA-Betting/NBA_AI/releases) into the project root and extract it. The `.env` file already points at it:

```bash
python -c "import gzip, shutil; shutil.copyfileobj(gzip.open('NBA_AI_starter.sqlite.gz','rb'), open('data/NBA_AI_starter.sqlite','wb'))"
```

Start the app (use `--port 5001` if port 5000 is taken, for example by macOS AirPlay):

```bash
python start_app.py
```

Open `http://localhost:5000`. The games page, the results dashboard (`/dashboard`) and Config (`/config`) all show whatever is in the database, so a fresh starter database shows games up to its export date. Bring it up to date with [Keeping data current](#keeping-data-current).

The starter database holds the current and previous seasons. To train Phase5 or Phase3, download `NBA_AI_full.sqlite.gz` instead (1.6 GB, 28 GB extracted; every season since 1999-2000), extract it to `data/NBA_AI_full.sqlite` and set `DATABASE_PATH=data/NBA_AI_full.sqlite` in `.env`.

## Models

| Model | Shipped | Output | Needs |
|---|---|---|---|
| Baseline: team points-per-game formula | Yes | Spread, win % | Nothing |
| Linear: ridge regression on 43 rolling features | Yes | Spread, win % | — |
| Tree: XGBoost on the same features | Yes | Spread, win % | Optuna to retrain |
| MLP: PyTorch network (256→128→64) | Yes | Spread, win % | PyTorch |
| Rouse: logistic model on verified history | Train in Config | Win % only | Rouse readiness in Config |
| Ensemble: equal-weight average of Linear, Tree, MLP (and Phase5/Phase3 if present) | Computed | Spread, win % | Two or more components |
| Phase5, Phase3: deep learning | No | Spread, win % | Full database; CUDA for Phase3 |

- **Training.** Train and validate models in **Config → Forecast**. Every available model starts checked; uncheck the ones you do not want.
- **Rouse.** After it is trained and activated, the daily pipeline predicts with it automatically. It never feeds the Ensemble.
- **Viewing predictions.** On the games page, the model dropdown (default Tree) chooses the predictions shown in the list and the game details. It stays in the URL as `?date=…&predictor=…`.
- **Grading.** The dashboard grades every model that has predictions saved before tip-off.

Engine details and evaluation: [docs/architecture.md](docs/architecture.md). Config workflows, command-line retraining, Phase5/Phase3: [docs/config-and-training.md](docs/config-and-training.md).

## Keeping data current

Use **Config → Update Data** for a data-only refresh, schedule it there, or run the full pipeline, which also generates the day's predictions:

```bash
python -m src.pipeline.orchestrator --mode=full --season=Current
```

The first run after downloading the starter database backfills every game since its export and can take 10–30+ minutes because of API rate limits; later runs take a minute or two. For a daily cron job, pick an hour that is morning US Eastern on your machine's clock:

```bash
0 10 * * * cd /path/to/NBA_AI && venv/bin/python -m src.pipeline.orchestrator --mode=full --season=Current >> logs/cron_daily.log 2>&1
```

Each update also catches up games whose day was missed. Games still marked scheduled or in progress 4+ hours after tip-off get their real status from NBA (up to 40 per run), and then their scores, players and play-by-play are collected.

**NBA requests fail with 403, `JSONDecodeError` or timeouts?** NBA's bot filter rejects outdated browser identities. Every `User-Agent` in the `nba_api` section of `config.yaml` must be a current Firefox (150 or later). Check access with:

```bash
NBA_LIVE_TESTS=1 pytest tests/test_nba_api_access.py
```

## Architecture

Three layers share one SQLite database: data collection (`src/database_updater/`), prediction engines (`src/predictions/`, `src/pipeline/`) and the Flask web app (`src/web_app/`, `start_app.py`). `start_app.py` also owns the local job worker and scheduler for updates, training and publication. Diagram, engine details and design principles: [docs/architecture.md](docs/architecture.md).

## Tests

```bash
pytest -m "not slow and not integration"                         # fast suite
pip install playwright && python -m playwright install chromium  # once, for browser tests
pytest tests/test_game_results_browser_e2e.py tests/test_games_predictor_browser_e2e.py
```

## Data and license

The code is [MIT licensed](LICENSE). Game and betting data come from NBA.com, ESPN and Covers, belong to them, and are shared for personal, non-commercial research. This project is provided "as is", with no guarantees of quality, functionality or ongoing maintenance, and nothing here is betting advice.
