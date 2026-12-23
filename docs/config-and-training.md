# Config and training

## The Config page

Open **Config** at `/config`. It manages three workflows:

- **Update Data** refreshes the data the predictors use, without publishing predictions. The page shows the last successful update, elapsed time and execution history.
- **Scheduled** saves one-time, daily, weekly or monthly updates in Eastern Time. The NBA AI backend must be running; the browser can be closed. When the backend comes back after downtime it can run the most recent missed occurrence of each schedule, not the whole backlog. Manual and scheduled updates share one active update slot.
- **Forecast** checks the selected training cutoff and validation season, trains the selected models, and shows their validation metrics.
  - Every available model (Baseline, Linear, Tree, MLP, Rouse) starts checked; uncheck any you do not want to train.
  - Pick the latest season with completed games for validation and keep earlier seasons for training. The cutoff is exclusive. If either group is empty, choose a different split or add historical games first.
  - Baseline uses scoring averages and needs no training. Rouse uses fixed training and evaluation seasons and has its own readiness check.
  - **Technical details** on each model card holds advanced options, such as Tree tuning trials and MLP training rounds and early-stop patience.
  - The training activity panel shows recent messages from the running job.
  - Generate a private draft for the next seven Eastern dates (including today), review it, then choose **Publish predictions**. Started, postponed and preseason games are excluded. Publication keeps the pre-tip history and makes the results available in the app. Publishing a draft does not activate a model bundle for other workflows.

The `/forecast` tools remain for legacy operations and advanced models, with their own activation and generation behavior. An activated Rouse bundle is also used by the daily pipeline (see the README).

`start_app.py` owns the local job worker and scheduler, including with `--debug`; creating the Flask app alone does not start them. Jobs are durable and run one at a time. Shutdown waits for the running job and keeps queued jobs for the next launch. Only one process can own the worker: while `start_app.py` runs, submit jobs through its HTTP API.

### HTTP interface

The local Config interface provides `GET /api/config/state`, `GET /api/config/results/<run_id>`, `GET /api/config/schedules/<id>/history` and `POST /api/config/actions`. Actions use a fixed allowlist and require a same-origin JSON request. The API does not accept commands, model paths or database paths. Keep the web server on loopback.

## Retraining the legacy models from the command line

```bash
python scripts/train_legacy_models.py --cutoff-date 2026-03-31
```

This writes to the active `models/` directory. To save candidate models elsewhere, use `--output-dir`:

```bash
python scripts/train_legacy_models.py --output-dir candidate-models --epochs 20 --patience 5 --xgb-trials 10
```

Options: `--models` (default `ridge xgboost mlp`), `--cutoff-date` (default `2026-03-31`), `--val-season` (default `2025-2026`), `--epochs` and `--patience` for MLP (defaults 200 and 25), `--xgb-trials` for XGBoost (default 50), `--dry-run`. Saving to a separate directory does not activate those models. The trainer needs `optuna` and PyTorch.

## Phase5 and Phase3

The deep learning models are not included because of their size. Train them with the full database (`NBA_AI_full.sqlite`, see the README):

- **Phase5:** run the `train_phase5_*`, `extract_l1_vectors` and `build_phase5_cache` scripts in `scripts/`, then `scripts/promote_phase5.py`.
- **Phase3:** `python scripts/train_phase2.py --config configs/transformer/phase3.yaml` (CUDA GPU required; CPU is not supported), then copy `best.pt` and `config.yaml` from the checkpoint directory to `models/phase3/model.pt` and `models/phase3/config.yaml`. Keep `data/phase3_cache/player_mapping.json` afterwards: the model's player embeddings depend on it.
