"""Exercise the trainer entry point without using the live database or models."""

import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "train_legacy_models.py"
ARTIFACTS = {
    "linear": {"model.joblib", "scaler.json", "metadata.json"},
    "tree": {"home_model.json", "away_model.json", "scaler.json", "metadata.json"},
    "mlp": {"model.pth", "metadata.json"},
}


@pytest.fixture
def sandbox():
    with TemporaryDirectory(prefix="legacy-trainer-cli-") as directory:
        root = Path(directory)
        db = root / "games.sqlite"
        with sqlite3.connect(db) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript("""
                CREATE TABLE Games (game_id, date_time_utc, season, status, season_type);
                CREATE TABLE Features (game_id, feature_set);
                CREATE TABLE GameStates (game_id, home_score, away_score, is_final_state);
            """)
            for i in range(104):
                season, date = (
                    ("2024-2025", "2025-03-01") if i < 64 else
                    ("2025-2026", "2026-03-01") if i < 96 else
                    ("2023-2024", "2024-03-01") if i < 100 else
                    ("2025-2026", "2026-03-31")
                )
                connection.execute("INSERT INTO Games VALUES (?, ?, ?, 3, 'Regular Season')", (i, date, season))
                connection.execute("INSERT INTO Features VALUES (?, ?)", (i, json.dumps({"Home_PPG": 95 + i % 17})))
                connection.execute("INSERT INTO GameStates VALUES (?, ?, ?, 1)", (i, 90 + i % 17, 92 + i % 13))
        connection.close()
        yield root, db


def run_cli(sandbox, *args, script=SCRIPT):
    root, db = sandbox
    env = dict(os.environ, DATABASE_PATH=str(db), PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    # Do not load a workstation's .env. The database is supplied explicitly above.
    bootstrap = (
        "import dotenv, runpy, sys; dotenv.load_dotenv = lambda *a, **kw: None; "
        "sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    return subprocess.run(
        [sys.executable, "-B", "-c", bootstrap, str(script), *args],
        cwd=root, env=env, text=True, capture_output=True, timeout=120,
    )


def read_artifacts(root, expected, path_prefix):
    assert {p.name for p in root.iterdir()} == set(expected)
    result = {}
    for family in expected:
        directory = root / family
        assert {p.name for p in directory.iterdir()} == ARTIFACTS[family]
        metadata = json.loads((directory / "metadata.json").read_text())
        files = {
            str(path_prefix / family / name)
            for name in ARTIFACTS[family] - {"scaler.json", "metadata.json"}
        }
        if len(files) == 1:
            assert metadata["model_file"] == files.pop()
            assert "model_files" not in metadata
        else:
            assert set(metadata["model_files"]) == files
            assert "model_file" not in metadata
        assert metadata["version"] == "0.5"
        assert metadata["num_features"] == 43
        assert len(metadata["feature_names"]) == 43
        result[family] = metadata
    return result


def test_explicit_stage_trains_all_backends(sandbox):
    root, _ = sandbox
    output = root / "scratch artifacts"
    result = run_cli(sandbox, "--output-dir", output.name, "--epochs", "1", "--patience", "2", "--xgb-trials", "1")
    assert result.returncode == 0, result.stderr
    assert result.stdout.endswith("\nTraining complete.\n")
    assert "Epochs: 1, Patience: 2" in result.stderr
    assert "Optuna, 1 trials" in result.stderr
    artifacts = read_artifacts(output, ARTIFACTS, output)
    assert artifacts["mlp"]["hyperparameters"]["max_epochs"] == 1
    assert artifacts["mlp"]["hyperparameters"]["epochs_trained"] == 1
    assert artifacts["mlp"]["hyperparameters"]["patience"] == 2
    assert artifacts["tree"]["hyperparameters"]["n_optuna_trials"] == 1


def test_no_options_keep_live_layout_and_defaults(sandbox):
    root, _ = sandbox
    # Recreate the script's normal project-relative layout in the OS temp directory.
    copied_script = root / "scripts" / SCRIPT.name
    copied_script.parent.mkdir()
    shutil.copyfile(SCRIPT, copied_script)
    result = run_cli(sandbox, script=copied_script)
    assert result.returncode == 0, result.stderr
    assert "Models:      ['ridge', 'xgboost', 'mlp']" in result.stdout
    assert "XGB trials:  50" in result.stdout
    assert result.stdout.endswith("\nTraining complete.\n")
    assert "Epochs: 200, Patience: 25" in result.stderr
    artifacts = read_artifacts(root / "models", ARTIFACTS, Path("models"))
    assert artifacts["mlp"]["hyperparameters"]["max_epochs"] == 200
    assert artifacts["mlp"]["hyperparameters"]["patience"] == 25
    assert artifacts["tree"]["hyperparameters"]["n_optuna_trials"] == 50
    for metadata in artifacts.values():
        assert metadata["cutoff_date"] == "2026-03-31"
        assert metadata["val_season"] == ["2025-2026"]
        assert metadata["metrics"]["n_samples"] == 32


def test_selection_cutoff_and_validation_options(sandbox):
    root, _ = sandbox
    output = root / "selected"
    result = run_cli(sandbox, "--models", "ridge", "--cutoff-date", "2025-12-31", "--val-season", "2023-2024", "--output-dir", str(output))
    assert result.returncode == 0, result.stderr
    assert "Models:      ['ridge']" in result.stdout
    assert "XGB trials:" not in result.stdout
    metadata = read_artifacts(output, {"linear"}, output)["linear"]
    assert metadata["cutoff_date"] == "2025-12-31"
    assert metadata["val_season"] == ["2023-2024"]
    assert metadata["train_seasons"] == ["2024-2025"]
    assert metadata["metrics"]["n_samples"] == 4


@pytest.mark.parametrize("cutoff,season,count,exit_code,partition,mode", [
    ("2024-03-02", "2023-2024", 4, 24, "Training partition is empty.", []),
    ("2026-03-31", "2026-2027", 100, 25, "Validation partition is empty.", []),
    ("2024-03-01", "2023-2024", 0, 26, "Training and validation partitions are empty.", ["--dry-run"]),
])
def test_empty_split_is_rejected_before_normalization(sandbox, cutoff, season, count, exit_code, partition, mode):
    root, db = sandbox
    before = db.read_bytes()
    result = run_cli(
        sandbox, "--models", "ridge", "--cutoff-date", cutoff, "--val-season", season,
        "--output-dir", str(root / "rejected"), *mode,
    )
    assert result.returncode == exit_code, result.stderr
    assert result.stdout == (
        "\n" + "=" * 60 + "\n  NBA LEGACY MODEL TRAINING (v0.5)\n" + "=" * 60
        + f"\n  Models:      ['ridge']\n  Cutoff date: {cutoff}\n  Val season:  {season}\n\n"
    )
    loading, loaded, error = result.stderr.splitlines()
    assert loading[8:] == " [INFO] Loading data from database..."
    assert loaded[8:].startswith(f" [INFO]   Loaded {count} games in ")
    assert error == f"{partition} Change the cutoff date or validation season, or add historical games."
    assert sorted(p.name for p in root.iterdir()) == [db.name]
    assert db.read_bytes() == before


def test_valid_dry_run_reports_sizes_without_artifacts(sandbox):
    root, db = sandbox
    before = db.read_bytes()
    result = run_cli(sandbox, "--models", "ridge", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "[DRY RUN] Data loaded successfully. No training performed." in result.stdout
    assert "  Training:   68 games\n  Validation: 32 games\n" in result.stdout
    assert sorted(p.name for p in root.iterdir()) == [db.name]
    assert db.read_bytes() == before


@pytest.mark.parametrize("flag", ["--epochs", "--patience", "--xgb-trials"])
@pytest.mark.parametrize("value", ["0", "-1", "1.5"])
def test_invalid_budgets_fail_before_loading_data(sandbox, flag, value):
    root, db = sandbox
    before = db.read_bytes()
    output = root / "rejected"
    result = run_cli(sandbox, flag, value, "--dry-run", "--output-dir", str(output))
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.startswith("usage: train_legacy_models.py ")
    assert result.stderr.splitlines()[-1] == f"train_legacy_models.py: error: argument {flag}: must be a positive integer"
    assert sorted(p.name for p in root.iterdir()) == [db.name]
    assert db.read_bytes() == before
