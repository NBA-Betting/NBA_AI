"""Phase 3 CLI checks with stubbed training and database access.

In a clean archive, point DATABASE_PATH at an existing empty file in a fresh
system temp directory and set PYTHON_DOTENV_DISABLED=1 before invoking pytest.
The app validates the path at import time; these tests never query the file.
Select ``-k configured_defaults`` for the config abbreviation RED/GREEN
check, or run this whole file for the final focused suite.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts import train_phase2 as cli


PHASE3_CONFIG = Path(__file__).resolve().parents[1] / "configs/transformer/phase3.yaml"
METRICS = SimpleNamespace(
    **dict.fromkeys(
        "spread_mae spread_rmse home_mae away_mae win_accuracy win_auc brier_score ece spread_coverage_90".split(),
        1.0,
    )
)
RESULTS = (
    "\n" + "=" * 60 + "\nPHASE 2 TRAINING COMPLETE\n" + "=" * 60 + "\n"
    "Spread MAE:  1.00\nSpread RMSE: 1.00\nHome MAE:    1.00\nAway MAE:    1.00\n"
    "Win Accuracy: 1.000\nWin AUC:     1.000\nBrier Score: 1.0000\nECE:         1.0000\n"
    "90% Coverage: 1.000\n" + "=" * 60 + "\n"
)


def invoke(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["train_phase2.py", *map(str, args)])
    return cli.main()


@pytest.fixture
def isolated_training(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    config = cli.Phase2ExperimentConfig.from_yaml(str(PHASE3_CONFIG))
    config_path = tmp_path / "phase3.yaml"
    config.training.save_every_n_epochs = 1
    config.to_yaml(config_path)
    default_output = Path(config.training.checkpoint_dir) / config.training.experiment_name
    default_cache = Path(config.data.cache_dir)
    default_output.mkdir(parents=True)
    default_cache.mkdir(parents=True)
    (default_output / "best.pt").write_bytes(b"active model")
    (default_cache / "game_features.pt").write_bytes(b"active cache")
    built = []
    loaded = []
    epochs = []
    season = config.data.train_seasons[0]

    def build_cache(seasons, cache_dir):
        built.append((seasons, Path(cache_dir)))
        cache = Path(cache_dir)
        cache.mkdir(parents=True)
        (cache / "game_features.pt").write_bytes(b"run cache")

    def load_cache(cache_dir):
        loaded.append(Path(cache_dir))
        return {"game_features": {"game": SimpleNamespace(season=season)}}

    class Loader:
        dataset = [None]

        def __len__(self):
            return len(self.dataset)

    def create_loaders(config, cache):
        cli.load_projected_rosters(cache, config.data.train_seasons, config.data.cache_dir)
        return (Loader(),) * 3

    from src.pipeline.roster_assembler import RosterAssembler

    monkeypatch.setattr(RosterAssembler, "__init__", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        RosterAssembler, "get_projected_rosters",
        lambda self, ids: {gid: {"home_players": [1], "away_players": [2]} for gid in ids},
    )
    monkeypatch.setattr(cli, "build_cache", build_cache)
    monkeypatch.setattr(cli, "load_cache", load_cache)
    monkeypatch.setattr(cli, "create_dataloaders", create_loaders)
    monkeypatch.setattr(cli, "create_model", lambda config: torch.nn.Linear(1, 1))
    monkeypatch.setattr(cli.Phase2Trainer, "_train_epoch", lambda self, epoch: epochs.append(epoch) or 0.0)
    monkeypatch.setattr(cli.Phase2Trainer, "_validate", lambda self: (0.0, METRICS))
    monkeypatch.setattr(cli.Phase2Trainer, "_evaluate", lambda *args, **kwargs: METRICS)
    return SimpleNamespace(
        config=config, config_path=config_path, default_output=default_output,
        default_cache=default_cache, built=built, loaded=loaded, epochs=epochs,
    )


def test_forecast_overrides_stage_checkpoints_config_and_cache(monkeypatch, tmp_path, capsys, isolated_training):
    run = isolated_training
    output = tmp_path / "forecast" / "job" / "model"
    cache = output.parent / "cache"
    assert invoke(monkeypatch, "--config", run.config_path, "--epochs", 1,
                  "--output-dir", output, "--cache-dir", cache) == 0
    assert capsys.readouterr() == (RESULTS, "")
    assert run.epochs == [0]
    data = run.config.data
    assert run.built == [(sorted(set(data.train_seasons + data.val_seasons + data.test_seasons)), cache)]
    assert run.loaded == [cache]
    assert {p.name for p in cache.iterdir()} == {"game_features.pt", "projected_rosters.json"}
    assert {p.name for p in output.iterdir()} == {"config.yaml", "best.pt", "epoch_1.pt"}
    resolved = cli.Phase2ExperimentConfig.from_yaml(str(output / "config.yaml"))
    assert resolved.training.max_epochs == 1
    assert resolved.data.cache_dir == str(cache)
    checkpoint = torch.load(output / "best.pt", weights_only=False)
    assert checkpoint["config"] == resolved.to_dict()
    assert (run.default_output / "best.pt").read_bytes() == b"active model"
    assert (run.default_cache / "game_features.pt").read_bytes() == b"active cache"
    assert {p.name for p in run.default_output.iterdir()} == {"best.pt"}
    assert {p.name for p in run.default_cache.iterdir()} == {"game_features.pt"}


@pytest.mark.parametrize("value", ["0", "-1", "1.5"])
def test_invalid_epochs_exit_without_touching_run_or_defaults(monkeypatch, tmp_path, capsys, isolated_training, value):
    run = isolated_training
    output, cache = tmp_path / "output", tmp_path / "cache"
    with pytest.raises(SystemExit) as error:
        invoke(monkeypatch, "--config", run.config_path, "--epochs", value,
               "--output-dir", output, "--cache-dir", cache)
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("usage: train_phase2.py ")
    assert captured.err.splitlines()[-1] == "train_phase2.py: error: argument --epochs: must be a positive integer"
    assert not output.exists() and not cache.exists()
    assert not run.built and not run.loaded and not run.epochs
    assert {p.name: p.read_bytes() for p in run.default_output.iterdir()} == {"best.pt": b"active model"}
    assert {p.name: p.read_bytes() for p in run.default_cache.iterdir()} == {"game_features.pt": b"active cache"}


@pytest.mark.parametrize("option", ["--config", "--c"], ids=["full-option", "abbreviation"])
def test_configured_defaults_are_preserved(monkeypatch, capsys, isolated_training, option):
    run = isolated_training
    assert invoke(monkeypatch, option, run.config_path) == 0
    assert capsys.readouterr() == (RESULTS, "")
    resolved = cli.Phase2ExperimentConfig.from_yaml(str(run.default_output / "config.yaml"))
    assert resolved.to_dict() == run.config.to_dict()
    assert run.loaded == [run.default_cache]
    assert not run.built
    assert run.epochs


def test_resume_uses_the_existing_experiment_directory(monkeypatch, capsys, isolated_training):
    run = isolated_training
    output = run.default_output.parent / "custom"
    assert invoke(monkeypatch, "--config", run.config_path, "--experiment-name", "custom") == 0
    assert capsys.readouterr() == (RESULTS, "")
    saved_epoch = run.epochs[-1]
    checkpoint = output / f"epoch_{saved_epoch + 1}.pt"
    assert checkpoint.is_file()
    run.epochs.clear()
    assert invoke(monkeypatch, "--config", run.config_path, "--experiment-name", "custom",
                  "--resume", checkpoint.name) == 0
    assert capsys.readouterr() == (RESULTS, "")
    assert run.epochs[0] == saved_epoch
    assert (run.default_output / "best.pt").read_bytes() == b"active model"


def test_experiment_name_abbreviation(monkeypatch, capsys, isolated_training):
    assert invoke(monkeypatch, "--e", "custom", "--quick-test") == 0
    assert capsys.readouterr() == (RESULTS, "")
    resolved = cli.Phase2ExperimentConfig.from_yaml("checkpoints/phase2/custom/config.yaml")
    assert resolved.training.experiment_name == "custom"


def test_quick_test_defaults_are_preserved(monkeypatch, capsys, isolated_training):
    run = isolated_training
    assert invoke(monkeypatch, "--quick-test") == 0
    assert capsys.readouterr() == (RESULTS, "")
    resolved = cli.Phase2ExperimentConfig.from_yaml("checkpoints/phase2/phase2_quick_test/config.yaml")
    assert resolved.training.max_epochs == 2
    assert resolved.data.train_seasons == ["2023-2024"]
    assert not resolved.training.use_ema
    assert run.built == [(["2023-2024"], Path("data/phase2_cache"))]
    assert run.loaded == [Path("data/phase2_cache")]
    assert run.epochs == [0, 1]
