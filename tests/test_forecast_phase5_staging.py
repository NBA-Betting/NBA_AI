"""Phase5 CLI staging tests; no training or production artifact access needed."""

from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
ENV = "NBA_PHASE5_WORKSPACE"
SCRIPTS = (
    "train_phase5_l1", "extract_l1_vectors", "train_phase5_l2",
    "build_phase5_cache", "train_phase5_b", "train_phase5_c",
)


@pytest.fixture
def job(tmp_path, monkeypatch):
    workspace = tmp_path / "job"
    workspace.mkdir()
    db = tmp_path / "input.sqlite"
    db.touch()
    monkeypatch.setenv("DATABASE_PATH", str(db))
    monkeypatch.setenv(ENV, str(workspace))
    return workspace


def cli(script, *args, workspace=None):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if workspace is not None:
        env[ENV] = str(workspace)
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / f"{script}.py"), *args],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=45,
    )


@pytest.fixture
def wal_source(job, tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir()
    source = shared / "source.sqlite"
    with closing(sqlite3.connect(source)) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        conn.executescript("""
            CREATE TABLE marker (value TEXT);
            INSERT INTO marker VALUES ('checkpointed row');
            CREATE TABLE Teams (abbreviation, team_id);
            CREATE TABLE TeamBox (game_id, team_id, pts);
            CREATE TABLE Games (game_id, date_time_utc, season, home_team, away_team,
                                status, season_type);
        """)
    assert {path.name for path in shared.iterdir()} == {source.name}
    monkeypatch.setenv("DATABASE_PATH", str(source))
    return source


def _source_contents(source):
    return {p.name: p.read_bytes() for p in source.parent.iterdir()}


@pytest.mark.parametrize("public_cli", (False, True), ids=("helper", "cli"))
@pytest.mark.parametrize("pending", (False, True), ids=("clean_wal", "pending_wal"))
def test_game_database_snapshot_never_changes_source(job, wal_source, public_cli, pending):
    from src.phase5.training_workspace import snapshot_database

    source = wal_source
    target = job / "phase5-inputs/training.sqlite"
    if public_cli:
        checkpoint = job / "checkpoints/phase5/l2_best.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        vectors = job / "data/l2_cache/l1_vectors"
        vectors.mkdir(parents=True)
        (vectors / "7.npz").touch()

    def run_snapshot():
        before = _source_contents(source)
        if public_cli:
            result = cli("build_phase5_cache", "--test", "1")
            assert result.returncode == 2, result.stderr
            assert result.stdout == ""
            expected = ("Phase5 source database has SQLite sidecars" if pending
                        else "No Phase5 training games found")
            assert f"error: {expected}" in result.stderr
            assert str(source) in result.stderr
        elif pending:
            with pytest.raises(ValueError, match="Phase5 source database has SQLite sidecars"):
                snapshot_database(source, target)
        else:
            snapshot_database(source, target)
        assert _source_contents(source) == before
        if pending:
            assert not target.exists()
        else:
            with closing(sqlite3.connect(target)) as conn:
                assert conn.execute("SELECT value FROM marker").fetchall() == [("checkpointed row",)]
        assert not (job / "data/phase5_games").exists()

    if pending:
        with closing(sqlite3.connect(source)) as writer:
            writer.execute("INSERT INTO marker VALUES ('committed to WAL')")
            writer.commit()
            wal = source.with_name(source.name + "-wal")
            assert wal.stat().st_size > 0
            run_snapshot()
            assert writer.execute("SELECT count(*) FROM marker").fetchone() == (2,)
    else:
        run_snapshot()


def test_snapshot_rejects_change_during_copy(job, wal_source, monkeypatch):
    from src.phase5.training_workspace import snapshot_database

    target = job / "phase5-inputs/training.sqlite"
    copyfileobj = shutil.copyfileobj

    def copy_then_commit(src, dst, *args, **kwargs):
        copyfileobj(src, dst, *args, **kwargs)
        with closing(sqlite3.connect(wal_source)) as writer:
            writer.execute("UPDATE marker SET value = 'changed during snapshot'")
            writer.commit()

    monkeypatch.setattr(shutil, "copyfileobj", copy_then_commit)
    with pytest.raises(ValueError, match="Phase5 source database changed during snapshot"):
        snapshot_database(wal_source, target)
    assert set(_source_contents(wal_source)) == {wal_source.name}
    assert not target.exists()


@pytest.mark.parametrize("script", SCRIPTS)
def test_cli_help_documents_staging(script, job):
    result = cli(script, "--help")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert ENV in result.stdout
    assert list(job.iterdir()) == []


@pytest.mark.parametrize(("script", "extra", "missing"), [
    ("train_phase5_l1", ("--phase", "2"), "phase1_best.pt"),
    ("extract_l1_vectors", (), "phase2_best.pt"),
    ("train_phase5_l2", (), "l1_vectors"),
    ("build_phase5_cache", (), "l2_best.pt"),
    ("train_phase5_b", (), "phase5_games"),
    ("train_phase5_c", (), "phase_b_best.pt"),
])
def test_cli_missing_job_input_does_not_fall_back(script, extra, missing, job):
    # Help gates this test so the legacy executable is never allowed to train.
    assert ENV in cli(script, "--help").stdout
    result = cli(script, *extra)
    assert result.returncode == 2
    assert result.stdout == ""
    assert "error: Missing required Phase5 input:" in result.stderr
    assert str(job) in result.stderr and missing in result.stderr
    assert list(job.iterdir()) == []


@pytest.mark.parametrize("script", ("extract_l1_vectors", "build_phase5_cache"))
def test_cli_rejects_output_overrides_in_job(script, job, tmp_path):
    outside = tmp_path / "live"
    outside.mkdir()
    sentinel = outside / "metadata.json"
    sentinel.write_bytes(b"live")
    assert ENV in cli(script, "--help").stdout
    result = cli(script, "--output-dir", str(outside))
    assert result.returncode == 2
    assert result.stdout == ""
    assert "path overrides are not allowed" in result.stderr
    assert list(job.iterdir()) == []
    assert {p.name: p.read_bytes() for p in outside.iterdir()} == {"metadata.json": b"live"}


@pytest.mark.parametrize("path", ("checkpoints", "results", "data/l2_cache", "models"))
def test_cli_rejects_live_workspace_roots(path, job):
    script = "extract_l1_vectors"
    assert ENV in cli(script, "--help").stdout
    result = cli(script, workspace=ROOT / path)
    assert result.returncode == 2
    assert result.stdout == ""
    assert "overlaps a live Phase5 path" in result.stderr
    assert list(job.iterdir()) == []


def test_cli_rejects_hard_link_to_existing_output(job, tmp_path):
    outside = tmp_path / "live.pt"
    outside.write_bytes(b"live")
    checkpoints = job / "checkpoints" / "phase5"
    checkpoints.mkdir(parents=True)
    os.link(outside, checkpoints / "phase2_best.pt")
    assert ENV in cli("train_phase5_l1", "--help").stdout
    result = cli("train_phase5_l1")
    assert result.returncode == 2
    assert result.stdout == ""
    assert "linked Phase5 workspace path" in result.stderr
    assert outside.read_bytes() == b"live"
    assert list(checkpoints.iterdir()) == [checkpoints / "phase2_best.pt"]


@pytest.mark.parametrize("staged", (True, False))
def test_extract_cli_writes_vectors_and_summary_only_to_selected_directory(
    staged, job, monkeypatch, tmp_path,
):
    import numpy as np
    from scripts import extract_l1_vectors as cli_module

    live = tmp_path / "live-vectors"
    live.mkdir()
    (live / "7.npz").write_bytes(b"live vector")
    monkeypatch.setattr(cli_module, "OUTPUT_DIR", live)
    read_cache = tmp_path / "l1-inputs"
    (read_cache / "players").mkdir(parents=True)
    (read_cache / "metadata.json").write_text("{}")
    np.savez(read_cache / "profiles.npz", person_ids=[7])
    np.savez(
        read_cache / "players" / "7.npz", game_ids=["g1", "g2"],
        box_stats=[], pbp_stats=[], context=[],
    )
    monkeypatch.setattr(cli_module, "CACHE_DIR", read_cache)
    monkeypatch.setattr(cli_module, "load_metadata", lambda: {"profile_columns": []})
    monkeypatch.setattr(cli_module, "load_profiles", lambda: {"person_ids": [7]})
    monkeypatch.setattr(cli_module, "Normalizer", lambda metadata: None)
    monkeypatch.setattr(cli_module, "extract_player", lambda *args: {
        "ability": [1], "uncertainty": [2], "archetype_weights": [3],
    })
    if staged:
        checkpoint = job / "checkpoints/phase5/phase2_best.pt"
        output = job / "data/l2_cache/l1_vectors"
        args = []
    else:
        monkeypatch.delenv(ENV)
        checkpoint = tmp_path / "custom.pt"
        output = tmp_path / "custom-vectors"
        args = ["--checkpoint", str(checkpoint), "--output-dir", str(output)]
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"weights")
    loaded = []
    monkeypatch.setattr(cli_module, "load_model", lambda metadata, path: loaded.append(path))
    monkeypatch.setattr(sys, "argv", ["extract_l1_vectors.py", *args])
    cli_module.main()
    assert loaded == [checkpoint]
    assert {p.name for p in output.iterdir()} == {"7.npz", "summary.json"}
    assert json.loads((output / "summary.json").read_text())["checkpoint"] == str(checkpoint)
    assert {p.name: p.read_bytes() for p in live.iterdir()} == {"7.npz": b"live vector"}
    assert not staged or checkpoint.read_bytes() == b"weights"


def test_game_cache_b_and_c_cli_write_and_consume_only_job_artifacts(job, tmp_path, monkeypatch):
    import numpy as np
    import torch
    from scripts import build_phase5_cache as cache, train_phase5_b as b, train_phase5_c as c
    from src.phase5 import game_dataset

    checkpoints = job / "checkpoints/phase5"
    checkpoints.mkdir(parents=True)
    l2_path = checkpoints / "l2_best.pt"
    torch.save({"model_state_dict": torch.nn.Linear(1, 1).state_dict(),
                "player_to_idx": {"7": 1}}, l2_path)
    vectors = job / "data/l2_cache/l1_vectors"
    vectors.mkdir(parents=True)
    np.savez(vectors / "7.npz", ability=[1])
    games = job / "data/phase5_games"
    snapshot = job / "phase5-inputs/training.sqlite"
    source_db = Path(os.environ["DATABASE_PATH"])
    with closing(sqlite3.connect(source_db)) as conn:
        conn.execute("CREATE TABLE marker (name TEXT)")
    before = source_db.read_bytes()
    live = tmp_path / "live-artifacts"
    live.mkdir()
    (live / "sentinel").write_bytes(b"live")
    monkeypatch.setattr(cache, "OUTPUT_DIR", live)
    monkeypatch.setattr(game_dataset, "PHASE_B_CACHE_DIR", live)
    for module in (b, c):
        monkeypatch.setattr(module, "CHECKPOINT_DIR", live)
        monkeypatch.setattr(module, "RESULTS_DIR", live)
    monkeypatch.setattr(cache, "DB_PATH", str(source_db))
    monkeypatch.setattr(c, "DB_PATH", str(source_db))

    def load_dates(conn):
        assert Path(conn.execute("PRAGMA database_list").fetchone()[2]) == snapshot
        assert conn.execute("SELECT name FROM marker").fetchall() == []
        return {"g": "2023-01-01"}

    class FakeStore:
        def __init__(self, dates, vectors_dir):
            assert dates == {"g": "2023-01-01"} and vectors_dir == vectors

        def roster_arrays(self, rosters, dates, player_to_idx, max_roster):
            assert player_to_idx == {7: 1}
            return {key: np.ones((2, max_roster)) for key in (
                "mask", "abilities", "uncertainties", "archetypes", "player_ids", "player_idx",
            )}

    class FakePipeline:
        def __init__(self, db_path, **kwargs):
            assert db_path == snapshot

        def get_projected_rosters(self, ids):
            return {"g": {"home_players": [7], "away_players": [7]}}

        def compute_for_games(self, ids, rosters):
            return {"g": {"home_team_features": [0], "away_team_features": [0],
                          "game_context": [0], "home_coach": (1, 2), "away_coach": (2, 3)}}

    monkeypatch.setattr(cache, "load_games", lambda conn, limit: [("g", "2023-01-01", "2022-23", 1, 0)])
    for module in (cache, c):
        monkeypatch.setattr(module, "load_game_dates", load_dates)
        monkeypatch.setattr(module, "L1Store", FakeStore)
    monkeypatch.setattr(cache, "RosterAssembler", FakePipeline)
    monkeypatch.setattr(cache, "TeamFeatureComputer", FakePipeline)
    monkeypatch.setattr(cache, "l2_team_vectors", lambda arrays, path, device: np.ones((2, 1)))
    monkeypatch.setattr(cache, "compute_roster_summary", lambda *args: np.ones(1))
    monkeypatch.setattr(sys, "argv", ["build_phase5_cache.py", "--test", "1"])
    cache.main()
    assert json.loads((games / "metadata.json").read_text())["l2_checkpoint"] == str(l2_path)

    losses = {"total_loss": 1.0, "spread": 1.0, "win": 1.0}
    metrics = dict.fromkeys(("spread_mae", "win_auc", "win_acc", "ece", "mean_sigma"), 1.0)
    for module in (b, c):
        monkeypatch.setattr(module, "TeamModel", lambda cfg: torch.nn.Linear(1, 1))
        monkeypatch.setattr(module, "GamePredictor", lambda cfg: torch.nn.Linear(1, 1))
        monkeypatch.setattr(module, "train_epoch", lambda *args: losses)
        monkeypatch.setattr(module, "evaluate", lambda *args: (losses, metrics))
    monkeypatch.setattr(b, "make_train_val_datasets", lambda data, **kwargs: ([0], [0]))
    monkeypatch.setattr(c, "make_train_val_datasets", lambda data, **kwargs: ([0], [0], {}))
    monkeypatch.setattr(c, "PlayerSynergyNetwork", lambda cfg: torch.nn.Linear(1, 1))
    monkeypatch.setattr(c, "l2_param_groups", lambda model: ([model.weight], [model.bias]))

    def fake_c_epoch(l2, l3, l4, loader, optimizer, *args):
        optimizer.step()
        return losses

    monkeypatch.setattr(c, "train_epoch", fake_c_epoch)
    for module, phase in ((b, "b"), (c, "c")):
        monkeypatch.setattr(sys, "argv", [f"train_phase5_{phase}.py", "--epochs", "1"])
        module.main()
        for label in ("best", "final"):
            assert (checkpoints / f"phase_{phase}_{label}.pt").is_file()
        result = json.loads((job / f"results/phase5/phase_{phase}_results.json").read_text())
        assert result["args"]["epochs"] == 1 and len(result["history"]) == 1
    assert source_db.read_bytes() == before
    assert not list(tmp_path.glob("input.sqlite-*"))
    assert {p.name: p.read_bytes() for p in live.iterdir()} == {"sentinel": b"live"}


def test_l1_and_l2_cli_route_weights_and_epochs(job, tmp_path, monkeypatch):
    import numpy as np
    import torch
    from scripts import train_phase5_l1 as l1, train_phase5_l2 as l2

    checkpoints = job / "checkpoints/phase5"
    player_cache = tmp_path / "live-phase5-cache"
    (player_cache / "players").mkdir(parents=True)
    for name in ("metadata.json", "profiles.npz", "archetypes.npz", "players/7.npz"):
        (player_cache / name).write_bytes(b"read only")
    live = tmp_path / "live-checkpoints"
    live.mkdir()
    (live / "phase1_best.pt").write_bytes(b"live")
    monkeypatch.setattr(l1, "CACHE_DIR", player_cache)
    monkeypatch.setattr(l1, "CHECKPOINT_DIR", live)
    monkeypatch.setattr(l2, "CHECKPOINT_DIR", live)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    def phase1(cfg, *, epochs, device, debug, output_dir):
        assert (epochs, device, debug, output_dir) == (7, "cpu", False, checkpoints)
        l1.save_checkpoint(model, optimizer, epochs, {}, output_dir / "phase1_best.pt")

    def phase2(cfg, *, epochs, device, debug, checkpoint_path, output_dir):
        assert (epochs, device, debug, output_dir) == (9, "cpu", False, checkpoints)
        assert checkpoint_path == output_dir / "phase1_best.pt" and checkpoint_path.is_file()
        l1.save_checkpoint(model, optimizer, epochs, {}, output_dir / "phase2_best.pt")

    monkeypatch.setattr(l1, "train_phase1", phase1)
    monkeypatch.setattr(l1, "train_phase2", phase2)
    monkeypatch.setattr(sys, "argv", ["l1", "--epochs1", "7", "--epochs2", "9", "--device", "cpu"])
    l1.main()
    assert (checkpoints / "phase2_best.pt").is_file()

    wowy = tmp_path / "wowy"
    wowy.mkdir()
    db = wowy / "wowy.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        for table in ("PairwiseWOWY", "LineupStints"):
            conn.execute(f"CREATE TABLE {table} (example INTEGER)")
            conn.execute(f"INSERT INTO {table} VALUES (1)")
        conn.commit()
    before = db.read_bytes()
    monkeypatch.setattr(l2, "L2_CACHE_DIR", wowy)
    monkeypatch.setattr(l2, "WOWY_DB_PATH", db)
    vectors = job / "data/l2_cache/l1_vectors"
    vectors.mkdir(parents=True)
    np.savez(vectors / "7.npz", game_ids=["g"], ability=[[1]], uncertainty=[[1]], archetype_weights=[[1]])

    def train(cfg, *, epochs, device, test_mode, workspace):
        assert (epochs, device, test_mode) == (8, "cpu", False)
        assert workspace.vectors == vectors and workspace.checkpoints == checkpoints
        assert set(l2.load_l1_vectors(workspace.vectors)) == {7}
        l2.save_checkpoint(model, optimizer, epochs, {}, workspace.checkpoints / "l2_best.pt", {7: 1})

    monkeypatch.setattr(l2, "train", train)
    monkeypatch.setattr(sys, "argv", ["l2", "--epochs", "8", "--device", "cpu"])
    l2.main()
    assert (checkpoints / "l2_best.pt").is_file()
    assert {p.name: p.read_bytes() for p in wowy.iterdir()} == {"wowy.sqlite": before}
    assert {p.name: p.read_bytes() for p in live.iterdir()} == {"phase1_best.pt": b"live"}
    assert all(p.read_bytes() == b"read only" for p in player_cache.rglob("*") if p.is_file())
