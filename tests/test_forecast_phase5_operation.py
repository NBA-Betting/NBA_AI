"""Exercise the staged operation without launching any trainer."""
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from types import SimpleNamespace

import pytest

from src.forecast_runtime import phase5
from src.phase5.training_workspace import ENV, GAME_FILES, TrainingWorkspace


STAGES = ('train_phase5_l1', 'extract_l1_vectors', 'train_phase5_l2',
          'build_phase5_cache', 'train_phase5_b', 'train_phase5_c')


@pytest.fixture
def job(tmp_path, monkeypatch):
    project = tmp_path / 'project'
    root = tmp_path / 'run'
    root.mkdir()
    (project / 'scripts').mkdir(parents=True)
    for stage in STAGES:
        (project / 'scripts' / f'{stage}.py').touch()
    cache = project / 'data/phase5_cache'
    (cache / 'players').mkdir(parents=True)
    for name in ('metadata.json', 'profiles.npz', 'archetypes.npz', 'players/7.npz', 'players/8.npz'):
        (cache / name).write_text(name)
    wowy = project / 'data/l2_cache/wowy.sqlite'
    wowy.parent.mkdir()
    with closing(sqlite3.connect(wowy)) as db, db:
        for name in ('PairwiseWOWY', 'LineupStints'):
            db.execute(f'CREATE TABLE {name} (marker INTEGER)')
            db.execute(f'INSERT INTO {name} VALUES (1)')
    source = project / 'input.sqlite'
    with closing(sqlite3.connect(source)) as db:
        db.execute('CREATE TABLE Games (marker INTEGER)')
    monkeypatch.setattr(phase5, '_PROJECT_ROOT', project)
    monkeypatch.setattr(phase5, '_database_path', lambda: source)
    monkeypatch.setattr(phase5, 'find_spec', lambda name: object())
    monkeypatch.setattr(phase5, '_cuda_available', lambda: False)
    monkeypatch.setenv(ENV, 'untrusted-inherited-workspace')
    logs, progress, calls = [], [], []
    context = SimpleNamespace(root=root, log=logs.append, progress=progress.append)
    workspace = TrainingWorkspace(root / 'workspace')

    def run(argv, **kwargs):
        assert workspace.root.is_dir()
        assert kwargs['cwd'] == project
        assert kwargs['env'][ENV] == str(workspace.root)
        assert not kwargs['shell'] and not kwargs['check']
        assert all(kwargs[key] == subprocess.DEVNULL for key in ('stdin', 'stdout', 'stderr'))
        assert argv[:3] == [sys.executable, '-I', '-B']
        stage = STAGES[len(calls)]
        assert argv[3] == str(project / 'scripts' / f'{stage}.py')
        calls.append(argv[4:])
        checkpoints = dict(train_phase5_l1=('phase1_best.pt', 'phase2_best.pt'),
                           train_phase5_l2=('l2_best.pt',), train_phase5_b=('phase_b_best.pt',),
                           train_phase5_c=('phase_c_best.pt',))
        for name in checkpoints.get(stage, ()):
            workspace.checkpoints.mkdir(parents=True, exist_ok=True)
            (workspace.checkpoints / name).write_text(name)
        if stage == 'extract_l1_vectors':
            workspace.vectors.mkdir(parents=True)
            for name in ('7.npz', '8.npz'):
                (workspace.vectors / name).write_text(name)
            (workspace.vectors / 'summary.json').write_text(json.dumps({
                'checkpoint': str(workspace.checkpoints / 'phase2_best.pt'),
                'n_players': 2, 'n_processed': 2, 'n_skipped': 0, 'n_errors': 0,
            }))
        if stage == 'build_phase5_cache':
            workspace.games.mkdir(parents=True)
            for name in (*GAME_FILES, 'dates.npy', 'rosters.npy', 'player_to_idx.json', 'coach_mapping.json'):
                (workspace.games / name).write_text(name)
            workspace.database.parent.mkdir()
            workspace.database.write_bytes(b'snapshot')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(phase5.subprocess, 'run', run)
    return SimpleNamespace(project=project, source=source, root=root, workspace=workspace,
                           cache=cache, wowy=wowy, context=context, calls=calls, run=run,
                           logs=logs, progress=progress, operation=phase5.phase5_operation())


def test_catalog_and_pipeline_bundle(job):
    row = phase5.phase5_catalog()
    assert (row['id'], row['kind'], row['enabled'], row['unavailable_reason']) == ('train_phase5', 'train', True, None)
    assert {field['name']: field['default'] for field in row['fields']} == {
        'l1_epochs1': 100, 'l1_epochs2': 60, 'l2_epochs': 30, 'b_epochs': 60,
        'c_epochs': 20, 'b_batch_size': 128, 'c_batch_size': 64, 'device': 'auto',
    }
    params = job.operation.validate(dict(l1_epochs1=1, l1_epochs2=2, l2_epochs=3, b_epochs=4,
                                         c_epochs=5, b_batch_size=6, c_batch_size=7, device='cpu'))
    job.operation.run(job.context, params)
    assert job.calls == [
        ['--phase', 'both', '--epochs1', '1', '--epochs2', '2', '--device', 'cpu'], [],
        ['--epochs', '3', '--device', 'cpu'], [],
        ['--epochs', '4', '--batch-size', '6'], ['--epochs', '5', '--batch-size', '7'],
    ]
    bundle = job.root / 'artifacts/phase5'
    layout = phase5.phase5_bundle_layout(bundle)
    assert (layout.model, layout.root) == ('phase5', 'artifacts/phase5')
    files = {p.relative_to(bundle).as_posix(): p.read_text() for p in bundle.rglob('*') if p.is_file()}
    assert set(layout.artifacts) == set(files)
    assert files.pop('l1_vectors/summary.json') == (job.workspace.vectors / 'summary.json').read_text()
    assert files == {'l1.pt': 'phase2_best.pt', 'l2.pt': 'l2_best.pt', 'l3l4.pt': 'phase_c_best.pt',
                     'metadata.json': 'metadata.json', 'profiles.npz': 'profiles.npz',
                     'archetypes.npz': 'archetypes.npz', 'l1_vectors/7.npz': '7.npz', 'l1_vectors/8.npz': '8.npz'}
    assert job.progress == sorted(job.progress) and job.progress[-1] == 95
    assert job.logs[-1] == 'Phase 5 artifacts staged for manual activation.'
    assert not (job.project / 'models').exists()
    assert os.environ[ENV] == 'untrusted-inherited-workspace'


@pytest.mark.parametrize('params', [[], {'device': 'cuda:1'}, {'device': ['cpu']}, {'output_dir': 'live'},
                                   {'l1_epochs1': True}, {'l1_epochs2': 0}, {'l2_epochs': 1001},
                                   {'b_epochs': '60'}, {'c_epochs': -1}, {'b_batch_size': 0}, {'c_batch_size': 1025}])
def test_rejects_invalid_public_inputs(job, params):
    with pytest.raises(ValueError):
        job.operation.validate(params)
    assert not job.calls and not list(job.root.iterdir())
    assert not job.logs and not job.progress


@pytest.mark.parametrize(('missing', 'reason'), [
    ('scripts/train_phase5_c.py', 'Phase 5 training script is unavailable.'),
    ('data/phase5_cache/archetypes.npz', 'Phase 5 L1 cache is unavailable.'),
    ('data/l2_cache/wowy.sqlite', 'Phase 5 WOWY cache is unavailable.'),
    ('input.sqlite', 'Phase 5 training database is unavailable.'),
])
def test_unavailable_catalog_and_run(job, missing, reason):
    (job.project / missing).unlink()
    row = phase5.phase5_catalog()
    assert row['enabled'] is False and row['unavailable_reason'] == reason
    with pytest.raises(RuntimeError) as error:
        job.operation.run(job.context, job.operation.validate({}))
    assert str(error.value) == reason and job.logs == [reason]
    assert not job.calls and not list(job.root.iterdir()) and not job.progress


def test_wowy_with_pending_wal_is_not_available(job):
    job.wowy.with_name('wowy.sqlite-wal').write_bytes(b'pending')
    row = phase5.phase5_catalog()
    assert (row['enabled'], row['unavailable_reason']) == (False, 'Phase 5 WOWY cache is unavailable.')


def test_explicit_unavailable_cuda_does_not_fall_back(job):
    with pytest.raises(RuntimeError, match=r'^Phase 5 CUDA is unavailable\.$'):
        job.operation.run(job.context, job.operation.validate({'device': 'cuda'}))
    assert job.logs == ['Phase 5 CUDA is unavailable.']
    assert not job.calls and not list(job.root.iterdir())


@pytest.mark.parametrize('start_error', [False, True])
def test_failed_subprocess_stops_chain_and_sanitizes(job, monkeypatch, start_error):
    def run(argv, **kwargs):
        if len(job.calls) == 2:
            if start_error:
                raise OSError('private system path')
            return SimpleNamespace(returncode=12, stdout='secret stdout', stderr='secret stderr')
        return job.run(argv, **kwargs)

    monkeypatch.setattr(phase5.subprocess, 'run', run)
    expected = ('Phase 5 L2 training could not start.' if start_error
                else 'Phase 5 L2 training failed (exit 12).')
    with pytest.raises(RuntimeError) as error:
        job.operation.run(job.context, job.operation.validate({}))
    assert str(error.value) == expected
    assert job.logs == ['Running Phase 5 L1 training.', 'Running Phase 5 vector extraction.',
                        'Running Phase 5 L2 training.', expected]
    assert len(job.calls) == 2 and not (job.root / 'artifacts').exists()


@pytest.mark.parametrize('asset', ['profiles.npz', 'players/7.npz'])
def test_cache_change_stops_chain(job, monkeypatch, asset):
    def run(argv, **kwargs):
        result = job.run(argv, **kwargs)
        if len(job.calls) == 2:
            (job.cache / asset).write_bytes(b'changed cache')
        return result

    monkeypatch.setattr(phase5.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match=r'^Phase 5 source cache changed during training\.$'):
        job.operation.run(job.context, job.operation.validate({}))
    assert job.logs[-1] == 'Phase 5 source cache changed during training.'
    assert len(job.calls) == 2 and not (job.root / 'artifacts').exists()


def test_preexisting_workspace_is_never_reused(job):
    job.workspace.root.mkdir()
    sentinel = job.workspace.root / 'sentinel'
    sentinel.write_text('old run')
    with pytest.raises(RuntimeError, match=r'^Phase 5 could not initialize a fresh workspace\.$'):
        job.operation.run(job.context, job.operation.validate({}))
    assert not job.calls and sentinel.read_text() == 'old run'
    assert not (job.root / 'artifacts').exists()


def test_incomplete_extraction_stops_before_l2(job, monkeypatch):
    def run(argv, **kwargs):
        result = job.run(argv, **kwargs)
        if len(job.calls) == 2:
            (job.workspace.vectors / '8.npz').unlink()
        return result

    monkeypatch.setattr(phase5.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match=r'^Phase 5 vector extraction did not produce a complete output\.$'):
        job.operation.run(job.context, job.operation.validate({}))
    assert len(job.calls) == 2 and not (job.root / 'artifacts').exists()


def test_missing_final_checkpoint_cannot_publish(job, monkeypatch):
    def run(argv, **kwargs):
        result = job.run(argv, **kwargs)
        if len(job.calls) == 6:
            (job.workspace.checkpoints / 'phase_c_best.pt').unlink()
        return result

    monkeypatch.setattr(phase5.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match=r'^Phase 5 C training did not produce a complete output\.$'):
        job.operation.run(job.context, job.operation.validate({}))
    assert len(job.calls) == 6 and not (job.root / 'artifacts').exists()
