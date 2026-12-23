from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import pytest

from src.forecast_jobs.service import ForecastJobService, InvalidJob, Operation


@pytest.fixture
def private():
    with TemporaryDirectory() as directory:
        yield Path(directory) / "forecast"


def api_and_layouts():
    api = import_module("src.forecast_runtime.activation")
    layout = api.BundleLayout
    return api, {
        "train_linear": layout("linear", "output/linear", ("model.joblib", "metadata.json")),
        "train_phase3": layout("phase3", ".", (
            "checkpoints/best.pt", "checkpoints/config.yaml", "cache/game_features.pt",
        )),
        "train_phase5": layout("phase5", "stage", ("l1/model.pt", "l2/model.pt")),
    }


def stage(root, relative_paths):
    for relative in relative_paths:
        file = root / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(relative.encode())


def wait(service, operation, params, expected):
    run_id = service.submit(operation, params)
    deadline = monotonic() + 5
    while monotonic() < deadline:
        row = service.get_job(run_id)
        if row["state"] not in {"queued", "running"}:
            assert row["state"] == expected
            assert row["progress"] == (100 if expected == "succeeded" else 0)
            assert row["error"] == (None if expected == "succeeded" else "operation_failed")
            assert row["logs"] == []
            return run_id
        sleep(0.01)
    pytest.fail("forecast job did not finish")


def test_real_worker_selects_runs_without_copying_artifacts(private, capsys):
    api, layouts = api_and_layouts()
    assert api.active_bundle_paths(private, layouts) == {}
    assert not private.exists()
    operations = {
        name: Operation(lambda params: params, lambda ctx, params, layout=layout:
                        stage(ctx.root / layout.root, layout.artifacts))
        for name, layout in layouts.items()
    }
    service = ForecastJobService(private, operations | {
        "activate": api.activation_operation(private, lambda key: service.get_job(key), layouts),
    })
    service.start()
    try:
        selected = {}
        for name in (*layouts, "train_linear"):
            layout = layouts[name]
            run_id = wait(service, name, {}, "succeeded")
            root = private / "runs" / run_id / layout.root
            before = {key: ((root / key).read_bytes(), (root / key).stat().st_mtime_ns)
                      for key in layout.artifacts}
            assert api.active_bundle_paths(private, layouts) == selected
            wait(service, "activate", {"run_id": run_id}, "succeeded")
            selected[layout.model] = root
            assert api.active_bundle_paths(private, layouts) == selected
            assert {key: ((root / key).read_bytes(), (root / key).stat().st_mtime_ns)
                    for key in layout.artifacts} == before
        assert (selected["phase3"] / "cache/game_features.pt").read_bytes() == b"cache/game_features.pt"
        assert {p.name for p in private.iterdir()} == {"runs", "jobs.sqlite3", "active-bundles.json"}
    finally:
        service.close()
    assert api.active_bundle_paths(private, layouts) == selected
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("params", [
    {}, {"run_id": None}, {"run_id": True}, {"run_id": "a" * 31},
    {"run_id": "A" * 32}, {"run_id": "a" * 32 + "\n"}, {"run_id": "../other"},
    {"run_id": "a" * 32, "model": "linear"}, {"run_id": "a" * 32, "path": "output"},
])
def test_invalid_submission_does_not_lookup_or_enqueue(private, params, capsys):
    api, layouts = api_and_layouts()
    operation = api.activation_operation(private, lambda _: pytest.fail("unexpected lookup"), layouts)
    service = ForecastJobService(private, {"activate": operation})
    service.start()
    try:
        with pytest.raises(InvalidJob, match="^invalid params$"):
            service.submit("activate", params)
        assert service.list_jobs() == []
        assert list((private / "runs").iterdir()) == []
        assert api.active_bundle_paths(private, layouts) == {}
        assert not (private / "active-bundles.json").exists()
    finally:
        service.close()
    assert capsys.readouterr() == ("", "")


def link_or_skip(link, target):
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"symlinks unavailable: {exc}")


@pytest.mark.parametrize("fault", ["unknown", "different-id", "queued", "running", "failed", "interrupted",
                                   "non-training", "missing-cache", "empty-cache", "cache-directory",
                                   "cache-link", "directory-link", "run-link", "replace-failure"])
def test_failed_activation_keeps_previous_manifest_and_bundles(private, fault, monkeypatch, capsys):
    api, layouts = api_and_layouts()
    old, new = "a" * 32, "b" * 32
    runs = private / "runs"
    old_root = runs / old / layouts["train_linear"].root
    stage(old_root, layouts["train_linear"].artifacts)
    rows = {old: {"run_id": old, "operation": "train_linear", "state": "succeeded"},
            new: {"run_id": new, "operation": "train_phase3", "state": "succeeded"}}
    run = runs / new
    outside = private.parent / "outside"
    files = layouts["train_phase3"].artifacts
    if fault == "run-link":
        stage(outside, files)
        link_or_skip(run, outside)
    else:
        stage(run, files[:2])
        cache = run / files[2]
        if fault == "cache-link":
            stage(outside, files[2:])
            cache.parent.mkdir()
            link_or_skip(cache, outside / files[2])
        elif fault == "directory-link":
            stage(outside, files[2:])
            link_or_skip(cache.parent, outside / "cache")
        elif fault == "cache-directory":
            cache.mkdir(parents=True)
        elif fault != "missing-cache":
            stage(run, files[2:])
            if fault == "empty-cache":
                cache.write_bytes(b"")
    if fault == "unknown":
        rows.pop(new)
    elif fault == "different-id":
        rows[new]["run_id"] = old
    elif fault == "non-training":
        rows[new]["operation"] = "generate_predictions"
    elif fault in {"queued", "running", "failed", "interrupted"}:
        rows[new]["state"] = fault

    service = ForecastJobService(private, {"activate": api.activation_operation(private, rows.get, layouts)})
    service.start()
    try:
        wait(service, "activate", {"run_id": old}, "succeeded")
        manifest = private / "active-bundles.json"
        before = manifest.read_bytes(), manifest.stat().st_mtime_ns
        root_entries = set(private.iterdir())
        if fault == "replace-failure":
            def fail_replace(source, target):
                assert Path(source).parent == target.parent == private
                assert target == manifest
                assert api.active_bundle_paths(private, layouts) == {"linear": old_root}
                raise OSError("replace failed")
            monkeypatch.setattr(api.os, "replace", fail_replace)
        wait(service, "activate", {"run_id": new}, "failed")
        assert (manifest.read_bytes(), manifest.stat().st_mtime_ns) == before
        assert api.active_bundle_paths(private, layouts) == {"linear": old_root}
        assert set(private.iterdir()) == root_entries
        assert (old_root / "model.joblib").read_bytes() == b"model.joblib"
    finally:
        service.close()
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("fault", ["invalid-json", "unsafe-id", "unknown-layout", "duplicate-model",
                                   "changed-file", "manifest-link"])
def test_reader_fails_closed_on_invalid_selection_without_writing(private, fault, capsys):
    api, layouts = api_and_layouts()
    key = "a" * 32
    manifest = private / "active-bundles.json"
    stage(private / "runs" / key / "output/linear", ("model.joblib", "metadata.json"))
    entry = f'"linear": {{"operation": "train_linear", "run_id": "{key}"}}'
    payload = {
        "invalid-json": "{",
        "unsafe-id": "{" + entry.replace(key, "../outside") + "}",
        "unknown-layout": "{" + entry.replace("train_linear", "train_unknown") + "}",
        "duplicate-model": "{" + entry + "," + entry + "}",
    }.get(fault, "{" + entry + "}")
    if fault == "changed-file":
        (private / "runs" / key / "output/linear/model.joblib").write_bytes(b"")
    if fault == "manifest-link":
        outside = private.parent / "outside.json"
        outside.write_text(payload, encoding="utf-8")
        link_or_skip(manifest, outside)
    else:
        manifest.write_text(payload, encoding="utf-8")
    before = set(private.iterdir())
    with pytest.raises(ValueError):
        api.active_bundle_paths(private, layouts)
    assert set(private.iterdir()) == before
    assert manifest.read_text(encoding="utf-8") == payload
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("path", ["../outside", "/absolute", "C:/outside", "output/../cache",
                                  "output\\other", "artifact.pt:stream", "aux.txt", "file."])
def test_layout_rejects_unsafe_bundle_roots_and_artifact_names(private, path, capsys):
    api, _ = api_and_layouts()
    with pytest.raises(ValueError):
        api.BundleLayout("linear", path, ("model.pt",))
    with pytest.raises(ValueError):
        api.BundleLayout("linear", ".", (path,))
    assert not private.exists()
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("damage", ["missing", "empty", "invalid-name"])
def test_phase5_expands_on_activation_and_rechecks_on_read(private, damage, capsys):
    from src.forecast_runtime.phase5 import phase5_bundle_layout

    api, layouts = api_and_layouts()
    first_id, second_id = "a" * 32, "b" * 32
    root = "artifacts/phase5"
    fixed = ("l1.pt", "l2.pt", "l3l4.pt", "metadata.json", "profiles.npz", "archetypes.npz")
    calls = []

    def expand(bundle):
        calls.append(bundle)
        return phase5_bundle_layout(bundle)

    layouts["train_phase5"] = api.BundleLayout("phase5", root, fixed, expand=expand)
    first, second = (private / "runs" / run_id / root for run_id in (first_id, second_id))
    for bundle in (first, second):
        stage(bundle, (*fixed, "l1_vectors/1.npz", "l1_vectors/2.npz"))
        (bundle / "l1_vectors/summary.json").write_text(json.dumps({
            "n_errors": 0, "n_skipped": 0, "n_players": 2, "n_processed": 2,
        }), encoding="utf-8")

    def damage_vector(bundle):
        vector = bundle / "l1_vectors/2.npz"
        if damage == "missing":
            vector.rename(bundle / "removed-vector.npz")
        elif damage == "empty":
            vector.write_bytes(b"")
        else:
            vector.rename(vector.with_name("not-a-player.npz"))

    def get_job(run_id):
        assert run_id in {first_id, second_id}
        return {"run_id": run_id, "operation": "train_phase5", "state": "succeeded"}

    service = ForecastJobService(private, {"activate": api.activation_operation(private, get_job, layouts)})
    service.start()
    try:
        wait(service, "activate", {"run_id": first_id}, "succeeded")
        assert api.active_bundle_paths(private, layouts) == {"phase5": first}
        manifest = private / "active-bundles.json"
        before = manifest.read_bytes(), manifest.stat().st_mtime_ns, set(private.iterdir())
        assert json.loads(before[0]) == {"phase5": {"run_id": first_id, "operation": "train_phase5"}}
        damage_vector(second)
        wait(service, "activate", {"run_id": second_id}, "failed")
        assert api.active_bundle_paths(private, layouts) == {"phase5": first}
        damage_vector(first)
        with pytest.raises(ValueError):
            api.active_bundle_paths(private, layouts)
        assert calls == [first, first, second, first, first]
        assert (manifest.read_bytes(), manifest.stat().st_mtime_ns, set(private.iterdir())) == before
    finally:
        service.close()
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("fault", ["missing-root", "empty-static", "changed-model", "changed-root",
                                   "missing-vector", "empty-vector", "linked-vector"])
def test_expansion_cannot_bypass_static_or_dynamic_validation(private, fault, capsys):
    api, _ = api_and_layouts()
    run_id = "a" * 32
    root = "artifacts/phase5"
    bundle = private / "runs" / run_id / root
    vector = "l1_vectors/1.npz"
    calls = []

    def expand(path):
        calls.append(path)
        return api.BundleLayout("linear" if fault == "changed-model" else "phase5",
                                "elsewhere" if fault == "changed-root" else root, (vector,))

    if fault != "missing-root":
        stage(bundle, ("l1.pt",))
    if fault == "empty-static":
        (bundle / "l1.pt").write_bytes(b"")
    if fault in {"changed-model", "changed-root", "empty-vector"}:
        stage(bundle, (vector,))
        if fault == "empty-vector":
            (bundle / vector).write_bytes(b"")
    if fault == "linked-vector":
        stage(private.parent, ("external.npz",))
        (bundle / vector).parent.mkdir()
        link_or_skip(bundle / vector, private.parent / "external.npz")

    layout = api.BundleLayout("phase5", root, ("l1.pt",), expand=expand)
    layouts = {"train_phase5": layout}

    def get_job(key):
        return {"run_id": key, "operation": "train_phase5", "state": "succeeded"}

    service = ForecastJobService(private, {"activate": api.activation_operation(private, get_job, layouts)})
    service.start()
    try:
        wait(service, "activate", {"run_id": run_id}, "failed")
        assert calls == ([] if fault in {"missing-root", "empty-static"} else [bundle])
        assert api.active_bundle_paths(private, layouts) == {}
        assert {p.name for p in private.iterdir()} == {"runs", "jobs.sqlite3"}
    finally:
        service.close()
    assert capsys.readouterr() == ("", "")
