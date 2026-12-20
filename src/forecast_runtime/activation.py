"""Select isolated NBA training bundles without changing live model artifacts."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path, PureWindowsPath
import re
import stat
from tempfile import NamedTemporaryFile
from typing import Any

from src.forecast_jobs.service import JobContext, Operation


_MANIFEST = "active-bundles.json"
_RUN_ID = re.compile(r"[0-9a-f]{32}")  # ForecastJobService uses uuid4().hex.
_IDENTIFIER = re.compile(r"[a-z][a-z0-9_-]{0,63}")
_COMPONENT = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")


def _relative_parts(path: str) -> tuple[str, ...]:
    parts = tuple(path.split("/"))
    if any(not _COMPONENT.fullmatch(part) or part.endswith(".") or
           PureWindowsPath(part).is_reserved() for part in parts):
        raise ValueError("unsafe bundle path")
    return parts


@dataclass(frozen=True)
class BundleLayout:
    """Fixed artifact allowlist for one training operation.

    Use slash-separated paths: `root` is relative to the training run directory
    (`.` selects the run directory itself), and `artifacts` are relative to
    that root. For Phase3, choose a common root covering the checkpoint,
    resolved config, and matching cache, and list all required files there.

    A server-owned `expand` callback may discover run-specific artifacts. It
    receives the bundle root after validation of the static files and must
    return a concrete layout for the same model and root. It must be read-only
    and check any additional paths itself before opening or traversing them.
    """

    model: str
    root: str
    artifacts: tuple[str, ...]
    expand: Callable[[Path], BundleLayout] | None = None

    def __post_init__(self) -> None:
        if not _IDENTIFIER.fullmatch(self.model):
            raise ValueError("invalid bundle model identifier")
        if self.root != ".":
            _relative_parts(self.root)
        if not isinstance(self.artifacts, tuple) or not self.artifacts:
            raise ValueError("a bundle must declare required artifacts")
        for artifact in self.artifacts:
            _relative_parts(artifact)


def _is_run_id(value: object) -> bool:
    return isinstance(value, str) and _RUN_ID.fullmatch(value) is not None


def _validate(params: dict[str, Any]) -> str:
    if set(params) != {"run_id"} or not _is_run_id(params["run_id"]):
        raise ValueError("activation requires only a valid run_id")
    return params["run_id"]


def _private_root(path: Path) -> Path:
    root = Path(path).absolute()
    if ".." in root.parts:
        raise ValueError("invalid private Forecast root")
    return root


def _entry(path: Path, *, directory: bool) -> os.stat_result:
    info = path.lstat()
    # Windows junctions and other reparse points are not ordinary directories/files.
    expected_type = stat.S_ISDIR if directory else stat.S_ISREG
    if (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not expected_type(info.st_mode)):
        raise ValueError("invalid Forecast directory or file")
    return info


def _check_artifacts(bundle: Path, artifacts: tuple[str, ...]) -> None:
    for artifact in artifacts:
        *directories, filename = _relative_parts(artifact)
        folder = bundle
        for part in directories:
            folder /= part
            _entry(folder, directory=True)
        if not _entry(folder / filename, directory=False).st_size:
            raise ValueError("training bundle has an empty artifact")


def _bundle_path(root: Path, run_id: str, layout: BundleLayout) -> Path:
    try:
        _entry(root, directory=True)
        bundle = root
        bundle_parts = () if layout.root == "." else _relative_parts(layout.root)
        for part in ("runs", run_id, *bundle_parts):
            bundle /= part
            _entry(bundle, directory=True)
        _check_artifacts(bundle, layout.artifacts)
        if layout.expand is not None:
            expanded = layout.expand(bundle)
            if (not isinstance(expanded, BundleLayout) or expanded.model != layout.model
                    or expanded.root != layout.root or expanded.expand is not None):
                raise ValueError("invalid expanded training bundle layout")
            _check_artifacts(bundle, expanded.artifacts)
    except OSError:
        raise ValueError("training bundle is unavailable") from None
    return bundle


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate keys in activation manifest")
    return result


def _read_manifest(root: Path, layouts: Mapping[str, BundleLayout]) -> dict[str, dict[str, str]]:
    manifest = root / _MANIFEST
    try:
        _entry(root, directory=True)
        _entry(manifest, directory=False)
        with manifest.open(encoding="utf-8") as file:
            entries = json.load(file, object_pairs_hook=_unique_object)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError):
        raise ValueError("activation manifest is unreadable") from None
    if not isinstance(entries, dict):
        raise ValueError("invalid activation manifest")
    for model, selection in entries.items():
        if (not isinstance(selection, dict) or set(selection) != {"operation", "run_id"}
                or not _is_run_id(selection["run_id"])):
            raise ValueError("invalid activation manifest entry")
        operation = selection["operation"]
        layout = layouts.get(operation) if isinstance(operation, str) else None
        if layout is None or layout.model != model:
            raise ValueError("activation manifest references an unknown model layout")
    return entries


def _write_manifest(root: Path, entries: dict[str, dict[str, str]]) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root,
                                prefix=f".{_MANIFEST}.", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            json.dump(entries, file, sort_keys=True)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, root / _MANIFEST)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class UnsuccessfulTrainingRun(ValueError):
    """The run ID does not identify a succeeded training job."""


def resolve_training_bundle(
    private_root: Path,
    get_job: Callable[[str], Mapping[str, Any] | None],
    layouts: Mapping[str, BundleLayout],
    run_id: str,
) -> tuple[str, BundleLayout, Path]:
    """Resolve a succeeded training job and its validated private bundle, without activating it."""
    if not _is_run_id(run_id):
        raise ValueError("A valid training run ID is required.")
    job = get_job(run_id)
    if job is None or job.get("run_id") != run_id or job.get("state") != "succeeded":
        raise UnsuccessfulTrainingRun("activation requires a succeeded training run")
    operation = job.get("operation")
    layout = layouts.get(operation) if isinstance(operation, str) else None
    if layout is None:
        raise ValueError("activation requires an allowlisted training operation")
    return operation, layout, _bundle_path(_private_root(private_root), run_id, layout)


def activation_operation(
    private_root: Path,
    get_job: Callable[[str], Mapping[str, Any] | None],
    layouts: Mapping[str, BundleLayout],
) -> Operation[str]:
    """Build a job for the single Forecast worker owning `private_root`.

    `layouts` is a server-owned allowlist keyed by training operation name.
    Finished runs and the private directory are managed by that owner, not
    writable by clients. The job lookup is the service's public snapshot API.
    """
    root = _private_root(private_root)
    allowlist = dict(layouts)

    def run(_context: JobContext, run_id: str) -> None:
        operation, layout, _ = resolve_training_bundle(root, get_job, allowlist, run_id)
        entries = _read_manifest(root, allowlist)
        entries[layout.model] = {"operation": operation, "run_id": run_id}
        _write_manifest(root, entries)

    return Operation(validate=_validate, run=run)


def active_bundle_paths(private_root: Path, layouts: Mapping[str, BundleLayout]) -> dict[str, Path]:
    """Return model-to-bundle roots, or raise ValueError on invalid selections.

    Use the same server-owned layouts as activation. Static and expanded
    artifacts are revalidated; consumers should use those paths, not scan arbitrary files
    or follow paths embedded in artifact contents. An absent manifest selects
    no bundles and this reader never initializes storage.
    """
    root = _private_root(private_root)
    return {
        model: _bundle_path(root, selection["run_id"], layouts[selection["operation"]])
        for model, selection in _read_manifest(root, layouts).items()
    }
