# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project confinement, relocation, and startup migration behavior."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from inventory_agent.config import _repo_key
from inventory_agent.project_paths import ProjectPaths
from inventory_agent.project_state import migrate_project_state
from inventory_agent.services.experiments.models import Experiment
from inventory_agent.services.experiments.service import ExperimentService
from inventory_agent.services.inbox.models import JudgeInboxItem
from inventory_agent.services.registry import Registry
from inventory_agent.services.subagents.models import SubagentJob


@pytest.mark.parametrize("absolute", [False, True])
def test_project_paths_normalize_input_from_nested_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    absolute: bool,
) -> None:
    """Input paths use the project root regardless of the current directory."""
    nested = tmp_path / "nested"
    nested.mkdir()
    monkeypatch.chdir(nested)
    paths = ProjectPaths(tmp_path)
    path = tmp_path / "plans/experiment.md" if absolute else Path("plans/experiment.md")

    assert paths.relative(path) == Path("plans/experiment.md")
    assert paths.resolve(path) == tmp_path / "plans/experiment.md"


def test_project_paths_reject_external_paths_and_symlinks(tmp_path: Path) -> None:
    """Resolved containment rejects absolute, traversal, and symlink escapes."""
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "escape").symlink_to(outside, target_is_directory=True)
    paths = ProjectPaths(root)

    for path in (outside / "report.md", Path("../outside/report.md"), Path("escape/new/report.md")):
        with pytest.raises(ValueError, match="outside the project root"):
            paths.resolve(path)


def test_experiment_state_survives_relocation_and_nested_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Copied state resolves plans and reports against the new checkout."""
    source = tmp_path / "original"
    service = ExperimentService.from_config(registry_path=source / ".arena/experiments", repo_root=source)
    experiment = service.create(name="Portable", slug="portable")
    assert experiment.report_md_path is not None
    service.artifact_path(experiment.report_md_path).write_text("# Measured result\n", encoding="utf-8")
    service.update_plan(experiment.id, "# Plan")
    record = next((source / ".arena/experiments").glob("*.json"))
    assert json.loads(record.read_text())["report_md_path"] == "src/portable/README.md"

    destination = tmp_path / "moved"
    shutil.copytree(source, destination)
    shutil.rmtree(source)
    monkeypatch.chdir(destination / "src/portable")
    reloaded = ExperimentService.from_config(registry_path=destination / ".arena/experiments", repo_root=destination)
    restored = reloaded.get(experiment.id)
    assert reloaded.read_artifact(restored.report_md_path) == "# Measured result"
    reloaded.update_plan(experiment.id, "# Updated after moving")
    assert (destination / "plans/portable.md").read_text() == "# Updated after moving\n"


def test_experiment_creation_rejects_symlink_before_writing(tmp_path: Path) -> None:
    """Standard artifact directories cannot escape the project through symlinks."""
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "src").symlink_to(outside, target_is_directory=True)
    service = ExperimentService.from_config(registry_path=root / ".arena/experiments", repo_root=root)

    with pytest.raises(ValueError, match="outside the project root"):
        service.create(name="Escape", slug="escape")
    assert not list(outside.iterdir())
    assert not (root / "plans").exists()
    assert not service.list_all()


def _legacy_state(tmp_path: Path) -> tuple[Path, Path, dict[str, Path], Path]:
    """Create representative legacy registries with absolute artifact references."""
    root = tmp_path / "repo"
    root.mkdir()
    legacy = tmp_path / "agent-root/projects/old-key"
    experiment = Experiment(id="experiment-one", name="Legacy", report_md_path=root / "src/legacy/README.md")
    job = SubagentJob(
        run_id="run-one", subagent="developer", prompt="Run", response_path=str(root / "responses/one.md")
    )
    item = JudgeInboxItem(
        event_id="run-one",
        experiment_id=experiment.id,
        sequence=1,
        payload={"response_path": str(root / "responses/one.md")},
    )
    for name, record, key in (
        ("experiments", experiment, experiment.id),
        ("subagents", job, job.run_id),
        ("judge_inbox", item, item.event_id),
    ):
        directory = legacy / name
        directory.mkdir(parents=True)
        (directory / f"{key}.json").write_text(record.model_dump_json(), encoding="utf-8")
    pid = legacy / "arena.pid"
    pid.write_text(json.dumps({"pid": os.getpid(), "working_directory": str(root)}), encoding="utf-8")
    stores = {name: root / ".arena" / name for name in ("experiments", "subagents", "judge_inbox")}
    return root, legacy, stores, pid


def test_migration_imports_all_registries_and_preserves_pid(tmp_path: Path) -> None:
    """Startup migration preserves IDs and pending work while making paths portable."""
    root, legacy, stores, pid = _legacy_state(tmp_path)

    migrate_project_state(root, legacy, stores, pid)

    experiment = json.loads((stores["experiments"] / "experiment-one.json").read_text())
    job = json.loads((stores["subagents"] / "run-one.json").read_text())
    inbox = json.loads((stores["judge_inbox"] / "run-one.json").read_text())
    assert experiment["report_md_path"] == "src/legacy/README.md"
    assert job["response_path"] == "responses/one.md"
    assert inbox["payload"]["response_path"] == "responses/one.md"
    assert inbox["consumed_at"] is None
    assert pid.is_file()
    assert not (root / ".arena/arena.pid").exists()
    assert all(not (legacy / name).exists() for name in stores)
    migrate_project_state(root, legacy, stores, pid)
    assert json.loads((stores["experiments"] / "experiment-one.json").read_text()) == experiment


@pytest.mark.parametrize("failure", ["outside", "invalid", "filename", "conflict", "divergent", "symlink"])
def test_migration_preserves_source_and_destination_on_validation_failure(tmp_path: Path, failure: str) -> None:
    """Migration rejects unsafe paths, invalid records, and conflicting histories without loss."""
    root, legacy, stores, pid = _legacy_state(tmp_path)
    record = legacy / "experiments/experiment-one.json"
    if failure == "outside":
        data = json.loads(record.read_text())
        data["report_md_path"] = str(tmp_path / "outside/report.md")
        record.write_text(json.dumps(data), encoding="utf-8")
    elif failure == "invalid":
        record.write_text('{"unexpected": "invalid"}', encoding="utf-8")
    elif failure == "filename":
        record.rename(record.with_name("wrong-id.json"))
    elif failure in {"conflict", "divergent"}:
        stores["experiments"].mkdir(parents=True)
        other = Experiment(id="experiment-one" if failure == "conflict" else "other", name="Other")
        (stores["experiments"] / f"{other.id}.json").write_text(other.model_dump_json(), encoding="utf-8")
    else:
        outside = tmp_path / "external-store"
        outside.mkdir()
        (root / ".arena").mkdir()
        stores["experiments"].symlink_to(outside, target_is_directory=True)
    before = {file.relative_to(legacy): file.read_bytes() for file in legacy.rglob("*.json")}
    destination_before = {file.relative_to(root): file.read_bytes() for file in root.rglob("*.json")}

    with pytest.raises(ValueError):
        migrate_project_state(root, legacy, stores, pid)

    assert {file.relative_to(legacy): file.read_bytes() for file in legacy.rglob("*.json")} == before
    assert {file.relative_to(root): file.read_bytes() for file in root.rglob("*.json")} == destination_before
    assert not list(root.glob(".arena-migration-*"))


def test_migration_leaves_explicit_store_overrides_untouched(tmp_path: Path) -> None:
    """An explicitly selected store is not replaced by a legacy default."""
    root, legacy, stores, pid = _legacy_state(tmp_path)
    stores = {name: tmp_path / "custom" / name for name in stores}

    migrate_project_state(root, legacy, stores, pid)

    assert (legacy / "experiments/experiment-one.json").is_file()
    assert not (root / ".arena").exists()


def test_migration_rejects_live_legacy_daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A different live writer must stop before migration."""
    root, legacy, stores, pid = _legacy_state(tmp_path)
    pid.write_text(json.dumps({"pid": os.getpid() + 1000}), encoding="utf-8")
    monkeypatch.setattr(os, "kill", lambda *_args: None)

    with pytest.raises(ValueError, match="Stop the running Arena"):
        migrate_project_state(root, legacy, stores, pid)
    assert (legacy / "experiments/experiment-one.json").is_file()


def test_existing_registry_rejects_external_report_before_use(tmp_path: Path) -> None:
    """Loading local state cannot silently authorize reading an external file."""
    registry = Registry(tmp_path / ".arena/experiments", record_type=Experiment, key=lambda record: record.id)
    registry.save(Experiment(name="External", report_md_path=tmp_path.parent / "external.md"))

    with pytest.raises(ValueError, match="outside the project root"):
        ExperimentService(registry=registry, repo_root=tmp_path)


def test_existing_absolute_artifact_input_is_persisted_relative(tmp_path: Path) -> None:
    """Absolute paths inside the project are normalized when a service loads them."""
    registry = Registry(tmp_path / ".arena/experiments", record_type=Experiment, key=lambda record: record.id)
    experiment = Experiment(name="Absolute input", report_md_path=tmp_path / "src/report.md")
    registry.save(experiment)

    service = ExperimentService(registry=registry, repo_root=tmp_path)

    assert service.get(experiment.id).report_md_path == Path("src/report.md")
    record = next((tmp_path / ".arena/experiments").glob("*.json"))
    assert json.loads(record.read_text())["report_md_path"] == "src/report.md"


def test_bootstrap_migrates_before_loading_services(tmp_path: Path) -> None:
    """Real startup from a nested directory loads the migrated project registries."""
    root, legacy, _stores, pid = _legacy_state(tmp_path)
    (root / ".git").mkdir()
    nested = root / "nested"
    nested.mkdir()
    agent_root = legacy.parent.parent
    pid.unlink()
    legacy.rename(legacy.parent / _repo_key(root))
    config = agent_root / "config.yaml"
    config.write_text(
        "judge: {model: {url: 'http://localhost:11434/v1', name: test}}\nsubagents: {developer: {type: codex}}\n",
        encoding="utf-8",
    )
    env = {key: value for key, value in os.environ.items() if not key.startswith("AGENT_")}
    env.update(AGENT_ROOT=str(agent_root), AGENT_CONFIG=str(config))

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import asyncio, json; from inventory_agent.core import Application; "
            "app = asyncio.run(Application.bootstrap()); "
            "print(json.dumps(app.experiment_service.get('experiment-one').model_dump(mode='json')))",
        ],
        cwd=nested,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert json.loads(result.stdout)["report_md_path"] == "src/legacy/README.md"
    assert (root / ".arena/subagents/run-one.json").is_file()
    assert not (agent_root / "projects" / _repo_key(root) / "experiments").exists()
