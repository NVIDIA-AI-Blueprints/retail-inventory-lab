# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project confinement, relative artifact input, and relocation behavior."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from inventory_arena.helpers import resolve_project_path
from inventory_arena.services.experiments.models import Experiment
from inventory_arena.services.experiments.service import ExperimentService
from inventory_arena.services.registry import Registry
from pipeline_test_utils import FakeSubagents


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
    path = tmp_path / "plans/experiment.md" if absolute else Path("plans/experiment.md")

    resolved = resolve_project_path(tmp_path, path)
    assert resolved.relative_to(tmp_path) == Path("plans/experiment.md")
    assert resolved == tmp_path / "plans/experiment.md"


def test_project_paths_reject_external_paths_and_symlinks(tmp_path: Path) -> None:
    """Resolved containment rejects absolute, traversal, and symlink escapes."""
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "escape").symlink_to(outside, target_is_directory=True)

    for path in (outside / "report.md", Path("../outside/report.md"), Path("escape/new/report.md")):
        with pytest.raises(ValueError, match="outside the project root"):
            resolve_project_path(root, path)


def test_experiment_state_survives_relocation_and_nested_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Copied state resolves plans and reports against the new checkout."""
    source = tmp_path / "original"
    service = ExperimentService.from_config(
        subagents=FakeSubagents(source), registry_path=source / ".arena/experiments", repo_root=source,
    )
    experiment = service.create(name="Portable", slug="portable")
    assert experiment.report_md_path is not None
    service.artifact_path(experiment.report_md_path).write_text("# Measured result\n", encoding="utf-8")
    service.artifact_path(experiment.plan_md_path).write_text("# Plan\n", encoding="utf-8")
    record = next((source / ".arena/experiments").glob("*.json"))
    assert json.loads(record.read_text())["report_md_path"] == "src/portable/README.md"

    destination = tmp_path / "moved"
    shutil.copytree(source, destination)
    shutil.rmtree(source)
    monkeypatch.chdir(destination / "src/portable")
    reloaded = ExperimentService.from_config(
        subagents=FakeSubagents(destination), registry_path=destination / ".arena/experiments",
        repo_root=destination,
    )
    restored = reloaded.get(experiment.id)
    assert reloaded.read_artifact(restored.report_md_path) == "# Measured result"
    reloaded.artifact_path(restored.plan_md_path).write_text("# Updated after moving\n", encoding="utf-8")
    assert (destination / "plans/portable.md").read_text() == "# Updated after moving\n"


def test_experiment_creation_rejects_symlink_before_writing(tmp_path: Path) -> None:
    """Standard artifact directories cannot escape the project through symlinks."""
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "src").symlink_to(outside, target_is_directory=True)
    service = ExperimentService.from_config(
        subagents=FakeSubagents(root), registry_path=root / ".arena/experiments", repo_root=root,
    )

    with pytest.raises(ValueError, match="outside the project root"):
        service.create(name="Escape", slug="escape")
    assert not list(outside.iterdir())
    assert not (root / "plans").exists()
    assert not service.list_all()


def test_existing_registry_rejects_external_report_before_use(tmp_path: Path) -> None:
    """Loading local state cannot silently authorize reading an external file."""
    registry = Registry(tmp_path / ".arena/experiments", record_type=Experiment, key=lambda record: record.id)
    record = Experiment(
        name="External", plan_md_path=Path("plans/a.md"), src_dir_path=Path("src/a"), run_dir_path=Path("runs/a"),
        report_md_path=tmp_path.parent / "external.md",
    )
    registry.save(record)
    service = ExperimentService(registry=registry, subagents=FakeSubagents(tmp_path), repo_root=tmp_path)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="outside the project root"):
        service.read_artifact(record.report_md_path)
