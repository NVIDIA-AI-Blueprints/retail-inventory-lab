# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify project discovery and CLI behavior in fresh processes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _environment(tmp_path: Path) -> dict[str, str]:
    """Isolate operator paths without overriding the project registries under test."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("AGENT_")}
    env["AGENT_ROOT"] = str(tmp_path / "operator")
    env["AGENT_CONFIG"] = str(tmp_path / "missing-config.yaml")
    return env


@pytest.mark.parametrize("nested", [False, True])
def test_examples_project_loads_its_own_state_and_artifacts(tmp_path: Path, nested: bool) -> None:
    """Issue #112: an examples project is independent of the containing Git repository."""
    repo = tmp_path / "repository"
    (repo / ".git").mkdir(parents=True)
    project = repo / "examples"
    registry = project / ".arena/experiments"
    registry.mkdir(parents=True)
    (project / "plans").mkdir()
    (project / "plans/example.md").write_text("# Example plan\n", encoding="utf-8")
    (project / "src/example").mkdir(parents=True)
    (project / "src/example/README.md").write_text("# Example results\n", encoding="utf-8")
    (registry / "experiment-example.json").write_text(
        json.dumps(
            {
                "id": "experiment-example",
                "name": "Example",
                "plan_md_path": "plans/example.md",
                "src_dir_path": "src/example",
                "run_dir_path": "runs/example",
                "report_md_path": "src/example/README.md",
            }
        ),
        encoding="utf-8",
    )
    cwd = project / "src/example" if nested else project

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json; from inventory_arena import config; "
            "from inventory_arena.services.experiments import ExperimentService; "
            # Reading records needs no subagent service.
            "config.require_project_root(); service = ExperimentService.from_config(subagents=None); "
            "record = service.get('experiment-example'); "
            "print(json.dumps({'root': str(config.REPO_ROOT), 'store': str(config.EXPERIMENT_STORE), "
            "'pid': str(config.ARENA_PID), 'key': config.REPO_KEY, "
            "'plan': service.read_artifact(record.plan_md_path), "
            "'report': service.read_artifact(record.report_md_path)}))",
        ],
        cwd=cwd,
        env=_environment(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )

    data = json.loads(result.stdout)
    assert data["root"] == str(project.resolve())
    assert data["store"] == str(registry.resolve())
    assert data["key"].startswith("examples-")
    assert data["pid"] == str(tmp_path / "operator/projects" / data["key"] / "arena.pid")
    assert data["plan"] == "# Example plan"
    assert data["report"] == "# Example results"
    assert not (repo / ".arena").exists()
    assert not (project / ".git").exists()


@pytest.mark.parametrize(
    "arguments",
    [
        ["start"],
        ["restart"],
        ["run"],
        ["stop"],
        ["status"],
        ["project", "status"],
        ["project", "update"],
    ],
)
def test_project_commands_require_arena_marker(tmp_path: Path, arguments: list[str]) -> None:
    """Project commands report initialization guidance instead of creating accidental state."""
    (tmp_path / ".git").mkdir()

    result = subprocess.run(
        [sys.executable, "-m", "inventory_arena.cli", *arguments],
        cwd=tmp_path,
        env=_environment(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "No Arena project found" in result.stderr
    assert "inventory-arena project init" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / ".arena").exists()


def test_removed_clear_command_preserves_state(tmp_path: Path) -> None:
    """The removed command cannot delete a project marker or its records."""
    state = tmp_path / ".arena"
    state.mkdir()
    marker = state / ".gitkeep"
    marker.touch()

    result = subprocess.run(
        [sys.executable, "-m", "inventory_arena.cli", "project", "clear", "--yes"],
        cwd=tmp_path,
        env=_environment(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "No such command 'clear'" in result.stderr
    assert marker.is_file()
