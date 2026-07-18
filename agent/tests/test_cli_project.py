"""Tests for Inventory Agent project commands."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest
from click.testing import CliRunner

from inventory_agent.cli import project as project_cli
from inventory_agent.cli.runtime import main
from inventory_agent.experiments.models import Experiment, ExperimentStatus
from inventory_agent.experiments.service import ExperimentService
from inventory_agent.utilities.registry import Registry


@pytest.fixture(autouse=True)
def isolated_git_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep project initialization independent of developer Git settings."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def test_project_init_creates_and_commits_project(tmp_path: Path) -> None:
    """Project initialization creates the complete skeleton and first commit."""
    subprocess.run(["git", "config", "--global", "user.name", "Inventory Agent Test"], check=True)
    subprocess.run(["git", "config", "--global", "user.email", "inventory-agent@example.com"], check=True)
    project = tmp_path / "inventory-project"

    result = CliRunner().invoke(main, ["project", "init", str(project)])

    assert result.exit_code == 0, result.output
    assert {path.relative_to(project) for path in project.rglob("*") if path.name != ".git"} >= {
        Path(".agents"),
        Path(".agents/skills"),
        Path(".agents/skills/.gitkeep"),
        Path(".vscode"),
        Path(".vscode/extensions.json"),
        Path(".vscode/settings.json"),
        Path("plans"),
        Path("plans/.gitkeep"),
        Path("runs"),
        Path("runs/.gitkeep"),
        Path("src"),
        Path("src/.gitkeep"),
    }
    assert json.loads((project / ".vscode" / "extensions.json").read_text()) == {
        "recommendations": ["duclvz.acp-pro"]
    }
    assert json.loads((project / ".vscode" / "settings.json").read_text()) == {
        "acpPro.agents": {
            "Inventory Agent": {
                "command": "inventory-agent",
                "args": ["acp"],
            }
        },
        "acpPro.defaultAgent": "Inventory Agent",
    }
    assert _git(project, "log", "-1", "--pretty=%s") == "Initialize Inventory Agent project"
    assert _git(project, "branch", "--show-current") == "main"
    assert _git(project, "status", "--porcelain") == ""
    assert "\n\nNext steps:\n\n" in result.output
    assert f"cd {project}" in result.output


def test_project_init_defaults_to_current_empty_directory() -> None:
    """The default project path is the current directory."""
    runner = CliRunner()
    with runner.isolated_filesystem():
        result = runner.invoke(main, ["project", "init"])
        root = Path.cwd()

        assert result.exit_code == 0, result.output
        assert (root / ".git").is_dir()
        assert (root / ".vscode" / "settings.json").is_file()


def test_project_init_rejects_nonempty_directory(tmp_path: Path) -> None:
    """Project initialization never modifies a nonempty directory."""
    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "keep.txt"
    marker.write_text("keep", encoding="utf-8")

    result = CliRunner().invoke(main, ["project", "init", str(existing)])

    assert result.exit_code == 1
    assert "project directory must be empty" in result.output
    assert marker.read_text(encoding="utf-8") == "keep"
    assert not (existing / ".git").exists()


def test_project_init_adds_files_without_modifying_existing_git_repository(tmp_path: Path) -> None:
    """An existing empty Git repository receives files without Git commands."""
    project = tmp_path / "existing-repository"
    project.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=project, check=True)

    result = CliRunner().invoke(main, ["project", "init", str(project)])

    assert result.exit_code == 0, result.output
    assert (project / ".vscode" / "settings.json").is_file()
    status = _git(project, "status", "--porcelain")
    assert "?? .vscode/" in status
    assert all(line.startswith("??") for line in status.splitlines())


def test_project_init_skips_commit_when_git_identity_is_missing(tmp_path: Path) -> None:
    """Missing Git identity leaves generated files staged with a warning."""
    project = tmp_path / "uncommitted-project"

    result = CliRunner().invoke(main, ["project", "init", str(project)])

    assert result.exit_code == 0, result.output
    assert "initial commit skipped" in result.output
    assert f"git -C {project} config --local user.name 'Your Name'" in result.output
    assert f"git -C {project} config --local user.email you@example.com" in result.output
    assert f"git -C {project} commit -m 'Initialize Inventory Agent project'" in result.output
    assert all(line.startswith("A ") for line in _git(project, "status", "--porcelain").splitlines())


def test_project_init_returns_only_the_missing_identity_command(tmp_path: Path) -> None:
    """The warning omits setup commands for configured identity values."""
    subprocess.run(["git", "config", "--global", "user.name", "Configured User"], check=True)
    project = tmp_path / "missing-email-project"

    result = CliRunner().invoke(main, ["project", "init", str(project)])

    assert result.exit_code == 0, result.output
    assert "config --local user.name" not in result.output
    assert f"git -C {project} config --local user.email you@example.com" in result.output


def test_project_status_prints_static_ascii_kanban(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Project status prints persisted experiments in lifecycle columns."""
    service, registry = _experiment_service(tmp_path)
    registry.save(
        Experiment(
            id="experiment-draft",
            name="Draft policy",
            status=ExperimentStatus.DRAFT,
        )
    )
    registry.save(
        Experiment(
            id="experiment-evaluate",
            name="Evaluate policy",
            status=ExperimentStatus.EVALUATE,
        )
    )
    monkeypatch.setattr(project_cli.ExperimentService, "from_config", lambda: service)

    result = CliRunner().invoke(main, ["project", "status"])

    assert result.exit_code == 0, result.output
    assert "Experiment Kanban" in result.output
    assert "+" in result.output
    assert "Draft (1)" in result.output
    assert "Evaluate (1)" in result.output
    assert "Draft policy" in result.output
    assert "Evaluate policy" in result.output


def test_project_status_json_preserves_columns_and_orders_recent_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JSON output is an ordered machine-readable board snapshot."""
    service, registry = _experiment_service(tmp_path)
    for experiment in (
        Experiment(
            id="experiment-older",
            name="Older",
            updated_at=datetime(2026, 1, 1, tzinfo=UTC),
        ),
        Experiment(
            id="experiment-newer",
            name="Newer",
            updated_at=datetime(2026, 1, 2, tzinfo=UTC),
        ),
    ):
        registry.save(experiment)
    monkeypatch.setattr(project_cli.ExperimentService, "from_config", lambda: service)

    result = CliRunner().invoke(main, ["project", "status", "--json"])

    assert result.exit_code == 0, result.output
    columns = json.loads(result.output)["columns"]
    assert [column["status"] for column in columns] == [status.value for status in ExperimentStatus]
    assert [experiment["id"] for experiment in columns[0]["experiments"]] == [
        "experiment-newer",
        "experiment-older",
    ]


def _experiment_service(tmp_path: Path) -> tuple[ExperimentService, Registry[Experiment]]:
    """Build an isolated experiment service for project command tests."""
    registry = Registry(
        tmp_path / "experiments",
        record_type=Experiment,
        key=lambda experiment: experiment.id,
    )
    service = ExperimentService(
        registry=registry,
        repo_root=tmp_path,
    )
    return service, registry


def _git(project: Path, *args: str) -> str:
    """Run a read-only Git assertion command."""
    return subprocess.run(
        ["git", *args],
        cwd=project,
        capture_output=True,
        check=True,
        text=True,
    ).stdout.strip()
