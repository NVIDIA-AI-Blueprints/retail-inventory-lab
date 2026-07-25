"""Tests for Inventory Agent project commands."""

from __future__ import annotations

import json
import os
import subprocess
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest
from click.testing import CliRunner

from inventory_agent.cli import project as project_cli
from inventory_agent.cli.runtime import main
from inventory_agent.services.experiments.models import Experiment, ExperimentStatus
from inventory_agent.services.experiments.service import ExperimentService
from inventory_agent.services.registry import Registry


@pytest.fixture(autouse=True)
def isolated_git_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep project initialization independent of developer Git settings."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


@pytest.fixture(autouse=True)
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide an offline uv subprocess that materializes representative files."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / "uv"
    executable.write_text(
        """#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
with Path(os.environ["FAKE_UV_LOG"]).open("a", encoding="utf-8") as log:
    log.write(json.dumps(args) + "\\n")

if os.environ.get("FAKE_UV_FAIL") == args[0]:
    print(f"simulated uv {args[0]} failure", file=sys.stderr)
    raise SystemExit(17)

root = Path.cwd()
if args[0] == "init":
    (root / "pyproject.toml").write_text(
        '[project]\\nname = "inventory-project"\\nversion = "0.1.0"\\n'
        'requires-python = ">=3.11"\\ndependencies = []\\n',
        encoding="utf-8",
    )
elif args[0] == "add":
    requirement = args[-1]
    (root / "pyproject.toml").write_text(
        '[project]\\nname = "inventory-project"\\nversion = "0.1.0"\\n'
        f'requires-python = ">=3.11"\\ndependencies = [{json.dumps(requirement)}]\\n',
        encoding="utf-8",
    )
    (root / "uv.lock").write_text("version = 1\\n", encoding="utf-8")
    environment = root / ".venv"
    environment.mkdir()
    (environment / "installed-from-remote").touch()
else:
    raise SystemExit(f"unexpected uv command: {args}")
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    log_path = tmp_path / "uv-commands.jsonl"
    monkeypatch.setenv("FAKE_UV_LOG", str(log_path))
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return log_path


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
        Path(".agents/skills/inventory-policy-development/SKILL.md"),
        Path(".agents/skills/run-slurm-cluster/SKILL.md"),
        Path(".agents/skills/run-slurm-cluster/scripts/submit_slurm_job.sh"),
        Path(".agents/skills/run-slurm-cluster/scripts/sync_to_cluster.sh"),
        Path(".vscode"),
        Path(".vscode/extensions.json"),
        Path(".vscode/settings.json"),
        Path("configs"),
        Path("configs/.gitkeep"),
        Path("plans"),
        Path("plans/.gitkeep"),
        Path("reports"),
        Path("reports/.gitkeep"),
        Path("runs"),
        Path("runs/.gitkeep"),
        Path("src"),
        Path("src/.gitkeep"),
        Path("AGENTS.md"),
        Path(".gitignore"),
        Path("pyproject.toml"),
        Path("uv.lock"),
        Path(".venv"),
    }
    assert json.loads((project / ".vscode" / "extensions.json").read_text()) == {
        "recommendations": ["formulahendry.acp-client"]
    }
    assert json.loads((project / ".vscode" / "settings.json").read_text()) == {
        "acp.agents": {
            "Inventory Lab": {
                "command": "inventory-agent",
                "args": ["acp"],
            }
        }
    }
    assert (project / "AGENTS.md").read_text(encoding="utf-8") == ""
    assert "project-level `pyproject.toml`" in (
        project / ".agents" / "skills" / "inventory-policy-development" / "SKILL.md"
    ).read_text(encoding="utf-8")
    assert os.access(
        project / ".agents" / "skills" / "run-slurm-cluster" / "scripts" / "submit_slurm_job.sh",
        os.X_OK,
    )
    assert _git(project, "log", "-1", "--pretty=%s") == "Initialize Inventory Agent project"
    assert _git(project, "branch", "--show-current") == "main"
    assert _git(project, "status", "--porcelain") == ""
    assert _git(project, "ls-files", ".venv") == ""
    project_data = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    assert project_data["project"]["dependencies"] == [project_cli._INVENTORY_LAB_REQUIREMENT]
    assert "build-system" not in project_data
    assert "tool" not in project_data
    assert "\n\nNext steps:\n\n" in result.output
    assert f"cd {project}" in result.output
    assert "uv run python" in result.output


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


def test_project_init_requires_uv_before_creating_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing uv executable fails before creating a new project."""
    project = tmp_path / "missing-uv"
    git = project_cli.shutil.which("git")
    monkeypatch.setattr(project_cli.shutil, "which", lambda name: git if name == "git" else None)

    result = CliRunner().invoke(main, ["project", "init", str(project)])

    assert result.exit_code == 1
    assert "uv is required" in result.output
    assert not project.exists()


def test_project_init_uses_standalone_remote_only_uv_commands(tmp_path: Path, fake_uv: Path) -> None:
    """uv initialization cannot discover or install local workspace packages."""
    project = tmp_path / "uv-command-project"

    result = CliRunner().invoke(main, ["project", "init", str(project)])

    assert result.exit_code == 0, result.output
    commands = [json.loads(line) for line in fake_uv.read_text(encoding="utf-8").splitlines()]
    assert commands == [
        ["init", "--bare", "--no-workspace", "--vcs", "none", "."],
        [
            "add",
            "--raw",
            "--no-workspace",
            "--no-install-project",
            "--no-install-workspace",
            "--no-install-local",
            project_cli._INVENTORY_LAB_REQUIREMENT,
        ],
    ]
    serialized_commands = json.dumps(commands)
    assert str(Path(__file__).parents[2] / "inventory-lab") not in serialized_commands
    assert "path =" not in (project / "pyproject.toml").read_text(encoding="utf-8")


def test_project_init_uv_failure_prevents_initial_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed dependency installation surfaces uv's error without committing."""
    project = tmp_path / "failed-uv-project"
    monkeypatch.setenv("FAKE_UV_FAIL", "add")

    result = CliRunner().invoke(main, ["project", "init", str(project)])

    assert result.exit_code == 1
    assert "simulated uv add failure" in result.output
    head = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=project,
        capture_output=True,
        check=False,
        text=True,
    )
    assert head.returncode != 0


def test_project_init_adds_files_without_modifying_existing_git_repository(tmp_path: Path) -> None:
    """An existing empty Git repository receives files without Git commands."""
    project = tmp_path / "existing-repository"
    project.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=project, check=True)

    result = CliRunner().invoke(main, ["project", "init", str(project)])

    assert result.exit_code == 0, result.output
    assert (project / ".vscode" / "settings.json").is_file()
    assert (project / "pyproject.toml").is_file()
    assert (project / "uv.lock").is_file()
    status = _git(project, "status", "--porcelain")
    assert "?? .vscode/" in status
    assert "?? pyproject.toml" in status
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
            id="experiment-develop",
            name="Develop policy",
            status=ExperimentStatus.DEVELOP,
        )
    )
    monkeypatch.setattr(project_cli.ExperimentService, "from_config", lambda: service)

    result = CliRunner().invoke(main, ["project", "status"])

    assert result.exit_code == 0, result.output
    assert "Experiment Kanban" in result.output
    assert "+" in result.output
    assert "Draft (1)" in result.output
    assert "Develop (1)" in result.output
    assert "Draft policy" in result.output
    assert "Develop policy" in result.output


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


def test_project_clear_removes_only_current_project_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Project clear deletes scoped agent state without touching repository or global files."""
    repository = tmp_path / "repository"
    repository.mkdir()
    repository_marker = repository / "keep.txt"
    repository_marker.write_text("keep", encoding="utf-8")
    agent_root = tmp_path / "agent-root"
    global_marker = agent_root / "AGENTS.md"
    global_marker.parent.mkdir()
    global_marker.write_text("global memory", encoding="utf-8")
    project_state = agent_root / "projects" / "repository-key"
    project_state.mkdir(parents=True)
    for relative_path in (
        Path("checkpoints.db"),
        Path("judge_checkpoints.db"),
        Path("chat_history"),
        Path("experiments/cache.db"),
        Path("subagents/cache.db"),
        Path("judge_inbox/cache.db"),
    ):
        target = project_state / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("state", encoding="utf-8")
    monkeypatch.setattr(project_cli.config, "AGENT_ROOT", agent_root)
    monkeypatch.setattr(project_cli.config, "PROJECT_STATE_ROOT", project_state)
    monkeypatch.setattr(project_cli.config, "REPO_ROOT", repository)

    result = CliRunner().invoke(main, ["project", "clear", "--yes"])

    assert result.exit_code == 0, result.output
    assert not project_state.exists()
    assert repository_marker.read_text(encoding="utf-8") == "keep"
    assert global_marker.read_text(encoding="utf-8") == "global memory"
    assert f"Cleared Inventory Agent project state for {repository}" in result.output
    assert f"Removed {project_state}" in result.output


def test_project_clear_requires_confirmation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Declining project-state deletion leaves every file intact."""
    agent_root = tmp_path / "agent-root"
    project_state = agent_root / "projects" / "repository-key"
    project_state.mkdir(parents=True)
    marker = project_state / "checkpoints.db"
    marker.write_text("state", encoding="utf-8")
    monkeypatch.setattr(project_cli.config, "AGENT_ROOT", agent_root)
    monkeypatch.setattr(project_cli.config, "PROJECT_STATE_ROOT", project_state)

    result = CliRunner().invoke(main, ["project", "clear"], input="n\n")

    assert result.exit_code == 1
    assert marker.read_text(encoding="utf-8") == "state"


def test_project_clear_rejects_unsafe_state_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Project clear cannot delete the shared projects directory."""
    agent_root = tmp_path / "agent-root"
    projects_root = agent_root / "projects"
    projects_root.mkdir(parents=True)
    marker = projects_root / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(project_cli.config, "AGENT_ROOT", agent_root)
    monkeypatch.setattr(project_cli.config, "PROJECT_STATE_ROOT", projects_root)

    result = CliRunner().invoke(main, ["project", "clear", "--yes"])

    assert result.exit_code == 1
    assert "refusing to clear unsafe project state path" in result.output
    assert marker.read_text(encoding="utf-8") == "keep"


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
