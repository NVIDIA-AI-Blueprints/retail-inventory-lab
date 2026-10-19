# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create, update, and inspect Inventory Agent project repositories."""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import click
from rich import box
from rich.console import Console, Group
from rich.table import Table

from .. import config
from .project_setup import (
    AGENT_LAUNCH_COMMANDS,
    AGENT_TYPES,
    configured_harnesses,
    create_project_files,
    reinstall_project_guidance,
    write_mcp_config,
)

if TYPE_CHECKING:
    from ..services.experiments.models import Experiment, ExperimentStatusDetail

_INITIAL_COMMIT_MESSAGE = "Initialize Inventory Agent project"
_INVENTORY_LAB_REQUIREMENT = (
    "inventory-lab @ "
    "git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git@main#subdirectory=inventory-lab"
)
_CUOPT_SKILLS = (
    "cuopt-install",
    "cuopt-multi-objective-exploration",
    "cuopt-numerical-optimization-api",
    "cuopt-numerical-optimization-formulation",
    "cuopt-routing-api-python",
    "cuopt-server-api-python",
)


@click.group("project")
def project_group() -> None:
    """Create and operate Inventory Agent projects."""


@project_group.command("init")
@click.argument(
    "arguments",
    metavar="AGENT_TYPE... [PATH]",
    nargs=-1,
)
def project_init(arguments: tuple[str, ...]) -> None:
    """Initialize a project for one or more manager harnesses."""
    agent_types, path = _parse_project_init_arguments(arguments)

    # Resolve required tools and repository state before creating any files.
    project_root = path.expanduser().resolve()
    existing_git_repository = (project_root / ".git").exists()
    existing_entries = (
        [entry for entry in project_root.iterdir() if entry.name != ".git"] if project_root.exists() else []
    )
    populated_without_git = bool(existing_entries) and not existing_git_repository
    git = shutil.which("git")
    uv = shutil.which("uv")
    npx = shutil.which("npx")
    if uv is None:
        raise click.ClickException("uv is required to initialize a project")
    if not existing_git_repository and git is None:
        raise click.ClickException("git is required to initialize a project")
    if npx is None:
        raise click.ClickException("npx (Node.js and npm) is required to install NVIDIA cuOpt skills")

    # Preserve existing contents and create only a missing target directory.
    if not project_root.exists():
        try:
            project_root.mkdir(parents=True)
        except OSError as exc:
            raise click.ClickException(f"unable to create project directory {project_root}: {exc}") from exc

    # Initialize new repositories consistently and inspect their effective identity.
    git_identity_commands: list[str] = []
    if not existing_git_repository:
        assert git is not None
        if not populated_without_git:
            for command in (
                _git_name_command(git, project_root),
                _git_email_command(git, project_root),
            ):
                if command is not None:
                    git_identity_commands.append(command)
        _run_git(git, project_root, "init", "--quiet", "--initial-branch=main")

    # Initialize an independent non-package project only when one is not present.
    if not (project_root / "pyproject.toml").exists():
        _run_uv(uv, project_root, "init", "--bare", "--no-workspace", "--vcs", "none", ".")

    # Ignore uv's environment before installation and materialize the skeleton.
    try:
        create_project_files(project_root, agent_types)
    except OSError as exc:
        raise click.ClickException(f"unable to create project files in {project_root}: {exc}") from exc

    # Install only the canonical remote package and forbid local project discovery.
    _run_uv(
        uv,
        project_root,
        "add",
        "--raw",
        "--no-workspace",
        "--no-install-project",
        "--no-install-workspace",
        "--no-install-local",
        _INVENTORY_LAB_REQUIREMENT,
    )

    # Fetch upstream skills rather than maintaining copies in the project template.
    _install_cuopt_skills(npx, project_root, agent_types)

    # Stage new projects and commit only when Git has a complete identity.
    if not existing_git_repository and not populated_without_git:
        assert git is not None
        _run_git(git, project_root, "add", "--all")
        if git_identity_commands:
            commands = "\n".join(f"  {command}" for command in git_identity_commands)
            click.echo(
                f"Warning: initial commit skipped because Git identity is not configured.\n\n"
                f"Run:\n\n{commands}\n"
                f"  git -C {shlex.quote(str(project_root))} commit -m {shlex.quote(_INITIAL_COMMIT_MESSAGE)}",
                err=True,
            )
        else:
            _run_git(
                git, project_root, "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", _INITIAL_COMMIT_MESSAGE
            )
    elif populated_without_git:
        click.echo(
            "Existing files were preserved and were not staged or committed. "
            "Review the initialized repository before committing.",
            err=True,
        )
    # Direct the user into the configured project and selected manager clients.
    if len(agent_types) == 1:
        launch_commands = f"  {AGENT_LAUNCH_COMMANDS[agent_types[0]]}  # Launch the selected manager"
    else:
        launch_commands = "\n".join(
            f"  {AGENT_LAUNCH_COMMANDS[agent_type]}  # Launch {agent_type}" for agent_type in agent_types
        )
    click.echo(
        f"Configured Inventory Agent project in {project_root}\n\n"
        f"Next steps:\n\n"
        f"  cd {shlex.quote(str(project_root))}\n"
        "  inventory-arena start  # Start Arena\n"
        f"{launch_commands}"
    )


@project_group.command("update")
def project_update() -> None:
    """Reinstall managed guidance and verify detected harness MCP configs."""
    project_root = config.REPO_ROOT.resolve()
    if not (project_root / ".git").exists():
        raise click.ClickException("project update must run inside an initialized Git repository")

    # Replace only Inventory Agent-owned guidance while retaining custom sibling skills.
    try:
        reinstall_project_guidance(project_root)
        harnesses = configured_harnesses(project_root)
        for agent_type in harnesses:
            write_mcp_config(project_root, agent_type)
    except OSError as exc:
        raise click.ClickException(f"unable to update project files in {project_root}: {exc}") from exc

    harness_summary = ", ".join(harnesses) if harnesses else "none found"
    click.echo(
        f"Updated Inventory Agent project guidance in {project_root}.\n"
        f"Verified harness MCP configuration: {harness_summary}."
    )


@project_group.command("status")
@click.option("--json", "json_output", is_flag=True, help="Emit machine-readable JSON.")
def project_status(json_output: bool) -> None:
    """Print a snapshot of the project experiment board."""
    # Read persisted state directly without starting application services.
    from ..services.experiments.service import ExperimentService

    service = ExperimentService.from_config()
    statuses = service.list_statuses()
    experiments = service.list_all()

    # Keep structured output separate from the human-oriented board renderer.
    if json_output:
        click.echo(json.dumps(_kanban_payload(statuses, experiments)))
        return

    Console().print(_kanban_table(statuses, experiments))


@project_group.command("clear")
@click.option("-y", "--yes", is_flag=True, help="Skip the confirmation prompt.")
def project_clear(yes: bool) -> None:
    """Delete all Inventory Agent state for the current project."""
    project_state_root = _validated_project_state_root()
    if not project_state_root.exists():
        click.echo(f"No Inventory Agent project state exists at {project_state_root}")
        return

    if not yes:
        click.confirm(
            "Permanently delete this project's experiments, subagent jobs, and judge state? "
            "Repository files and shared Inventory Agent configuration, secrets, and logs are preserved. "
            "Stop running Inventory Agent processes for this project before continuing.",
            abort=True,
        )

    try:
        shutil.rmtree(project_state_root)
    except OSError as exc:
        raise click.ClickException(f"unable to clear project state {project_state_root}: {exc}") from exc
    click.echo(f"Cleared Inventory Agent project state for {config.REPO_ROOT.resolve()}\nRemoved {project_state_root}")


def _validated_project_state_root() -> Path:
    """Return the current project state after enforcing its deletion boundary."""
    projects_root = (config.AGENT_ROOT / "projects").expanduser().resolve()
    project_state_root = config.PROJECT_STATE_ROOT.expanduser().resolve()
    if project_state_root == projects_root or project_state_root.parent != projects_root:
        raise click.ClickException(
            f"refusing to clear unsafe project state path {project_state_root}; "
            f"expected one direct child of {projects_root}"
        )
    return project_state_root


def _kanban_payload(
    statuses: list[ExperimentStatusDetail],
    experiments: list[Experiment],
) -> dict[str, object]:
    """Return the ordered board as a JSON-safe object."""
    return {
        "columns": [
            {
                **status.model_dump(mode="json"),
                "experiments": [
                    experiment.model_dump(mode="json") for experiment in _experiments_for_status(experiments, status)
                ],
            }
            for status in statuses
        ]
    }


def _kanban_table(
    statuses: list[ExperimentStatusDetail],
    experiments: list[Experiment],
) -> Group:
    """Build a static ASCII kanban table."""
    tables = [
        _kanban_table_section(statuses[offset : offset + 3], experiments, title=offset == 0)
        for offset in range(0, len(statuses), 3)
    ]
    return Group(*tables)


def _kanban_table_section(
    statuses: list[ExperimentStatusDetail],
    experiments: list[Experiment],
    *,
    title: bool,
) -> Table:
    """Build one terminal-width row of the ASCII kanban board."""
    # Group cards before calculating column labels and row count.
    grouped = [_experiments_for_status(experiments, status) for status in statuses]
    table = Table(title="Experiment Kanban" if title else None, box=box.ASCII, expand=True)
    for status, column in zip(statuses, grouped, strict=True):
        table.add_column(f"{status.label} ({len(column)})", overflow="fold")

    # Preserve the board shape when the project has no experiments.
    row_count = max((len(column) for column in grouped), default=0)
    if row_count == 0:
        table.add_row(*("-" for _status in statuses))
        return table

    # Align cards by their position within each lifecycle column.
    for row_index in range(row_count):
        table.add_row(
            *(
                f"{column[row_index].name}\n{column[row_index].id}" if row_index < len(column) else ""
                for column in grouped
            )
        )
    return table


def _experiments_for_status(
    experiments: list[Experiment],
    status: ExperimentStatusDetail,
) -> list[Experiment]:
    """Return one board column ordered by most recent update."""
    return sorted(
        (experiment for experiment in experiments if experiment.status == status.status),
        key=lambda experiment: (experiment.updated_at, experiment.id),
        reverse=True,
    )


def _parse_project_init_arguments(arguments: tuple[str, ...]) -> tuple[tuple[str, ...], Path]:
    """Separate leading harness names from the optional destination path."""
    agent_types: list[str] = []
    remaining = list(arguments)
    while remaining and remaining[0].lower() in AGENT_TYPES:
        agent_type = remaining.pop(0).lower()
        if agent_type not in agent_types:
            agent_types.append(agent_type)

    if not agent_types:
        supported = ", ".join(AGENT_TYPES)
        raise click.UsageError(f"AGENT_TYPE must be one of: {supported}")
    if len(remaining) > 1:
        raise click.UsageError("PATH must follow all AGENT_TYPE values")

    path = Path(remaining[0]) if remaining else Path(".")
    return tuple(agent_types), path


def _git_name_command(git: str, project_root: Path) -> str | None:
    """Return the project-local Git name command when it is needed."""
    if _git_config_exists(git, project_root, "user.name"):
        return None
    return f"git -C {shlex.quote(str(project_root))} config --local user.name {shlex.quote('Your Name')}"


def _git_email_command(git: str, project_root: Path) -> str | None:
    """Return the project-local Git email command when it is needed."""
    if _git_config_exists(git, project_root, "user.email"):
        return None
    return f"git -C {shlex.quote(str(project_root))} config --local user.email you@example.com"


def _git_config_exists(git: str, project_root: Path, key: str) -> bool:
    """Return whether an effective Git configuration value exists."""
    # Run outside a repository so only system and user configuration apply.
    result = subprocess.run(
        [git, "config", "--get", key],
        cwd=project_root,
        capture_output=True,
        check=False,
        text=True,
    )
    return result.returncode == 0 and bool(result.stdout.strip())


def _run_git(git: str, project_root: Path, *args: str) -> None:
    """Run one Git command and surface concise initialization errors."""
    # Capture command output so failed initialization stays concise.
    result = subprocess.run(
        [git, *args],
        cwd=project_root,
        capture_output=True,
        check=False,
        text=True,
    )
    if result.returncode == 0:
        return

    # Prefer Git's own diagnostic when one is available.
    detail = result.stderr.strip() or result.stdout.strip() or f"exit status {result.returncode}"
    raise click.ClickException(f"git {' '.join(args)} failed: {detail}")


def _install_cuopt_skills(npx: str, project_root: Path, agent_types: tuple[str, ...]) -> None:
    """Install NVIDIA's cuOpt skills into the selected project harnesses."""
    # dcode shares Claude's project configuration; Copilot uses its upstream CLI name.
    aliases = {"dcode": "claude-code", "vscode-copilot": "github-copilot"}
    targets = dict.fromkeys(aliases.get(agent_type, agent_type) for agent_type in agent_types)
    command = [npx, "--yes", "skills@latest", "add", "NVIDIA/cuopt", "--skill", *_CUOPT_SKILLS]
    for target in targets:
        command.extend(("--agent", target))
    command.append("--yes")

    # Keep upstream progress visible and fail before staging an incomplete project.
    try:
        result = subprocess.run(command, cwd=project_root, check=False)
    except OSError as exc:
        raise click.ClickException(f"unable to install NVIDIA cuOpt skills: {exc}") from exc
    if result.returncode != 0:
        raise click.ClickException(f"NVIDIA cuOpt skills installation failed with exit status {result.returncode}")


def _run_uv(uv: str, project_root: Path, *args: str) -> None:
    """Run one uv command with output attached to the current terminal."""
    # Inherit the terminal streams so dependency resolution and installation remain visible.
    result = subprocess.run(
        [uv, *args],
        cwd=project_root,
        check=False,
    )
    if result.returncode == 0:
        return

    # uv has already printed its diagnostic, so retain only the status in Click's error.
    raise click.ClickException(f"uv {' '.join(args)} failed with exit status {result.returncode}")
