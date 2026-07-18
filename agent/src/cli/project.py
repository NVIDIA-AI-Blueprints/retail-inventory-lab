"""Create and initialize Inventory Agent project repositories."""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from pathlib import Path

import click
from rich import box
from rich.console import Console, Group
from rich.table import Table

from ..experiments.models import Experiment, ExperimentStatusDetail
from ..experiments.service import ExperimentService

_INITIAL_COMMIT_MESSAGE = "Initialize Inventory Agent project"
_KEEP_DIRECTORIES = (
    Path(".agents/skills"),
    Path("plans"),
    Path("runs"),
    Path("src"),
)
_VSCODE_EXTENSIONS = {"recommendations": ["duclvz.acp-pro"]}
_VSCODE_SETTINGS = {
    "acpPro.agents": {
        "Inventory Agent": {
            "command": "inventory-agent",
            "args": ["acp"],
        }
    },
    "acpPro.defaultAgent": "Inventory Agent",
}


@click.group("project")
def project_group() -> None:
    """Create and operate Inventory Agent projects."""


@project_group.command("init")
@click.argument(
    "path",
    default=".",
    type=click.Path(path_type=Path, file_okay=False, dir_okay=True),
)
def project_init(path: Path) -> None:
    """Create a project in an empty directory or empty Git repository."""
    # Resolve repository state before creating any files.
    project_root = path.expanduser().resolve()
    existing_git_repository = (project_root / ".git").exists()
    git = shutil.which("git")
    if not existing_git_repository and git is None:
        raise click.ClickException("git is required to initialize a project")

    # Accept a new directory or an existing repository with an empty worktree.
    if project_root.exists():
        existing_entries = [entry for entry in project_root.iterdir() if entry.name != ".git"]
        if existing_entries:
            raise click.ClickException(f"project directory must be empty: {project_root}")
    else:
        try:
            project_root.mkdir(parents=True)
        except OSError as exc:
            raise click.ClickException(f"unable to create project directory {project_root}: {exc}") from exc

    # Initialize new repositories consistently and inspect their effective identity.
    missing_git_identity: list[str] = []
    if not existing_git_repository:
        assert git is not None
        missing_git_identity = _missing_git_identity(git, project_root)
        _run_git(git, project_root, "init", "--quiet", "--initial-branch=main")

    # Materialize the project skeleton after repository setup succeeds.
    try:
        _create_project_files(project_root)
    except OSError as exc:
        raise click.ClickException(f"unable to create project files in {project_root}: {exc}") from exc

    # Stage new projects and commit only when Git has a complete identity.
    if not existing_git_repository:
        assert git is not None
        _run_git(git, project_root, "add", "--all")
        if missing_git_identity:
            missing = ", ".join(missing_git_identity)
            click.echo(f"Warning: initial commit skipped because Git {missing} is not configured.", err=True)
        else:
            _run_git(
                git, project_root, "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", _INITIAL_COMMIT_MESSAGE
            )
    click.echo(
        f"Initialized Inventory Agent project in {project_root}\n\n"
        f"Next steps:\n\n"
        f"  cd {shlex.quote(str(project_root))}\n"
        "  inventory-agent  # Start CLI chat\n"
        "  code .           # Open in VS Code"
    )


@project_group.command("status")
@click.option("--json", "json_output", is_flag=True, help="Emit machine-readable JSON.")
def project_status(json_output: bool) -> None:
    """Print a snapshot of the project experiment board."""
    # Read persisted state directly without starting application services.
    service = ExperimentService.from_config()
    statuses = service.list_statuses()
    experiments = service.list_all()

    # Keep structured output separate from the human-oriented board renderer.
    if json_output:
        click.echo(json.dumps(_kanban_payload(statuses, experiments)))
        return

    Console().print(_kanban_table(statuses, experiments))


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
                    experiment.model_dump(mode="json")
                    for experiment in _experiments_for_status(experiments, status)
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
                f"{column[row_index].name}\n{column[row_index].id}"
                if row_index < len(column)
                else ""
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


def _create_project_files(project_root: Path) -> None:
    """Create the standard project directories and VS Code configuration."""
    # Keep otherwise-empty workflow directories under source control.
    for directory in _KEEP_DIRECTORIES:
        target = project_root / directory
        target.mkdir(parents=True)
        (target / ".gitkeep").touch()

    # Configure ACP Pro to discover Inventory Agent in VS Code.
    vscode_dir = project_root / ".vscode"
    vscode_dir.mkdir()
    _write_json(vscode_dir / "extensions.json", _VSCODE_EXTENSIONS)
    _write_json(vscode_dir / "settings.json", _VSCODE_SETTINGS)


def _write_json(path: Path, value: object) -> None:
    """Write deterministic project configuration JSON."""
    path.write_text(f"{json.dumps(value, indent=2)}\n", encoding="utf-8")


def _missing_git_identity(git: str, project_root: Path) -> list[str]:
    """Return effective Git identity settings that are not configured."""
    # Run outside a repository so only system and user configuration apply.
    result = subprocess.run(
        [git, "config", "--get-regexp", r"^user\.(name|email)$"],
        cwd=project_root,
        capture_output=True,
        check=False,
        text=True,
    )

    # Count only nonempty configured values as a usable identity.
    configured: set[str] = set()
    for line in result.stdout.splitlines():
        key, _, value = line.partition(" ")
        if value.strip():
            configured.add(key)
    return [key for key in ("user.name", "user.email") if key not in configured]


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
