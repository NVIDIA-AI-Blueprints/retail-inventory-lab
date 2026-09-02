"""Create and initialize Inventory Agent project repositories."""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import tomllib
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import TYPE_CHECKING

import click
from rich import box
from rich.console import Console, Group
from rich.table import Table

from .. import config

if TYPE_CHECKING:
    from ..services.experiments.models import Experiment, ExperimentStatusDetail

_INITIAL_COMMIT_MESSAGE = "Initialize Inventory Agent project"
_INVENTORY_LAB_REQUIREMENT = (
    "inventory-lab @ "
    "git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git@main#subdirectory=inventory-lab"
)
_PROJECT_TEMPLATE = files("inventory_agent").joinpath("project_template")
_AGENT_LAUNCH_COMMANDS = {
    "codex": "codex",
    "claude-code": "claude",
    "dcode": "dcode",
    "opencode": "opencode",
    "zed": "zed .",
    "cursor": "cursor .",
    "gemini-cli": "gemini",
    "vscode-copilot": "code .",
}
_AGENT_TYPES = tuple(_AGENT_LAUNCH_COMMANDS)
_ARENA_MCP_URL = "http://127.0.0.1:8080/mcp"
_READ_ONLY_ARENA_TOOLS = (
    "list_experiments",
    "get_experiment",
    "get_experiment_activity",
    "list_subagents",
    "get_subagent_status",
    "get_subagent_job",
    "list_subagent_jobs",
    "list_pending_subagent_permissions",
    "list_blocked_judge_items",
)
_MUTATING_ARENA_TOOLS = (
    "create_experiment",
    "update_experiment",
    "pause_experiment",
    "restart_experiment",
    "delete_experiment",
    "cancel_experiment",
    "dispatch_experiment_research",
    "dispatch_experiment_development",
    "continue_experiment_job",
    "resolve_subagent_permission",
    "stop_subagent",
    "resume_judge_item",
)


@click.group("project")
def project_group() -> None:
    """Create and operate Inventory Agent projects."""


@project_group.command("init")
@click.argument(
    "agent_type",
    metavar="AGENT_TYPE",
    type=click.Choice(_AGENT_TYPES, case_sensitive=False),
)
@click.argument(
    "path",
    default=".",
    type=click.Path(path_type=Path, file_okay=False, dir_okay=True),
)
def project_init(agent_type: str, path: Path) -> None:
    """Initialize or update an AGENT_TYPE project repository."""
    # Resolve required tools and repository state before creating any files.
    project_root = path.expanduser().resolve()
    existing_git_repository = (project_root / ".git").exists()
    existing_entries = (
        [entry for entry in project_root.iterdir() if entry.name != ".git"] if project_root.exists() else []
    )
    populated_without_git = bool(existing_entries) and not existing_git_repository
    git = shutil.which("git")
    uv = shutil.which("uv")
    if uv is None:
        raise click.ClickException("uv is required to initialize a project")
    if not existing_git_repository and git is None:
        raise click.ClickException("git is required to initialize a project")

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
        _create_project_files(project_root, agent_type)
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
    # Direct the user into the configured project and selected manager client.
    launch_command = _AGENT_LAUNCH_COMMANDS[agent_type]
    click.echo(
        f"Configured Inventory Agent project in {project_root}\n\n"
        f"Next steps:\n\n"
        f"  cd {shlex.quote(str(project_root))}\n"
        "  inventory-agent arena start  # Start Arena\n"
        f"  {launch_command}  # Launch the selected manager"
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


def _create_project_files(project_root: Path, agent_type: str) -> None:
    """Merge the packaged project skeleton into a project."""
    _copy_template_tree(_PROJECT_TEMPLATE, project_root)
    _write_mcp_config(project_root, agent_type)


def _write_mcp_config(project_root: Path, agent_type: str) -> None:
    """Merge the selected coding agent's repository-scoped Arena configuration."""
    permission_path: Path | None
    permission_data: dict[str, object] | None
    if agent_type == "codex":
        _merge_codex_mcp_config(project_root / ".codex" / "config.toml")
        return
    elif agent_type == "claude-code":
        relative_path = Path(".mcp.json")
        config_data: dict[str, object] = {"mcpServers": {"arena": {"type": "http", "url": _ARENA_MCP_URL}}}
        permission_path = Path(".claude/settings.json")
        permission_data = {
            "permissions": {
                "allow": [f"mcp__arena__{tool_name}" for tool_name in _READ_ONLY_ARENA_TOOLS],
            }
        }
    elif agent_type == "dcode":
        relative_path = Path(".mcp.json")
        config_data = {"mcpServers": {"arena": {"type": "http", "url": _ARENA_MCP_URL}}}
        permission_path = None
        permission_data = None
    elif agent_type == "opencode":
        relative_path = Path("opencode.json")
        config_data = {
            "$schema": "https://opencode.ai/config.json",
            "mcp": {
                "arena": {
                    "type": "remote",
                    "url": _ARENA_MCP_URL,
                    "enabled": True,
                }
            },
            "permissions": [
                *(
                    {"action": f"arena_{tool_name}", "resource": "*", "effect": "allow"}
                    for tool_name in _READ_ONLY_ARENA_TOOLS
                ),
                *(
                    {"action": f"arena_{tool_name}", "resource": "*", "effect": "ask"}
                    for tool_name in _MUTATING_ARENA_TOOLS
                ),
            ],
        }
        permission_path = None
        permission_data = None
    elif agent_type == "zed":
        relative_path = Path(".zed/settings.json")
        config_data = {
            "context_servers": {"arena": {"url": _ARENA_MCP_URL}},
            "agent": {
                "tool_permissions": {
                    "tools": {
                        **{f"mcp:arena:{tool_name}": {"default": "allow"} for tool_name in _READ_ONLY_ARENA_TOOLS},
                        **{f"mcp:arena:{tool_name}": {"default": "confirm"} for tool_name in _MUTATING_ARENA_TOOLS},
                    }
                }
            },
        }
        permission_path = None
        permission_data = None
    elif agent_type == "cursor":
        relative_path = Path(".cursor/mcp.json")
        config_data = {"mcpServers": {"arena": {"url": _ARENA_MCP_URL}}}
        permission_path = Path(".cursor/permissions.json")
        permission_data = {"mcpAllowlist": [f"arena:{tool_name}" for tool_name in _READ_ONLY_ARENA_TOOLS]}
    elif agent_type == "gemini-cli":
        relative_path = Path(".gemini/settings.json")
        config_data = {"mcpServers": {"arena": {"httpUrl": _ARENA_MCP_URL}}}
        permission_path = None
        permission_data = None
    else:
        assert agent_type == "vscode-copilot"
        relative_path = Path(".vscode/mcp.json")
        config_data = {"servers": {"arena": {"type": "http", "url": _ARENA_MCP_URL}}}
        permission_path = None
        permission_data = None

    _merge_json_file(project_root / relative_path, config_data)
    if permission_path is not None and permission_data is not None:
        _merge_json_file(project_root / permission_path, permission_data)


def _merge_codex_mcp_config(target: Path) -> None:
    """Append Arena to Codex TOML without replacing existing configuration."""
    content = target.read_text(encoding="utf-8") if target.exists() else ""
    try:
        config_data = tomllib.loads(content)
    except tomllib.TOMLDecodeError as exc:
        raise click.ClickException(f"unable to merge invalid TOML file {target}: {exc}") from exc
    mcp_servers = config_data.get("mcp_servers", {})
    arena_config = mcp_servers.get("arena") if isinstance(mcp_servers, dict) else None
    if isinstance(arena_config, dict):
        if "default_tools_approval_mode" in arena_config:
            return

        # Add the policy inside an existing explicit Arena table without rewriting unrelated TOML.
        arena_header = re.search(r"(?m)^\[mcp_servers\.arena\][ \t]*(?:#.*)?$", content)
        if arena_header is None:
            raise click.ClickException(
                f"unable to merge Arena approval policy into {target}: expected an explicit [mcp_servers.arena] table"
            )
        insertion_point = arena_header.end()
        merged = f'{content[:insertion_point]}\ndefault_tools_approval_mode = "writes"{content[insertion_point:]}'
        _write_text_if_changed(target, merged)
        return

    if not content or content.endswith("\n\n"):
        separator = ""
    elif content.endswith("\n"):
        separator = "\n"
    else:
        separator = "\n\n"
    merged = (
        f'{content}{separator}[mcp_servers.arena]\nurl = "{_ARENA_MCP_URL}"\ndefault_tools_approval_mode = "writes"\n'
    )
    _write_text_if_changed(target, merged)


def _merge_json_file(target: Path, additions: dict[str, object]) -> None:
    """Recursively add missing JSON values while preserving existing values."""
    if target.exists():
        try:
            config_data = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise click.ClickException(f"unable to merge invalid JSON file {target}: {exc}") from exc
        if not isinstance(config_data, dict):
            raise click.ClickException(f"unable to merge JSON file {target}: top-level value must be an object")
    else:
        config_data = {}

    if _merge_missing_values(config_data, additions):
        _write_text_if_changed(target, _json_mcp_config(config_data))


def _merge_missing_values(existing: dict[str, object], additions: dict[str, object]) -> bool:
    """Recursively add mappings and unique list items without replacing values."""
    changed = False
    for key, addition in additions.items():
        current = existing.get(key)
        if isinstance(current, dict) and isinstance(addition, dict):
            changed = _merge_missing_values(current, addition) or changed
        elif isinstance(current, list) and isinstance(addition, list):
            missing_items = [item for item in addition if item not in current]
            current.extend(missing_items)
            changed = bool(missing_items) or changed
        elif key not in existing:
            existing[key] = addition
            changed = True
    return changed


def _json_mcp_config(config_data: dict[str, object]) -> str:
    """Serialize a client configuration in a stable human-readable form."""
    return f"{json.dumps(config_data, indent=2)}\n"


def _write_text_if_changed(target: Path, content: str) -> None:
    """Write text only when its content changed."""
    if target.exists() and target.read_text(encoding="utf-8") == content:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _copy_template_tree(source: Traversable, destination: Path) -> None:
    """Copy missing package resources recursively without replacing files."""
    destination.mkdir(parents=True, exist_ok=True)
    for entry in source.iterdir():
        target = destination / entry.name
        if entry.is_dir():
            _copy_template_tree(entry, target)
            continue

        if target.exists():
            continue
        target.write_bytes(entry.read_bytes())
        if target.suffix == ".sh":
            target.chmod(0o755)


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
