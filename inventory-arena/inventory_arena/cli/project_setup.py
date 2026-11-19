# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install project guidance and configure supported manager harnesses."""

from __future__ import annotations

import json
import re
import shutil
import tomllib
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import cast

import click

_PROJECT_TEMPLATE = files("inventory_arena").joinpath("project_template")
_CUSTOM_PROJECT_TEMPLATE = files("inventory_arena").joinpath("project_template_custom")
_EVALUATOR_MARKER = Path(".arena/project.json")
EVALUATOR_TYPES = ("inventory-lab", "custom")
AGENT_LAUNCH_COMMANDS = {
    "codex": "codex",
    "claude-code": "claude",
    "dcode": "dcode",
    "opencode": "opencode",
    "zed": "zed .",
    "cursor": "cursor .",
    "gemini-cli": "gemini",
    "vscode-copilot": "code .",
}
AGENT_TYPES = tuple(AGENT_LAUNCH_COMMANDS)
_ARENA_MCP_URL = "http://127.0.0.1:57341/mcp"
_HARNESS_MCP_CONFIG_PATHS = {
    "codex": Path(".codex/config.toml"),
    "claude-code": Path(".mcp.json"),
    "dcode": Path(".mcp.json"),
    "opencode": Path("opencode.json"),
    "zed": Path(".zed/settings.json"),
    "cursor": Path(".cursor/mcp.json"),
    "gemini-cli": Path(".gemini/settings.json"),
    "vscode-copilot": Path(".vscode/mcp.json"),
}
_HARNESS_PERMISSION_PATHS = {
    "claude-code": Path(".claude/settings.json"),
    "cursor": Path(".cursor/permissions.json"),
}
_READ_ONLY_ARENA_TOOLS = (
    "list_experiments",
    "list_experiment_metrics",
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
    "finish_experiment",
    "block_experiment",
    "dispatch_experiment_development",
    "dispatch_experiment_evaluation",
    "continue_experiment_job",
    "resolve_subagent_permission",
    "stop_subagent",
    "resume_judge_item",
)


def project_evaluator(project_root: Path, requested: str | None = None) -> str:
    """Read a project's evaluator choice and reject implicit template conversions."""
    marker = project_root / _EVALUATOR_MARKER
    selected = "inventory-lab"
    if marker.exists():
        try:
            saved = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise click.ClickException(f"unable to read evaluator choice from {marker}: {exc}") from exc
        if not isinstance(saved, dict) or saved.get("evaluator") not in EVALUATOR_TYPES:
            raise click.ClickException(f"invalid evaluator choice in {marker}")
        selected = saved["evaluator"]
        if requested is not None and requested != selected:
            raise click.ClickException(
                f"Project already uses evaluator {selected!r}; "
                "preserve its scripts and configure a new runner manually."
            )
    elif requested is not None:
        selected = requested
    if selected not in EVALUATOR_TYPES:
        raise click.ClickException(f"unsupported evaluator: {selected}")
    return selected


def create_project_files(
    project_root: Path,
    agent_types: tuple[str, ...],
    *,
    evaluator: str | None = None,
) -> None:
    """Merge the packaged project skeleton into a project."""
    selected = project_evaluator(project_root, evaluator)
    excluded = _custom_template_exclusions() if selected == "custom" else frozenset()
    _copy_template_tree(_PROJECT_TEMPLATE, project_root, excluded_names=excluded)
    if selected == "custom":
        _copy_template_tree(_CUSTOM_PROJECT_TEMPLATE, project_root)
    marker = project_root / _EVALUATOR_MARKER
    if not marker.exists():
        marker.write_text(_json_mcp_config({"evaluator": selected}), encoding="utf-8")
    for agent_type in agent_types:
        write_mcp_config(project_root, agent_type)


def reinstall_project_guidance(project_root: Path) -> None:
    """Refresh bundled guidance and install missing project execution scripts."""
    selected = project_evaluator(project_root)
    template = _CUSTOM_PROJECT_TEMPLATE if selected == "custom" else _PROJECT_TEMPLATE
    agents_source = template.joinpath("AGENTS.md")
    _write_text_if_changed(project_root / "AGENTS.md", agents_source.read_text(encoding="utf-8"))

    # Execution scripts belong to the project once installed. In particular,
    # retain site-specific SSH, staging, and scheduler commands during updates.
    excluded = _custom_template_exclusions() if selected == "custom" else frozenset()
    _copy_template_tree(_PROJECT_TEMPLATE.joinpath("scripts"), project_root / "scripts", excluded_names=excluded)
    _copy_template_tree(template.joinpath("scripts"), project_root / "scripts")
    _copy_template_tree(template.joinpath("configs"), project_root / "configs")

    skills_source = _PROJECT_TEMPLATE.joinpath(".agents", "skills")
    skills_target = project_root / ".agents" / "skills"
    skills_target.mkdir(parents=True, exist_ok=True)
    for skill_source in skills_source.iterdir():
        if not skill_source.is_dir():
            continue
        if selected == "custom" and skill_source.name == "inventory-policy-development":
            continue
        skill_target = skills_target / skill_source.name
        if skill_target.is_dir():
            shutil.rmtree(skill_target)
        elif skill_target.exists():
            skill_target.unlink()
        _copy_template_tree(skill_source, skill_target)

    # Arena operations now belong to inventory-agent-manager. Remove the old
    # discovery entry only after its replacement and references are installed.
    retired_skill = skills_target / "operate-inventory-agent"
    if retired_skill.is_symlink() or retired_skill.is_file():
        retired_skill.unlink()
    elif retired_skill.is_dir():
        shutil.rmtree(retired_skill)


def _custom_template_exclusions() -> frozenset[str]:
    """List domain-specific files supplied by the custom project template."""
    return frozenset(
        {
            "AGENTS.md",
            "run-evaluation.sh",
            "evaluate_inventory_lab.py",
            "evaluation.yaml",
            "inventory-policy-development",
        }
    )


def configured_harnesses(project_root: Path) -> tuple[str, ...]:
    """Return supported harnesses with repository-scoped configuration."""
    detected: list[str] = []
    for agent_type, relative_path in _HARNESS_MCP_CONFIG_PATHS.items():
        permission_path = _HARNESS_PERMISSION_PATHS.get(agent_type)
        has_mcp_config = (project_root / relative_path).exists()
        has_permission_config = permission_path is not None and (project_root / permission_path).exists()
        # The shared .mcp.json alone does not identify a Claude Code project.
        if agent_type == "claude-code" and not has_permission_config:
            continue
        if has_mcp_config or has_permission_config:
            detected.append(agent_type)
    if "claude-code" in detected and "dcode" in detected:
        detected.remove("dcode")
    return tuple(detected)


def write_mcp_config(project_root: Path, agent_type: str) -> None:
    """Configure one manager harness's MCP access and skill discovery."""
    # Only Claude Code needs its own discovery path into the shared skills.
    if agent_type == "claude-code":
        _link_claude_skills(project_root)

    permission_path: Path | None
    permission_data: dict[str, object] | None
    if agent_type == "codex":
        _merge_codex_mcp_config(project_root / _HARNESS_MCP_CONFIG_PATHS[agent_type])
        return
    if agent_type == "claude-code":
        config_data: dict[str, object] = {"mcpServers": {"arena": {"type": "http", "url": _ARENA_MCP_URL}}}
        permission_path = _HARNESS_PERMISSION_PATHS[agent_type]
        permission_data = {
            "permissions": {
                "allow": [f"mcp__arena__{tool_name}" for tool_name in _READ_ONLY_ARENA_TOOLS],
            }
        }
    elif agent_type == "dcode":
        config_data = {"mcpServers": {"arena": {"type": "http", "url": _ARENA_MCP_URL}}}
        permission_path = None
        permission_data = None
    elif agent_type == "opencode":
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
        config_data = {"mcpServers": {"arena": {"url": _ARENA_MCP_URL}}}
        permission_path = _HARNESS_PERMISSION_PATHS[agent_type]
        permission_data = {"mcpAllowlist": [f"arena:{tool_name}" for tool_name in _READ_ONLY_ARENA_TOOLS]}
    elif agent_type == "gemini-cli":
        config_data = {"mcpServers": {"arena": {"httpUrl": _ARENA_MCP_URL}}}
        permission_path = None
        permission_data = None
    else:
        assert agent_type == "vscode-copilot"
        config_data = {"servers": {"arena": {"type": "http", "url": _ARENA_MCP_URL}}}
        permission_path = None
        permission_data = None

    _merge_json_file(project_root / _HARNESS_MCP_CONFIG_PATHS[agent_type], config_data)
    if permission_path is not None and permission_data is not None:
        _merge_json_file(project_root / permission_path, permission_data)


def _link_claude_skills(project_root: Path) -> None:
    """Expose shared project skills without replacing existing Claude skills."""
    shared_skills = project_root / ".agents" / "skills"
    claude_skills = project_root / ".claude" / "skills"

    # Reuse a correct alias and reject conflicts, including dangling links.
    if claude_skills.is_symlink() and claude_skills.resolve() == shared_skills.resolve():
        return
    if claude_skills.exists() or claude_skills.is_symlink():
        raise click.ClickException(
            f"unable to link {claude_skills}: existing path does not link to {shared_skills}. "
            "Preserve any custom skills in .agents/skills and move the conflicting path before retrying."
        )

    # A relative target keeps discovery working when the project directory moves.
    shared_skills.mkdir(parents=True, exist_ok=True)
    claude_skills.parent.mkdir(parents=True, exist_ok=True)
    claude_skills.symlink_to(Path("..") / ".agents" / "skills", target_is_directory=True)


def _merge_codex_mcp_config(target: Path) -> None:
    """Append Arena to Codex TOML without replacing existing configuration."""
    content = target.read_text(encoding="utf-8") if target.exists() else ""
    try:
        config_data = cast(dict[str, object], tomllib.loads(content))
    except tomllib.TOMLDecodeError as exc:
        raise click.ClickException(f"unable to merge invalid TOML file {target}: {exc}") from exc
    mcp_servers = config_data.get("mcp_servers", {})
    arena_config = cast(dict[str, object], mcp_servers).get("arena") if isinstance(mcp_servers, dict) else None
    if isinstance(arena_config, dict):
        if "default_tools_approval_mode" in arena_config:
            _verify_codex_mcp_config(target)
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
        _verify_codex_mcp_config(target)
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
    _verify_codex_mcp_config(target)


def _verify_codex_mcp_config(target: Path) -> None:
    """Require Codex to use the project Arena endpoint and write approvals."""
    config_data = cast(dict[str, object], tomllib.loads(target.read_text(encoding="utf-8")))
    expected = {
        "mcp_servers": {
            "arena": {
                "url": _ARENA_MCP_URL,
                "default_tools_approval_mode": "writes",
            }
        }
    }
    if not _contains_expected_values(config_data, expected):
        raise click.ClickException(f"Arena MCP configuration in {target} conflicts with the required project settings")


def _merge_json_file(target: Path, additions: dict[str, object]) -> None:
    """Recursively add missing JSON values while preserving existing values."""
    if target.exists():
        try:
            loaded: object = json.loads(target.read_text(encoding="utf-8"))  # pyright: ignore[reportAny]
        except json.JSONDecodeError as exc:
            raise click.ClickException(f"unable to merge invalid JSON file {target}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise click.ClickException(f"unable to merge JSON file {target}: top-level value must be an object")
        config_data = cast(dict[str, object], loaded)
    else:
        config_data = {}

    if _merge_missing_values(config_data, additions):
        _write_text_if_changed(target, _json_mcp_config(config_data))
    if not _contains_expected_values(config_data, additions):
        raise click.ClickException(f"Arena MCP configuration in {target} conflicts with the required project settings")


def _merge_missing_values(existing: dict[str, object], additions: dict[str, object]) -> bool:
    """Recursively add mappings and unique list items without replacing values."""
    changed = False
    for key, addition in additions.items():
        current = existing.get(key)
        if isinstance(current, dict) and isinstance(addition, dict):
            changed = (
                _merge_missing_values(
                    cast(dict[str, object], current),
                    cast(dict[str, object], addition),
                )
                or changed
            )
        elif isinstance(current, list) and isinstance(addition, list):
            current_items = cast(list[object], current)
            addition_items = cast(list[object], addition)
            missing_items = [item for item in addition_items if item not in current_items]
            current_items.extend(missing_items)
            changed = bool(missing_items) or changed
        elif key not in existing:
            existing[key] = addition
            changed = True
    return changed


def _contains_expected_values(existing: object, expected: object) -> bool:
    """Return whether nested configuration contains every expected value."""
    if isinstance(expected, dict):
        if not isinstance(existing, dict):
            return False
        existing_values = cast(dict[object, object], existing)
        expected_values = cast(dict[object, object], expected)
        return all(
            key in existing_values and _contains_expected_values(existing_values[key], value)
            for key, value in expected_values.items()
        )
    if isinstance(expected, list):
        return isinstance(existing, list) and all(
            value in cast(list[object], existing) for value in cast(list[object], expected)
        )
    return existing == expected


def _json_mcp_config(config_data: dict[str, object]) -> str:
    """Serialize MCP configuration as stable, human-readable JSON."""
    return f"{json.dumps(config_data, indent=2)}\n"


def _write_text_if_changed(target: Path, content: str) -> None:
    """Write text only when content differs."""
    if target.exists() and target.read_text(encoding="utf-8") == content:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _copy_template_tree(
    source: Traversable,
    destination: Path,
    *,
    excluded_names: frozenset[str] = frozenset(),
) -> None:
    """Copy missing package resources recursively without replacing files."""
    destination.mkdir(parents=True, exist_ok=True)
    for entry in source.iterdir():
        if entry.name in excluded_names:
            continue
        target = destination / entry.name
        if entry.is_dir():
            _copy_template_tree(entry, target, excluded_names=excluded_names)
            continue
        if target.exists() or target.is_symlink():
            continue
        target.write_bytes(entry.read_bytes())
        if target.suffix == ".sh":
            target.chmod(0o755)
