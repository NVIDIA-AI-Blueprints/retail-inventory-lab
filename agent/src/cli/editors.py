"""Validated configuration and secret editor commands."""

from __future__ import annotations

import os
import shlex
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Callable
from io import StringIO
from pathlib import Path

import click
from dotenv.parser import parse_stream

from .. import config

_ERROR_HEADER_START = "# --- inventory-agent validation errors ---"
_ERROR_HEADER_END = "# --- end validation errors ---"
_DEFAULT_CONFIG = """\
model:
  url: https://openrouter.ai/api/v1
  name: nvidia/nemotron-3-ultra-550b-a55b:free
  api_key_var: OPENROUTER_API_KEY
  temperature: 0
judge_model: null
agent:
  sandbox:
    read_only_mounts: []
    read_write_mounts: []
api:
  host: 127.0.0.1
  port: 8080
  mcp_enabled: true
  mcp_path: /mcp
subagents:
  developer:
    type: codex
  researcher:
    type: disabled
"""
_AIQ_ENV_BLOCK = """\
# AIQ Config
# AIQ_PORT=8000
# AIQ_LLM_BASE_URL=https://openrouter.ai/api/v1
# AIQ_LLM_API_KEY=
# AIQ_INTENT_LLM_BASE_URL=https://openrouter.ai/api/v1
# AIQ_INTENT_LLM_API_KEY=
# AIQ_INTENT_LLM_MODEL=nvidia/nemotron-3-nano-30b-a3b:free
# AIQ_RESEARCH_LLM_BASE_URL=https://openrouter.ai/api/v1
# AIQ_RESEARCH_LLM_API_KEY=
# AIQ_RESEARCH_LLM_MODEL=nvidia/nemotron-3-nano-30b-a3b:free
# AIQ_DEEP_LLM_BASE_URL=https://openrouter.ai/api/v1
# AIQ_DEEP_LLM_API_KEY=
# AIQ_DEEP_LLM_MODEL=nvidia/nemotron-3-super-120b-a12b:free
# AIQ_SUMMARY_LLM_BASE_URL=https://openrouter.ai/api/v1
# AIQ_SUMMARY_LLM_API_KEY=
# AIQ_SUMMARY_LLM_MODEL=nvidia/nemotron-3-nano-30b-a3b:free
"""
_DEFAULT_ENV = f"""\
# Add secret values yourself. Inventory Agent never writes or displays them.
OPENROUTER_API_KEY=

{_AIQ_ENV_BLOCK}TAVILY_API_KEY=
"""
_DEFAULT_MEMORY = """\
# Inventory Agent Memory
"""


@click.group("edit")
def edit_group() -> None:
    """Edit assistant configuration, memory, and secrets."""


@edit_group.command("config")
def config_command() -> None:
    """Edit and validate the active assistant configuration."""
    _create_default(config.CONFIG_FILE, _DEFAULT_CONFIG)

    _edit_validated_file(
        config.CONFIG_FILE,
        draft_name="config.yaml",
        validate=_config_errors,
        success_message=f"Updated configuration: {config.CONFIG_FILE}",
    )


@edit_group.command("secrets")
def edit_secrets_command() -> None:
    """Open the active assistant environment file in the configured editor."""
    _create_default(config.ENV_FILE, _DEFAULT_ENV)
    _edit_validated_file(
        config.ENV_FILE,
        draft_name=".env",
        validate=_dotenv_errors,
        success_message=f"Updated secrets: {config.ENV_FILE}",
        prepare=_with_aiq_env_block,
    )


@edit_group.command("memory")
def edit_memory_command() -> None:
    """Open the user-profile AGENTS.md memory file in the configured editor."""
    _create_default(config.AGENTS_MD, _DEFAULT_MEMORY)
    _run_editor(config.AGENTS_MD)
    click.echo(f"Updated memory: {config.AGENTS_MD}")


def _edit_validated_file(
    source_path: Path,
    *,
    draft_name: str,
    validate: Callable[[Path], list[str]],
    success_message: str,
    prepare: Callable[[str], str] | None = None,
) -> None:
    """Edit a private draft until valid, then atomically replace its source."""
    with tempfile.TemporaryDirectory(prefix="inventory-agent-editor-", dir="/tmp") as directory:
        draft_path = Path(directory) / draft_name
        shutil.copyfile(source_path, draft_path)
        draft_path.chmod(0o600)
        if prepare is not None:
            draft_path.write_text(prepare(draft_path.read_text(encoding="utf-8")), encoding="utf-8")

        while True:
            _run_editor(draft_path)
            content = _without_error_header(draft_path.read_text(encoding="utf-8"))
            draft_path.write_text(content, encoding="utf-8")
            errors = validate(draft_path)
            if errors:
                draft_path.write_text(_error_header(errors) + content, encoding="utf-8")
                continue
            _replace_file(source_path, content)
            click.echo(success_message)
            return


def _with_aiq_env_block(content: str) -> str:
    """Add the AIQ configuration block to an existing secret-file draft."""
    if "# AIQ Config" in content:
        return content

    # Preserve an existing Tavily assignment instead of creating a duplicate.
    has_tavily_key = any(
        binding.key == "TAVILY_API_KEY"
        for binding in parse_stream(StringIO(content))
        if not binding.error
    )
    tavily_line = "" if has_tavily_key else "TAVILY_API_KEY=\n"
    return f"{content.rstrip()}\n\n{_AIQ_ENV_BLOCK}{tavily_line}"


def _create_default(path: Path, content: str) -> None:
    """Create one private default file without replacing an existing path."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as file:
            file.write(content)
    except FileExistsError:
        return
    path.chmod(0o600)


def _run_editor(path: Path) -> None:
    """Open a file with `$EDITOR`, defaulting to vim."""
    editor = os.environ.get("EDITOR") or "vim"
    try:
        command = [*shlex.split(editor), str(path)]
    except ValueError as exc:
        raise click.ClickException(f"Invalid EDITOR value: {exc}") from exc
    if not command:
        command = ["vim", str(path)]

    try:
        result = subprocess.run(command, check=False)
    except FileNotFoundError as exc:
        raise click.ClickException(f"Editor not found: {command[0]}") from exc
    if result.returncode:
        raise click.exceptions.Exit(result.returncode)


def _without_error_header(content: str) -> str:
    """Remove a generated validation header from draft content."""
    if not content.startswith(_ERROR_HEADER_START):
        return content
    _header, separator, remainder = content.partition(f"{_ERROR_HEADER_END}\n")
    return remainder.lstrip("\n") if separator else content


def _error_header(errors: list[str]) -> str:
    """Format validation errors as comments for the next editor pass."""
    details = "\n".join(f"# {line}" if line else "#" for error in errors for line in error.splitlines())
    return (
        f"{_ERROR_HEADER_START}\n"
        "# Fix these errors, save, and close the editor to validate again.\n"
        "# Exit the editor with a non-zero status to cancel.\n"
        f"{details}\n"
        f"{_ERROR_HEADER_END}\n\n"
    )


def _config_errors(draft_path: Path) -> list[str]:
    """Return YAML and assistant-schema errors for a configuration draft."""
    try:
        config.AssistantConfig.from_yaml_file(draft_path)
    except (OSError, ValueError) as exc:
        return [str(exc)]
    return []


def _dotenv_errors(draft_path: Path) -> list[str]:
    """Return dotenv syntax and duplicate-key errors without exposing values."""
    errors: list[str] = []
    first_lines: dict[str, int] = {}
    with draft_path.open(encoding="utf-8") as stream:
        for binding in parse_stream(stream):
            line = binding.original.line
            if binding.error:
                errors.append(f"Line {line}: invalid dotenv syntax.")
                continue
            if binding.key is None:
                continue
            if binding.value is None:
                errors.append(f"Line {line}: {binding.key} must use KEY=VALUE syntax.")
            if binding.key in first_lines:
                errors.append(
                    f"Line {line}: duplicate variable {binding.key}; first defined on line {first_lines[binding.key]}."
                )
            else:
                first_lines[binding.key] = line
    return errors


def _replace_file(destination: Path, content: str) -> None:
    """Atomically replace a file while preserving its mode."""
    mode = stat.S_IMODE(destination.stat().st_mode)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        temporary_path.chmod(mode)
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)
