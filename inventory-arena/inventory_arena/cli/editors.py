# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validated configuration and secret editor commands."""

from __future__ import annotations

import os
import shlex
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import click
from dotenv.parser import parse_stream

from .. import config

_ERROR_HEADER_START = "# --- inventory-agent validation errors ---"
_ERROR_HEADER_END = "# --- end validation errors ---"
_DEFAULT_CONFIG = """\
sandbox:
  # auto, true, or false: run ACP agents in OpenShell sandboxes.
  enable: auto
api:
  host: 127.0.0.1
  port: 57341
subagents:
  developer:
    type: codex
  evaluator:
    type: process
    runner: [bash, evaluation/run.sh]
  judge:
    type: codex
    permission_policy: deny
  assistant:
    type: codex
"""
_DEFAULT_ENV = """\
# Add secret values yourself. Inventory Agent never writes or displays them.
# Subagents receive only the variables named in their env settings, on the host or in an
# OpenShell sandbox. For example:
# OPENAI_API_KEY=
"""


@click.group("edit")
def edit_group() -> None:
    """Edit Inventory Agent configuration and secrets."""


@edit_group.command("config")
def config_command() -> None:
    """Edit and validate the active Inventory Agent configuration."""
    _create_default(config.CONFIG_FILE, _DEFAULT_CONFIG)

    _edit_validated_file(
        config.CONFIG_FILE,
        draft_name="config.yaml",
        validate=_config_errors,
        success_message=f"Updated configuration: {config.CONFIG_FILE}",
    )


@edit_group.command("secrets")
def edit_secrets_command() -> None:
    """Open the active Inventory Agent environment file in the configured editor."""
    _create_default(config.ENV_FILE, _DEFAULT_ENV)
    _edit_validated_file(
        config.ENV_FILE,
        draft_name=".env",
        validate=_dotenv_errors,
        success_message=f"Updated secrets: {config.ENV_FILE}",
    )


def _edit_validated_file(
    source_path: Path,
    *,
    draft_name: str,
    validate: Callable[[Path], list[str]],
    success_message: str,
) -> None:
    """Edit a private draft until valid, then atomically replace its source."""
    with tempfile.TemporaryDirectory(prefix="inventory-agent-editor-", dir="/tmp") as directory:
        draft_path = Path(directory) / draft_name
        shutil.copyfile(source_path, draft_path)
        draft_path.chmod(0o600)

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
    try:
        editor = shlex.split(os.environ.get("EDITOR", ""))
    except ValueError as exc:
        raise click.ClickException(f"Invalid EDITOR value: {exc}") from exc
    command = [*(editor or ["vim"]), str(path)]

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
    """Return YAML and schema errors for a configuration draft."""
    try:
        config.InventoryAgentConfig.from_yaml_file(draft_path)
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
