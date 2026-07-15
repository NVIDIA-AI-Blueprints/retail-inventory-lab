"""Secret-file editor command for Inventory Lab Assistant."""

from __future__ import annotations

import os
import shlex
import subprocess

import click

from .. import config


@click.command("edit-secrets")
def edit_secrets_command() -> None:
    """Open the active assistant environment file in the configured editor."""
    if not config.ENV_FILE.exists():
        raise click.ClickException(f"Missing {config.ENV_FILE}; run inventory-lab-assistant init first.")

    editor = os.environ.get("EDITOR") or "vim"
    try:
        command = [*shlex.split(editor), str(config.ENV_FILE)]
    except ValueError as exc:
        raise click.ClickException(f"Invalid EDITOR value: {exc}") from exc
    if not command:
        command = ["vim", str(config.ENV_FILE)]

    try:
        result = subprocess.run(command, check=False)
    except FileNotFoundError as exc:
        raise click.ClickException(f"Editor not found: {command[0]}") from exc
    if result.returncode:
        raise click.exceptions.Exit(result.returncode)
