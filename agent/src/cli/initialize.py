"""First-run initialization command for Inventory Lab Assistant."""

from __future__ import annotations

from pathlib import Path

import click

from .. import config

_INITIAL_CONFIG = """\
model:
  url: https://openrouter.ai/api/v1
  name: nvidia/nemotron-3-ultra-550b-a55b:free
  api_key_var: OPENROUTER_API_KEY
agent: {}
api:
  host: 127.0.0.1
  port: 8080
subagents:
  developer:
    type: codex
  researcher:
    type: disabled
"""

_INITIAL_ENV = """\
# Add secret values yourself. Inventory Lab Assistant never writes or displays them.
OPENROUTER_API_KEY=
OPENAI_API_KEY=
"""


@click.command("init")
def init_command() -> None:
    """Create missing configuration and secret placeholders."""
    for message in _initialize_assistant():
        click.echo(message)


def _initialize_assistant() -> list[str]:
    """Create missing first-run files without overwriting user data."""
    messages: list[str] = []
    config.AGENT_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    if config.CONFIG_FILE.exists():
        messages.append(f"Preserved existing configuration: {config.CONFIG_FILE}")
    else:
        _write_private_file(config.CONFIG_FILE, _INITIAL_CONFIG)
        messages.append(f"Created configuration: {config.CONFIG_FILE}")
    if config.ENV_FILE.exists():
        messages.append(f"Preserved existing environment file: {config.ENV_FILE}")
    else:
        _write_private_file(config.ENV_FILE, _INITIAL_ENV)
        messages.append(f"Created secret placeholders: {config.ENV_FILE}")
    config.SKILLS.mkdir(mode=0o700, parents=True, exist_ok=True)
    messages.append(f"Edit secret values with: inventory-lab-assistant edit-secrets  # {config.ENV_FILE}")
    messages.append("Verify configuration with: inventory-lab-assistant doctor")
    messages.append("Start the assistant with: inventory-lab-assistant")
    return messages


def _write_private_file(path: Path, content: str) -> None:
    """Create one user-only file without replacing an existing path."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(content)
    path.chmod(0o600)
