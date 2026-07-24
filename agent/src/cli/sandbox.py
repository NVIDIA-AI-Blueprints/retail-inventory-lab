"""Interactive manager sandbox shell command."""

from __future__ import annotations

import click

from .. import config
from ..agent.backends import SandboxedShellBackend
from ..agent.manager import build_manager_backend
from .context import runtime_context


@click.command("sandbox")
@click.pass_context
def sandbox_command(ctx: click.Context) -> None:
    """Open an interactive shell with the manager's sandbox and environment."""
    state = runtime_context(ctx)
    runtime_config = state.prepare_runtime(ctx)
    backend = build_manager_backend(config.REPO_ROOT, runtime_config.agent.sandbox)
    shell_backend = backend.default
    if not isinstance(shell_backend, SandboxedShellBackend):
        raise click.ClickException("manager backend does not support an interactive shell")

    exit_code = shell_backend.open_shell()
    if exit_code:
        ctx.exit(exit_code)
