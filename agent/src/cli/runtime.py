"""Runtime command routing for Inventory Lab Assistant."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
from collections.abc import Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

import click
from dotenv import load_dotenv

from .. import config, package_version
from ..assistant.checkpointer import CheckpointSession, checkpoint_sessions, delete_checkpoint_session
from ..frontends.tui import run_chat
from ..logging import configure_logging, shutdown_logging
from .doctor import doctor_command
from .initialize import init_command
from .status import status_command

if TYPE_CHECKING:
    from ..core import Application

_T = TypeVar("_T")
_LOGGER = logging.getLogger(__name__)


@dataclass
class _CliContext:
    """Lazily initialized CLI state."""

    application: Application | None = None
    logging_configured: bool = False


def _run(coroutine: Coroutine[object, object, _T]) -> _T:
    """Run an async command and surface failures as Click exceptions."""
    try:
        return asyncio.run(coroutine)
    except KeyboardInterrupt as exc:
        raise click.Abort() from exc
    except Exception as exc:
        _LOGGER.exception("CLI command failed.")
        raise click.ClickException(f"inventory-lab-assistant error: {exc}") from exc


def _cli_context(ctx: click.Context) -> _CliContext:
    """Return the initialized root Click context."""
    root = ctx.find_root()
    if not isinstance(root.obj, _CliContext):
        root.obj = _CliContext()
    return root.obj


def _prepare_runtime(ctx: click.Context) -> config.AssistantConfig:
    """Load runtime configuration and logging for runtime commands."""
    cli_context = _cli_context(ctx)
    load_dotenv(config.ENV_FILE)
    try:
        runtime_config = config.load_config()
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(f"unable to load assistant configuration: {exc}") from exc
    if not cli_context.logging_configured:
        configure_logging(runtime_config.logging)
        cli_context.logging_configured = True
        ctx.find_root().call_on_close(shutdown_logging)
    if os.environ.get(config.IGNORE_SIGINT_ENV_VAR):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    return runtime_config


def _application(ctx: click.Context) -> Application:
    """Bootstrap the shared application only when required."""
    cli_context = _cli_context(ctx)
    if cli_context.application is not None:
        return cli_context.application
    _prepare_runtime(ctx)
    from ..core import Application

    application = _run(Application.bootstrap())
    cli_context.application = application
    ctx.find_root().call_on_close(lambda: asyncio.run(application.close()))
    return application


@click.group(context_settings={"help_option_names": ["-h", "--help"]}, invoke_without_command=True)
@click.version_option(package_version(), prog_name="inventory-lab-assistant")
@click.pass_context
def main(ctx: click.Context) -> None:
    """Run and operate Inventory Lab Assistant."""
    ctx.ensure_object(_CliContext)
    if ctx.invoked_subcommand is None:
        _prepare_runtime(ctx)
        _run(run_chat())


@main.command("acp")
@click.pass_context
def acp_command(ctx: click.Context) -> None:
    """Run the ACP server."""
    _run(_application(ctx).serve())


@main.command("exec")
@click.argument("prompt_parts", nargs=-1)
@click.option("--thread-id", "command_thread_id", default=None, help="Resume a LangGraph thread ID.")
@click.pass_context
def exec_command(ctx: click.Context, prompt_parts: tuple[str, ...], command_thread_id: str | None) -> None:
    """Run one prompt and print the final response."""
    prompt = _exec_prompt(prompt_parts)
    if not prompt:
        raise click.UsageError("Provide a prompt argument or pipe prompt text on stdin.")
    response = _run(_application(ctx).exec(prompt, thread_id=command_thread_id, cwd=Path.cwd()))
    if response:
        click.echo(response)


def _exec_prompt(prompt_parts: tuple[str, ...]) -> str:
    """Return prompt text from arguments or piped standard input."""
    if prompt_parts:
        return " ".join(prompt_parts).strip()
    return sys.stdin.read().strip() if not sys.stdin.isatty() else ""


@main.group("session")
def session_group() -> None:
    """Manage saved chat sessions."""


@session_group.command("list")
@click.pass_context
def session_list_command(ctx: click.Context) -> None:
    """List checkpointed chat sessions."""
    sessions = _run(checkpoint_sessions(_application(ctx).checkpointer))
    if not sessions:
        click.echo("No sessions found.")
        return
    _print_sessions(sessions)


@session_group.command("remove")
@click.argument("thread_id")
@click.pass_context
def session_remove_command(ctx: click.Context, thread_id: str) -> None:
    """Delete a checkpointed chat session."""
    _run(delete_checkpoint_session(_application(ctx).checkpointer, thread_id))
    click.echo(f"Deleted session {thread_id}.")


@session_group.command("open")
@click.argument("thread_id")
@click.pass_context
def session_open_command(ctx: click.Context, thread_id: str) -> None:
    """Open interactive chat for an existing session."""
    _prepare_runtime(ctx)
    _run(run_chat(thread_id=thread_id))


def _print_sessions(sessions: list[CheckpointSession]) -> None:
    """Print checkpointed chat sessions."""
    click.echo("thread_id                         checkpoints  first_request")
    for session in sessions:
        click.echo(f"{session.thread_id:<32}  {session.checkpoint_count:>11}  {session.first_request}")


session_group.add_command(session_list_command, "ls")
session_group.add_command(session_remove_command, "rm")
main.add_command(init_command)
main.add_command(doctor_command)
main.add_command(status_command)
