"""Command-line entry point for Inventory Lab Assistant.

Keep this module focused on Click command definitions, argument parsing, terminal
output formatting, and translating command input into calls on Application or
service helpers. Runtime lifecycle, agent graph construction, frontend startup,
and application behavior belong in core.py or the relevant service/frontend
module.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from collections.abc import Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import click
from dotenv import load_dotenv

from . import config
from .assistant.checkpointer import (
    CheckpointSession,
    checkpoint_sessions,
    delete_checkpoint_session,
    prune_checkpoint_sessions,
)
from .core import Application
from .diagnostic_acp import serve_diagnostic_acp
from .frontends.tui import run_chat

_T = TypeVar("_T")


@dataclass(frozen=True)
class _CliContext:
    application: Application


def _run(coroutine: Coroutine[object, object, _T]) -> _T:
    """Run an async command and surface failures as Click exceptions."""
    try:
        return asyncio.run(coroutine)
    except KeyboardInterrupt as exc:
        raise click.Abort() from exc
    except Exception as exc:
        raise click.ClickException(f"inventory-lab-assistant error: {exc}") from exc


def _root_context(ctx: click.Context) -> _CliContext:
    """Return the initialized root CLI context."""
    root_ctx = ctx.find_root().obj
    if not isinstance(root_ctx, _CliContext):
        raise click.ClickException("inventory-lab-assistant CLI context was not initialized.")
    return root_ctx


@click.group(
    context_settings={"help_option_names": ["-h", "--help"]},
    invoke_without_command=True,
)
@click.pass_context
def main(ctx: click.Context) -> None:
    """Bootstrap and run Inventory Lab Assistant."""
    # Bootstrap application and register closer
    load_dotenv(config.ENV_FILE)
    if os.environ.get(config.IGNORE_SIGINT_ENV_VAR):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    app = _run(Application.bootstrap())
    ctx.obj = _CliContext(application=app)
    ctx.call_on_close(lambda: asyncio.run(app.close()))

    # run chat if there is nothing requested
    if ctx.invoked_subcommand is None:
        _run(run_chat())


## ACP SERVER BOOTSTRAP
@main.command("acp")
@click.pass_context
def acp_command(ctx: click.Context) -> None:
    """Run the ACP server."""
    root_ctx = _root_context(ctx)
    _run(root_ctx.application.serve())


@main.command("diagnostic-acp")
def diagnostic_acp_command() -> None:
    """Run a diagnostic ACP echo server."""
    _run(serve_diagnostic_acp())


@main.command("exec")
@click.argument("prompt_parts", nargs=-1)
@click.option("--thread-id", "command_thread_id", default=None, help="Resume a specific LangGraph thread ID.")
@click.pass_context
def exec_command(ctx: click.Context, prompt_parts: tuple[str, ...], command_thread_id: str | None) -> None:
    """Run one prompt against the assistant and print the response."""
    root_ctx = _root_context(ctx)
    prompt = _exec_prompt(prompt_parts)
    if not prompt:
        raise click.UsageError("Provide a prompt argument or pipe prompt text on stdin.")
    response = _run(
        root_ctx.application.exec(
            prompt,
            thread_id=command_thread_id,
            cwd=Path.cwd(),
        )
    )
    if response:
        click.echo(response)


def _exec_prompt(prompt_parts: tuple[str, ...]) -> str:
    """Return prompt text from CLI arguments or piped stdin."""
    if prompt_parts:
        return " ".join(prompt_parts).strip()
    if not sys.stdin.isatty():
        return sys.stdin.read().strip()
    return ""


## SESSION MANAGEMENT
@main.group("session")
def session_group() -> None:
    """Manage saved chat sessions."""


@session_group.command("list")
@click.pass_context
def session_list_command(ctx: click.Context) -> None:
    """List checkpointed chat sessions."""
    root_ctx = _root_context(ctx)
    checkpointer = root_ctx.application.checkpointer
    sessions = _run(checkpoint_sessions(checkpointer))
    if not sessions:
        click.echo("No sessions found.")
        return

    _print_sessions(sessions)


@session_group.command("remove")
@click.argument("thread_id")
@click.pass_context
def session_remove_command(ctx: click.Context, thread_id: str) -> None:
    """Delete a checkpointed chat session."""
    root_ctx = _root_context(ctx)
    _run(delete_checkpoint_session(root_ctx.application.checkpointer, thread_id))
    click.echo(f"Deleted session {thread_id}.")


@session_group.command("open")
@click.argument("thread_id")
@click.pass_context
def session_open_command(ctx: click.Context, thread_id: str) -> None:
    """Open an interactive chat for an existing session."""
    _ = _root_context(ctx)
    _run(run_chat(thread_id=thread_id))


@session_group.command("prune")
@click.option(
    "--keep",
    default=20,
    show_default=True,
    type=click.IntRange(min=0),
    help="Number of newest sessions to keep.",
)
@click.option("--yes", is_flag=True, help="Delete sessions instead of showing a dry run.")
@click.pass_context
def session_prune_command(ctx: click.Context, keep: int, yes: bool) -> None:
    """Prune old checkpointed chat sessions."""
    root_ctx = _root_context(ctx)
    prune_sessions = _run(prune_checkpoint_sessions(root_ctx.application.checkpointer, keep=keep, delete=yes))
    if not prune_sessions:
        click.echo("No sessions to prune.")
        return

    if not yes:
        click.echo(f"Would delete {len(prune_sessions)} session(s). Re-run with --yes to delete:")
        _print_sessions(prune_sessions)
        return

    click.echo(f"Deleted {len(prune_sessions)} session(s).")


session_group.add_command(session_list_command, "ls")
session_group.add_command(session_remove_command, "rm")


def _print_sessions(sessions: list[CheckpointSession]) -> None:
    """Print checkpointed chat sessions."""
    click.echo("thread_id                         checkpoints  first_request")
    for session in sessions:
        click.echo(f"{session.thread_id:<32}  {session.checkpoint_count:>11}  {session.first_request}")


if __name__ == "__main__":
    main()
