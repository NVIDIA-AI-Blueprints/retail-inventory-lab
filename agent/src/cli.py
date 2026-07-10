"""Command-line entry point for the inventory-lab policy discovery agent."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from dataclasses import dataclass

import click
from dotenv import load_dotenv

from . import config
from .acp import serve_acp
from .checkpointer import (
    CheckpointSession,
    checkpoint_sessions,
    copy_checkpoint_session,
    delete_checkpoint_session,
    prune_checkpoint_sessions,
)
from .diagnostic_acp import serve_diagnostic_acp
from .tui import run_chat


@dataclass(frozen=True)
class _CliContext:
    thread_id: str | None


def _run(coroutine: Coroutine[object, object, None]) -> None:
    """Run an async command and surface failures as Click exceptions."""
    try:
        asyncio.run(coroutine)
    except KeyboardInterrupt as exc:
        raise click.Abort() from exc
    except Exception as exc:
        raise click.ClickException(f"inventory-lab-agent error: {exc}") from exc


@click.group(
    context_settings={"help_option_names": ["-h", "--help"]},
    invoke_without_command=True,
)
@click.option("--thread-id", default=None, help="Resume or serve a specific LangGraph thread ID.")
@click.pass_context
def main(ctx: click.Context, thread_id: str | None) -> None:
    """Bootstrap and run the inventory-lab policy discovery agent."""
    load_dotenv(config.ENV_FILE)
    ctx.obj = _CliContext(thread_id=thread_id)
    if ctx.invoked_subcommand is None:
        _run(run_chat(thread_id=thread_id))


## ACP SERVER BOOTSTRAP
@main.command("acp")
@click.pass_context
def acp_command(ctx: click.Context) -> None:
    """Run the ACP server."""
    cli_context = ctx.find_root().obj
    if not isinstance(cli_context, _CliContext):
        raise click.ClickException("inventory-lab-agent CLI context was not initialized.")
    _run(_serve(thread_id=cli_context.thread_id))


@main.command("diagnostic-acp")
def diagnostic_acp_command() -> None:
    """Run a diagnostic ACP echo server."""
    _run(serve_diagnostic_acp())


async def _serve(thread_id: str | None) -> None:
    """Run all agent services."""
    await asyncio.gather(
        serve_acp(thread_id=thread_id),
    )


## SESSION MANAGEMENT
@main.group("session")
def session_group() -> None:
    """Manage saved chat sessions."""


@session_group.command("list")
def session_list_command() -> None:
    """List checkpointed chat sessions."""
    _run(_list_sessions())


@session_group.command("remove")
@click.argument("thread_id")
def session_remove_command(thread_id: str) -> None:
    """Delete a checkpointed chat session."""
    _run(_remove_session(thread_id))


@session_group.command("fork")
@click.argument("source_thread_id")
@click.argument("target_thread_id", required=False)
def session_fork_command(source_thread_id: str, target_thread_id: str | None) -> None:
    """Copy a checkpointed chat session into a new thread."""
    _run(_fork_session(source_thread_id, target_thread_id))


@session_group.command("open")
@click.argument("thread_id")
def session_open_command(thread_id: str) -> None:
    """Open an interactive chat for an existing session."""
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
def session_prune_command(keep: int, yes: bool) -> None:
    """Prune old checkpointed chat sessions."""
    _run(_prune_sessions(keep=keep, delete=yes))


session_group.add_command(session_list_command, "ls")
session_group.add_command(session_remove_command, "rm")


async def _list_sessions() -> None:
    """Print checkpointed chat sessions."""
    sessions = await checkpoint_sessions()
    if not sessions:
        click.echo("No sessions found.")
        return

    _print_sessions(sessions)


async def _remove_session(thread_id: str) -> None:
    """Delete a checkpointed chat session."""
    await delete_checkpoint_session(thread_id)
    click.echo(f"Deleted session {thread_id}.")


async def _fork_session(source_thread_id: str, target_thread_id: str | None) -> None:
    """Copy a checkpointed chat session into a new thread."""
    copied_thread_id = await copy_checkpoint_session(source_thread_id, target_thread_id)
    click.echo(f"Forked session {source_thread_id} to {copied_thread_id}.")


async def _prune_sessions(*, keep: int, delete: bool) -> None:
    """Prune old checkpointed chat sessions."""
    sessions = await checkpoint_sessions()
    prune_sessions = sessions[keep:]
    if not prune_sessions:
        click.echo("No sessions to prune.")
        return

    if not delete:
        click.echo(f"Would delete {len(prune_sessions)} session(s). Re-run with --yes to delete:")
        _print_sessions(prune_sessions)
        return

    deleted_sessions = await prune_checkpoint_sessions(keep)
    click.echo(f"Deleted {len(deleted_sessions)} session(s).")


def _print_sessions(sessions: list[CheckpointSession]) -> None:
    """Print checkpointed chat sessions."""
    click.echo("thread_id                         checkpoints  first_request")
    for session in sessions:
        click.echo(f"{session.thread_id:<32}  {session.checkpoint_count:>11}  {session.first_request}")


if __name__ == "__main__":
    main()
