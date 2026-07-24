"""Persisted-session commands for Inventory Agent."""

from __future__ import annotations

import click

from ..agent.checkpointer import CheckpointSession, checkpoint_sessions, delete_checkpoint_session
from ..core import AssistantApplication
from ..frontends.tui import run_chat
from .context import runtime_context


@click.group("session")
def session_group() -> None:
    """Manage saved chat sessions."""


@session_group.command("list")
@click.pass_context
def session_list_command(ctx: click.Context) -> None:
    """List checkpointed chat sessions."""
    state = runtime_context(ctx)
    sessions = state.run(checkpoint_sessions(state.application(ctx, AssistantApplication).checkpointer))
    if not sessions:
        click.echo("No sessions found.")
        return
    _print_sessions(sessions)


@session_group.command("remove")
@click.argument("thread_id")
@click.pass_context
def session_remove_command(ctx: click.Context, thread_id: str) -> None:
    """Delete a checkpointed chat session."""
    state = runtime_context(ctx)
    state.run(
        delete_checkpoint_session(
            state.application(ctx, AssistantApplication).checkpointer,
            thread_id,
        )
    )
    click.echo(f"Deleted session {thread_id}.")


@session_group.command("open")
@click.argument("thread_id")
@click.pass_context
def session_open_command(ctx: click.Context, thread_id: str) -> None:
    """Open interactive chat for an existing session."""
    state = runtime_context(ctx)
    state.prepare_runtime(ctx)
    state.run(run_chat(thread_id=thread_id))


def _print_sessions(sessions: list[CheckpointSession]) -> None:
    """Print checkpointed chat sessions."""
    click.echo("thread_id                         checkpoints  first_request")
    for session in sessions:
        click.echo(f"{session.thread_id:<32}  {session.checkpoint_count:>11}  {session.first_request}")


session_group.add_command(session_list_command, "ls")
session_group.add_command(session_remove_command, "rm")
