"""Top-level runtime command routing for Inventory Agent."""

from __future__ import annotations

import sys
from pathlib import Path

import click

from .. import package_version
from ..core import AssistantApplication
from ..frontends.tui import run_chat
from .aiq import aiq_group
from .arena import arena_group
from .context import CliContext, runtime_context
from .doctor import doctor_command
from .editors import edit_group
from .project import project_group
from .sandbox import sandbox_command
from .session import session_group
from .status import status_command


@click.group(context_settings={"help_option_names": ["-h", "--help"]}, invoke_without_command=True)
@click.version_option(package_version(), prog_name="inventory-agent")
@click.pass_context
def main(ctx: click.Context) -> None:
    """Run and operate Inventory Agent."""
    state = ctx.ensure_object(CliContext)
    if ctx.invoked_subcommand is None:
        state.prepare_runtime(ctx)
        state.run(run_chat())


@main.command("acp")
@click.pass_context
def acp_command(ctx: click.Context) -> None:
    """Run the ACP server."""
    state = runtime_context(ctx)
    state.run(state.application(ctx, AssistantApplication).serve())


@main.command("exec")
@click.argument("prompt_parts", nargs=-1)
@click.option("--thread-id", "command_thread_id", default=None, help="Resume a LangGraph thread ID.")
@click.pass_context
def exec_command(ctx: click.Context, prompt_parts: tuple[str, ...], command_thread_id: str | None) -> None:
    """Run one prompt and print the final response."""
    prompt = _exec_prompt(prompt_parts)
    if not prompt:
        raise click.UsageError("Provide a prompt argument or pipe prompt text on stdin.")
    state = runtime_context(ctx)
    response = state.run(
        state.application(ctx, AssistantApplication).exec(
            prompt,
            thread_id=command_thread_id,
            cwd=Path.cwd(),
        )
    )
    if response:
        click.echo(response)


def _exec_prompt(prompt_parts: tuple[str, ...]) -> str:
    """Return prompt text from arguments or piped standard input."""
    if prompt_parts:
        return " ".join(prompt_parts).strip()
    return sys.stdin.read().strip() if not sys.stdin.isatty() else ""


main.add_command(edit_group)
main.add_command(aiq_group)
main.add_command(arena_group)
main.add_command(project_group)
main.add_command(doctor_command)
main.add_command(status_command)
main.add_command(session_group)
main.add_command(sandbox_command)
