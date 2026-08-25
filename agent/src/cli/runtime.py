"""Top-level runtime command routing for Inventory Agent."""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path
from typing import ClassVar, cast

import click
from typing_extensions import override

from .. import package_version


class _LazyCommandGroup(click.Group):
    """Load command modules only when Click resolves their command names."""

    _COMMANDS: ClassVar[dict[str, tuple[str, str]]] = {
        "aiq": (".aiq", "aiq_group"),
        "arena": (".arena", "arena_group"),
        "doctor": (".doctor", "doctor_command"),
        "edit": (".editors", "edit_group"),
        "project": (".project", "project_group"),
        "sandbox": (".sandbox", "sandbox_command"),
        "session": (".session", "session_group"),
        "status": (".status", "status_command"),
    }

    @override
    def list_commands(self, ctx: click.Context) -> list[str]:
        """Return eager and lazy command names in display order."""
        return sorted({*super().list_commands(ctx), *self._COMMANDS})

    @override
    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        """Resolve one command, importing its owner only when requested."""
        command = super().get_command(ctx, cmd_name)
        if command is not None:
            return command
        target = self._COMMANDS.get(cmd_name)
        if target is None:
            return None
        module_name, attribute_name = target
        module = import_module(module_name, package=__package__)
        return cast(click.Command, getattr(module, attribute_name))


@click.group(
    cls=_LazyCommandGroup,
    context_settings={"help_option_names": ["-h", "--help"]},
    invoke_without_command=True,
)
@click.version_option(package_version(), prog_name="inventory-agent")
@click.pass_context
def main(ctx: click.Context) -> None:
    """Run and operate Inventory Agent."""
    from .context import CliContext

    state = ctx.ensure_object(CliContext)
    if ctx.invoked_subcommand is None:
        # Load the TUI only when the user requests the default chat command.
        from ..frontends.tui import run_chat

        _ = state.prepare_runtime(ctx)
        state.run(run_chat())


@main.command("acp")
@click.pass_context
def acp_command(ctx: click.Context) -> None:
    """Run the ACP server."""
    from ..core import AssistantApplication
    from .context import runtime_context

    state = runtime_context(ctx)
    state.run(state.application(ctx, AssistantApplication).serve())


@main.command("exec")
@click.argument("prompt_parts", nargs=-1)
@click.option("--thread-id", "command_thread_id", default=None, help="Resume a LangGraph thread ID.")
@click.pass_context
def exec_command(ctx: click.Context, prompt_parts: tuple[str, ...], command_thread_id: str | None) -> None:
    """Run one prompt and print the final response."""
    from ..core import AssistantApplication
    from .context import runtime_context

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
