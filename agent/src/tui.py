"""Interactive terminal chat client for the inventory-lab ACP agent."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from acp.schema import (
    AllowedOutcome,
    ClientCapabilities,
    CreateElicitationResponse,
    CreateTerminalResponse,
    DeniedOutcome,
    ElicitationMode,
    EnvVariable,
    Implementation,
    KillTerminalResponse,
    PermissionOption,
    ReadTextFileResponse,
    ReleaseTerminalResponse,
    RequestPermissionResponse,
    TerminalOutputResponse,
    ToolCallUpdate,
    WaitForTerminalExitResponse,
    WriteTextFileResponse,
)
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from rich.console import Console
from rich.panel import Panel

from acp import PROTOCOL_VERSION, spawn_agent_process, text_block

from . import config

if TYPE_CHECKING:
    from prompt_toolkit.key_binding import KeyPressEvent


class _TuiClient:
    """Handle ACP client callbacks for the terminal chat UI."""

    def __init__(self, console: Console, permission_prompt: PromptSession[str]) -> None:
        self._console = console
        self._permission_prompt = permission_prompt

    def on_connect(self, conn: object) -> None:
        """Accept the ACP connection callback."""

    async def session_update(self, session_id: str, update: object, **kwargs: Any) -> None:
        """Render streamed ACP session updates."""
        update_kind = getattr(update, "session_update", None)
        if update_kind in {"agent_message_chunk", "agent_thought_chunk"}:
            text = _content_text(getattr(update, "content", None))
            if text:
                self._console.print(text, end="")
            return
        if update_kind in {"tool_call", "tool_call_update"}:
            title = getattr(update, "title", None) or getattr(update, "tool_call_id", "tool")
            status = getattr(update, "status", None)
            label = f"{title} ({status})" if status else str(title)
            self._console.print(f"\n[dim]tool:[/dim] {label}")

    async def request_permission(
        self,
        session_id: str,
        tool_call: ToolCallUpdate,
        options: list[PermissionOption],
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        """Ask the user to choose an ACP permission option."""
        self._console.print(Panel(str(tool_call.title or tool_call.tool_call_id), title="Permission Request"))
        for index, option in enumerate(options, start=1):
            self._console.print(f"{index}. {option.name} [dim]{option.kind}[/dim]")
        response = await self._permission_prompt.prompt_async("Approve option [1]: ")
        if not response.strip():
            response = "1"
        try:
            selected = options[int(response) - 1]
        except (IndexError, ValueError):
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        return RequestPermissionResponse(outcome=AllowedOutcome(outcome="selected", option_id=selected.option_id))

    async def write_text_file(self, session_id: str, path: str, content: str, **kwargs: Any) -> WriteTextFileResponse:
        """Decline agent-side client file writes."""
        return WriteTextFileResponse()

    async def read_text_file(
        self,
        session_id: str,
        path: str,
        line: int | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> ReadTextFileResponse:
        """Decline agent-side client file reads."""
        raise RuntimeError("client-side file reads are not supported by the TUI")

    async def create_terminal(
        self,
        session_id: str,
        command: str,
        args: list[str] | None = None,
        env: list[EnvVariable] | None = None,
        cwd: str | None = None,
        output_byte_limit: int | None = None,
        **kwargs: Any,
    ) -> CreateTerminalResponse:
        """Decline agent-side terminal creation."""
        raise RuntimeError("client-side terminals are not supported by the TUI")

    async def terminal_output(self, session_id: str, terminal_id: str, **kwargs: Any) -> TerminalOutputResponse:
        """Decline agent-side terminal output requests."""
        raise RuntimeError("client-side terminals are not supported by the TUI")

    async def release_terminal(
        self,
        session_id: str,
        terminal_id: str,
        **kwargs: Any,
    ) -> ReleaseTerminalResponse | None:
        """Decline agent-side terminal release requests."""
        raise RuntimeError("client-side terminals are not supported by the TUI")

    async def wait_for_terminal_exit(
        self,
        session_id: str,
        terminal_id: str,
        **kwargs: Any,
    ) -> WaitForTerminalExitResponse:
        """Decline agent-side terminal wait requests."""
        raise RuntimeError("client-side terminals are not supported by the TUI")

    async def kill_terminal(
        self,
        session_id: str,
        terminal_id: str,
        **kwargs: Any,
    ) -> KillTerminalResponse | None:
        """Decline agent-side terminal kill requests."""
        raise RuntimeError("client-side terminals are not supported by the TUI")

    async def create_elicitation(self, message: str, mode: ElicitationMode, **kwargs: Any) -> CreateElicitationResponse:
        """Decline agent-side elicitation requests."""
        raise RuntimeError("client-side elicitation is not supported by the TUI")

    async def complete_elicitation(self, elicitation_id: str, **kwargs: Any) -> None:
        """Accept elicitation completion notifications."""

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Return an empty response for unsupported extension methods."""
        return {}

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        """Ignore unsupported extension notifications."""


async def run_chat(thread_id: str | None = None) -> None:
    """Run an interactive ACP chat session."""
    console = Console()
    prompt = PromptSession[str](history=FileHistory(str(config.CHAT_HISTORY)), key_bindings=_exit_key_bindings())
    permission_prompt = PromptSession[str]()
    client = _TuiClient(console, permission_prompt)
    env = dict(os.environ)
    env["AGENT_ROOT"] = str(config.AGENT_ROOT)
    acp_args = ["-m", "inventory_lab_agent.cli", "acp"]
    if thread_id is not None:
        acp_args = ["-m", "inventory_lab_agent.cli", "--thread-id", thread_id, "acp"]

    console.print(Panel("Type /exit or /quit to leave.", title="inventory-lab agent"))
    async with spawn_agent_process(
        client,
        sys.executable,
        *acp_args,
        cwd=Path.cwd(),
        env=env,
    ) as (conn, _process):
        await conn.initialize(
            protocol_version=PROTOCOL_VERSION,
            client_capabilities=ClientCapabilities(),
            client_info=Implementation(name="inventory-lab-agent-chat", version="0"),
        )
        session = await conn.new_session(cwd=str(Path.cwd()))
        while True:
            try:
                user_input = await prompt.prompt_async("\nYou> ")
            except (EOFError, KeyboardInterrupt):
                break
            message = user_input.strip()
            if not message:
                continue
            if message in {"/exit", "/quit"}:
                break
            await conn.prompt(session_id=session.session_id, prompt=[text_block(message)])
            console.print()


def _exit_key_bindings() -> KeyBindings:
    """Return prompt bindings that clear input before exiting."""
    bindings = KeyBindings()

    @bindings.add("c-c")
    def _handle_ctrl_c(event: KeyPressEvent) -> None:
        if event.current_buffer.text:
            return event.current_buffer.reset()
        event.app.exit(exception=KeyboardInterrupt)

    @bindings.add("c-d")
    def _handle_ctrl_d(event: KeyPressEvent) -> None:
        if event.current_buffer.text:
            return event.current_buffer.reset()
        event.app.exit(exception=EOFError)

    return bindings


def _content_text(content: object) -> str:
    """Return text from an ACP content block."""
    text = getattr(content, "text", None)
    return text if isinstance(text, str) else ""
