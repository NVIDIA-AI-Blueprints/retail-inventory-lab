"""Interactive terminal chat client for Inventory Agent."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from acp import PROTOCOL_VERSION, spawn_agent_process, text_block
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
from prompt_toolkit.patch_stdout import patch_stdout
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from .. import config, package_version

if TYPE_CHECKING:
    from prompt_toolkit.key_binding import KeyPressEvent

_MAX_STDERR_CHARS = 16_000


class _TuiClient:
    """Handle ACP client callbacks for the terminal chat UI."""

    def __init__(self, console: Console, permission_prompt: PromptSession[str]) -> None:
        self._console = console
        self._permission_prompt = permission_prompt
        self._tool_labels: dict[str, str] = {}
        self._message_text = ""
        self._message_live: Live | None = None

    def start_turn(self) -> None:
        """Prepare a live Markdown region for the next assistant response."""
        self.finish_turn()
        self._message_text = ""

    def finish_turn(self) -> None:
        """Finish the current live Markdown response."""
        if self._message_live is not None:
            self._message_live.stop()
            self._message_live = None

    def on_connect(self, conn: object) -> None:
        """Accept the ACP connection callback."""

    async def session_update(self, session_id: str, update: object, **kwargs: Any) -> None:
        """Render streamed ACP session updates."""
        update_kind = getattr(update, "session_update", None)
        if update_kind == "agent_message_chunk":
            text = _content_text(getattr(update, "content", None))
            if text:
                self._message_text += text
                markdown = Markdown(self._message_text)
                if self._message_live is None:
                    self._message_live = Live(markdown, console=self._console, auto_refresh=False)
                    self._message_live.start(refresh=True)
                else:
                    self._message_live.update(markdown, refresh=True)
            return
        if update_kind == "agent_thought_chunk":
            text = _content_text(getattr(update, "content", None))
            if text:
                await _print_session_text(self._console, text)
            return
        if update_kind in {"tool_call", "tool_call_update"}:
            title = _tool_call_label(update, self._tool_labels)
            status = getattr(update, "status", None)
            label = f"{title} ({status})" if status else str(title)
            await _print_session_line(self._console, f"[dim]tool:[/dim] {label}")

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
    env[config.IGNORE_SIGINT_ENV_VAR] = "1"
    acp_args = ["-m", "inventory_agent.cli", "acp"]

    async with spawn_agent_process(
        client,
        sys.executable,
        *acp_args,
        cwd=Path.cwd(),
        env=env,
    ) as (conn, process):
        stderr_chunks: list[str] = []
        stderr_task = (
            asyncio.create_task(_capture_process_stderr(process.stderr, stderr_chunks))
            if process.stderr is not None
            else None
        )
        try:
            await conn.initialize(
                protocol_version=PROTOCOL_VERSION,
                client_capabilities=ClientCapabilities(),
                client_info=Implementation(name="inventory-agent-chat", version=package_version()),
            )
            cwd = str(Path.cwd())
            if thread_id is None:
                session_id = (await conn.new_session(cwd=cwd)).session_id
            else:
                await conn.load_session(cwd=cwd, session_id=thread_id)
                session_id = thread_id
            console.print(_startup_panel(is_new_thread=thread_id is None, api_config=config.get_config().api))
            with patch_stdout(raw=True):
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
                    client.start_turn()
                    try:
                        await _prompt_turn(conn, session_id, message, console)
                    finally:
                        client.finish_turn()
                    console.print()
        except Exception as exc:
            if process.returncode is None:
                with suppress(TimeoutError):
                    await asyncio.wait_for(process.wait(), timeout=0.25)
            if stderr_task is not None and process.returncode is not None:
                with suppress(TimeoutError):
                    await asyncio.wait_for(asyncio.shield(stderr_task), timeout=0.25)
            stderr = "".join(stderr_chunks).strip()
            if stderr:
                raise RuntimeError(f"ACP server failed:\n{stderr}") from exc
            raise
        finally:
            client.finish_turn()
            if stderr_task is not None:
                stderr_task.cancel()
                with suppress(asyncio.CancelledError):
                    await stderr_task


def _startup_panel(*, is_new_thread: bool, api_config: config.APIConfig) -> Panel:
    """Return the new-thread welcome or compact resumed-thread guidance."""
    if not is_new_thread:
        return Panel("Type /exit or /quit to leave.", title="Inventory Agent")

    dashboard_url = _dashboard_url(api_config)
    message = Text("Welcome to Inventory Agent.\n\n")
    message.append("Plan and run Inventory Lab experiments here, and monitor active work in the Dashboard.\n\n")
    message.append("Dashboard: ")
    message.append(dashboard_url, style=f"link {dashboard_url}")
    message.append("\n\nType /exit or /quit to leave.")
    return Panel(message, title="Inventory Agent")


def _dashboard_url(api_config: config.APIConfig) -> str:
    """Return a browser-reachable Dashboard URL from the API bind address."""
    browser_host = "127.0.0.1" if api_config.host in {"0.0.0.0", "::", "[::]"} else api_config.host
    if ":" in browser_host and not browser_host.startswith("["):
        browser_host = f"[{browser_host}]"
    return f"http://{browser_host}:{api_config.port}/"


async def _capture_process_stderr(stream: asyncio.StreamReader, chunks: list[str]) -> None:
    """Capture bounded diagnostics from the ACP server process."""
    while chunk := await stream.read(4096):
        chunks.append(chunk.decode(errors="replace"))
        joined = "".join(chunks)
        if len(joined) > _MAX_STDERR_CHARS:
            chunks[:] = [joined[-_MAX_STDERR_CHARS:]]


async def _prompt_turn(
    conn: Any,
    session_id: str,
    message: str,
    console: Console,
    *,
    install_cancel_handler: Callable[[asyncio.Event], Callable[[], None]] | None = None,
) -> None:
    """Run one ACP prompt, allowing Ctrl-C to cancel the active turn."""
    prompt_task = asyncio.create_task(conn.prompt(session_id=session_id, prompt=[text_block(message)]))
    cancel_event = asyncio.Event()
    if install_cancel_handler is None:
        install_cancel_handler = _install_turn_cancel_handler
    remove_handler = install_cancel_handler(cancel_event)
    cancel_task = asyncio.create_task(cancel_event.wait())
    try:
        done, _pending = await asyncio.wait(
            {prompt_task, cancel_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if prompt_task in done:
            await prompt_task
            return

        console.print("\n[dim]Cancelling turn...[/dim]")
        await conn.cancel(session_id=session_id)
        try:
            await asyncio.wait_for(asyncio.shield(prompt_task), timeout=2.0)
        except TimeoutError:
            prompt_task.cancel()
            with suppress(asyncio.CancelledError):
                await prompt_task
    finally:
        cancel_task.cancel()
        with suppress(asyncio.CancelledError):
            await cancel_task
        remove_handler()


def _install_turn_cancel_handler(cancel_event: asyncio.Event) -> Callable[[], None]:
    """Install a temporary Ctrl-C handler for an active ACP turn."""
    loop = asyncio.get_running_loop()
    previous_handler = signal.getsignal(signal.SIGINT)

    def request_cancel() -> None:
        cancel_event.set()

    try:
        loop.add_signal_handler(signal.SIGINT, request_cancel)
    except NotImplementedError:
        signal.signal(signal.SIGINT, lambda _signum, _frame: request_cancel())

        def remove_signal_handler() -> None:
            signal.signal(signal.SIGINT, previous_handler)

        return remove_signal_handler

    def remove_loop_handler() -> None:
        loop.remove_signal_handler(signal.SIGINT)
        if callable(previous_handler) or previous_handler in {signal.SIG_DFL, signal.SIG_IGN}:
            signal.signal(signal.SIGINT, previous_handler)

    return remove_loop_handler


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


async def _print_session_text(console: Console, text: str) -> None:
    """Write streamed text through prompt-toolkit's stdout proxy."""
    _write_session_text(console, text)


def _write_session_text(console: Console, text: str) -> None:
    """Write one streamed chunk without forcing a partial-line flush."""
    console.file.write(text)


async def _print_session_line(console: Console, text: str) -> None:
    """Print one complete session update through the stdout proxy."""
    console.print(f"\n{text}")


def _tool_call_label(update: object, labels_by_id: dict[str, str]) -> str:
    """Return a stable descriptive label for a tool call update."""
    tool_call_id = getattr(update, "tool_call_id", None)
    raw_input = getattr(update, "raw_input", None)
    if isinstance(tool_call_id, str) and not raw_input:
        cached_label = labels_by_id.get(tool_call_id)
        if cached_label is not None:
            return cached_label

    title = _tool_call_title(update)
    args_preview = _tool_args_preview(raw_input)
    label = f"{title} {args_preview}" if args_preview else title

    if isinstance(tool_call_id, str) and label and label != tool_call_id:
        labels_by_id[tool_call_id] = label
        return label
    if isinstance(tool_call_id, str):
        return labels_by_id.get(tool_call_id, tool_call_id)
    return label or "tool"


def _tool_call_title(update: object) -> str:
    """Return the best available tool call title."""
    title = getattr(update, "title", None)
    tool_call_id = getattr(update, "tool_call_id", None)
    if isinstance(title, str) and title and title != tool_call_id:
        return title
    raw_input = getattr(update, "raw_input", None)
    if isinstance(raw_input, dict):
        tool_name = raw_input.get("name") or raw_input.get("tool") or raw_input.get("tool_name")
        if isinstance(tool_name, str) and tool_name:
            return tool_name
    return "tool"


def _tool_args_preview(raw_input: object, *, max_length: int = 120) -> str:
    """Return a compact one-line preview of tool arguments."""
    if not isinstance(raw_input, dict) or not raw_input:
        return ""
    args = {
        key: value
        for key, value in raw_input.items()
        if key not in {"name", "tool", "tool_name"} and _is_previewable_tool_arg(value)
    }
    if not args:
        return ""
    text = json.dumps(args, sort_keys=True, ensure_ascii=False)
    if len(text) <= max_length:
        return text
    return f"{text[: max_length - 3]}..."


def _is_previewable_tool_arg(value: object) -> bool:
    """Return whether a tool argument is useful to show inline."""
    if value is None or isinstance(value, bool | int | float | str):
        return True
    if isinstance(value, list):
        return len(value) <= 3 and all(isinstance(item, bool | int | float | str | None) for item in value)
    return False
