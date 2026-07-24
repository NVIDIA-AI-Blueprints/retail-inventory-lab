"""Tests for terminal chat UI rendering helpers."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Callable
from contextlib import redirect_stdout
from types import SimpleNamespace

from acp.schema import ToolCallProgress, ToolCallStart
from prompt_toolkit import PromptSession
from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output.vt100 import Vt100_Output
from prompt_toolkit.patch_stdout import patch_stdout
from rich.console import Console

from inventory_agent.config import APIConfig
from inventory_agent.frontends.tui import (
    _capture_process_stderr,
    _dashboard_url,
    _print_session_text,
    _prompt_turn,
    _startup_panel,
    _tool_call_label,
    _TuiClient,
)


class _FakeConnection:
    """Fake ACP connection for TUI turn tests."""

    def __init__(self) -> None:
        self.prompt_started = asyncio.Event()
        self.prompt_released = asyncio.Event()
        self.cancelled_sessions: list[str] = []

    async def prompt(self, session_id: str, prompt: object) -> None:
        """Block until cancellation releases the fake turn."""
        self.prompt_started.set()
        await self.prompt_released.wait()

    async def cancel(self, session_id: str) -> None:
        """Record cancellation and release the fake prompt."""
        self.cancelled_sessions.append(session_id)
        self.prompt_released.set()


def test_new_thread_panel_welcomes_user_and_links_dashboard() -> None:
    """New TUI threads show the Dashboard before the first user prompt."""
    output = io.StringIO()
    console = Console(file=output, width=100)

    console.print(_startup_panel(is_new_thread=True, api_config=APIConfig(host="0.0.0.0", port=8080)))

    rendered = output.getvalue()
    assert "Welcome to Inventory Agent." in rendered
    assert "Dashboard" in rendered
    assert "http://127.0.0.1:8080/" in rendered


def test_resumed_thread_panel_omits_welcome() -> None:
    """Loaded TUI threads retain the compact session guidance."""
    output = io.StringIO()
    console = Console(file=output, width=80)

    console.print(_startup_panel(is_new_thread=False, api_config=APIConfig()))

    rendered = output.getvalue()
    assert "Type /exit or /quit to leave." in rendered
    assert "Welcome to Inventory Agent." not in rendered
    assert "Dashboard:" not in rendered


def test_dashboard_url_brackets_ipv6_hosts() -> None:
    """Dashboard links are browser-safe for IPv6 API addresses."""
    assert _dashboard_url(APIConfig(host="::1", port=8080)) == "http://[::1]:8080/"


def test_capture_process_stderr_keeps_recent_diagnostics() -> None:
    """ACP stderr capture remains bounded while preserving the failure tail."""

    async def capture() -> list[str]:
        reader = asyncio.StreamReader()
        chunks: list[str] = []
        reader.feed_data(b"x" * 17_000)
        reader.feed_data(b"specific failure")
        reader.feed_eof()
        await _capture_process_stderr(reader, chunks)
        return chunks

    stderr = "".join(asyncio.run(capture()))

    assert len(stderr) == 16_000
    assert stderr.endswith("specific failure")


def test_tool_call_label_includes_title_and_arguments() -> None:
    """Tool labels include the function title and compact arguments."""
    labels_by_id: dict[str, str] = {}
    update = ToolCallStart(
        session_update="tool_call",
        tool_call_id="call-1",
        title="dispatch_subagent",
        status="pending",
        raw_input={"subagent_name": "developer", "prompt": "fix the tests"},
    )

    assert _tool_call_label(update, labels_by_id) == (
        'dispatch_subagent {"prompt": "fix the tests", "subagent_name": "developer"}'
    )
    assert labels_by_id == {"call-1": 'dispatch_subagent {"prompt": "fix the tests", "subagent_name": "developer"}'}


def test_tool_call_label_reuses_started_label_for_completion() -> None:
    """Completion updates reuse the label captured from the start update."""
    labels_by_id = {"call-1": 'dispatch_subagent {"prompt": "fix the tests", "subagent_name": "developer"}'}
    update = ToolCallProgress(
        session_update="tool_call_update",
        tool_call_id="call-1",
        status="completed",
    )

    assert _tool_call_label(update, labels_by_id) == (
        'dispatch_subagent {"prompt": "fix the tests", "subagent_name": "developer"}'
    )


def test_tool_call_label_omits_large_structured_arguments() -> None:
    """Large nested arguments are omitted from inline labels."""
    labels_by_id: dict[str, str] = {}
    update = ToolCallStart(
        session_update="tool_call",
        tool_call_id="call-1",
        title="write_todos",
        status="pending",
        raw_input={"todos": [{"content": "one"}, {"content": "two"}]},
    )

    assert _tool_call_label(update, labels_by_id) == "write_todos"


def test_streamed_text_preserves_chunk_boundaries_without_rich_wrapping() -> None:
    """Streamed chunks use the terminal cursor instead of independent Rich layouts."""
    output = io.StringIO()
    console = Console(file=output, width=10)

    asyncio.run(_print_session_text(console, "Done. The developer "))
    asyncio.run(_print_session_text(console, "subagent created hello_world.py."))

    assert output.getvalue() == "Done. The developer subagent created hello_world.py."


def test_streamed_agent_message_rerenders_markdown() -> None:
    """Agent message chunks update one live Markdown response."""
    output = io.StringIO()
    client = _TuiClient(Console(file=output, width=80), object())  # type: ignore[arg-type]
    client.start_turn()

    asyncio.run(
        client.session_update(
            "session-1",
            SimpleNamespace(
                session_update="agent_message_chunk",
                content=SimpleNamespace(text="Dashboard: **http"),
            ),
        )
    )
    asyncio.run(
        client.session_update(
            "session-1",
            SimpleNamespace(
                session_update="agent_message_chunk",
                content=SimpleNamespace(text="://127.0.0.1:8080/**"),
            ),
        )
    )
    client.finish_turn()

    assert output.getvalue().strip() == "Dashboard: http://127.0.0.1:8080/"


def test_background_stream_preserves_text_while_prompt_is_active() -> None:
    """Background chunks render once above an active input prompt."""

    async def render() -> str:
        output_buffer = io.StringIO()
        output = Vt100_Output(
            output_buffer,
            get_size=lambda: Size(rows=24, columns=80),
            term="xterm",
            enable_cpr=False,
        )
        with (
            create_pipe_input() as pipe_input,
            create_app_session(input=pipe_input, output=output),
            redirect_stdout(output_buffer),
            patch_stdout(raw=True),
        ):
            console = Console()
            prompt = PromptSession[str]()
            prompt_task = asyncio.create_task(prompt.prompt_async("You> "))
            await asyncio.sleep(0)
            await _print_session_text(console, "Background response ")
            await _print_session_text(console, "finished intact.")
            await _print_session_text(console, "\n")
            async with asyncio.timeout(1):
                while "Background response finished intact." not in output_buffer.getvalue():
                    await asyncio.sleep(0.01)
            pipe_input.send_text("/quit\n")
            await prompt_task
        return output_buffer.getvalue()

    output = asyncio.run(render())

    assert output.count("Background response finished intact.") == 1


def test_prompt_turn_cancels_active_prompt() -> None:
    """_prompt_turn sends ACP cancellation when the active turn is interrupted."""

    async def run_turn() -> None:
        conn = _FakeConnection()
        removed = False

        tasks: list[asyncio.Task[None]] = []

        def install_cancel_handler(cancel_event: asyncio.Event) -> Callable[[], None]:
            async def trigger_cancel() -> None:
                await conn.prompt_started.wait()
                cancel_event.set()

            tasks.append(asyncio.create_task(trigger_cancel()))

            def remove() -> None:
                nonlocal removed
                removed = True

            return remove

        await _prompt_turn(
            conn,
            "session-1",
            "hello",
            Console(file=io.StringIO()),
            install_cancel_handler=install_cancel_handler,
        )

        assert conn.cancelled_sessions == ["session-1"]
        assert removed is True
        assert all(task.done() for task in tasks)

    asyncio.run(run_turn())
