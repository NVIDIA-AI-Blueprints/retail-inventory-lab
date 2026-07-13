"""Tests for terminal chat UI rendering helpers."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Callable

from acp.schema import ToolCallProgress, ToolCallStart
from rich.console import Console

from inventory_lab_assistant.frontends.tui import (
    _capture_process_stderr,
    _print_session_text,
    _prompt_turn,
    _tool_call_label,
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
