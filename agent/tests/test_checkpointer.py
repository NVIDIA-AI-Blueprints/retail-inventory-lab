"""Tests for agent checkpoint session helpers."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from inventory_lab_assistant.assistant import checkpointer
from inventory_lab_assistant.utilities.eventbus import CheckpointerStopped, EventBus, Shutdown


def test_message_role_supports_mapping_and_human_message() -> None:
    """message_role normalizes mapping and LangChain human messages."""
    assert checkpointer.message_role({"role": "user"}) == "user"
    assert checkpointer.message_role(HumanMessage(content="hello")) == "user"
    assert checkpointer.message_role({"role": 123}) == ""


def test_message_text_supports_strings_and_content_blocks() -> None:
    """message_text extracts text from supported message content shapes."""
    assert checkpointer.message_text({"content": "hello"}) == "hello"
    assert checkpointer.message_text({"content": [{"text": "hello"}, "world", {"ignored": True}]}) == "hello world"
    assert checkpointer.message_text({"content": 123}) == ""


def test_first_request_preview_returns_truncated_first_user_message() -> None:
    """first_request_preview returns a normalized preview from the first user message."""
    checkpoint = {
        "channel_values": {
            "__start__": {
                "messages": [
                    {"role": "assistant", "content": "ignored"},
                    {"role": "user", "content": "hello\n" + ("world " * 40)},
                ],
            },
        },
    }

    preview = checkpointer.first_request_preview(checkpoint)

    assert preview.startswith("hello world")
    assert len(preview) == 150
    assert preview.endswith("...")


def test_truncate_normalizes_whitespace() -> None:
    """truncate collapses whitespace before applying the length cap."""
    assert checkpointer.truncate("hello\n\nworld", 20) == "hello world"
    assert checkpointer.truncate("abcdef", 5) == "ab..."


def test_checkpoint_session_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checkpoint sessions can be listed, pruned, and deleted."""
    monkeypatch.setattr(checkpointer.config, "CHECKPOINTS_DB", tmp_path / "checkpoints.db")

    async def scenario() -> None:
        saver = await checkpointer.build_checkpointer(EventBus())
        try:
            await _write_checkpoint(saver, "older", "00000000-0000-4000-8000-000000000001", "older request")
            await _write_checkpoint(saver, "newer", "00000000-0000-4000-8000-000000000002", "newer request")

            sessions = await checkpointer.checkpoint_sessions(saver)
            assert [session.thread_id for session in sessions] == ["newer", "older"]
            assert sessions[0].first_request == "newer request"

            dry_run = await checkpointer.prune_checkpoint_sessions(saver, 1)
            assert [session.thread_id for session in dry_run] == ["older"]
            assert len(await checkpointer.checkpoint_sessions(saver)) == 2

            deleted = await checkpointer.prune_checkpoint_sessions(saver, 1, delete=True)
            assert len(deleted) == 1
            remaining = await checkpointer.checkpoint_sessions(saver)
            assert len(remaining) == 1

            await checkpointer.delete_checkpoint_session(saver, remaining[0].thread_id)
            assert await checkpointer.checkpoint_sessions(saver) == []
        finally:
            await saver.conn.close()

    asyncio.run(scenario())


def test_checkpointer_closes_on_shutdown_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AssistantCheckpointer closes its SQLite connection on core shutdown."""
    monkeypatch.setattr(checkpointer.config, "CHECKPOINTS_DB", tmp_path / "checkpoints.db")

    async def scenario() -> None:
        event_bus = EventBus()
        saver = await checkpointer.build_checkpointer(event_bus)
        stopped = event_bus.wait_for(CheckpointerStopped)

        Shutdown().publish(event_bus)
        await stopped

        with pytest.raises(ValueError, match="no active connection"):
            await saver.conn.execute("select 1")

    asyncio.run(scenario())


async def _write_checkpoint(
    saver: AsyncSqliteSaver,
    thread_id: str,
    checkpoint_id: str,
    request: str,
) -> None:
    """Write one checkpoint with a user request."""
    checkpoint = empty_checkpoint()
    checkpoint["id"] = checkpoint_id
    checkpoint["channel_values"] = {"__start__": {"messages": [{"role": "user", "content": request}]}}
    await saver.aput(
        {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}},
        checkpoint,
        {},
        {},
    )
