"""Tests for agent checkpoint session helpers."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from inventory_agent.agent import checkpointer


class _FakeDeltaSnapshot(list[object]):
    """Match the list-like shape returned by LangGraph delta checkpoints."""

    def __init__(self, value: list[object]) -> None:
        super().__init__([value])
        self.value = value


def test_message_role_supports_mapping_and_human_message() -> None:
    """The private role helper normalizes mappings and LangChain messages."""
    assert checkpointer._message_role({"role": "user"}) == "user"
    assert checkpointer._message_role(HumanMessage(content="hello")) == "user"
    assert checkpointer._message_role(AIMessage(content="hello")) == "assistant"
    assert checkpointer._message_role({"role": 123}) == ""


def test_message_text_supports_strings_and_content_blocks() -> None:
    """The private text helper extracts supported message content shapes."""
    assert checkpointer._message_text({"content": "hello"}) == "hello"
    assert checkpointer._message_text({"content": [{"text": "hello"}, "world", {"ignored": True}]}) == "hello world"
    assert checkpointer._message_text({"content": 123}) == ""


def test_message_list_unwraps_delta_snapshot() -> None:
    """The message helper returns the value carried by a delta snapshot."""
    messages = [HumanMessage(content="hello")]

    assert checkpointer._message_list(_FakeDeltaSnapshot(messages)) == messages


def test_first_request_preview_returns_truncated_first_user_message() -> None:
    """The private preview helper normalizes the first user message."""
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

    preview = checkpointer._first_request_preview(checkpoint)

    assert preview.startswith("hello world")
    assert len(preview) == 150
    assert preview.endswith("...")


def test_truncate_normalizes_whitespace() -> None:
    """The private truncation helper normalizes whitespace before applying its cap."""
    assert checkpointer._truncate("hello\n\nworld", 20) == "hello world"
    assert checkpointer._truncate("abcdef", 5) == "ab..."


def test_checkpoint_session_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checkpoint sessions can be listed and deleted."""
    monkeypatch.setattr(checkpointer.config, "CHECKPOINTS_DB", tmp_path / "checkpoints.db")

    async def scenario() -> None:
        saver = await checkpointer.build_checkpointer()
        try:
            await _write_checkpoint(saver, "older", "00000000-0000-4000-8000-000000000001", "older request")
            await _write_checkpoint(saver, "newer", "00000000-0000-4000-8000-000000000002", "newer request")

            sessions = await checkpointer.checkpoint_sessions(saver)
            assert [session.thread_id for session in sessions] == ["newer", "older"]
            assert sessions[0].first_request == "newer request"

            await checkpointer.delete_checkpoint_session(saver, "older")
            remaining = await checkpointer.checkpoint_sessions(saver)
            assert [session.thread_id for session in remaining] == ["newer"]
            await checkpointer.delete_checkpoint_session(saver, "newer")
            assert await checkpointer.checkpoint_sessions(saver) == []
        finally:
            await saver.conn.close()

    asyncio.run(scenario())


def test_checkpoint_messages_returns_ordered_conversation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checkpoint history combines the latest snapshot with newer prompts."""
    monkeypatch.setattr(checkpointer.config, "CHECKPOINTS_DB", tmp_path / "checkpoints.db")

    async def scenario() -> None:
        saver = await checkpointer.build_checkpointer()
        try:
            checkpoint = empty_checkpoint()
            checkpoint["id"] = "00000000-0000-4000-8000-000000000001"
            checkpoint["channel_values"] = {
                "messages": [
                    HumanMessage(content="hello", id="user-1"),
                    AIMessage(content="hi there", id="assistant-1"),
                    AIMessage(content="\n\n", id="assistant-blank"),
                    ToolMessage(content="internal result", tool_call_id="tool-1"),
                ]
            }
            await saver.aput(
                {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}},
                checkpoint,
                {},
                {},
            )
            await _write_checkpoint(
                saver,
                "thread-1",
                "00000000-0000-4000-8000-000000000002",
                "follow up",
                message_id="user-2",
            )

            assert await checkpointer.checkpoint_messages(saver, "thread-1") == [
                checkpointer.CheckpointMessage(role="user", content="hello", message_id="user-1"),
                checkpointer.CheckpointMessage(role="assistant", content="hi there", message_id="assistant-1"),
                checkpointer.CheckpointMessage(role="user", content="follow up", message_id="user-2"),
            ]
            assert await checkpointer.checkpoint_messages(saver, "missing") == []
        finally:
            await saver.conn.close()

    asyncio.run(scenario())


def test_checkpoint_messages_replays_pending_message_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checkpoint history reconstructs complete turns stored only as pending writes."""
    monkeypatch.setattr(checkpointer.config, "CHECKPOINTS_DB", tmp_path / "checkpoints.db")

    async def scenario() -> None:
        saver = await checkpointer.build_checkpointer()
        try:
            conversation = [
                HumanMessage(content="can you move it back to draft now?", id="user-1"),
                AIMessage(content="The experiment is back in DRAFT.", id="assistant-1"),
                HumanMessage(content="what is the status now?", id="user-2"),
                AIMessage(content="The experiment remains in DRAFT.", id="assistant-2"),
            ]
            for index, message in enumerate(conversation, start=1):
                checkpoint = empty_checkpoint()
                checkpoint["id"] = f"00000000-0000-4000-8000-{index:012d}"
                saved_config = await saver.aput(
                    {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}},
                    checkpoint,
                    {},
                    {},
                )
                await saver.aput_writes(saved_config, [("messages", [message])], task_id=f"task-{index}")

            assert await checkpointer.checkpoint_messages(saver, "thread-1") == [
                checkpointer.CheckpointMessage(
                    role="user",
                    content="can you move it back to draft now?",
                    message_id="user-1",
                ),
                checkpointer.CheckpointMessage(
                    role="assistant",
                    content="The experiment is back in DRAFT.",
                    message_id="assistant-1",
                ),
                checkpointer.CheckpointMessage(role="user", content="what is the status now?", message_id="user-2"),
                checkpointer.CheckpointMessage(
                    role="assistant",
                    content="The experiment remains in DRAFT.",
                    message_id="assistant-2",
                ),
            ]
        finally:
            await saver.conn.close()

    asyncio.run(scenario())


def test_checkpointer_closes_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The SQLite saver exposes its connection for explicit closure."""
    monkeypatch.setattr(checkpointer.config, "CHECKPOINTS_DB", tmp_path / "checkpoints.db")

    async def scenario() -> None:
        saver = await checkpointer.build_checkpointer()
        await saver.conn.close()

        with pytest.raises(ValueError, match="no active connection"):
            await saver.conn.execute("select 1")

    asyncio.run(scenario())


async def _write_checkpoint(
    saver: AsyncSqliteSaver,
    thread_id: str,
    checkpoint_id: str,
    request: str,
    message_id: str | None = None,
) -> None:
    """Write one checkpoint with a user request."""
    checkpoint = empty_checkpoint()
    checkpoint["id"] = checkpoint_id
    checkpoint["channel_values"] = {"__start__": {"messages": [{"role": "user", "content": request, "id": message_id}]}}
    await saver.aput(
        {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}},
        checkpoint,
        {},
        {},
    )
