"""Build and inspect the LangGraph SQLite checkpointer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from .. import config


@dataclass(frozen=True)
class CheckpointSession:
    """Summarize one checkpointed agent session."""

    thread_id: str
    checkpoint_count: int
    latest_checkpoint_id: str
    first_request: str


@dataclass(frozen=True)
class CheckpointMessage:
    """Represent one persisted conversation message for client replay."""

    role: Literal["user", "assistant"]
    content: str
    message_id: str | None = None


@dataclass(frozen=True)
class _SessionSummary:
    checkpoint_count: int
    first_checkpoint_id: str
    latest_checkpoint_id: str
    first_request: str


async def build_checkpointer() -> AsyncSqliteSaver:
    """Create the persistent SQLite LangGraph checkpointer."""
    conn = await aiosqlite.connect(config.CHECKPOINTS_DB)
    checkpointer = AsyncSqliteSaver(conn)
    await checkpointer.setup()
    return checkpointer


async def checkpoint_sessions(checkpointer: AsyncSqliteSaver) -> list[CheckpointSession]:
    """Return checkpointed sessions ordered by most recent checkpoint."""
    sessions: dict[str, _SessionSummary] = {}
    async for checkpoint_tuple in checkpointer.alist(None):
        thread_id, checkpoint_id = _checkpoint_ids(checkpoint_tuple.config)
        if thread_id is None or checkpoint_id is None:
            continue
        summary = sessions.get(thread_id)
        if summary is None:
            sessions[thread_id] = _SessionSummary(
                checkpoint_count=1,
                first_checkpoint_id=checkpoint_id,
                latest_checkpoint_id=checkpoint_id,
                first_request=_first_request_preview(checkpoint_tuple.checkpoint),
            )
            continue

        sessions[thread_id] = _updated_summary(summary, checkpoint_id, checkpoint_tuple.checkpoint)

    return [
        CheckpointSession(
            thread_id=thread_id,
            checkpoint_count=summary.checkpoint_count,
            latest_checkpoint_id=summary.latest_checkpoint_id,
            first_request=summary.first_request,
        )
        for thread_id, summary in sorted(
            sessions.items(),
            key=lambda item: item[1].latest_checkpoint_id,
            reverse=True,
        )
    ]


async def delete_checkpoint_session(checkpointer: AsyncSqliteSaver, thread_id: str) -> None:
    """Delete a checkpointed session by thread ID."""
    await checkpointer.adelete_thread(thread_id)


async def checkpoint_messages(checkpointer: AsyncSqliteSaver, thread_id: str) -> list[CheckpointMessage]:
    """Return the latest persisted user and assistant messages for a thread."""
    checkpoint_tuple = await checkpointer.aget_tuple(
        {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}},
    )
    if checkpoint_tuple is None:
        return []

    messages = _checkpoint_message_values(checkpoint_tuple.checkpoint)
    history: list[CheckpointMessage] = []
    for message in messages:
        role = _message_role(message)
        content = _message_text(message)
        if role == "" or not content:
            continue
        history.append(
            CheckpointMessage(
                role=role,
                content=content,
                message_id=_message_id(message),
            )
        )
    return history


def _checkpoint_ids(checkpoint_config: Mapping[str, object]) -> tuple[str | None, str | None]:
    """Return thread and checkpoint IDs from a LangGraph checkpoint config."""
    configurable = checkpoint_config.get("configurable")
    if not isinstance(configurable, Mapping):
        return None, None

    thread_id = configurable.get("thread_id")
    checkpoint_id = configurable.get("checkpoint_id")
    if thread_id is None or checkpoint_id is None:
        return None, None
    return str(thread_id), str(checkpoint_id)


def _updated_summary(summary: _SessionSummary, checkpoint_id: str, checkpoint: object) -> _SessionSummary:
    """Return a session summary updated with one checkpoint."""
    first_checkpoint_id = summary.first_checkpoint_id
    latest_checkpoint_id = summary.latest_checkpoint_id
    first_request = summary.first_request
    if checkpoint_id < first_checkpoint_id:
        first_checkpoint_id = checkpoint_id
        first_request = _first_request_preview(checkpoint)
    if checkpoint_id > latest_checkpoint_id:
        latest_checkpoint_id = checkpoint_id

    return _SessionSummary(
        checkpoint_count=summary.checkpoint_count + 1,
        first_checkpoint_id=first_checkpoint_id,
        latest_checkpoint_id=latest_checkpoint_id,
        first_request=first_request,
    )


def _first_request_preview(checkpoint: object) -> str:
    """Return the first user request preview from a checkpoint."""
    if not isinstance(checkpoint, Mapping):
        return ""

    channel_values = checkpoint.get("channel_values")
    if not isinstance(channel_values, Mapping):
        return ""

    start_values = channel_values.get("__start__")
    if not isinstance(start_values, Mapping):
        return ""

    messages = start_values.get("messages")
    if not isinstance(messages, list):
        return ""

    for message in messages:
        if _message_role(message) == "user":
            return _truncate(_message_text(message), 150)
    return ""


def _message_role(message: object) -> Literal["user", "assistant", ""]:
    """Return a normalized message role."""
    if isinstance(message, Mapping):
        role = message.get("role")
        if role in {"user", "human"}:
            return "user"
        if role in {"assistant", "ai"}:
            return "assistant"
        return ""

    message_type = getattr(message, "type", "")
    if message_type == "human":
        return "user"
    if message_type == "ai":
        return "assistant"
    return ""


def _checkpoint_message_values(checkpoint: object) -> list[object]:
    """Return conversation messages from a checkpoint's channel values."""
    if not isinstance(checkpoint, Mapping):
        return []
    channel_values = checkpoint.get("channel_values")
    if not isinstance(channel_values, Mapping):
        return []

    messages = channel_values.get("messages")
    if isinstance(messages, list):
        return messages

    # Initial checkpoints store the first request under the start channel.
    start_values = channel_values.get("__start__")
    if not isinstance(start_values, Mapping):
        return []
    start_messages = start_values.get("messages")
    return start_messages if isinstance(start_messages, list) else []


def _message_id(message: object) -> str | None:
    """Return a persisted message identifier when available."""
    message_id = message.get("id") if isinstance(message, Mapping) else getattr(message, "id", None)
    return str(message_id) if message_id is not None else None


def _message_text(message: object) -> str:
    """Return text content from a message."""
    content = message.get("content") if isinstance(message, Mapping) else getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""

    text_parts: list[str] = []
    for block in content:
        if isinstance(block, Mapping):
            block_text = block.get("text")
            if isinstance(block_text, str):
                text_parts.append(block_text)
        elif isinstance(block, str):
            text_parts.append(block)
    return " ".join(text_parts)


def _truncate(text: str, max_length: int) -> str:
    """Return text capped to the requested display length."""
    normalized = " ".join(text.split())
    if len(normalized) <= max_length:
        return normalized
    return f"{normalized[: max_length - 3]}..."
