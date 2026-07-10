"""Build and inspect the LangGraph SQLite checkpointer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from uuid import uuid4

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from . import config


@dataclass(frozen=True)
class CheckpointSession:
    """Summarize one checkpointed agent session."""

    thread_id: str
    checkpoint_count: int
    latest_checkpoint_id: str
    first_request: str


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


async def checkpoint_sessions() -> list[CheckpointSession]:
    """Return checkpointed sessions ordered by most recent checkpoint."""
    if not config.CHECKPOINTS_DB.exists():
        return []

    sessions: dict[str, _SessionSummary] = {}
    checkpointer = await build_checkpointer()
    try:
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
    finally:
        await checkpointer.conn.close()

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


async def delete_checkpoint_session(thread_id: str) -> None:
    """Delete a checkpointed session by thread ID."""
    checkpointer = await build_checkpointer()
    try:
        await checkpointer.adelete_thread(thread_id)
    finally:
        await checkpointer.conn.close()


async def copy_checkpoint_session(source_thread_id: str, target_thread_id: str | None = None) -> str:
    """Copy a checkpointed session into a new thread ID."""
    target_thread_id = target_thread_id or uuid4().hex
    checkpointer = await build_checkpointer()
    try:
        source_count = await _thread_checkpoint_count(checkpointer, source_thread_id)
        if source_count == 0:
            raise ValueError(f"Source session does not exist: {source_thread_id}")
        target_count = await _thread_checkpoint_count(checkpointer, target_thread_id)
        if target_count > 0:
            raise ValueError(f"Target session already exists: {target_thread_id}")

        await checkpointer.conn.execute(
            """
            INSERT INTO checkpoints (
                thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                type, checkpoint, metadata
            )
            SELECT
                ?, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                type, checkpoint, metadata
            FROM checkpoints
            WHERE thread_id = ?
            """,
            (target_thread_id, source_thread_id),
        )
        await checkpointer.conn.execute(
            """
            INSERT INTO writes (
                thread_id, checkpoint_ns, checkpoint_id, task_id,
                idx, channel, type, value
            )
            SELECT
                ?, checkpoint_ns, checkpoint_id, task_id,
                idx, channel, type, value
            FROM writes
            WHERE thread_id = ?
            """,
            (target_thread_id, source_thread_id),
        )
        await checkpointer.conn.commit()
    finally:
        await checkpointer.conn.close()
    return target_thread_id


async def prune_checkpoint_sessions(keep: int) -> list[CheckpointSession]:
    """Delete old checkpointed sessions and return the deleted sessions."""
    sessions = await checkpoint_sessions()
    deleted_sessions = sessions[keep:]
    for session in deleted_sessions:
        await delete_checkpoint_session(session.thread_id)
    return deleted_sessions


async def _thread_checkpoint_count(checkpointer: AsyncSqliteSaver, thread_id: str) -> int:
    """Return checkpoint count for one thread."""
    async with checkpointer.conn.execute(
        "SELECT count(*) FROM checkpoints WHERE thread_id = ?",
        (thread_id,),
    ) as cursor:
        row = await cursor.fetchone()
    return int(row[0]) if row is not None else 0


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


def _message_role(message: object) -> str:
    """Return a normalized message role."""
    if isinstance(message, Mapping):
        role = message.get("role")
        return role if isinstance(role, str) else ""

    message_type = getattr(message, "type", "")
    return "user" if message_type == "human" else ""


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
