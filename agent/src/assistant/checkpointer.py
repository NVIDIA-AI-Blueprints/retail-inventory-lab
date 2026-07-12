"""Build and inspect the LangGraph SQLite checkpointer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from .. import config
from ..utilities.eventbus import AssistantEvent, CheckpointerStopped, EventBus, RemoveListener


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


class AssistantCheckpointer(AsyncSqliteSaver):
    """SQLite checkpointer that closes itself on application shutdown."""

    def __init__(self, conn: aiosqlite.Connection, *, event_bus: EventBus) -> None:
        super().__init__(conn)
        self._event_bus = event_bus
        self._remove_shutdown_listener: RemoveListener | None = event_bus.listen(
            "core.shutdown",
            self._shutdown_handler,
        )

    async def close(self) -> None:
        """Unsubscribe lifecycle listeners and close the SQLite connection."""
        if self._remove_shutdown_listener is not None:
            self._remove_shutdown_listener()
            self._remove_shutdown_listener = None
        await self.conn.close()
        CheckpointerStopped().publish(self._event_bus)

    async def _shutdown_handler(self, event: AssistantEvent) -> None:
        """Handle application shutdown."""
        await self.close()


async def build_checkpointer(event_bus: EventBus) -> AssistantCheckpointer:
    """Create the persistent SQLite LangGraph checkpointer."""
    conn = await aiosqlite.connect(config.CHECKPOINTS_DB)
    checkpointer = AssistantCheckpointer(conn, event_bus=event_bus)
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
                first_request=first_request_preview(checkpoint_tuple.checkpoint),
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


async def prune_checkpoint_sessions(
    checkpointer: AsyncSqliteSaver,
    keep: int,
    *,
    delete: bool = False,
) -> list[CheckpointSession]:
    """Return sessions selected for pruning and optionally delete them."""
    sessions = await checkpoint_sessions(checkpointer)
    prune_sessions = sessions[keep:]
    if delete:
        for session in prune_sessions:
            await delete_checkpoint_session(checkpointer, session.thread_id)
    return prune_sessions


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
        first_request = first_request_preview(checkpoint)
    if checkpoint_id > latest_checkpoint_id:
        latest_checkpoint_id = checkpoint_id

    return _SessionSummary(
        checkpoint_count=summary.checkpoint_count + 1,
        first_checkpoint_id=first_checkpoint_id,
        latest_checkpoint_id=latest_checkpoint_id,
        first_request=first_request,
    )


def first_request_preview(checkpoint: object) -> str:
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
        if message_role(message) == "user":
            return truncate(message_text(message), 150)
    return ""


def message_role(message: object) -> str:
    """Return a normalized message role."""
    if isinstance(message, Mapping):
        role = message.get("role")
        return role if isinstance(role, str) else ""

    message_type = getattr(message, "type", "")
    return "user" if message_type == "human" else ""


def message_text(message: object) -> str:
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


def truncate(text: str, max_length: int) -> str:
    """Return text capped to the requested display length."""
    normalized = " ".join(text.split())
    if len(normalized) <= max_length:
        return normalized
    return f"{normalized[: max_length - 3]}..."
