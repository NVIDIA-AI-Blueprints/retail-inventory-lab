# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conversation messages owned by experiments and passed to their workers."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import ClassVar
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

MAX_CONVERSATION_CHARS = 40_000
TRUNCATION_MARKER = "\n[Message truncated; read the full conversation for the remainder.]"
CONVERSATION_READ_HINT = (
    "Read the full conversation with get_experiment_messages(experiment_id=..., offset=0, limit=40000). "
    "Offsets and limits count characters; follow next_offset to read another page."
)


class ConversationMessage(BaseModel):
    """One attributed message, optionally linked to its worker run details."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(default_factory=lambda: f"message-{uuid4()}", min_length=1)
    author: str = Field(min_length=1)
    content: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    run_id: str | None = Field(default=None, min_length=1)


def bound_message(content: str, max_chars: int = MAX_CONVERSATION_CHARS) -> str:
    """Return a message within a character budget, ending an oversized one with the truncation marker.

    The stored message is never modified; this bounds only what an agent is
    sent, as the prompt history does.
    """
    if len(content) <= max_chars:
        return content
    return content[:max_chars - len(TRUNCATION_MARKER)] + TRUNCATION_MARKER


def format_conversation(
    messages: Sequence[ConversationMessage], *, max_chars: int | None = MAX_CONVERSATION_CHARS,
) -> str:
    """Render history in order, keeping recent messages and the latest user request.

    A bounded prompt keeps whole messages where possible. An oversized latest
    user request (or latest message when there is no user request) gets an
    explicit truncation marker. Stored messages are never modified. Passing
    ``max_chars=None`` renders the full transcript for paginated reads.
    """
    entries = [f"{message.author}:\n{message.content}" for message in messages]
    transcript = "\n\n".join(entries)
    if max_chars is None or len(transcript) <= max_chars:
        return transcript

    notice = "[Some conversation history was omitted. Use get_experiment_messages to read it.]\n\n"
    truncated = TRUNCATION_MARKER
    remaining = max_chars - len(notice)
    # Reserve space for the latest user instruction before adding recent replies.
    anchor = next(
        (index for index in range(len(messages) - 1, -1, -1) if messages[index].author == "user"),
        len(messages) - 1,
    )
    entry = entries[anchor]
    if len(entry) > remaining:
        entry = entry[:remaining - len(truncated)] + truncated
    selected = {anchor: entry}
    remaining -= len(entry)
    # Fill the rest of the budget with whole messages, newest first. Sorting
    # the selected indices restores their original order for the agent.
    for index in range(len(entries) - 1, -1, -1):
        if index == anchor:
            continue
        if len(entries[index]) + 2 > remaining:
            break
        selected[index] = entries[index]
        remaining -= len(entries[index]) + 2
    return notice + "\n\n".join(selected[index] for index in sorted(selected))
