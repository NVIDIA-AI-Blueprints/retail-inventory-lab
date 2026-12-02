# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""General helpers shared across Inventory Agent components."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .services.subagents import ConversationMessage

# The conversation history a worker's prompt receives, in characters.
MAX_CONVERSATION_CHARS = 40_000
TRUNCATION_MARKER = "\n[Message truncated; read the full conversation for the remainder.]"


def resolve_project_path(root: Path, path: Path | str) -> Path:
    """Resolve a project path, rejecting traversal and symlink escapes."""
    root = root.expanduser().resolve()
    resolved = (root / Path(path).expanduser()).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path {path} is outside the project root {root}")
    return resolved


def tool_response_json(value: object) -> str:
    """Serialize a tool response as stable JSON."""
    return json.dumps(value, indent=2, sort_keys=True)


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
