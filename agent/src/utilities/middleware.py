"""Shared helpers for agent middleware adapters."""

from __future__ import annotations

import json
from typing import Any, TypeAlias

from langchain_core.messages import SystemMessage

_MessageContent: TypeAlias = str | dict[Any, Any]


def append_system_text(system_message: SystemMessage | None, text: str) -> SystemMessage:
    """Append text to a model request system message."""
    if system_message is None:
        return SystemMessage(content=text)
    if isinstance(system_message.content, str):
        base_prompt = system_message.content.rstrip()
        if not base_prompt:
            return SystemMessage(content=text)
        content: list[_MessageContent] = [
            {"type": "text", "text": base_prompt},
            {"type": "text", "text": text},
        ]
        return SystemMessage(content=content)
    content = [*system_message.content, {"type": "text", "text": text}]
    return SystemMessage(content=content)


def tool_response_json(value: object) -> str:
    """Serialize a tool response as stable JSON."""
    return json.dumps(value, indent=2, sort_keys=True)
