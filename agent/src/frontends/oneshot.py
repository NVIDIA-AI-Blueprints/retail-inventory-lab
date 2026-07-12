"""Non-interactive assistant execution helpers."""

from __future__ import annotations

from uuid import uuid4

from langchain_core.messages import BaseMessage

from ..assistant import AgentGraph


async def execute_prompt(graph: AgentGraph, prompt: str, thread_id: str | None = None) -> str:
    """Run one prompt through the assistant graph and return the final response text."""
    result = await graph.ainvoke(
        {"messages": [{"role": "user", "content": prompt}]},
        config={"configurable": {"thread_id": thread_id or uuid4().hex}},
    )
    return final_message_text(result)


def final_message_text(result: object) -> str:
    """Extract the final assistant message text from an agent result."""
    if not isinstance(result, dict):
        return ""
    messages = result.get("messages")
    if not isinstance(messages, list):
        return ""
    for message in reversed(messages):
        if message_role(message) == "assistant":
            return message_text(message)
    return ""


def message_role(message: object) -> str:
    """Return a normalized message role."""
    if isinstance(message, BaseMessage):
        return "assistant" if message.type == "ai" else message.type
    if isinstance(message, dict):
        role = message.get("role")
        return role if isinstance(role, str) else ""
    return ""


def message_text(message: object) -> str:
    """Return text content from a message."""
    if isinstance(message, BaseMessage):
        return message.text
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return " ".join(_content_block_text(block) for block in content).strip()


def _content_block_text(block: object) -> str:
    """Return text from one message content block."""
    if isinstance(block, str):
        return block
    if not isinstance(block, dict):
        return ""
    text = block.get("text")
    return text if isinstance(text, str) else ""
