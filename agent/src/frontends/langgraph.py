"""LangGraph Agent Server frontend for Inventory Lab Assistant."""

from __future__ import annotations

from os import PathLike
from pathlib import Path

from ..agent import AgentGraph
from ..core import Application
from ..subagents.middleware import ASSISTANT_THREAD_ID_METADATA_KEY
from ..utilities import AssistantEvent, RemoveListener

_application: Application | None = None
_remove_subagent_completion_listener: RemoveListener | None = None


async def build_graph(cwd: str | PathLike[str] | None = None) -> AgentGraph:
    """Bootstrap the application and build a graph for LangGraph Agent Server."""
    global _application
    global _remove_subagent_completion_listener

    # create the application and agent graph
    if _application is None:
        _application = await Application.bootstrap()
    await _application.start()
    graph = _application.agent_factory(cwd=Path.cwd() if cwd is None else cwd)

    # Create a subagent job completion listener
    if _remove_subagent_completion_listener is not None:
        _remove_subagent_completion_listener()
        _remove_subagent_completion_listener = None

    async def handle_event(event: AssistantEvent) -> None:
        await _resume_thread_for_subagent_completion(graph, event)

    _remove_subagent_completion_listener = _application.event_bus.listen("subagents.job-end", handle_event)

    return graph


async def close_application() -> None:
    """Close the bootstrapped application during process shutdown."""
    global _remove_subagent_completion_listener
    if _remove_subagent_completion_listener is not None:
        _remove_subagent_completion_listener()
        _remove_subagent_completion_listener = None
    if _application is None:
        return
    await _application.close()


async def _resume_thread_for_subagent_completion(graph: AgentGraph, event: AssistantEvent) -> None:
    """Run the manager graph for the thread that launched a completed subagent job."""
    assistant_thread_id = _assistant_thread_id(event)
    run_id = _event_text_value(event, "run_id")
    if assistant_thread_id is None or run_id is None:
        return

    await graph.ainvoke(
        {"messages": [{"role": "user", "content": _subagent_completion_prompt(event, run_id)}]},
        config={"configurable": {"thread_id": assistant_thread_id}},
    )


def _assistant_thread_id(event: AssistantEvent) -> str | None:
    """Return the manager LangGraph thread id from a subagent lifecycle event."""
    launch_metadata = event.payload.get("launch_metadata")
    if not isinstance(launch_metadata, dict):
        return None
    assistant_thread_id = launch_metadata.get(ASSISTANT_THREAD_ID_METADATA_KEY)
    if not isinstance(assistant_thread_id, str) or not assistant_thread_id:
        return None
    return assistant_thread_id


def _subagent_completion_prompt(event: AssistantEvent, run_id: str) -> str:
    """Build the prompt used to resume the manager after a subagent completes."""
    subagent = _event_text_value(event, "subagent") or "subagent"
    status = _event_text_value(event, "status") or "UNKNOWN"
    return (
        f"{subagent} subagent job {run_id} finished with status {status}. "
        f"Use get_subagent_job with run_id {run_id!r} to inspect the result, then continue the user's task."
    )


def _event_text_value(event: AssistantEvent, key: str) -> str | None:
    """Return a scalar event payload value as text."""
    value = event.payload.get(key)
    if isinstance(value, str) and value:
        return value
    return None
