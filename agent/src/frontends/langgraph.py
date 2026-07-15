"""LangGraph Agent Server frontend for Inventory Lab Assistant."""

from __future__ import annotations

from os import PathLike
from pathlib import Path

from dotenv import load_dotenv
from langsmith import tracing_context

from .. import config
from ..assistant import AgentGraph
from ..assistant.prompts import subagent_finished_prompt
from ..core import Application
from ..logging import configure_logging
from ..subagents.events import JobEnd
from ..utilities.eventbus import AssistantEvent, RemoveListener

_application: Application | None = None
_remove_subagent_completion_listener: RemoveListener | None = None


async def build_graph(cwd: str | PathLike[str] | None = None) -> AgentGraph:
    """Bootstrap the application and build a graph for LangGraph Agent Server."""
    global _application
    global _remove_subagent_completion_listener

    # create the application and agent graph
    if _application is None:
        load_dotenv(config.ENV_FILE)
        runtime_config = config.load_config()
        configure_logging(runtime_config.logging)
        _application = await Application.bootstrap()
    await _application.start()
    graph = _application.agent_factory(cwd=Path.cwd() if cwd is None else cwd)

    # Create a subagent job completion listener
    if _remove_subagent_completion_listener is not None:
        _remove_subagent_completion_listener()
        _remove_subagent_completion_listener = None

    async def handle_event(event: AssistantEvent) -> None:
        await _resume_thread_for_subagent_completion(graph, event)

    _remove_subagent_completion_listener = _application.event_bus.listen(JobEnd.topic, handle_event)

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
    if not isinstance(event, JobEnd):
        return
    assistant_thread_id = event.assistant_thread_id
    if assistant_thread_id is None:
        return

    with tracing_context(
        parent=False,
        enabled=True,
        tags=["subagent-completion"],
        metadata={"assistant_thread_id": assistant_thread_id},
    ):
        await graph.ainvoke(
            {"messages": [{"role": "user", "content": subagent_finished_prompt(event)}]},
            config={
                "configurable": {"thread_id": assistant_thread_id},
                "run_name": "subagent_completion_follow_up",
            },
        )
