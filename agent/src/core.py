"""Core application runtime bootstrap."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from os import PathLike
from types import TracebackType
from typing import TYPE_CHECKING

from langsmith import tracing_context

from . import config
from .agent import (
    AgentGraph,
    ManagerInboxItem,
    ManagerInboxService,
    build_agent_graph,
    build_checkpointer,
    checkpoint_messages,
    checkpoint_sessions,
    subagent_finished_prompt,
)
from .api import APIService
from .experiments import ExperimentService
from .frontends.acp import serve_acp
from .frontends.oneshot import execute_prompt, final_message_text
from .logging import shutdown_logging
from .subagents import SubagentService
from .subagents.events import JobEnd
from .utilities.eventbus import EventBus, Shutdown

if TYPE_CHECKING:
    from deepagents_acp.server import AgentSessionContext  # type: ignore[import-untyped]
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

_SHUTDOWN_TIMEOUT_SECONDS = 30.0
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Application:
    """Shared assistant runtime services for one assistant process."""

    event_bus: EventBus
    checkpointer: AsyncSqliteSaver
    subagent_service: SubagentService
    experiment_service: ExperimentService
    api_service: APIService
    manager_inbox_service: ManagerInboxService
    _closed: bool = field(default=False, init=False, repr=False)

    @classmethod
    async def bootstrap(cls) -> Application:
        """Create an application runtime from configuration in an async context."""
        _LOGGER.info("Bootstrapping application services.")
        runtime_config = config.get_config()
        event_bus = EventBus()
        subagent_service = SubagentService.from_config(runtime_config.subagents, event_bus=event_bus)
        experiment_service = ExperimentService.from_config(subagents=subagent_service, event_bus=event_bus)
        api_service = APIService.from_config(runtime_config.api, experiments=experiment_service, event_bus=event_bus)
        checkpointer = await build_checkpointer()
        application: Application

        async def run_completion(item: ManagerInboxItem) -> str:
            return await application._run_manager_completion(item)

        manager_inbox_service = ManagerInboxService.from_config(
            run_completion=run_completion,
            event_bus=event_bus,
        )
        application = cls(
            event_bus=event_bus,
            checkpointer=checkpointer,
            subagent_service=subagent_service,
            experiment_service=experiment_service,
            api_service=api_service,
            manager_inbox_service=manager_inbox_service,
        )
        _LOGGER.info("Application services bootstrapped.")
        return application

    async def start(self) -> None:
        """Start application services in the current event loop."""
        _LOGGER.info("Starting application services.")
        await asyncio.gather(
            self.subagent_service.start(),
            self.experiment_service.start(),
        )
        await self.manager_inbox_service.start()
        await self.api_service.start()
        _LOGGER.info("Application services started.")

    async def close(self) -> None:
        """Publish application shutdown and wait for subscribers to close."""
        if self._closed:
            return
        object.__setattr__(self, "_closed", True)
        _LOGGER.info("Stopping application services.")

        subagent_stopped = self.event_bus.wait_for(f"{self.subagent_service.service_name}.stop")
        experiment_stopped = self.event_bus.wait_for(f"{self.experiment_service.service_name}.stop")
        api_stopped = self.event_bus.wait_for(f"{self.api_service.service_name}.stop")
        manager_inbox_stopped = self.event_bus.wait_for(f"{self.manager_inbox_service.service_name}.stop")
        Shutdown().publish(self.event_bus)
        try:
            async with asyncio.timeout(_SHUTDOWN_TIMEOUT_SECONDS):
                await asyncio.gather(subagent_stopped, experiment_stopped, api_stopped, manager_inbox_stopped)
        except TimeoutError as exc:
            _LOGGER.exception("Application shutdown timed out.")
            raise TimeoutError(f"Application shutdown exceeded {_SHUTDOWN_TIMEOUT_SECONDS:g} seconds.") from exc
        finally:
            try:
                await self.checkpointer.conn.close()
                _LOGGER.info("Application services stopped.")
            finally:
                shutdown_logging()

    def agent_factory(
        self,
        context: AgentSessionContext | None = None,
        *,
        cwd: str | PathLike[str] | None = None,
    ) -> AgentGraph:
        """Build an agent graph for an ACP session context or explicit cwd."""
        workspace_cwd = cwd
        if workspace_cwd is None and context is not None:
            workspace_cwd = context.cwd
        if workspace_cwd is None:
            raise ValueError("agent_factory requires either a context or a cwd.")
        return build_agent_graph(
            self.checkpointer,
            cwd=str(workspace_cwd),
            subagent_service=self.subagent_service,
            experiment_service=self.experiment_service,
            api_config=config.get_config().api,
        )

    async def serve(self) -> None:
        """Run long-lived application frontends and services."""
        await asyncio.gather(
            serve_acp(
                agent=self.agent_factory,
                event_bus=self.event_bus,
                startup=self.start,
                interrupted_jobs=self.subagent_service.list_interrupted,
                session_history=lambda thread_id: checkpoint_messages(self.checkpointer, thread_id),
                session_lister=lambda: checkpoint_sessions(self.checkpointer),
                session_cwd=str(config.REPO_ROOT),
                thread_turn=self.manager_inbox_service.thread_turn,
            ),
        )

    async def exec(
        self,
        prompt: str,
        thread_id: str | None = None,
        *,
        cwd: str | PathLike[str] | None = None,
    ) -> str:
        """Run one assistant prompt and return the final assistant message."""
        await self.start()
        graph = self.agent_factory(cwd=cwd)
        if thread_id is None:
            return await execute_prompt(graph, prompt)
        async with self.manager_inbox_service.thread_turn(thread_id):
            return await execute_prompt(graph, prompt, thread_id=thread_id)

    async def _run_manager_completion(self, item: ManagerInboxItem) -> str:
        """Run one queued subagent completion through its manager thread."""
        workspace_root = item.workspace_root or str(config.REPO_ROOT)
        graph = self.agent_factory(cwd=workspace_root)
        event = JobEnd(item.payload)
        with tracing_context(
            parent=False,
            tags=["subagent-completion"],
            metadata={"assistant_thread_id": item.thread_id},
        ):
            result = await graph.ainvoke(
                {"messages": [{"role": "system", "content": subagent_finished_prompt(event)}]},
                config={
                    "configurable": {"thread_id": item.thread_id},
                    "run_name": "subagent_completion_follow_up",
                },
            )
        return final_message_text(result)

    async def __aenter__(self) -> Application:
        """Enter the application async context."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the application when leaving the async context."""
        await self.close()
