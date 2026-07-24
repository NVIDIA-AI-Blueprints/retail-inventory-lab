"""Core application runtime bootstrap."""

from __future__ import annotations

import asyncio
import logging
import signal
from dataclasses import dataclass, field
from os import PathLike
from types import TracebackType
from typing import TYPE_CHECKING

from . import config
from .agent import (
    AgentGraph,
    build_agent_graph,
    build_checkpointer,
    build_judge_graph,
    checkpoint_messages,
    checkpoint_sessions,
)
from .frontends.acp import serve_acp
from .frontends.oneshot import execute_prompt
from .logging import shutdown_logging
from .services.api.service import APIService
from .services.eventbus import EventBus, Shutdown
from .services.experiments import ExperimentService
from .services.inbox import JudgeInboxService
from .services.subagents import SubagentService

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
    judge_checkpointer: AsyncSqliteSaver
    subagent_service: SubagentService
    experiment_service: ExperimentService
    api_service: APIService
    judge_inbox_service: JudgeInboxService
    _closed: bool = field(default=False, init=False, repr=False)

    @classmethod
    async def bootstrap(cls) -> Application:
        """Create an application runtime from configuration in an async context."""
        _LOGGER.info("Bootstrapping application services.")
        runtime_config = config.get_config()
        event_bus = EventBus()
        subagent_service = SubagentService.from_config(runtime_config.subagents, event_bus=event_bus)
        experiment_service = ExperimentService.from_config(subagents=subagent_service, event_bus=event_bus)
        checkpointer = await build_checkpointer(config.CHECKPOINTS_DB)
        judge_checkpointer = await build_checkpointer(config.JUDGE_CHECKPOINTS_DB)
        judge_inbox_service = JudgeInboxService.from_config(
            graph=build_judge_graph(
                judge_checkpointer,
                cwd=config.REPO_ROOT,
                experiment_service=experiment_service,
                subagent_service=subagent_service,
            ),
            experiments=experiment_service,
            event_bus=event_bus,
            max_concurrent=runtime_config.agent.judge_max_concurrent,
        )
        api_service = APIService.from_config(
            runtime_config.api,
            experiments=experiment_service,
            subagents=subagent_service,
            judge_inbox=judge_inbox_service,
            event_bus=event_bus,
        )
        application = cls(
            event_bus=event_bus,
            checkpointer=checkpointer,
            judge_checkpointer=judge_checkpointer,
            subagent_service=subagent_service,
            experiment_service=experiment_service,
            api_service=api_service,
            judge_inbox_service=judge_inbox_service,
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
        await self.judge_inbox_service.start()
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
        judge_inbox_stopped = self.event_bus.wait_for(f"{self.judge_inbox_service.service_name}.stop")
        Shutdown().publish(self.event_bus)
        try:
            async with asyncio.timeout(_SHUTDOWN_TIMEOUT_SECONDS):
                await asyncio.gather(subagent_stopped, experiment_stopped, api_stopped, judge_inbox_stopped)
        except TimeoutError as exc:
            _LOGGER.exception("Application shutdown timed out.")
            raise TimeoutError(f"Application shutdown exceeded {_SHUTDOWN_TIMEOUT_SECONDS:g} seconds.") from exc
        finally:
            try:
                await asyncio.gather(
                    self.checkpointer.conn.close(),
                    self.judge_checkpointer.conn.close(),
                )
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
            judge_inbox_service=self.judge_inbox_service,
            api_config=config.get_config().api,
        )

    async def serve_assistant(self) -> None:
        """Run long-lived application frontends and services."""
        await asyncio.gather(
            serve_acp(
                agent=self.agent_factory,
                startup=self.start,
                session_history=lambda thread_id: checkpoint_messages(self.checkpointer, thread_id),
                session_lister=lambda: checkpoint_sessions(self.checkpointer),
                session_cwd=str(config.REPO_ROOT),
            ),
        )

    async def serve_arena(self) -> None:
        """Run core services and MCP without constructing the manager agent."""
        await self.start()
        stop_requested = asyncio.Event()
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(signal.SIGTERM, stop_requested.set)
        api_stopped = asyncio.create_task(self.api_service.wait_until_stopped())
        signal_received = asyncio.create_task(stop_requested.wait())
        try:
            done, _ = await asyncio.wait(
                {api_stopped, signal_received},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if api_stopped in done:
                await api_stopped
        finally:
            loop.remove_signal_handler(signal.SIGTERM)
            for task in (api_stopped, signal_received):
                if not task.done():
                    task.cancel()
            await asyncio.gather(api_stopped, signal_received, return_exceptions=True)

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
        return await execute_prompt(graph, prompt, thread_id=thread_id)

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
