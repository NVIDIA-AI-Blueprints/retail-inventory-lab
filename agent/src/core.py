"""Application runtimes for the Arena and assistant processes."""

from __future__ import annotations

import asyncio
import logging
import signal
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Self

from . import config
from .agent import (
    AgentGraph,
    build_checkpointer,
    build_judge_graph,
    checkpoint_messages,
    checkpoint_sessions,
)
from .agent.manager import ManagerGraphFactory, build_manager_factory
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


class Application(Protocol):
    """Common lifecycle implemented by each Inventory Agent process."""

    @property
    def checkpointer(self) -> AsyncSqliteSaver:
        """Return the checkpointer owned by this application."""
        ...

    @classmethod
    async def bootstrap(cls) -> Self:
        """Construct the application from runtime configuration."""
        ...

    async def start(self) -> None:
        """Start resources owned by this application."""
        ...

    async def close(self) -> None:
        """Close resources owned by this application."""
        ...

    async def serve(self) -> None:
        """Run the application's long-lived frontend."""
        ...


@dataclass(frozen=True)
class ArenaApplication:
    """Own workflow services, judge automation, Dashboard, and MCP."""

    event_bus: EventBus
    checkpointer: AsyncSqliteSaver
    subagent_service: SubagentService
    experiment_service: ExperimentService
    api_service: APIService
    judge_inbox_service: JudgeInboxService
    _closed: bool = field(default=False, init=False, repr=False)

    @classmethod
    async def bootstrap(cls) -> Self:
        """Create the service runtime without constructing a manager."""
        _LOGGER.info("Bootstrapping Arena application.")
        runtime_config = config.get_config()
        event_bus = EventBus()
        subagent_service = SubagentService.from_config(runtime_config.subagents, event_bus=event_bus)
        experiment_service = ExperimentService.from_config(
            subagents=subagent_service,
            event_bus=event_bus,
        )
        judge_checkpointer = await build_checkpointer(config.JUDGE_CHECKPOINTS_DB)
        judge_graph = build_judge_graph(
            judge_checkpointer,
            cwd=config.REPO_ROOT,
            experiment_service=experiment_service,
            subagent_service=subagent_service,
        )
        judge_inbox_service = JudgeInboxService.from_config(
            graph=judge_graph,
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
            checkpointer=judge_checkpointer,
            subagent_service=subagent_service,
            experiment_service=experiment_service,
            api_service=api_service,
            judge_inbox_service=judge_inbox_service,
        )
        _LOGGER.info("Arena application bootstrapped.")
        return application

    async def start(self) -> None:
        """Start Arena-owned services in the current event loop."""
        _LOGGER.info("Starting Arena services.")
        await asyncio.gather(
            self.subagent_service.start(),
            self.experiment_service.start(),
        )
        await self.judge_inbox_service.start()
        await self.api_service.start()
        _LOGGER.info("Arena services started.")

    async def close(self) -> None:
        """Publish Arena shutdown and close the judge checkpointer."""
        if self._closed:
            return
        object.__setattr__(self, "_closed", True)
        _LOGGER.info("Stopping Arena services.")

        stopped = [
            self.event_bus.wait_for(f"{service.service_name}.stop")
            for service in (
                self.subagent_service,
                self.experiment_service,
                self.api_service,
                self.judge_inbox_service,
            )
        ]
        Shutdown().publish(self.event_bus)
        try:
            async with asyncio.timeout(_SHUTDOWN_TIMEOUT_SECONDS):
                await asyncio.gather(*stopped)
        except TimeoutError as exc:
            _LOGGER.exception("Arena shutdown timed out.")
            raise TimeoutError(f"Arena shutdown exceeded {_SHUTDOWN_TIMEOUT_SECONDS:g} seconds.") from exc
        finally:
            try:
                await self.checkpointer.conn.close()
                _LOGGER.info("Arena services stopped.")
            finally:
                shutdown_logging()

    async def serve(self) -> None:
        """Run Arena services and MCP until the API stops or SIGTERM arrives."""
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


@dataclass(frozen=True)
class AssistantApplication:
    """Own the manager checkpointer and assistant-facing frontends."""

    checkpointer: AsyncSqliteSaver
    _closed: bool = field(default=False, init=False, repr=False)

    @classmethod
    async def bootstrap(cls) -> Self:
        """Create the assistant runtime without constructing Arena services."""
        _LOGGER.info("Bootstrapping assistant application.")
        application = cls(checkpointer=await build_checkpointer(config.CHECKPOINTS_DB))
        _LOGGER.info("Assistant application bootstrapped.")
        return application

    async def start(self) -> None:
        """Start assistant-owned resources."""

    async def close(self) -> None:
        """Close the manager checkpointer."""
        if self._closed:
            return
        object.__setattr__(self, "_closed", True)
        try:
            await self.checkpointer.conn.close()
            _LOGGER.info("Assistant application stopped.")
        finally:
            shutdown_logging()

    async def manager_factory(self) -> ManagerGraphFactory:
        """Connect to Arena and build the manager graph factory."""
        return await build_manager_factory(
            self.checkpointer,
            config.get_config().api,
        )

    async def serve(self) -> None:
        """Run the ACP frontend backed by the manager graph."""
        await self.start()
        manager_factory = await self.manager_factory()

        def agent_factory(context: AgentSessionContext) -> AgentGraph:
            """Wrap manager factory with ACP types."""
            return manager_factory(context.cwd)

        await serve_acp(
            agent=agent_factory,
            session_history=lambda thread_id: checkpoint_messages(self.checkpointer, thread_id),
            session_lister=lambda: checkpoint_sessions(self.checkpointer),
            session_cwd=str(config.REPO_ROOT),
        )

    async def exec(
        self,
        prompt: str,
        thread_id: str | None = None,
        *,
        cwd: str | PathLike[str] | None = None,
    ) -> str:
        """Run one manager prompt and return the final assistant message."""
        await self.start()
        if cwd is None:
            raise ValueError("exec requires a workspace cwd.")
        manager_factory = await self.manager_factory()
        graph = manager_factory(Path(cwd))
        return await execute_prompt(graph, prompt, thread_id=thread_id)
