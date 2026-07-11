"""Core application runtime bootstrap."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from os import PathLike
from types import TracebackType
from typing import TYPE_CHECKING

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from . import config
from .agent import AgentGraph, build_agent_graph
from .checkpointer import build_checkpointer
from .frontends.acp import serve_acp
from .frontends.oneshot import execute_prompt
from .subagents import SubagentService
from .utilities import EventBus

if TYPE_CHECKING:
    from deepagents_acp.server import AgentSessionContext  # type: ignore[import-untyped]


@dataclass(frozen=True)
class Application:
    """Shared assistant runtime services for one assistant process."""

    event_bus: EventBus
    checkpointer: AsyncSqliteSaver
    subagent_service: SubagentService

    @classmethod
    async def bootstrap(cls) -> Application:
        """Create an application runtime from configuration in an async context."""
        event_bus = EventBus()
        subagent_service = SubagentService.from_config(config.CONFIG.subagents, event_bus=event_bus)
        checkpointer = await build_checkpointer()
        return cls(
            event_bus=event_bus,
            checkpointer=checkpointer,
            subagent_service=subagent_service,
        )

    async def start(self) -> None:
        """Start application services in the current event loop."""
        await self.subagent_service.start()

    async def close(self) -> None:
        """Close services and persistent resources owned by this application."""
        await self.subagent_service.close()
        await self.checkpointer.conn.close()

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
        )

    async def serve(self) -> None:
        """Run long-lived application frontends and services."""
        await self.start()
        await asyncio.gather(
            serve_acp(
                agent=self.agent_factory,
                event_bus=self.event_bus,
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
