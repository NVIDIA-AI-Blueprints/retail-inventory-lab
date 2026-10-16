# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose and run the Inventory Agent services."""

from __future__ import annotations

import asyncio
import logging
import signal
from dataclasses import dataclass, field
from typing import Self

from . import config
from .agent import build_judge_graph
from .agent.acp_judge import ACPJudge
from .services.api.service import APIService
from .services.eventbus import EventBus, Shutdown
from .services.experiments import ExperimentService
from .services.inbox import JudgeInboxService
from .services.subagents import SubagentService

_SHUTDOWN_TIMEOUT_SECONDS = 30.0
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Application:
    """Own workflow services, judge automation, Dashboard, and MCP."""

    event_bus: EventBus
    subagent_service: SubagentService
    experiment_service: ExperimentService
    api_service: APIService
    judge_inbox_service: JudgeInboxService
    mcp_server_url: str
    _started: bool = field(default=False, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    @classmethod
    async def bootstrap(cls) -> Self:
        """Construct the Inventory Agent service runtime."""
        _LOGGER.info("Bootstrapping application.")
        runtime_config = config.get_config()
        event_bus = EventBus()
        mcp_host = "127.0.0.1" if runtime_config.api.host in {"0.0.0.0", "::"} else runtime_config.api.host
        mcp_server_url = f"http://{mcp_host}:{runtime_config.api.port}/mcp"
        subagent_service = SubagentService.from_config(
            runtime_config.subagents,
            event_bus=event_bus,
            judge_type=runtime_config.judge.type,
            mcp_server_url=mcp_server_url,
        )
        experiment_service = ExperimentService.from_config(
            experiment_config=runtime_config.experiments,
            subagents=subagent_service,
            event_bus=event_bus,
        )
        judge_inbox_service = JudgeInboxService.from_config(
            experiments=experiment_service,
            event_bus=event_bus,
            max_concurrent=runtime_config.judge.max_concurrent,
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
            subagent_service=subagent_service,
            experiment_service=experiment_service,
            api_service=api_service,
            judge_inbox_service=judge_inbox_service,
            mcp_server_url=mcp_server_url,
        )
        _LOGGER.info("Application bootstrapped.")
        return application

    async def start(self) -> None:
        """Start application services in the current event loop."""
        if self._started:
            return

        # Start the core application services
        _LOGGER.info("Starting services.")
        await asyncio.gather(
            self.subagent_service.start(),
            self.experiment_service.start(),
        )
        await self.api_service.start()

        if config.get_config().judge.type == "acp":
            self.judge_inbox_service.set_judge(ACPJudge(self.subagent_service, project_root=config.REPO_ROOT))
        else:
            # Build the judge against Arena's live MCP endpoint.
            judge_graph = await build_judge_graph(
                self.mcp_server_url,
                cwd=config.REPO_ROOT,
            )
            self.judge_inbox_service.set_graph(judge_graph)
        await self.judge_inbox_service.start()
        object.__setattr__(self, "_started", True)
        _LOGGER.info("Services started.")

    async def close(self) -> None:
        """Publish shutdown and wait for every service to stop."""
        if self._closed:
            return
        object.__setattr__(self, "_closed", True)
        _LOGGER.info("Stopping services.")

        stopped = [
            self.event_bus.wait_for(f"{service.service_name}.stop")
            for service in (
                self.subagent_service,
                self.experiment_service,
                self.api_service,
                self.judge_inbox_service,
            )
        ]
        try:
            Shutdown().publish(self.event_bus)
            async with asyncio.timeout(_SHUTDOWN_TIMEOUT_SECONDS):
                await asyncio.gather(*stopped)
        except TimeoutError as exc:
            _LOGGER.exception("Shutdown timed out.")
            raise TimeoutError(f"Shutdown exceeded {_SHUTDOWN_TIMEOUT_SECONDS:g} seconds.") from exc
        _LOGGER.info("Services stopped.")

    async def serve(self) -> None:
        """Run services until the API stops or SIGTERM arrives."""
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
            await self.close()
