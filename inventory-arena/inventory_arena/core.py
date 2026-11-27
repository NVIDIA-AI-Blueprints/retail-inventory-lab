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
from .services.api.agent_listener import AgentListenerAddress
from .services.api.service import APIService
from .services.eventbus import EventBus, Shutdown
from .services.experiments import ExperimentService
from .services.subagents import SubagentService
from .services.subagents.sandbox.startup import prepare_sandboxes

_SHUTDOWN_TIMEOUT_SECONDS = 30.0
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Application:
    """Own the workflow services, the stage pipeline, the Dashboard, and the MCP endpoints."""

    event_bus: EventBus
    subagent_service: SubagentService
    experiment_service: ExperimentService
    api_service: APIService
    _started: bool = field(default=False, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    @classmethod
    async def bootstrap(cls) -> Self:
        """Construct the Inventory Agent service runtime."""
        _LOGGER.info("Bootstrapping application.")
        project_root = config.require_project_root()
        runtime_config = config.get_config()
        event_bus = EventBus()
        # The project's sandbox state lives under the agent root, keyed by the repository.
        sandboxes = await prepare_sandboxes(
            runtime_config,
            repo_root=project_root,
            project_state_dir=config.AGENT_ROOT / "projects" / config.REPO_KEY,
        )
        subagent_service = SubagentService.from_config(
            runtime_config.subagents,
            event_bus=event_bus,
            arena_mcp_urls={"judge": runtime_config.api.local_url("/mcp-judge/")},
            openshell=runtime_config.openshell,
            sandbox=sandboxes.settings,
            execution_status=sandboxes.status,
        )
        experiment_service = ExperimentService.from_config(
            experiment_config=runtime_config.experiments,
            subagents=subagent_service,
            event_bus=event_bus,
        )
        listener = sandboxes.listener
        api_service = APIService.from_config(
            runtime_config.api,
            experiments=experiment_service,
            subagents=subagent_service,
            event_bus=event_bus,
            agent_listener=(
                AgentListenerAddress(host=listener.host, port=listener.port) if listener is not None else None
            ),
        )
        _LOGGER.info("Application bootstrapped.")
        return cls(
            event_bus=event_bus,
            subagent_service=subagent_service,
            experiment_service=experiment_service,
            api_service=api_service,
        )

    async def start(self) -> None:
        """Start services in dependency order, then let ended runs advance their experiments.

        Progression starts only after the API serves both MCP endpoints, so an
        agent session it starts can reach its tools. The startup scan handles
        experiments whose current run ended while Arena was stopped.
        """
        if self._started:
            return
        _LOGGER.info("Starting services.")
        await self.subagent_service.start()
        await self.experiment_service.start()
        await self.api_service.start()
        self.experiment_service.start_progression()
        self.experiment_service.scan()
        object.__setattr__(self, "_started", True)
        _LOGGER.info("Services started.")

    async def close(self) -> None:
        """Stop progression, then publish shutdown and wait for every service to stop."""
        if self._closed:
            return
        object.__setattr__(self, "_closed", True)
        _LOGGER.info("Stopping services.")
        # Runs that end during shutdown must not start new work; the next startup scan continues them.
        self.experiment_service.stop_progression()
        stopped = [
            self.event_bus.wait_for(f"{service.service_name}.stop")
            for service in (
                self.subagent_service,
                self.experiment_service,
                self.api_service,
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
