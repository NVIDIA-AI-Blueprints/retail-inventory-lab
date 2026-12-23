# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose and run the Inventory Agent services."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from dataclasses import dataclass, field
from typing import Self

from . import config
from .services import (
    STAGES,
    APIService,
    EventBus,
    ExperimentService,
    SandboxService,
    Shutdown,
    SubagentService,
)

_SHUTDOWN_TIMEOUT_SECONDS = 30.0
_LOGGER = logging.getLogger(__name__)


def _startup_phase(message: str) -> None:
    """Publish a process-tagged milestone for detached CLI startup progress."""
    _LOGGER.info("Startup [%s]: %s", os.getpid(), message)


@dataclass(frozen=True)
class Application:
    """Own the workflow services, the stage pipeline, the Dashboard, and the MCP endpoints."""

    event_bus: EventBus
    subagent_service: SubagentService
    experiment_service: ExperimentService
    api_service: APIService
    sandbox_service: SandboxService | None = None
    _started: bool = field(default=False, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    @classmethod
    async def bootstrap(cls) -> Self:
        """Construct the Inventory Agent service runtime.

        The subagents' OpenShell sandboxes come up first, since whether a
        subagent runs in one decides how its backend starts processes.
        """
        _startup_phase("Loading configuration")

        # The project's root folder where the .arena configuration is found.
        project_root = config.require_project_root()
        # The directory where the agent stores its machine-local state for the current project.
        state_dir = config.AGENT_ROOT / "projects" / config.REPO_KEY
        # The directory where isolated subagents store their session data for the current project.
        session_root = state_dir / "sessions"

        # Load the runtime configuration from the project's .arena configuration.
        runtime_config = config.get_config()
        # Each subagent's stage decides what its sandbox may write and which MCP endpoint it reaches.
        session_options = {stage.subagent: stage.session for stage in STAGES.values() if stage.subagent is not None}

        # Initialize the event bus for inter-service communication.
        event_bus = EventBus()

        # Initialize the sandbox service for isolated subagent execution.
        sandbox_service = SandboxService.from_config(
            runtime_config.sandbox,
            # Evaluation always runs on the host, so only the ACP subagents can have sandboxes.
            subagents={
                name: subagent
                for name, subagent in runtime_config.subagents.backend_configs().items()
                if subagent.type != "process"
            },
            api=runtime_config.api,
            project_root=project_root,
            state_dir=state_dir,
            session_options=session_options,
            session_root=session_root,
        )
        # Initialize the subagent, experiment, and API services.
        try:
            # Inside the try, so that an interrupted start deletes the sandboxes it already created.
            _startup_phase("Preparing agent sandboxes (first startup may download an image)")
            await sandbox_service.start()
            _startup_phase("Building application services")
            executors = sandbox_service.executors()
            arena_mcp_urls: dict[str | tuple[str, str], str] = {
                "judge": runtime_config.api.local_url("/mcp-judge/"),
                "manager": runtime_config.api.local_url("/mcp/"),
            }
            # Host workers use loopback; only sandbox workers get OpenShell's host alias, even for a shared endpoint.
            for name, session in session_options.items():
                if (
                    name in executors and session.arena_mcp is not None
                    and (url := sandbox_service.mcp_url(session.arena_mcp)) is not None
                ):
                    arena_mcp_urls[name, session.arena_mcp] = url
            subagent_service = SubagentService.from_config(
                runtime_config.subagents,
                event_bus=event_bus,
                arena_mcp_urls=arena_mcp_urls,
                executors=executors,
                ensure_ready=sandbox_service.ensure_ready,
                session_root=session_root,
            )
            experiment_service = ExperimentService.from_config(
                experiment_config=runtime_config.experiments,
                subagents=subagent_service,
                event_bus=event_bus,
            )
            api_service = APIService.from_config(
                runtime_config.api,
                experiments=experiment_service,
                subagents=subagent_service,
                event_bus=event_bus,
                sandboxes=sandbox_service,
            )
        except BaseException:
            await sandbox_service.close()
            raise

        _LOGGER.info("Application bootstrapped.")

        return cls(
            event_bus=event_bus,
            subagent_service=subagent_service,
            experiment_service=experiment_service,
            api_service=api_service,
            sandbox_service=sandbox_service,
        )

    async def start(self) -> None:
        """Start services in dependency order, then let ended runs advance their experiments.

        Progression starts only after the API serves both MCP endpoints, so an
        agent session it starts can reach its tools. The startup scan handles
        experiments whose current run ended while Arena was stopped.
        """
        if self._started:
            return
        _startup_phase("Starting subagent and experiment services")
        await self.subagent_service.start()
        await self.experiment_service.start()
        _startup_phase("Starting API")
        await self.api_service.start()
        _startup_phase("Enabling experiment progression")
        self.experiment_service.start_progression()
        self.experiment_service.scan()
        object.__setattr__(self, "_started", True)
        _startup_phase("Waiting for API health and readiness")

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
        finally:
            # The agents' processes have stopped, so their sandboxes can go; their homes stay on their volumes.
            if self.sandbox_service is not None:
                await self.sandbox_service.close()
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
