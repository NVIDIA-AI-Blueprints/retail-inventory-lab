# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decide at startup what sandboxed runs need, and say so in one log line.

Startup reads the configuration and the environment once: whether the CLI is
installed, the sandbox image, the OpenShell version, and the judge listener's
address on the Docker bridge. It never creates, changes, or deletes anything on
the gateway. Each run still makes its own decision; this only sets the status
the Dashboard shows and the warning that an operator sees at startup.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import shutil
import socket
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ....config import ACPBackendConfig, InventoryAgentConfig, project_digest
from .decision import OpenShellSetting
from .openshell import EXECUTABLE, CliError, OpenShellCli
from .policy import ArenaListener
from .settings import SandboxSettings
from .status import ExecutionStatus

_LOGGER = logging.getLogger(__name__)
_DOCKER_EXECUTABLE = "docker"
_DOCKER_TIMEOUT_SECONDS = 10.0
# Read the bridge's gateway address only; the format string names no other field.
_BRIDGE_GATEWAY_FORMAT = "{{range .IPAM.Config}}{{.Gateway}} {{end}}"


@dataclass(frozen=True, slots=True)
class SandboxStartup:
    """What the application wires in: the settings for runs, the judge listener, and the status."""

    settings: SandboxSettings | None
    listener: ArenaListener | None
    status: ExecutionStatus


async def prepare_sandboxes(
    config: InventoryAgentConfig,
    *,
    repo_root: Path,
    project_state_dir: Path,
) -> SandboxStartup:
    """Read the sandbox configuration and environment, and return what the application needs.

    ``project_state_dir`` is the repository's directory under the agent root. Retained
    developer state goes in ``sandboxes`` under it, and sandbox scratch in ``sandbox-state``.
    """
    setting: OpenShellSetting = config.openshell
    sandbox = config.sandbox
    acp_agents = {
        name: subagent
        for name, subagent in config.subagents.backend_configs().items()
        if isinstance(subagent, ACPBackendConfig)
    }
    settings = None
    if sandbox is not None:
        settings = SandboxSettings(
            image=sandbox.image,
            providers=tuple(sandbox.providers),
            gpus=sandbox.gpus,
            gateway=sandbox.gateway,
            project=project_digest(repo_root),
            state_root=project_state_dir / "sandbox-state",
            agents=acp_agents,
            retained_root=project_state_dir / "sandboxes",
        )

    status = ExecutionStatus(
        openshell=setting,
        ready=False,
        image=sandbox.image if sandbox is not None else None,
        gateway=sandbox.gateway if sandbox is not None else None,
        gpus=sandbox.gpus if sandbox is not None else "all",
        checked_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    if setting is False:
        return SandboxStartup(settings=settings, listener=None, status=status)

    cli_path = shutil.which(EXECUTABLE)
    if sandbox is None or sandbox.image is None:
        if setting is True:
            _LOGGER.warning("openshell is true but no sandbox image is configured; agent runs will be refused.")
            status.note_refused("No sandbox image is configured.")
        else:
            _LOGGER.info("No OpenShell sandbox is configured; developer and judge agents run on the host.")
        return SandboxStartup(settings=settings, listener=None, status=status)
    if cli_path is None:
        if setting is True:
            _LOGGER.warning("openshell is true but the openshell CLI is not on PATH; agent runs will be refused.")
            status.note_refused("The openshell CLI is not on PATH.")
        return SandboxStartup(settings=settings, listener=None, status=status)

    status.openshell_version = await _version()
    listener, problem = await _listener(sandbox.listener_host, sandbox.listener_port)
    if problem is not None:
        _warn(setting, f"the judge listener is unavailable ({problem})")
        _note(status, setting, problem)
        return SandboxStartup(settings=settings, listener=None, status=status)

    status.ready = True
    _LOGGER.info(
        "Developer and judge agents run in OpenShell sandboxes (image %s, gpus %s).",
        sandbox.image,
        sandbox.gpus,
    )
    return SandboxStartup(settings=settings, listener=listener, status=status)


def _warn(setting: OpenShellSetting, problem: str) -> None:
    """Log the startup problem once: a warning for ``auto`` and ``true`` alike."""
    if setting is True:
        _LOGGER.warning("openshell is true but %s; agent runs will be refused.", problem)
    else:
        _LOGGER.warning("OpenShell sandboxes are unavailable: %s. Agents run on the host.", problem)


def _note(status: ExecutionStatus, setting: OpenShellSetting, problem: str) -> None:
    """Record the problem in the status as a refusal for ``true`` and a fallback for ``auto``."""
    text = f"The judge listener is unavailable: {problem}."
    if setting is True:
        status.note_refused(text)
    else:
        status.note_fallback(text)


async def _version() -> str | None:
    """Return the CLI version, or None when the probe fails; the status shows no version then."""
    try:
        return await OpenShellCli().version()
    except CliError:
        return None


async def _listener(host: str, port: int) -> tuple[ArenaListener | None, str | None]:
    """Return the judge listener's address, or the reason it cannot be had.

    ``auto`` asks Docker for the bridge's gateway address. A fixed port is used as given;
    port 0 takes a free port now, and the listener binds it when the API starts.
    """
    if host == "auto":
        bridge = await discover_bridge_host()
        if bridge is None:
            return None, "the Docker bridge address could not be read"
        host = bridge
    chosen = port if port != 0 else _free_port(host)
    if chosen is None:
        return None, f"no port is free on {host}"
    return ArenaListener(host=host, port=chosen), None


async def discover_bridge_host() -> str | None:
    """Return the IPv4 gateway of Docker's default bridge, or None when Docker cannot say.

    The call is read-only: ``docker network inspect bridge``. A missing Docker, a
    timeout, or a non-IPv4 answer returns None, so the caller can report it.
    """
    try:
        process = await asyncio.create_subprocess_exec(
            _DOCKER_EXECUTABLE,
            "network",
            "inspect",
            "bridge",
            "--format",
            _BRIDGE_GATEWAY_FORMAT,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        return None
    try:
        stdout, _ = await asyncio.wait_for(process.communicate(), timeout=_DOCKER_TIMEOUT_SECONDS)
    except TimeoutError:
        process.kill()
        _ = await process.wait()
        return None
    if process.returncode != 0:
        return None
    for token in stdout.decode("utf-8", errors="replace").split():
        try:
            address = ipaddress.IPv4Address(token)
        except ValueError:
            continue
        if not (address.is_unspecified or address.is_multicast or address.is_loopback):
            return str(address)
    return None


def _free_port(host: str) -> int | None:
    """Return a port that is free on the host right now, or None when the bind fails."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind((host, 0))
            return int(probe.getsockname()[1])
    except OSError:
        return None
