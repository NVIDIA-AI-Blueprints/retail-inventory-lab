# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isolated subprocess lifecycle for ACP-backed subagents.

An Arena process and its developer ACP subprocess can otherwise share one
terminal foreground process group. In that layout, an operator interrupt also
reaches the developer and any commands it launched.

The upstream ACP process helper does not currently expose
``start_new_session`` through its subprocess transport. This module owns that
missing process boundary: it starts the agent as the leader of its own
session and process group, returns its piped streams to ACP's public
connection API so protocol, prompt, and cancellation behavior remain
library-owned, and stops the whole group when the connection closes. The
process starts through an executor with ``asyncio.create_subprocess_exec``'s
signature, which is that function unless a caller, such as an OpenShell
sandbox, supplies one that starts the command elsewhere. Connections use
ACP's unstable protocol, so notifications such as Codex's
``auth/status_update`` reach the client instead of being logged as unknown.
"""

from __future__ import annotations

import asyncio
import asyncio.subprocess as aio_subprocess
import logging
import os
import signal
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

from acp import Client, connect_to_agent
from acp.client.connection import ClientSideConnection
from acp.transports import default_environment

ProcessExecutor = Callable[..., Awaitable[aio_subprocess.Process]]
"""Starts a process the way ``asyncio.create_subprocess_exec`` does, with the same arguments."""

_SHUTDOWN_TIMEOUT_SECONDS = 2.0
_GROUP_POLL_SECONDS = 0.05
_LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def spawn_isolated_agent_process(
    client: Client,
    command: str,
    *args: str,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    executor: ProcessExecutor | None = None,
) -> AsyncGenerator[tuple[ClientSideConnection, aio_subprocess.Process], None]:
    """Launch an ACP agent outside the caller's terminal process group, through ``executor`` when one is given."""
    process_env = default_environment()
    if env is not None:
        process_env.update(env)
    process = await (executor or asyncio.create_subprocess_exec)(
        command,
        *args,
        stdin=aio_subprocess.PIPE,
        stdout=aio_subprocess.PIPE,
        stderr=aio_subprocess.PIPE,
        env=process_env,
        cwd=str(cwd) if cwd is not None else None,
        start_new_session=True,
    )
    assert process.stdin is not None and process.stdout is not None
    # Agents send notifications that ACP keeps on its unstable protocol, such as Codex's auth/status_update; without
    # it the library answers them as unknown and logs an error. The client handles or declines each such method.
    connection = connect_to_agent(client, process.stdin, process.stdout, use_unstable_protocol=True)
    try:
        yield connection, process
    finally:
        try:
            await connection.close()
        finally:
            await _stop_process(process)


async def _stop_process(process: aio_subprocess.Process) -> None:
    """Close the agent's input, then stop its whole process group, escalating to SIGKILL.

    The group also holds the processes the agent started, such as the adapter
    behind ``npx``; one left running would keep the agent's pipes open. Every
    wait is bounded.
    """
    if process.stdin is not None:
        process.stdin.close()
    group_stopped = False
    for stop_signal in (0, signal.SIGTERM, signal.SIGKILL):
        if await _signal_group(process.pid, stop_signal):
            group_stopped = True
            break
    await asyncio.wait_for(process.wait(), _SHUTDOWN_TIMEOUT_SECONDS)
    if not group_stopped:
        _LOGGER.warning("ACP agent process group %d is still running after SIGKILL.", process.pid)
        raise RuntimeError("Unable to confirm the ACP agent process group stopped.")


async def _signal_group(group: int, stop_signal: int) -> bool:
    """Send a signal to the agent's process group and return whether the group empties within the timeout.

    Signal 0 only checks the group, leaving it time to exit on its own.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _SHUTDOWN_TIMEOUT_SECONDS
    try:
        os.killpg(group, stop_signal)
        while loop.time() < deadline:
            await asyncio.sleep(_GROUP_POLL_SECONDS)
            os.killpg(group, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False

