# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isolated subprocess lifecycle for ACP-backed subagents.

An Arena process and its developer ACP subprocess can otherwise share one
terminal foreground process group. In that layout, an operator interrupt also
reaches the developer and any commands it launched.

The upstream ACP process helper does not currently expose
``start_new_session`` through its subprocess transport. This module owns only
that missing process boundary: it starts the agent as the leader of its own
session and process group, returns its piped streams to ACP's public
connection API so protocol, prompt, and cancellation behavior remain
library-owned, and stops the whole group when the connection closes.
"""

from __future__ import annotations

import asyncio
import asyncio.subprocess as aio_subprocess
import logging
import os
import signal
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from acp import Client, connect_to_agent
from acp.client.connection import ClientSideConnection
from acp.transports import default_environment

from ..process_identity import ProcessIdentity, process_identity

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
) -> AsyncGenerator[tuple[ClientSideConnection, aio_subprocess.Process], None]:
    """Launch an ACP agent outside the caller's terminal process group."""
    process_env = default_environment()
    if env is not None:
        process_env.update(env)
    process = await asyncio.create_subprocess_exec(
        command,
        *args,
        stdin=aio_subprocess.PIPE,
        stdout=aio_subprocess.PIPE,
        stderr=aio_subprocess.PIPE,
        env=process_env,
        cwd=str(cwd) if cwd is not None else None,
        start_new_session=True,
    )
    identity = process_identity(process.pid)
    assert process.stdin is not None and process.stdout is not None
    connection = connect_to_agent(client, process.stdin, process.stdout)
    try:
        yield connection, process
    finally:
        try:
            await connection.close()
        finally:
            await _stop_process(process, identity)


async def _stop_process(process: aio_subprocess.Process, identity: ProcessIdentity | None) -> None:
    """Close the agent's input, then stop its whole process group, escalating to SIGKILL.

    The group also holds the processes the agent started, such as the adapter
    behind ``npx``; one left running would keep the agent's pipes open. The
    group is signalled only while its number has not passed to another
    process. Every wait is bounded.
    """
    if process.stdin is not None:
        process.stdin.close()
    for stop_signal in (0, signal.SIGTERM, signal.SIGKILL):
        if await _signal_group(process.pid, identity, stop_signal):
            break
    else:
        _LOGGER.warning("ACP agent process group %d is still running after SIGKILL.", process.pid)
    with suppress(TimeoutError):
        await asyncio.wait_for(process.wait(), _SHUTDOWN_TIMEOUT_SECONDS)


async def _signal_group(group: int, identity: ProcessIdentity | None, stop_signal: int) -> bool:
    """Send a signal to the agent's process group and return whether the group empties within the timeout.

    Signal 0 only checks the group, leaving it time to exit on its own.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _SHUTDOWN_TIMEOUT_SECONDS
    try:
        _killpg(group, identity, stop_signal)
        while loop.time() < deadline:
            await asyncio.sleep(_GROUP_POLL_SECONDS)
            _killpg(group, identity, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def _killpg(group: int, identity: ProcessIdentity | None, stop_signal: int) -> None:
    """Signal the agent's group; raise ``ProcessLookupError`` once its number names another process.

    While the agent leads the group, its identity matches. After the leader
    is gone, the number cannot be reused until the group is empty, so a
    different identity means the group has ended.
    """
    current = process_identity(group)
    if identity is not None and current is not None and current != identity:
        raise ProcessLookupError(group)
    os.killpg(group, stop_signal)
