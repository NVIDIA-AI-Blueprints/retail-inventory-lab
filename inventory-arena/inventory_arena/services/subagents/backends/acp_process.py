# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isolated subprocess lifecycle for ACP-backed subagents.

An Arena process and its developer ACP subprocess can otherwise share one
terminal foreground process group. In that layout, an operator interrupt also
reaches the developer and any commands it launched.

The upstream ACP process helper does not currently expose
``start_new_session`` through its subprocess transport. This module owns only
that missing process boundary: it starts the developer in a separate session,
then returns its piped streams to ACP's public connection API so protocol,
prompt, and cancellation behavior remain library-owned.
"""

from __future__ import annotations

import asyncio
import asyncio.subprocess as aio_subprocess
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

from acp import Client, connect_to_agent
from acp.client.connection import ClientSideConnection
from acp.transports import default_environment

_SHUTDOWN_TIMEOUT_SECONDS = 2.0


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
    if process.stdin is None or process.stdout is None:
        process.kill()
        await process.wait()
        raise RuntimeError("isolated ACP process requires piped stdin and stdout")

    connection = connect_to_agent(client, process.stdin, process.stdout)
    try:
        yield connection, process
    finally:
        try:
            await connection.close()
        finally:
            await _stop_process(process)


async def _stop_process(process: aio_subprocess.Process) -> None:
    """Wait for graceful exit, then terminate or kill a stuck ACP process."""
    try:
        await asyncio.wait_for(process.wait(), timeout=_SHUTDOWN_TIMEOUT_SECONDS)
    except TimeoutError:
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=_SHUTDOWN_TIMEOUT_SECONDS)
        except TimeoutError:
            process.kill()
            await process.wait()
