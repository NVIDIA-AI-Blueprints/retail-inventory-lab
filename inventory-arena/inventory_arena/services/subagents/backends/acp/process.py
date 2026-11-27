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
library-owned, and stops the whole group when the connection closes.

The module also installs one narrow private-API tolerance on each connection
(``_tolerate_unrouted_notifications``). It swallows the unrouted standard
``auth/status_update`` notification that Codex ACP sends, which ACP 1.0.0
cannot route, by replacing the connection's private ``_handler``. That is the
only place this module depends on ACP internals. The pin tests in
``tests/test_acp_notifications.py`` guard the version and those attributes.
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
from acp.exceptions import RequestError
from acp.transports import default_environment

_SHUTDOWN_TIMEOUT_SECONDS = 2.0
_GROUP_POLL_SECONDS = 0.05
_IGNORED_NOTIFICATIONS = frozenset({"auth/status_update"})
_METHOD_NOT_FOUND = -32601
_LOGGER = logging.getLogger(__name__)


def _tolerate_unrouted_notifications(connection: ClientSideConnection) -> None:
    """Swallow only the known notifications the installed ACP library has no route for; everything else is unchanged.

    Codex ACP sends the standard unstable ``auth/status_update`` notification, which ACP 1.0.0 cannot route. The
    library would log it as an error on the root logger once per connection. Its legacy ``_auth/status_update`` is
    routed to the client's ``ext_notification`` and is not affected here. When the private ACP attributes below are
    absent, the connection is left as it is; the regression test in ``tests/test_acp_notifications.py`` pins them.

    Only method-not-found for that method is swallowed. Any other error from the same method is re-raised and logged
    by ACP as before, including an error whose message echoes the params. ACP 1.0.0 has no typed route for the method,
    so no such error can occur with the pinned version; a future dependency that adds one must revisit this.
    """
    inner: object = getattr(connection, "_conn", None)
    handler: object = getattr(inner, "_handler", None)
    if inner is None or not callable(handler):
        return

    async def tolerant(method: str, params: object, is_notification: bool) -> object:
        try:
            return await handler(method, params, is_notification)
        except RequestError as exc:
            if is_notification and exc.code == _METHOD_NOT_FOUND and method in _IGNORED_NOTIFICATIONS:
                # The params carry the account's email and organization, so only the method name is logged.
                _LOGGER.debug("Ignored agent notification %s.", method)
                return None
            raise

    # ACP exposes no hook for unrouted notifications, so the dispatch handler is replaced. Private to acp 1.0.0.
    inner._handler = tolerant  # type: ignore[attr-defined]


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
    assert process.stdin is not None and process.stdout is not None
    connection = connect_to_agent(client, process.stdin, process.stdout)
    _tolerate_unrouted_notifications(connection)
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
    for stop_signal in (0, signal.SIGTERM, signal.SIGKILL):
        if await _signal_group(process.pid, stop_signal):
            break
    else:
        _LOGGER.warning("ACP agent process group %d is still running after SIGKILL.", process.pid)
    with suppress(TimeoutError):
        await asyncio.wait_for(process.wait(), _SHUTDOWN_TIMEOUT_SECONDS)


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

