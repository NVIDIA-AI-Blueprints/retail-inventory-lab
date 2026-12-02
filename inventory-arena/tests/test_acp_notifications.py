# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the notifications that ACP keeps on its unstable protocol, such as Codex's auth/status_update.

They run Arena's ACP client over the library's in-memory transport, with the connection settings that
``spawn_isolated_agent_process`` uses, so no process is started.
"""

from __future__ import annotations

import asyncio
import logging
import warnings
from typing import Any

import pytest
from acp import connect_to_agent
from acp._transport import memory_transport_pair

from inventory_arena.services.subagents.backends.acp.client import _ACPBackendClient

_EMAIL = "developer@example.com"
_AUTH_STATUS_UPDATE: dict[str, Any] = {
    "method": "auth/status_update",
    "params": {
        "state": "authenticated",
        "accounts": [{"label": "ChatGPT Plus", "active": True, "email": _EMAIL}],
    },
}
_UNKNOWN_NOTIFICATION: dict[str, Any] = {"method": "some/unrelated_notification", "params": {}}
_SESSION_UPDATE: dict[str, Any] = {
    "method": "session/update",
    "params": {
        "sessionId": "s1",
        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "hi"}},
    },
}


async def _handshake(notifications: list[dict[str, Any]], *, unstable: bool = True) -> _ACPBackendClient:
    """Send the notifications before the initialize response and one session update after it, then close."""
    left, right = memory_transport_pair()
    client = _ACPBackendClient("deny")
    connection = connect_to_agent(client, left, use_unstable_protocol=unstable)

    async def agent() -> None:
        request = await right.receive()
        assert request is not None and request["method"] == "initialize"
        for message in notifications:
            await right.send({"jsonrpc": "2.0", **message})
        await right.send({"jsonrpc": "2.0", "id": request["id"], "result": {"protocolVersion": 1}})
        await right.send({"jsonrpc": "2.0", **_SESSION_UPDATE})

    agent_task = asyncio.create_task(agent())
    try:
        await asyncio.wait_for(asyncio.gather(agent_task, connection.initialize(protocol_version=1)), 5)
        async with asyncio.timeout(5):
            while not client.output_text("s1"):
                await asyncio.sleep(0.01)
    finally:
        agent_task.cancel()
        await asyncio.gather(agent_task, return_exceptions=True)
        await connection.close()
        await right.close()
    return client


@pytest.fixture
def logs(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> pytest.LogCaptureFixture:
    """Capture DEBUG records from the ACP library and the Arena logger tree."""
    # configure_logging() detaches the inventory_arena tree from the root logger, so put it back for this test.
    monkeypatch.setattr(logging.getLogger("inventory_arena"), "propagate", True)
    caplog.set_level(logging.DEBUG)
    return caplog


def test_auth_status_update_reaches_the_client_quietly(logs: pytest.LogCaptureFixture) -> None:
    """No error, no warning, and the account details never reach a log; the next session update still arrives."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        client = asyncio.run(_handshake([_AUTH_STATUS_UPDATE]))

    assert [record.getMessage() for record in logs.records if record.levelno >= logging.ERROR] == []
    assert [str(warning.message) for warning in caught] == []
    assert _EMAIL not in logs.text
    assert client.output_text("s1") == "hi"


def test_without_the_unstable_protocol_the_library_reports_it(logs: pytest.LogCaptureFixture) -> None:
    """Documents why connections opt in: otherwise the library answers it as unknown and logs an error."""
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        asyncio.run(_handshake([_AUTH_STATUS_UPDATE], unstable=False))

    errors = [record.getMessage() for record in logs.records if record.levelno >= logging.ERROR]
    assert errors == ["Unhandled error while handling notification method=auth/status_update"]


def test_other_unknown_notifications_still_log_an_error(logs: pytest.LogCaptureFixture) -> None:
    """Only notifications the client handles are quiet; any other unrouted one is still reported."""
    client = asyncio.run(_handshake([_AUTH_STATUS_UPDATE, _UNKNOWN_NOTIFICATION]))

    errors = [record.getMessage() for record in logs.records if record.levelno >= logging.ERROR]
    assert errors == ["Unhandled error while handling notification method=some/unrelated_notification"]
    assert client.output_text("s1") == "hi"


def test_spawned_agents_use_the_unstable_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    """The connection to every spawned agent opts in, so its client receives those notifications."""
    import inventory_arena.services.subagents.backends.acp.process as acp_process

    seen: dict[str, object] = {}

    class _Connection:
        async def close(self) -> None:
            return None

    def connect(*args: object, **kwargs: object) -> _Connection:
        seen.update(kwargs)
        return _Connection()

    async def stop(process: object) -> None:
        return None

    monkeypatch.setattr(acp_process, "connect_to_agent", connect)
    monkeypatch.setattr(acp_process, "_stop_process", stop)

    async def spawn() -> None:
        client = _ACPBackendClient("deny")
        async with acp_process.spawn_isolated_agent_process(client, "true"):
            pass

    asyncio.run(spawn())
    assert seen == {"use_unstable_protocol": True}
