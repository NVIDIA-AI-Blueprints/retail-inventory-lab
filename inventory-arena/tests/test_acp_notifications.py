# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the tolerated auth/status_update notification that Codex ACP sends.

The standard notification has no route in the installed ACP library. These tests run the real library over its
in-memory transport (no process is started). The pin tests fail loudly when the dependency or the private ACP
attributes the tolerance reads change shape.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from importlib import metadata
from types import SimpleNamespace
from typing import Any

import pytest
from acp import connect_to_agent
from acp._transport import memory_transport_pair
from acp.connection import Connection
from acp.exceptions import RequestError

import inventory_arena.services.subagents.backends.acp.process as acp_process_module

_PINNED_SDK_VERSION = "1.0.0"
_EMAIL = "developer@example.com"
_AUTH_STATUS_UPDATE: dict[str, Any] = {
    "method": "auth/status_update",
    "params": {
        "state": "authenticated",
        "accounts": [{"label": "ChatGPT Plus", "active": True, "email": _EMAIL}],
    },
}
_LEGACY_AUTH_STATUS_UPDATE: dict[str, Any] = {
    "method": "_auth/status_update",
    "params": {"authStatus": {"state": "authenticated"}},
}
_UNKNOWN_NOTIFICATION: dict[str, Any] = {"method": "some/unrelated_notification", "params": {}}
_SESSION_UPDATE: dict[str, Any] = {
    "method": "session/update",
    "params": {
        "sessionId": "s1",
        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "hi"}},
    },
}


class _StubClient:
    """Records what the library routes to the client.

    It records every extension notification so the test can assert that the router strips the leading underscore.
    The production backend client ignores extension notifications (``client.py``, ``ext_notification``).
    """

    def __init__(self) -> None:
        self.extensions: list[tuple[str, dict[str, Any]]] = []
        self.updates: list[object] = []
        self.delivered = asyncio.Event()

    def on_connect(self, conn: object) -> None:
        """Accept the connection without keeping it."""

    async def session_update(self, session_id: str, update: object, **kwargs: object) -> None:
        """Record one delivered session update."""
        self.updates.append(update)
        self.delivered.set()

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Answer no extension requests."""
        return {}

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        """Record one extension notification; the router has already removed the leading underscore."""
        self.extensions.append((method, params))


class _ClosableConnection:
    """Stands in for a connection returned by connect_to_agent when only its lifecycle matters."""

    closed = False

    async def close(self) -> None:
        """Record that the connection was closed."""
        self.closed = True


async def _handshake(
    notifications: list[dict[str, Any]], *, tolerate: bool = True, expected_method: str = "initialize"
) -> _StubClient:
    """Send the notifications before the initialize response and one session update after it, then close.

    The agent script and the client's initialize run concurrently, so a failing agent script surfaces its own
    assertion instead of a timeout from initialize waiting for a response that never comes.
    """
    left, right = memory_transport_pair()
    client = _StubClient()
    connection = connect_to_agent(client, left)
    if tolerate:
        acp_process_module._tolerate_unrouted_notifications(connection)

    async def agent() -> None:
        request = await right.receive()
        assert request is not None and request["method"] == expected_method, f"agent script expected {expected_method}"
        for message in notifications:
            await right.send({"jsonrpc": "2.0", **message})
        await right.send({"jsonrpc": "2.0", "id": request["id"], "result": {"protocolVersion": 1}})
        await right.send({"jsonrpc": "2.0", **_SESSION_UPDATE})

    agent_task = asyncio.create_task(agent())
    initialize_task = asyncio.create_task(connection.initialize(protocol_version=1))
    try:
        await asyncio.wait_for(asyncio.gather(agent_task, initialize_task), 5)
        await asyncio.wait_for(client.delivered.wait(), 5)
    finally:
        for task in (agent_task, initialize_task):
            task.cancel()
        # Retrieve every task's outcome so no exception is left unobserved.
        await asyncio.gather(agent_task, initialize_task, return_exceptions=True)
        await connection.close()
        await right.close()
    return client


@pytest.fixture
def arena_logs(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> pytest.LogCaptureFixture:
    """Capture DEBUG records from the ACP root logger and the Arena logger tree."""
    # configure_logging() detaches the inventory_arena tree from the root logger, so put it back for this test.
    monkeypatch.setattr(logging.getLogger("inventory_arena"), "propagate", True)
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="inventory_arena")
    return caplog


def test_auth_status_update_is_not_logged_as_an_error(arena_logs: pytest.LogCaptureFixture) -> None:
    """The unrouted notification produces no ERROR record, and the session update after it is still delivered."""
    client = asyncio.run(_handshake([_AUTH_STATUS_UPDATE]))

    errors = [record.getMessage() for record in arena_logs.records if record.levelno >= logging.ERROR]
    assert errors == [], f"auth/status_update must not be logged as an error: {errors}"
    assert len(client.updates) == 1, "the session/update that follows the notification was not delivered"


def test_ignored_notification_is_logged_at_debug_without_its_params(arena_logs: pytest.LogCaptureFixture) -> None:
    """The debug record names the method only, because the params carry the account email."""
    asyncio.run(_handshake([_AUTH_STATUS_UPDATE]))

    ignored = [record for record in arena_logs.records if record.name == acp_process_module.__name__]
    assert [(record.levelno, record.getMessage()) for record in ignored] == [
        (logging.DEBUG, "Ignored agent notification auth/status_update."),
    ]
    assert all(record.exc_info is None and record.args == ("auth/status_update",) for record in ignored)
    assert _EMAIL not in arena_logs.text


def test_other_unknown_notifications_still_log_an_error(arena_logs: pytest.LogCaptureFixture) -> None:
    """Only the allowlisted method is tolerated; any other unrouted notification is still reported."""
    client = asyncio.run(_handshake([_AUTH_STATUS_UPDATE, _UNKNOWN_NOTIFICATION]))

    errors = [record.getMessage() for record in arena_logs.records if record.levelno >= logging.ERROR]
    assert errors == ["Unhandled error while handling notification method=some/unrelated_notification"]
    assert len(client.updates) == 1


def test_a_failing_agent_script_is_reported_instead_of_a_timeout() -> None:
    """The agent script's own assertion surfaces; initialize does not hide it behind a TimeoutError."""
    with pytest.raises(AssertionError, match="agent script expected session/new"):
        asyncio.run(_handshake([], expected_method="session/new"))


def test_without_the_tolerance_the_library_logs_the_notification_as_an_error(
    arena_logs: pytest.LogCaptureFixture,
) -> None:
    """Documents the library behaviour this change removes: one root-logger ERROR per unrouted notification."""
    asyncio.run(_handshake([_AUTH_STATUS_UPDATE], tolerate=False))

    errors = [record for record in arena_logs.records if record.levelno >= logging.ERROR]
    assert [record.getMessage() for record in errors] == [
        "Unhandled error while handling notification method=auth/status_update",
    ]
    assert errors[0].name == "root"


def test_legacy_extension_notification_still_reaches_ext_notification(arena_logs: pytest.LogCaptureFixture) -> None:
    """The underscore-prefixed notification keeps its existing route, and the router strips the underscore."""
    client = asyncio.run(_handshake([_LEGACY_AUTH_STATUS_UPDATE]))

    assert client.extensions == [("auth/status_update", {"authStatus": {"state": "authenticated"}})]
    assert [record for record in arena_logs.records if record.levelno >= logging.ERROR] == []


@pytest.mark.parametrize(
    ("method", "is_notification", "error"),
    [
        pytest.param("auth/status_update", True, RequestError(-32603, "Internal error"), id="other-error-code"),
        pytest.param("auth/status_update", False, RequestError.method_not_found("auth/status_update"), id="request"),
        pytest.param("_auth/status_update", True, RequestError.method_not_found("_auth/status_update"), id="legacy"),
        pytest.param("other/unknown", True, RequestError.method_not_found("other/unknown"), id="other-method"),
        pytest.param("auth/status_update", True, ValueError("boom"), id="not-a-request-error"),
    ],
)
def test_tolerance_rethrows_every_other_error_unchanged(
    method: str, is_notification: bool, error: BaseException
) -> None:
    """Only method-not-found for an allowlisted notification is swallowed; every other error propagates as it was."""

    async def failing(method_name: str, params: object, notification: bool) -> object:
        raise error

    async def run() -> None:
        left, _right = memory_transport_pair()
        connection = connect_to_agent(_StubClient(), left)
        try:
            connection._conn._handler = failing
            acp_process_module._tolerate_unrouted_notifications(connection)
            with pytest.raises(type(error)) as raised:
                await connection._conn._handler(method, None, is_notification)
            assert raised.value is error
        finally:
            await connection.close()

    asyncio.run(run())


def test_tolerance_swallows_method_not_found_for_the_allowlisted_notification() -> None:
    """The allowlisted notification answered with method-not-found returns None instead of raising."""

    async def not_routed(method_name: str, params: object, notification: bool) -> object:
        raise RequestError.method_not_found(method_name)

    async def run() -> object:
        left, _right = memory_transport_pair()
        connection = connect_to_agent(_StubClient(), left)
        try:
            connection._conn._handler = not_routed
            acp_process_module._tolerate_unrouted_notifications(connection)
            return await connection._conn._handler("auth/status_update", {"state": "unauthenticated"}, True)
        finally:
            await connection.close()

    assert asyncio.run(run()) is None


def test_tolerance_returns_results_of_handled_messages_unchanged() -> None:
    """Messages the library routes return their result through the tolerance untouched."""

    async def handled(method_name: str, params: object, notification: bool) -> object:
        return {"method": method_name, "notification": notification}

    async def run() -> object:
        left, _right = memory_transport_pair()
        connection = connect_to_agent(_StubClient(), left)
        try:
            connection._conn._handler = handled
            acp_process_module._tolerate_unrouted_notifications(connection)
            return await connection._conn._handler("initialize", None, False)
        finally:
            await connection.close()

    assert asyncio.run(run()) == {"method": "initialize", "notification": False}


def test_tolerance_leaves_connections_without_the_private_attributes_unchanged(
    arena_logs: pytest.LogCaptureFixture,
) -> None:
    """Missing private attributes degrade to today's behaviour without raising or logging."""
    acp_process_module._tolerate_unrouted_notifications(SimpleNamespace())  # no _conn at all

    async def run() -> None:
        left, _right = memory_transport_pair()
        connection = connect_to_agent(_StubClient(), left)
        inner = connection._conn
        try:
            inner._handler = None  # present but not callable
            acp_process_module._tolerate_unrouted_notifications(connection)
            assert inner._handler is None

            connection._conn = SimpleNamespace()  # present but without _handler
            acp_process_module._tolerate_unrouted_notifications(connection)
            assert not hasattr(connection._conn, "_handler")
        finally:
            connection._conn = inner
            await connection.close()

    asyncio.run(run())
    assert [record for record in arena_logs.records if record.levelno >= logging.WARNING] == []


def test_pinned_sdk_version_is_the_one_the_tolerance_was_verified_against() -> None:
    """Fails when the dependency moves, because the tolerance reads private ACP attributes verified on one version."""
    installed = metadata.version("agent-client-protocol")
    assert installed == _PINNED_SDK_VERSION, (
        f"agent-client-protocol is {installed}, but the auth/status_update tolerance was verified only against "
        f"{_PINNED_SDK_VERSION}. Re-check ClientSideConnection._conn, Connection._handler and the unrouted "
        "notification path in acp for this version, then update _PINNED_SDK_VERSION."
    )


def test_sdk_internals_the_tolerance_reads_keep_their_shape() -> None:
    """Fails with a clear message when acp renames or re-shapes what the tolerance relies on."""

    async def run() -> None:
        left, _right = memory_transport_pair()
        connection = connect_to_agent(_StubClient(), left)
        try:
            inner = getattr(connection, "_conn", None)
            assert isinstance(inner, Connection), (
                "ClientSideConnection._conn is no longer an acp.connection.Connection; update "
                "_tolerate_unrouted_notifications in services/subagents/backends/acp/process.py for this acp version."
            )
            handler = getattr(inner, "_handler", None)
            assert callable(handler), (
                "Connection._handler is no longer callable; update _tolerate_unrouted_notifications in "
                "services/subagents/backends/acp/process.py for this acp version."
            )
            try:
                inspect.signature(handler).bind("auth/status_update", None, True)
            except TypeError as exc:
                raise AssertionError(
                    "Connection._handler no longer takes (method, params, is_notification); update "
                    "_tolerate_unrouted_notifications in services/subagents/backends/acp/process.py."
                ) from exc
        finally:
            await connection.close()

    asyncio.run(run())

    error = RequestError.method_not_found("auth/status_update")
    assert (error.code, error.data) == (-32601, {"method": "auth/status_update"}), (
        "RequestError.method_not_found no longer produces the -32601 error the tolerance matches; update "
        "_METHOD_NOT_FOUND in services/subagents/backends/acp/process.py for this acp version."
    )


def test_spawn_applies_the_tolerance_before_yielding_the_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tolerance is installed on the connection right after connect_to_agent, before the caller receives it."""
    process = SimpleNamespace(pid=4243, stdin=object(), stdout=object(), stderr=None)
    connection = _ClosableConnection()
    tolerated: list[object] = []

    async def fake_create_subprocess_exec(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return process

    async def skip_stop(_process: object) -> None:
        return None

    monkeypatch.setattr(acp_process_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(acp_process_module, "connect_to_agent", lambda *_args: connection)
    monkeypatch.setattr(acp_process_module, "_tolerate_unrouted_notifications", tolerated.append)
    monkeypatch.setattr(acp_process_module, "_stop_process", skip_stop)

    async def run() -> None:
        async with acp_process_module.spawn_isolated_agent_process(_StubClient(), "codex-acp") as (actual, _process):
            assert actual is connection
            assert tolerated == [connection]

    asyncio.run(run())
    assert connection.closed
