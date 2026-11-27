# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the judge-only listener that sandboxed agents can reach."""

from __future__ import annotations

import asyncio
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from inventory_arena.config import APIConfig
from inventory_arena.services.api.agent_listener import (
    AgentListener,
    AgentListenerAddress,
    _RequestLimits,
    build_agent_listener_app,
    validate_listener_host,
)
from inventory_arena.services.api.mcp import build_judge_mcp_server
from inventory_arena.services.api.service import APIService
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments import ExperimentService
from inventory_arena.services.subagents import ARENA_TOKEN_HEADER, SubagentJob, SubagentJobStatus
from pipeline_test_utils import FakeSubagents, build_service, reach_judge

_PROTOCOL_VERSION = "2025-06-18"
_INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": _PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": {"name": "test-judge", "version": "1"},
    },
}
_JUDGE_PATH = "/mcp-judge/"
_NOT_JUDGE_PATHS = (
    "/",
    "/api/experiments",
    "/api/experiment-statuses",
    "/api/subagent-jobs/run-1",
    "/events",
    "/health",
    "/ready",
    "/mcp",
    "/mcp/",
    "/leaderboard",
    "/lineage",
    "/index.html",
    "/.well-known/oauth-protected-resource",
    "/mcp-judgex/",
)


def _headers(token: str | None) -> dict[str, str]:
    """Headers an agent sends to the judge endpoint, with its credential when it has one."""
    headers = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": _PROTOCOL_VERSION}
    if token is not None:
        headers[ARENA_TOKEN_HEADER] = token
    return headers


def _reviewing(tmp_path: Path) -> tuple[FakeSubagents, ExperimentService, SubagentJob]:
    """Advance one experiment to a live judge run whose credential is ``token``."""
    subagents = FakeSubagents(tmp_path)
    service = build_service(tmp_path, subagents)
    experiment = service.create(name="Policy search", slug="policy-search")
    judge = asyncio.run(reach_judge(service, subagents, experiment.id))
    subagents.tokens["token"] = judge.run_id
    return subagents, service, judge


def _listener_app(tmp_path: Path, **limits: Any) -> tuple[Any, SubagentJob]:
    """Build the listener app over fake services and return it with the live judge run."""
    subagents, service, judge = _reviewing(tmp_path)
    app = build_agent_listener_app(
        build_judge_mcp_server(service, subagents),  # type: ignore[arg-type]
        subagents,  # type: ignore[arg-type]
        **limits,
    )
    return app, judge


def test_listener_app_serves_only_the_judge_path(tmp_path: Path) -> None:
    """Every path outside the judge endpoint answers 404, and the judge path reaches the MCP transport."""
    app, _judge = _listener_app(tmp_path)
    with TestClient(app, follow_redirects=False) as client:
        for path in _NOT_JUDGE_PATHS:
            assert client.get(path).status_code == 404, path
            assert client.post(path, headers=_headers("token"), json=_INITIALIZE).status_code == 404, path
        redirect = client.post("/mcp-judge", headers=_headers("token"), json=_INITIALIZE)
        assert redirect.status_code == 307
        assert redirect.headers["location"] == "/mcp-judge/"
        served = client.post(_JUDGE_PATH, headers=_headers("token"), json=_INITIALIZE)
        assert served.status_code == 200, served.text
        assert "mcp-session-id" in served.headers


def test_listener_judge_path_requires_a_live_run_credential(tmp_path: Path) -> None:
    """The listener reuses the judge gate: missing, unknown, and ended credentials get 401."""
    app, judge = _listener_app(tmp_path)
    with TestClient(app) as client:
        for token in (None, "not-a-credential"):
            rejected = client.post(_JUDGE_PATH, headers=_headers(token), json=_INITIALIZE)
            assert rejected.status_code == 401
            assert ARENA_TOKEN_HEADER in rejected.json()["detail"]
        assert client.post(_JUDGE_PATH, headers=_headers("token"), json=_INITIALIZE).status_code == 200
        judge.status = SubagentJobStatus.DONE
        assert client.post(_JUDGE_PATH, headers=_headers("token"), json=_INITIALIZE).status_code == 401


def test_listener_limits_request_bodies(tmp_path: Path) -> None:
    """Oversized bodies get 413, whether the length is declared or only streamed."""
    app, _judge = _listener_app(tmp_path, max_body_bytes=64)
    oversized = {"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {"padding": "x" * 200}}

    def chunks() -> Iterator[bytes]:
        yield b'{"padding": "'
        yield b"x" * 200
        yield b'"}'

    with TestClient(app) as client:
        declared = client.post(_JUDGE_PATH, headers=_headers("token"), json=oversized)
        assert declared.status_code == 413
        streamed = client.post(_JUDGE_PATH, headers={**_headers("token"), "Content-Type": "application/json"},
                               content=chunks())
        assert streamed.status_code == 413
        assert "64 bytes" in streamed.json()["detail"]


def test_request_limits_time_out_requests_but_not_event_streams() -> None:
    """A request that never completes gets 408; a GET stream is not bounded by the deadline."""

    async def never_completes(scope: Any, receive: Any, send: Any) -> None:
        await asyncio.Event().wait()

    async def slow_stream(scope: Any, receive: Any, send: Any) -> None:
        await asyncio.sleep(0.2)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def scenario() -> None:
        timed_out = _RequestLimits(never_completes, max_body_bytes=1024, timeout_seconds=0.05)
        transport = httpx.ASGITransport(app=timed_out)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.post("/", content=b"{}")).status_code == 408

        bounded = _RequestLimits(slow_stream, max_body_bytes=1024, timeout_seconds=0.05)
        transport = httpx.ASGITransport(app=bounded)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/")).status_code == 200

    asyncio.run(scenario())


@pytest.mark.parametrize("host", ["127.0.0.1", "10.0.0.5", "172.17.0.1", "192.168.1.20"])
def test_listener_accepts_ipv4_literals(host: str) -> None:
    """Any IPv4 literal is a valid listener host and is returned normalized."""
    assert validate_listener_host(host) == host


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "arena.local",
        "host.openshell.internal",
        "::1",
        "::",
        "[::1]",
        "fe80::1",
        "0.0.0.0",
        "256.0.0.1",
        "127.0.0",
        "01.2.3.4",
        "224.0.0.1",
        "255.255.255.255",
        "",
    ],
)
def test_listener_rejects_hostnames_ipv6_and_wildcards(host: str) -> None:
    """Only IPv4 literals are accepted; the wildcard needs an explicit allowance."""
    with pytest.raises(ValueError, match=r"IPv4|wildcard|unicast"):
        validate_listener_host(host)
    with pytest.raises(ValueError):
        AgentListener(_NoApp(), host=host)


def test_listener_allows_the_wildcard_only_when_the_caller_asks() -> None:
    """The caller may explicitly allow 0.0.0.0; the default never does."""
    assert validate_listener_host("0.0.0.0", allow_unspecified=True) == "0.0.0.0"
    assert AgentListener(_NoApp(), host="0.0.0.0", allow_unspecified_host=True).host == "0.0.0.0"
    with pytest.raises(ValueError, match="wildcard"):
        AgentListener(_NoApp(), host="0.0.0.0")


@pytest.mark.parametrize("port", [-1, 65536])
def test_listener_rejects_ports_outside_the_valid_range(port: int) -> None:
    """Ports must fit TCP; zero is accepted and means an ephemeral port."""
    with pytest.raises(ValueError, match="port"):
        AgentListener(_NoApp(), host="127.0.0.1", port=port)


class _NoApp:
    """A placeholder application for validation tests that never start a listener."""

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        raise AssertionError("validation tests must not serve requests")


def test_listener_serves_the_judge_path_on_an_ephemeral_loopback_port(tmp_path: Path) -> None:
    """The helper binds the requested loopback address, reports the chosen port, and closes it on stop."""
    app, _judge = _listener_app(tmp_path)

    async def scenario() -> int:
        listener = AgentListener(app, host="127.0.0.1", port=0)
        with pytest.raises(RuntimeError, match="not running"):
            _ = listener.port
        await listener.start()
        try:
            port = listener.port
            assert listener.host == "127.0.0.1"
            assert port != 0
            with pytest.raises(RuntimeError, match="already running"):
                await listener.start()
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
                assert (await client.get("/")).status_code == 404
                assert (await client.post(_JUDGE_PATH, headers=_headers(None), json=_INITIALIZE)).status_code == 401
                served = await client.post(_JUDGE_PATH, headers=_headers("token"), json=_INITIALIZE)
                assert served.status_code == 200, served.text
        finally:
            await listener.stop()
        return port

    port = asyncio.run(scenario())
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1).close()


def test_listener_reports_a_bind_failure_clearly(tmp_path: Path) -> None:
    """A port that another socket holds fails with an actionable message and leaves no listener running."""
    app, _judge = _listener_app(tmp_path)
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    holder.bind(("127.0.0.1", 0))
    holder.listen()
    try:
        port = int(holder.getsockname()[1])

        async def scenario() -> None:
            listener = AgentListener(app, host="127.0.0.1", port=port)
            with pytest.raises(RuntimeError, match=rf"could not bind to 127\.0\.0\.1:{port}"):
                await listener.start()
            with pytest.raises(RuntimeError, match="not running"):
                _ = listener.port

        asyncio.run(scenario())
    finally:
        holder.close()


class _FakeMainServer:
    """Stand-in for the API's Uvicorn server, so lifecycle tests bind only the listener."""

    def __init__(self, config: object) -> None:
        self.config = config
        self.started = False
        self.should_exit = False

    async def serve(self) -> None:
        """Mark the server started and run until shutdown is requested."""
        self.started = True
        while not self.should_exit:
            await asyncio.sleep(0.01)


@pytest.fixture
def fake_main_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the API's own listener off the network in lifecycle tests."""
    monkeypatch.setattr("inventory_arena.services.api.service._EmbeddedUvicornServer", _FakeMainServer)


def _api(tmp_path: Path, **kwargs: Any) -> APIService:
    """Build the API over fake services with one live judge run."""
    subagents, service, _judge = _reviewing(tmp_path)
    return APIService(
        config=APIConfig(),
        experiments=service,
        subagents=subagents,  # type: ignore[arg-type]
        event_bus=EventBus(),
        **kwargs,
    )


def test_api_without_a_listener_argument_opens_no_judge_listener(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_main_server: None,
) -> None:
    """With no listener argument the API starts as before: no listener is built, started, or bound."""

    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("no judge listener may be built without an explicit address")

    monkeypatch.setattr("inventory_arena.services.api.service.build_agent_listener_app", fail)
    monkeypatch.setattr("inventory_arena.services.api.service.AgentListener", fail)
    api = _api(tmp_path)

    async def scenario() -> None:
        await api.start_all()
        assert api._agent_listener is None
        await api.stop_all()

    asyncio.run(scenario())


def test_api_with_a_listener_argument_serves_the_judge_path_on_its_own_port(
    tmp_path: Path, fake_main_server: None,
) -> None:
    """An explicit address adds the judge-only listener, which stops with the API."""
    api = _api(tmp_path, agent_listener=AgentListenerAddress("127.0.0.1", 0))

    async def scenario() -> int:
        await api.start_all()
        assert api._agent_listener is not None
        port = api._agent_listener.port
        try:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
                assert (await client.get("/leaderboard")).status_code == 404
                assert (await client.post("/mcp/", headers=_headers("token"), json=_INITIALIZE)).status_code == 404
                served = await client.post(_JUDGE_PATH, headers=_headers("token"), json=_INITIALIZE)
                assert served.status_code == 200, served.text
        finally:
            await api.stop_all()
        return port

    port = asyncio.run(scenario())
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1).close()


def test_api_rejects_an_invalid_listener_address_before_serving(tmp_path: Path) -> None:
    """A listener address that is not an IPv4 literal fails at construction."""
    with pytest.raises(ValueError, match="IPv4"):
        _api(tmp_path, agent_listener=AgentListenerAddress("localhost", 0))
