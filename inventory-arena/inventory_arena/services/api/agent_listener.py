# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A minimal HTTP listener that serves only the judge MCP endpoint.

Sandboxed agents cannot reach the API's loopback listener, so the judge
endpoint is also served on an address that a sandbox can reach. This listener
exposes nothing else: ``/mcp-judge/`` reaches the judge sub-application, which
applies the same per-run credential gate as the main API, and every other path
answers 404. Each request's body size and handling time are bounded.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
from collections.abc import AsyncIterator, Generator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import Final

import uvicorn
from fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse
from starlette.routing import Mount, Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..subagents import SubagentService
from .mcp import build_judge_http_app

JUDGE_MCP_PATH: Final = "/mcp-judge"
DEFAULT_MAX_BODY_BYTES: Final = 1024 * 1024
DEFAULT_REQUEST_TIMEOUT_SECONDS: Final = 120.0
_LOGGER = logging.getLogger(__name__)
_MAX_PORT: Final = 65535
_BROADCAST: Final = ipaddress.IPv4Address("255.255.255.255")


@dataclass(frozen=True, slots=True)
class AgentListenerAddress:
    """Where the judge listener binds; port 0 asks the operating system for a free port."""

    host: str
    port: int = 0


def validate_listener_host(host: str, *, allow_unspecified: bool = False) -> str:
    """Return a normalized IPv4 literal, rejecting names, IPv6 and wildcard addresses.

    The wildcard address ``0.0.0.0`` is accepted only when the caller allows it.
    Multicast and broadcast addresses are never valid listener hosts.
    """
    try:
        address = ipaddress.IPv4Address(host)
    except (TypeError, ValueError):
        raise ValueError(f"Agent listener host must be an IPv4 address literal, not {host!r}.") from None
    if address.is_unspecified and not allow_unspecified:
        raise ValueError("Agent listener host must not be the wildcard address 0.0.0.0.")
    if address.is_multicast or address == _BROADCAST:
        raise ValueError(f"Agent listener host must be a unicast address, not {host}.")
    return str(address)


class _ListenerServer(uvicorn.Server):
    """Run Uvicorn without taking ownership of application process signals."""

    @contextmanager
    def capture_signals(self) -> Generator[None, None, None]:
        """Leave SIGINT handling to the Inventory Agent process."""
        yield


class AgentListener:
    """Serve an ASGI application on one exact IPv4 address, started and stopped explicitly."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        host: str,
        port: int = 0,
        allow_unspecified_host: bool = False,
    ) -> None:
        if not 0 <= port <= _MAX_PORT:
            raise ValueError(f"Agent listener port must be between 0 and {_MAX_PORT}, not {port}.")
        self._app: ASGIApp = app
        self._host: str = validate_listener_host(host, allow_unspecified=allow_unspecified_host)
        self._requested_port: int = port
        self._socket: socket.socket | None = None
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task[None] | None = None
        self._bound_port: int | None = None

    @property
    def host(self) -> str:
        """The IPv4 address the listener binds."""
        return self._host

    @property
    def port(self) -> int:
        """The port the listener is bound to, which is the chosen one when the requested port was 0."""
        if self._bound_port is None:
            raise RuntimeError("Agent listener is not running.")
        return self._bound_port

    async def start(self) -> None:
        """Bind the address and serve until ``stop`` is awaited; return once Uvicorn accepts requests."""
        if self._server is not None:
            raise RuntimeError("Agent listener is already running.")
        sock = _bind(self._host, self._requested_port)
        server = _ListenerServer(uvicorn.Config(self._app, log_level="info", log_config=None))
        self._socket = sock
        self._server = server
        self._task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if self._task.done():
                    await self._task
                    raise RuntimeError(f"Agent listener on {self._host} stopped before it started.")
                await asyncio.sleep(0.01)
        except BaseException:
            await self._shutdown()
            raise
        self._bound_port = int(sock.getsockname()[1])
        _LOGGER.info("Judge endpoint listening on %s:%s%s/.", self._host, self._bound_port, JUDGE_MCP_PATH)

    async def stop(self) -> None:
        """Stop accepting requests, wait for Uvicorn to finish, and close the socket."""
        await self._shutdown()

    async def _shutdown(self) -> None:
        """Ask the server to exit, wait for its task, and release the socket."""
        server, task, sock = self._server, self._task, self._socket
        self._server = None
        self._task = None
        self._socket = None
        self._bound_port = None
        if server is not None:
            server.should_exit = True
        try:
            if task is not None:
                # A serve failure is already reported by the caller; stopping must still complete.
                _ = await asyncio.gather(task, return_exceptions=True)
        finally:
            if sock is not None:
                sock.close()


def _bind(host: str, port: int) -> socket.socket:
    """Bind a non-blocking IPv4 listening socket on exactly ``host``."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
    except OSError as exc:
        sock.close()
        raise RuntimeError(
            f"Agent listener could not bind to {host}:{port}: {exc.strerror or exc}. "
            "Check that the address belongs to this host and that the port is free.",
        ) from exc
    sock.setblocking(False)
    return sock


class _BodyTooLarge(Exception):
    """A request body exceeded the listener's limit."""


class _RequestLimits:
    """Bound each request's body size and handling time before the application sees it.

    The body is read fully, within the limit, before the application runs, so
    the application receives a complete request or none. A GET opens the
    long-lived server-to-client stream of the MCP transport and is not bounded
    by the deadline.
    """

    def __init__(self, app: ASGIApp, *, max_body_bytes: int, timeout_seconds: float) -> None:
        if max_body_bytes < 1:
            raise ValueError("Agent listener body limit must be at least 1 byte.")
        if timeout_seconds <= 0:
            raise ValueError("Agent listener request timeout must be positive.")
        self._app: ASGIApp = app
        self._max_body_bytes: int = max_body_bytes
        self._timeout_seconds: float = timeout_seconds

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Enforce the limits on HTTP requests; pass every other scope through unchanged."""
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        response_started = False

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        deadline = None if scope["method"] == "GET" else self._timeout_seconds
        try:
            async with asyncio.timeout(deadline):
                replay = await self._buffer_body(scope, receive)
                if replay is not None:
                    await self._app(scope, replay, tracking_send)
        except _BodyTooLarge:
            if not response_started:
                await _reject(scope, receive, send, 413, f"Request body exceeds {self._max_body_bytes} bytes.")
        except TimeoutError:
            if response_started:
                raise
            detail = f"Request did not complete within {self._timeout_seconds:g} seconds."
            await _reject(scope, receive, send, 408, detail)

    async def _buffer_body(self, scope: Scope, receive: Receive) -> Receive | None:
        """Read the request body within the limit and return a receive that replays it.

        Returns ``None`` when the client disconnects before the body is complete.
        """
        declared = Headers(scope=scope).get("content-length")
        if declared is not None and declared.isdecimal() and int(declared) > self._max_body_bytes:
            raise _BodyTooLarge
        chunks: list[bytes] = []
        total = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":
                return None
            chunk = bytes(message.get("body", b""))
            total += len(chunk)
            if total > self._max_body_bytes:
                raise _BodyTooLarge
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        body = b"".join(chunks)
        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        return replay


async def _reject(scope: Scope, receive: Receive, send: Send, status_code: int, detail: str) -> None:
    """Answer a request that the listener refuses before the application handles it."""
    response = JSONResponse({"detail": detail}, status_code=status_code)
    await response(scope, receive, send)


def build_agent_listener_app(
    judge: FastMCP,
    subagents: SubagentService,
    *,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> ASGIApp:
    """Serve the judge tools at ``/mcp-judge/`` behind the per-run credential gate, and nothing else.

    The judge sub-application is built by the same function the API uses, so it
    applies the same gate. It is a separate instance because each lifespan run
    replaces the transport's session manager, so one instance cannot serve two
    listeners.
    """
    judge_app = build_judge_http_app(judge, subagents)

    async def redirect_judge_root(request: Request) -> RedirectResponse:
        """Redirect the judge root to its mounted transport, as the API does."""
        return RedirectResponse(f"{request.url.path}/", status_code=307)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        """Run the judge transport for the life of the listener."""
        async with judge_app.lifespan(app):
            yield

    app = Starlette(
        routes=[
            Route(
                JUDGE_MCP_PATH,
                redirect_judge_root,
                methods=["GET", "POST", "DELETE"],
                include_in_schema=False,
            ),
            Mount(JUDGE_MCP_PATH, app=judge_app, name="mcp-judge"),
        ],
        lifespan=lifespan,
    )
    return _RequestLimits(app, max_body_bytes=max_body_bytes, timeout_seconds=request_timeout_seconds)
