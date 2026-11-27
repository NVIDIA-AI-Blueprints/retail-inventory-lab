# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A minimal ACP agent for tests: it advertises steering and finishes its turn once it is steered.

A prompt stays open until the agent has been steered once. The turn then ends, and its final message
repeats every text the agent was steered with, so a test can read them from the run's response. A
``session/cancel`` ends the running turn with the stop reason ``cancelled``. Options change what the
agent advertises and how it answers:

``--no-steering``
    Do not advertise ``_meta.steering.supported``.
``--finish-after N``
    End a turn after N steering messages instead of the first.
``--steer-outcome KIND``
    Answer every steering request with ``KIND`` instead of injecting its text. ``promptRequired``,
    ``failed``, ``startedNewTurn`` and ``surprise`` (an outcome nobody defined) are adapter outcomes;
    ``invalid`` is a JSON-RPC error, ``internal`` an unhandled exception, ``unknown-method`` a missing
    method, ``hang`` never answers, and ``crash-once`` kills the first process steered (it needs
    ``--log``) while the process that replaces it injects as usual.
``--log PATH``
    Append one JSON line per event to PATH: ``start``, ``session``, ``prompt``, ``steer``, ``cancel``
    and ``turn-end``. A ``prompt`` line is written once the turn is running and can be steered.
``--release-file PATH``
    End every turn normally once PATH exists.
``--http-mcp``
    Advertise HTTP MCP support, which isolated sessions need.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from acp import Agent, RequestError, run_agent
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    InitializeResponse,
    McpCapabilities,
    NewSessionResponse,
    PromptResponse,
    TextContentBlock,
)

_TURN_TIMEOUT_SECONDS = 20
_POLL_SECONDS = 0.02


@dataclass(slots=True)
class _Turn:
    """One running prompt, what it was steered with, and whether it should end."""

    steered: list[str] = field(default_factory=list)
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    cancelled: bool = False


class SteerableAgent(Agent):
    """Holds each prompt open until it is steered, released, or cancelled."""

    def __init__(self, options: argparse.Namespace) -> None:
        self.options = options
        self.turns: dict[str, _Turn] = {}

    def on_connect(self, conn: Any) -> None:
        self.conn = conn

    def log(self, event: str, **fields: Any) -> None:
        """Append one event as a single write, so a reader never sees half a line."""
        if self.options.log is None:
            return
        line = json.dumps({"event": event, **fields}) + "\n"
        descriptor = os.open(self.options.log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(descriptor, line.encode())
        finally:
            os.close(descriptor)

    async def initialize(self, protocol_version: int, **kwargs: Any) -> InitializeResponse:
        meta = None if self.options.no_steering else {"steering": {"supported": True}}
        capabilities = AgentCapabilities(mcp_capabilities=McpCapabilities(http=self.options.http_mcp))
        return InitializeResponse(protocol_version=protocol_version, agent_capabilities=capabilities, field_meta=meta)

    async def new_session(self, cwd: str, **kwargs: Any) -> NewSessionResponse:
        session_id = f"s-{uuid4()}"
        servers = [server.name for server in kwargs.get("mcp_servers") or []]
        self.log("session", session=session_id, cwd=cwd, mcp_servers=servers)
        return NewSessionResponse(session_id=session_id)

    async def prompt(self, prompt: list[Any], session_id: str, **kwargs: Any) -> PromptResponse:
        turn = self.turns[session_id] = _Turn()
        self.log("prompt", session=session_id, text="".join(getattr(block, "text", "") for block in prompt))
        ended = "interrupted"  # What the log says when the turn is cut short, for example by a cancelled request.
        try:
            await self._hold(turn)
            if turn.cancelled:
                ended = "cancelled"
                return PromptResponse(stop_reason="cancelled")
            report = ["The turn is finished.", *(f"Steered with: {text}" for text in turn.steered)]
            await self.conn.session_update(
                session_id, AgentMessageChunk(content=TextContentBlock(type="text", text="\n".join(report))),
            )
            ended = "end_turn"
            return PromptResponse(stop_reason="end_turn")
        finally:
            if self.turns.get(session_id) is turn:
                del self.turns[session_id]
            self.log("turn-end", session=session_id, stop_reason=ended)

    async def _hold(self, turn: _Turn) -> None:
        """Wait until the turn is finished or released; a test that forgets to end it fails here."""
        async with asyncio.timeout(_TURN_TIMEOUT_SECONDS):
            while not turn.finished.is_set():
                if self.options.release_file is not None and self.options.release_file.exists():
                    return
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(turn.finished.wait(), _POLL_SECONDS)

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        self.log("cancel", session=session_id)
        if (turn := self.turns.get(session_id)) is not None:
            turn.cancelled = True
            turn.finished.set()

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method != "session/steering":
            raise RequestError.method_not_found(f"_{method}")
        assert params["_meta"] == {"steering": {"idleBehavior": "promptRequired"}}
        session_id = params["sessionId"]
        text = "".join(block["text"] for block in params["prompt"] if block["type"] == "text")
        self.log("steer", session=session_id, text=text, meta=params["_meta"])
        outcome = self.options.steer_outcome
        if outcome == "crash-once":
            # The first agent process to be steered dies; the one that replaces it answers normally.
            marker = Path(f"{self.options.log}.crashed")
            if not marker.exists():
                marker.touch()
                os._exit(1)
            outcome = None
        if outcome == "hang":
            await asyncio.Event().wait()
        if outcome == "unknown-method":
            raise RequestError.method_not_found("_session/steering")
        if outcome == "invalid":
            raise RequestError.invalid_params({"reason": "The test agent rejects steering."})
        if outcome == "internal":
            raise RuntimeError("The test agent failed while steering.")
        if outcome is not None:
            return {"outcome": outcome}
        if (turn := self.turns.get(session_id)) is None:
            return {"outcome": "promptRequired", "reason": "noRunningTurn"}
        turn.steered.append(text)
        if len(turn.steered) >= self.options.finish_after:
            turn.finished.set()
        return {"outcome": "injected"}


def _options(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-steering", action="store_true")
    parser.add_argument("--finish-after", type=int, default=1)
    parser.add_argument("--steer-outcome")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--release-file", type=Path)
    parser.add_argument("--http-mcp", action="store_true")
    return parser.parse_args(argv)


async def _main(argv: list[str]) -> None:
    agent = SteerableAgent(_options(argv))
    agent.log("start", pid=os.getpid())
    await run_agent(agent)


if __name__ == "__main__":
    asyncio.run(_main(sys.argv[1:]))
