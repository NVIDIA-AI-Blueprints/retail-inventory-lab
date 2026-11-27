# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A minimal ACP agent for tests: it advertises steering and finishes its turn once it is steered."""

from __future__ import annotations

import asyncio
import sys
from typing import Any
from uuid import uuid4

from acp import Agent, run_agent
from acp.schema import (
    AgentCapabilities,
    InitializeResponse,
    NewSessionResponse,
    PromptResponse,
)

ADVERTISE = "--no-steering" not in sys.argv


class SteerableAgent(Agent):
    """Holds each prompt open until a steering message arrives, then ends the turn."""

    def __init__(self) -> None:
        self.steered: dict[str, asyncio.Event] = {}
        self.running: set[str] = set()

    def on_connect(self, conn: Any) -> None:
        self.conn = conn

    async def initialize(self, protocol_version: int, **kwargs: Any) -> InitializeResponse:
        meta = {"steering": {"supported": True}} if ADVERTISE else None
        return InitializeResponse(
            protocol_version=protocol_version, agent_capabilities=AgentCapabilities(), field_meta=meta,
        )

    async def new_session(self, cwd: str, **kwargs: Any) -> NewSessionResponse:
        session_id = f"s-{uuid4()}"
        self.steered[session_id] = asyncio.Event()
        return NewSessionResponse(session_id=session_id)

    async def prompt(self, prompt: list[Any], session_id: str, **kwargs: Any) -> PromptResponse:
        self.running.add(session_id)
        try:
            await asyncio.wait_for(self.steered[session_id].wait(), 20)
        finally:
            self.running.discard(session_id)
        return PromptResponse(stop_reason="end_turn")

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method != "session/steering":
            raise ValueError(method)
        assert params["_meta"] == {"steering": {"idleBehavior": "promptRequired"}}
        session_id = params["sessionId"]
        if session_id not in self.running:
            return {"outcome": "promptRequired", "reason": "noRunningTurn"}
        self.steered[session_id].set()
        return {"outcome": "injected"}


if __name__ == "__main__":
    asyncio.run(run_agent(SteerableAgent()))
