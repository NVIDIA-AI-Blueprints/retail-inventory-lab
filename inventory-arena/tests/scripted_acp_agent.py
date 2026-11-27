# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A scripted ACP agent for tests: fixed replies over stdio, with no model and no network.

It answers initialize, session creation, mode and model configuration, prompt,
cancel and delete. Environment variables shape it: ``SCRIPT_RECORD`` names a file
that receives one JSON line per request the tests inspect, and ``SCRIPT_PROMPT=hang``
makes a prompt wait until the process is stopped, ignoring cancellation.
``SCRIPT_STATE_DIR`` names a directory where each created session leaves a file,
so a later process can load it; a load without that file, or with
``SCRIPT_LOAD=fail``, is refused as an unknown session.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from pathlib import Path
from typing import Any

from acp import PROTOCOL_VERSION, run_agent
from acp.exceptions import RequestError
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    DeleteSessionResponse,
    InitializeResponse,
    LoadSessionResponse,
    McpCapabilities,
    NewSessionResponse,
    PromptResponse,
    SetSessionConfigOptionResponse,
    SetSessionModeResponse,
    TextContentBlock,
)

SCRIPTED_REPLY = "scripted reply"


def _session_path(session_id: str) -> Path | None:
    """Return the file that persists a session, or None when no state directory is configured."""
    state = os.environ.get("SCRIPT_STATE_DIR")
    return Path(state) / "sessions" / session_id if state else None


class ScriptedAgent:
    """Implements the agent side of the ACP methods that Arena's backend calls."""

    def __init__(self) -> None:
        self._conn: Any = None
        self._sessions = 0

    def on_connect(self, conn: Any) -> None:
        """Keep the connection so the agent can send session updates."""
        self._conn = conn

    def _record(self, **entry: object) -> None:
        path = os.environ.get("SCRIPT_RECORD")
        if path:
            with open(path, "a", encoding="utf-8") as file:
                _ = file.write(json.dumps(entry, sort_keys=True) + "\n")

    async def initialize(self, protocol_version: int, **kwargs: Any) -> InitializeResponse:
        """Advertise HTTP MCP servers, which Arena injects, and session loading."""
        capabilities = AgentCapabilities(mcp_capabilities=McpCapabilities(http=True), load_session=True)
        return InitializeResponse(protocol_version=PROTOCOL_VERSION, agent_capabilities=capabilities)

    async def new_session(self, cwd: str, mcp_servers: Any = None, **kwargs: Any) -> NewSessionResponse:
        """Create a numbered session and record its working directory and MCP servers."""
        self._sessions += 1
        session_id = f"scripted-{uuid.uuid4().hex[:12]}"
        servers = [server.model_dump(mode="json") for server in mcp_servers or []]
        self._record(event="new_session", session=session_id, cwd=cwd, mcp_servers=servers)
        path = _session_path(session_id)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            _ = path.write_text("", encoding="utf-8")
        return NewSessionResponse(session_id=session_id)

    async def load_session(
        self, cwd: str, session_id: str, mcp_servers: Any = None, **kwargs: Any,
    ) -> LoadSessionResponse:
        """Load a session that an earlier process persisted, unless the test forces a load failure."""
        self._record(event="load_session", session=session_id, cwd=cwd)
        path = _session_path(session_id)
        if os.environ.get("SCRIPT_LOAD") == "fail" or path is None or not path.exists():
            raise RequestError.invalid_request({"reason": "unknown session"})
        return LoadSessionResponse()

    async def set_session_mode(self, session_id: str, mode_id: str, **kwargs: Any) -> SetSessionModeResponse:
        """Accept the mode and record it."""
        self._record(event="set_session_mode", session=session_id, mode=mode_id)
        return SetSessionModeResponse()

    async def set_config_option(self, config_id: str, session_id: str, value: Any, **kwargs: Any) -> object:
        """Accept a configuration option."""
        self._record(event="set_config_option", session=session_id, config_id=config_id, value=value)
        return SetSessionConfigOptionResponse(config_options=[])

    async def prompt(self, prompt: list[Any], session_id: str, **kwargs: Any) -> PromptResponse:
        """Reply with fixed text and end the turn, or hang when the test asks for it."""
        text = "".join(getattr(block, "text", "") for block in prompt)
        self._record(event="prompt", session=session_id, text=text)
        if os.environ.get("SCRIPT_PROMPT") == "hang":
            await asyncio.Event().wait()
        await self._conn.session_update(
            session_id=session_id,
            update=AgentMessageChunk(
                session_update="agent_message_chunk",
                content=TextContentBlock(type="text", text=SCRIPTED_REPLY),
            ),
        )
        return PromptResponse(stop_reason="end_turn")

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        """Record the cancellation; the prompt keeps its own outcome."""
        self._record(event="cancel", session=session_id)

    async def delete_session(self, session_id: str, **kwargs: Any) -> DeleteSessionResponse:
        """Record the session deletion."""
        self._record(event="delete_session", session=session_id)
        return DeleteSessionResponse()


async def main() -> None:
    """Serve the scripted agent over this process's stdio."""
    await run_agent(ScriptedAgent())


if __name__ == "__main__":
    asyncio.run(main())
