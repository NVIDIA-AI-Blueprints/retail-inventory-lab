#!/usr/bin/env python
"""Standalone diagnostic ACP server for inspecting client launch context."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from acp import Client, run_agent, update_agent_message_text
from acp.schema import (
    AgentCapabilities,
    CloseSessionResponse,
    ForkSessionResponse,
    HttpMcpServer,
    Implementation,
    InitializeResponse,
    ListSessionsResponse,
    LoadSessionResponse,
    McpServerStdio,
    NewSessionResponse,
    PromptResponse,
    ResumeSessionResponse,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionInfo,
    SessionListCapabilities,
    SessionResumeCapabilities,
    SseMcpServer,
)

DIAGNOSTIC_LOG_ENV_VAR = "AGENT_ACP_DIAGNOSTIC_LOG"
DIAGNOSTIC_LOG_DEFAULT = Path("/tmp/inventory-lab-assistant-acp-diagnostic.log")


@runtime_checkable
class _ModelDump(Protocol):
    """Protocol for Pydantic-like models that can serialize themselves."""

    def model_dump(self, *, mode: Literal["json"], by_alias: bool) -> object:
        """Return a JSON-compatible model representation."""


class DiagnosticACPServer:
    """Minimal ACP server that logs client context and echoes prompts."""

    def __init__(self, log_path: Path) -> None:
        self._log_path = log_path
        self._client: Client | None = None
        self._session_cwds: dict[str, str] = {}
        self._log("server_start", log_path=str(log_path), process=_process_context())

    def on_connect(self, conn: Client) -> None:
        """Record the ACP client connection."""
        self._client = conn
        self._log("connect", process=_process_context())

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: object | None = None,
        client_info: Implementation | None = None,
        **kwargs: object,
    ) -> InitializeResponse:
        """Initialize the diagnostic ACP session."""
        self._log(
            "initialize",
            protocol_version=protocol_version,
            client_capabilities=_jsonable(client_capabilities),
            client_info=_jsonable(client_info),
            kwargs=_jsonable(kwargs),
            process=_process_context(),
        )
        return InitializeResponse(
            protocol_version=protocol_version,
            agent_capabilities=AgentCapabilities(
                load_session=True,
                session_capabilities=SessionCapabilities(
                    close=SessionCloseCapabilities(),
                    list=SessionListCapabilities(),
                    resume=SessionResumeCapabilities(),
                ),
            ),
            agent_info=Implementation(
                name="inventory-lab-assistant-diagnostic",
                title="Inventory Lab Diagnostic",
                version="0.1.0",
            ),
        )

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[HttpMcpServer | SseMcpServer | McpServerStdio] | None = None,
        **kwargs: object,
    ) -> NewSessionResponse:
        """Create a diagnostic session."""
        session_id = f"diagnostic-{uuid.uuid4()}"
        self._session_cwds[session_id] = cwd
        self._log(
            "new_session",
            session_id=session_id,
            cwd=cwd,
            additional_directories=additional_directories,
            mcp_servers=_jsonable(mcp_servers),
            kwargs=_jsonable(kwargs),
            process=_process_context(),
        )
        return NewSessionResponse(session_id=session_id)

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: list[HttpMcpServer | SseMcpServer | McpServerStdio] | None = None,
        additional_directories: list[str] | None = None,
        **kwargs: object,
    ) -> LoadSessionResponse:
        """Load a diagnostic session."""
        self._session_cwds[session_id] = cwd
        self._log(
            "load_session",
            session_id=session_id,
            cwd=cwd,
            additional_directories=additional_directories,
            mcp_servers=_jsonable(mcp_servers),
            kwargs=_jsonable(kwargs),
            process=_process_context(),
        )
        return LoadSessionResponse()

    async def resume_session(
        self,
        session_id: str,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[HttpMcpServer | SseMcpServer | McpServerStdio] | None = None,
        **kwargs: object,
    ) -> ResumeSessionResponse:
        """Resume a diagnostic session."""
        self._session_cwds[session_id] = cwd
        self._log(
            "resume_session",
            session_id=session_id,
            cwd=cwd,
            additional_directories=additional_directories,
            mcp_servers=_jsonable(mcp_servers),
            kwargs=_jsonable(kwargs),
            process=_process_context(),
        )
        return ResumeSessionResponse()

    async def fork_session(
        self,
        session_id: str,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[HttpMcpServer | SseMcpServer | McpServerStdio] | None = None,
        **kwargs: object,
    ) -> ForkSessionResponse:
        """Fork a diagnostic session."""
        forked_session_id = f"diagnostic-{uuid.uuid4()}"
        self._session_cwds[forked_session_id] = cwd
        self._log(
            "fork_session",
            session_id=session_id,
            forked_session_id=forked_session_id,
            cwd=cwd,
            additional_directories=additional_directories,
            mcp_servers=_jsonable(mcp_servers),
            kwargs=_jsonable(kwargs),
            process=_process_context(),
        )
        return ForkSessionResponse(session_id=forked_session_id)

    async def list_sessions(
        self,
        cwd: str | None = None,
        cursor: str | None = None,
        **kwargs: object,
    ) -> ListSessionsResponse:
        """List no diagnostic sessions."""
        self._log("list_sessions", cwd=cwd, cursor=cursor, kwargs=_jsonable(kwargs), process=_process_context())
        session_cwd = cwd or str(Path.cwd())
        return ListSessionsResponse(
            sessions=[
                SessionInfo(
                    session_id="diagnostic-session",
                    cwd=session_cwd,
                    title="Diagnostic ACP Session",
                )
            ]
        )

    async def prompt(self, session_id: str, prompt: list[object], **kwargs: object) -> PromptResponse:
        """Echo the prompt text and log diagnostic context."""
        prompt_text = _prompt_text(prompt)
        cwd = self._session_cwds.get(session_id)
        terminal_probe = await self._run_terminal_probe(session_id, cwd)
        self._log(
            "prompt",
            session_id=session_id,
            cwd=cwd,
            prompt_text=prompt_text,
            prompt=_jsonable(prompt),
            terminal_probe=terminal_probe,
            kwargs=_jsonable(kwargs),
            process=_process_context(),
        )
        if self._client is not None:
            terminal_output = terminal_probe.get("output")
            terminal_pwd = terminal_output.strip() if isinstance(terminal_output, str) else ""
            message = (
                "Diagnostic ACP echo\n\n"
                f"session_id: {session_id}\n"
                f"cwd: {cwd}\n"
                f"process_cwd: {Path.cwd()}\n\n"
                f"terminal_pwd: {terminal_pwd}\n"
                f"terminal_exit_code: {terminal_probe.get('exit_code')}\n\n"
                f"{prompt_text}"
            )
            await self._client.session_update(
                session_id=session_id,
                update=update_agent_message_text(message),
            )
        return PromptResponse(stop_reason="end_turn")

    async def close_session(self, session_id: str, **kwargs: object) -> CloseSessionResponse:
        """Close a diagnostic session."""
        self._session_cwds.pop(session_id, None)
        self._log("close_session", session_id=session_id, kwargs=_jsonable(kwargs), process=_process_context())
        return CloseSessionResponse()

    async def cancel(self, session_id: str, **kwargs: object) -> None:
        """Log cancellation."""
        self._log("cancel", session_id=session_id, kwargs=_jsonable(kwargs), process=_process_context())

    async def ext_method(self, method: str, params: dict[str, object]) -> dict[str, object]:
        """Log and acknowledge an extension method."""
        self._log("ext_method", method=method, params=_jsonable(params), process=_process_context())
        return {"ok": True, "method": method}

    async def ext_notification(self, method: str, params: dict[str, object]) -> None:
        """Log an extension notification."""
        self._log("ext_notification", method=method, params=_jsonable(params), process=_process_context())

    async def _run_terminal_probe(self, session_id: str, cwd: str | None) -> dict[str, object]:
        """Ask the ACP client to run `pwd` in a terminal."""
        if self._client is None:
            return {"error": "client is not connected"}
        try:
            terminal = await self._client.create_terminal(
                session_id=session_id,
                command="pwd",
                cwd=cwd,
                output_byte_limit=4096,
            )
            exit_status = await self._client.wait_for_terminal_exit(
                session_id=session_id,
                terminal_id=terminal.terminal_id,
            )
            output = await self._client.terminal_output(session_id=session_id, terminal_id=terminal.terminal_id)
            await self._client.release_terminal(session_id=session_id, terminal_id=terminal.terminal_id)
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

        return {
            "terminal_id": terminal.terminal_id,
            "output": output.output,
            "truncated": output.truncated,
            "exit_code": exit_status.exit_code,
            "signal": exit_status.signal,
        }

    def _log(self, event: str, **fields: object) -> None:
        """Append one diagnostic JSON event."""
        self._log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        record = {"ts": datetime.now(UTC).isoformat(), "event": event, **fields}
        with self._log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, sort_keys=True, default=str) + "\n")


async def serve_diagnostic_acp() -> None:
    """Run the diagnostic ACP server."""
    log_path = _diagnostic_log_path()
    print(f"inventory-lab-assistant diagnostic ACP log: {log_path}", file=sys.stderr)
    await run_agent(DiagnosticACPServer(log_path=log_path))  # type: ignore[arg-type]


def _diagnostic_log_path() -> Path:
    """Return the configured diagnostic log path."""
    configured_path = os.environ.get(DIAGNOSTIC_LOG_ENV_VAR)
    if configured_path:
        return Path(configured_path).expanduser()
    return DIAGNOSTIC_LOG_DEFAULT


def _prompt_text(prompt: list[object]) -> str:
    """Extract readable text from ACP content blocks."""
    texts = []
    for block in prompt:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            texts.append(text)
    return "\n".join(texts)


def _process_context() -> dict[str, object]:
    """Return process context useful for ACP launch diagnostics."""
    interesting_env = {
        key: os.environ.get(key)
        for key in [
            "PWD",
            "AGENT_WORKSPACE",
            "VSCODE_CWD",
            "WORKSPACE_FOLDER",
            "CODE_WORKSPACE",
            "TERM_PROGRAM",
            "SHELL",
            "PATH",
        ]
    }
    return {
        "cwd": str(Path.cwd()),
        "argv": list(sys.argv),
        "pid": os.getpid(),
        "env": interesting_env,
    }


def _jsonable(value: object) -> object:
    """Convert pydantic models and containers into JSON-serializable values."""
    if isinstance(value, _ModelDump):
        return value.model_dump(mode="json", by_alias=True)
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


if __name__ == "__main__":
    asyncio.run(serve_diagnostic_acp())
