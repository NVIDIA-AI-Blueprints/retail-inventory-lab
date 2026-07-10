"""Tests for DeepAgents manager construction."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from inventory_lab_agent import agent
from inventory_lab_agent.middleware import ToolRateLimitMiddleware


def test_build_agent_async_wires_deep_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """build_agent_async passes the configured model and checkpointer to DeepAgents."""
    model = object()
    backend = object()
    checkpointer = object()
    graph = object()
    captured: dict[str, object] = {}
    captured_backend: dict[str, object] = {}

    async def fake_build_checkpointer() -> object:
        return checkpointer

    def fake_create_deep_agent(**kwargs: object) -> object:
        captured.update(kwargs)
        return graph

    def fake_build_backend(root_dir: object) -> object:
        captured_backend["root_dir"] = root_dir
        return backend

    monkeypatch.setattr(agent, "_build_model", lambda: model)
    monkeypatch.setattr(agent, "_build_backend", fake_build_backend)
    monkeypatch.setattr(agent, "build_checkpointer", fake_build_checkpointer)
    monkeypatch.setattr(agent, "create_deep_agent", fake_create_deep_agent)

    result = asyncio.run(agent.build_agent_async(cwd="/"))

    assert result is graph
    assert captured["model"] is model
    assert captured["backend"] is backend
    assert captured["checkpointer"] is checkpointer
    assert captured["tools"] == []
    assert len(captured["middleware"]) == 1
    assert isinstance(captured["middleware"][0], ToolRateLimitMiddleware)
    assert captured["subagents"] == []
    assert captured["name"] == "lab_manager"
    assert "policy discovery manager" in captured["system_prompt"]
    assert captured_backend["root_dir"] != Path("/")


def test_build_agent_graph_uses_requested_workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """build_agent_graph roots the backend in the requested workspace."""
    model = object()
    backend = object()
    checkpointer = object()
    graph = object()
    captured_backend: dict[str, object] = {}

    def fake_build_backend(root_dir: object) -> object:
        captured_backend["root_dir"] = root_dir
        return backend

    monkeypatch.setattr(agent, "_build_model", lambda: model)
    monkeypatch.setattr(agent, "_build_backend", fake_build_backend)
    monkeypatch.setattr(agent, "create_deep_agent", lambda **_: graph)

    assert agent.build_agent_graph(checkpointer, cwd=tmp_path) is graph
    assert captured_backend["root_dir"] == tmp_path.resolve()


def test_build_backend_passes_agent_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """_build_backend passes the configured agent root to shell commands."""
    captured: dict[str, object] = {}
    backend = object()

    def fake_local_shell_backend(**kwargs: object) -> object:
        captured.update(kwargs)
        return backend

    monkeypatch.setattr(agent, "LocalShellBackend", fake_local_shell_backend)

    assert agent._build_backend(tmp_path) is backend
    assert captured["root_dir"] == tmp_path
    assert captured["virtual_mode"] is False
    assert captured["inherit_env"] is True
    assert captured["env"] == {agent.AGENT_ROOT_ENV_VAR: str(agent.AGENT_ROOT)}


def test_build_agent_wraps_async_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    """build_agent runs the async builder from synchronous callers."""
    graph = object()

    async def fake_build_agent_async() -> object:
        return graph

    monkeypatch.setattr(agent, "build_agent_async", fake_build_agent_async)

    assert agent.build_agent() is graph
