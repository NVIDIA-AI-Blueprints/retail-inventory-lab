"""Tests for DeepAgents manager construction."""

from __future__ import annotations

import asyncio

import pytest

from inventory_lab_agent import agent


def test_build_agent_async_wires_deep_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """build_agent_async passes the configured model and checkpointer to DeepAgents."""
    model = object()
    checkpointer = object()
    graph = object()
    captured: dict[str, object] = {}

    async def fake_build_checkpointer() -> object:
        return checkpointer

    def fake_create_deep_agent(**kwargs: object) -> object:
        captured.update(kwargs)
        return graph

    monkeypatch.setattr(agent, "_build_model", lambda: model)
    monkeypatch.setattr(agent, "build_checkpointer", fake_build_checkpointer)
    monkeypatch.setattr(agent, "create_deep_agent", fake_create_deep_agent)

    result = asyncio.run(agent.build_agent_async())

    assert result is graph
    assert captured["model"] is model
    assert captured["checkpointer"] is checkpointer
    assert captured["tools"] == []
    assert captured["subagents"] == []
    assert captured["name"] == "lab_manager"
    assert "policy discovery manager" in captured["system_prompt"]


def test_build_agent_wraps_async_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    """build_agent runs the async builder from synchronous callers."""
    graph = object()

    async def fake_build_agent_async() -> object:
        return graph

    monkeypatch.setattr(agent, "build_agent_async", fake_build_agent_async)

    assert agent.build_agent() is graph
