# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Inventory Agent application runtime."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from inventory_arena import core
from inventory_arena.services.eventbus import AssistantEvent, EventBus


class _FakeService:
    """Fake service that records lifecycle calls in one shared log."""

    def __init__(self, service_name: str, calls: list[str]) -> None:
        self.service_name = service_name
        self.calls = calls

    async def start(self) -> None:
        self.calls.append(f"{self.service_name}.start")

    async def close(self) -> None:
        self.calls.append(f"{self.service_name}.close")

    async def wait_until_stopped(self) -> None:
        self.calls.append(f"{self.service_name}.wait")

    def start_progression(self) -> None:
        self.calls.append("progression.start")

    def stop_progression(self) -> None:
        self.calls.append("progression.stop")

    def scan(self) -> None:
        self.calls.append("progression.scan")


def _application(calls: list[str]) -> core.Application:
    """Build an application with fake services that acknowledge shutdown."""
    application = core.Application(
        event_bus=EventBus(),
        subagent_service=_FakeService("subagents", calls),  # type: ignore[arg-type]
        experiment_service=_FakeService("experiments", calls),  # type: ignore[arg-type]
        api_service=_FakeService("api", calls),  # type: ignore[arg-type]
        sandbox_service=_FakeService("sandboxes", calls),  # type: ignore[arg-type]
    )

    async def close_service(_event: AssistantEvent, service: _FakeService) -> None:
        await service.close()
        application.event_bus.publish(f"{service.service_name}.stop")

    for service in (application.subagent_service, application.experiment_service, application.api_service):
        application.event_bus.listen(
            "core.shutdown",
            lambda event, selected=service: close_service(event, selected),  # type: ignore[arg-type,misc]
        )
    return application


class _FakeSandboxes(_FakeService):
    """Fake sandbox service with a judge URL and executors."""

    def __init__(self, calls: list[str], judge_url: str | None) -> None:
        super().__init__("sandboxes", calls)
        self.judge_url = judge_url
        self.executor_map = {"developer": object()}
        if judge_url is not None:
            self.executor_map["judge"] = object()

    def mcp_url(self, endpoint: str) -> str | None:
        return self.judge_url if endpoint == "judge" else None

    def executors(self) -> dict[str, object]:
        return self.executor_map

    async def ensure_ready(self, subagent_name: str) -> None:
        self.calls.append(f"{subagent_name}.check")


def _bootstrap_fakes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, calls: list[str], judge_url: str | None = None,
) -> tuple[_FakeSandboxes, dict[str, object]]:
    """Replace every service constructor with a fake that records what bootstrap passes it."""
    (tmp_path / ".arena").mkdir()
    monkeypatch.setattr(core.config, "REPO_ROOT", tmp_path)
    captured: dict[str, object] = {}
    services = {name: _FakeService(name, calls) for name in ("subagents", "experiments", "api")}
    sandboxes = _FakeSandboxes(calls, judge_url)

    def fake_sandboxes(config: object, **kwargs: object) -> _FakeSandboxes:
        captured["sandboxes"] = kwargs
        return sandboxes

    def fake_subagents(
        config: object, *, event_bus: EventBus, arena_mcp_urls: dict[str | tuple[str, str], str], executors: object,
        ensure_ready: Callable[[str], Awaitable[None]], session_root: Path,
    ) -> _FakeService:
        captured["subagents"] = (arena_mcp_urls, executors, ensure_ready)
        captured["session_root"] = session_root
        return services["subagents"]

    def fake_experiments(*, experiment_config: object, subagents: object, event_bus: EventBus) -> _FakeService:
        captured["experiment_subagents"] = subagents
        return services["experiments"]

    def fake_api(
        config: object, *, experiments: object, subagents: object, event_bus: EventBus, sandboxes: object,
    ) -> _FakeService:
        captured["api"] = (experiments, subagents, sandboxes)
        return services["api"]

    monkeypatch.setattr(core.SandboxService, "from_config", staticmethod(fake_sandboxes))
    monkeypatch.setattr(core.SubagentService, "from_config", staticmethod(fake_subagents))
    monkeypatch.setattr(core.ExperimentService, "from_config", staticmethod(fake_experiments))
    monkeypatch.setattr(core.APIService, "from_config", staticmethod(fake_api))
    return sandboxes, captured


@pytest.mark.parametrize("judge_url", [None, "http://host.openshell.internal:57341/mcp-judge/"])
def test_bootstrap_starts_the_sandboxes_first_and_wires_services(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, judge_url: str | None,
) -> None:
    """The sandboxes come up before the services are built, which bootstrap composes without starting.

    Subagents get the sandboxes' executors and readiness check, and a sandboxed judge gets its API URL.
    """
    calls: list[str] = []
    sandboxes, captured = _bootstrap_fakes(monkeypatch, tmp_path, calls, judge_url)

    application = asyncio.run(core.Application.bootstrap())

    api = core.config.get_config().api
    urls: dict[str | tuple[str, str], str] = {
        "judge": api.local_url("/mcp-judge/"), "manager": api.local_url("/mcp/"),
    }
    if judge_url is not None:
        urls["judge", "judge"] = judge_url
    assert captured["subagents"] == (
        urls,
        sandboxes.executor_map, sandboxes.ensure_ready,
    )
    prepared = captured["sandboxes"]
    assert isinstance(prepared, dict)
    # Develop writes and Judge reads with the judge endpoint; only the judge isolates its sessions.
    assert prepared["session_options"]["developer"].read_only is False
    assert prepared["session_options"]["judge"].arena_mcp == "judge" and prepared["session_options"]["judge"].isolated
    assistant = prepared["session_options"]["assistant"]
    assert assistant.read_only and not assistant.isolated and assistant.arena_mcp == "judge"
    # Both services use the project's own session root, beside its other Arena state.
    assert captured["session_root"] == prepared["session_root"] == prepared["state_dir"] / "sessions"
    assert prepared["project_root"] == tmp_path
    assert application.sandbox_service is sandboxes
    assert captured["experiment_subagents"] is application.subagent_service
    assert captured["api"] == (application.experiment_service, application.subagent_service, sandboxes)
    assert calls == ["sandboxes.start"]


@pytest.mark.parametrize("sandboxed", ["judge", "assistant"])
def test_bootstrap_routes_a_shared_endpoint_for_each_workers_execution_location(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sandboxed: str,
) -> None:
    """A host fallback uses loopback even when another worker reaches that endpoint through OpenShell."""
    sandbox_url = "http://host.openshell.internal:57341/mcp-judge/"
    sandboxes, captured = _bootstrap_fakes(monkeypatch, tmp_path, [], sandbox_url)
    sandboxes.executor_map = {sandboxed: object()}

    asyncio.run(core.Application.bootstrap())

    urls = captured["subagents"][0]
    assert urls["judge"] == core.config.get_config().api.local_url("/mcp-judge/")
    assert urls[sandboxed, "judge"] == sandbox_url
    other = "assistant" if sandboxed == "judge" else "judge"
    assert (other, "judge") not in urls


def test_bootstrap_removes_the_sandboxes_when_a_service_cannot_be_built(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A failure after the sandboxes came up deletes them before it propagates."""
    calls: list[str] = []
    _bootstrap_fakes(monkeypatch, tmp_path, calls)

    def failing(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("cannot build")

    monkeypatch.setattr(core.ExperimentService, "from_config", staticmethod(failing))
    with pytest.raises(RuntimeError, match="cannot build"):
        asyncio.run(core.Application.bootstrap())
    assert calls == ["sandboxes.start", "sandboxes.close"]


def test_start_enables_progression_after_the_api_serves() -> None:
    """Subagents, experiments, and the API start first; then ended runs are scanned."""
    calls: list[str] = []

    asyncio.run(_application(calls).start())

    assert calls == [
        "subagents.start", "experiments.start", "api.start", "progression.start", "progression.scan",
    ]


def test_start_failure_leaves_a_process_tagged_api_milestone(monkeypatch, caplog) -> None:
    """The composition root names the current phase before entering a service that can fail."""
    application = _application([])

    async def fail_api() -> None:
        raise RuntimeError("port already in use")

    monkeypatch.setattr(application.api_service, "start", fail_api)
    with (
        caplog.at_level(logging.INFO, logger="inventory_arena.core"),
        pytest.raises(RuntimeError, match="port already in use"),
    ):
        asyncio.run(application.start())

    assert [record.getMessage() for record in caplog.records] == [
        f"Startup [{os.getpid()}]: Starting subagent and experiment services",
        f"Startup [{os.getpid()}]: Starting API",
    ]


def test_bootstrap_reports_sandbox_preparation_before_it_waits(monkeypatch, tmp_path, caplog) -> None:
    """Image-download guidance is available even when sandbox startup raises."""
    sandboxes, _ = _bootstrap_fakes(monkeypatch, tmp_path, [])

    async def fail_sandboxes() -> None:
        raise RuntimeError("gateway unavailable")

    monkeypatch.setattr(sandboxes, "start", fail_sandboxes)
    with (
        caplog.at_level(logging.INFO, logger="inventory_arena.core"),
        pytest.raises(RuntimeError, match="gateway unavailable"),
    ):
        asyncio.run(core.Application.bootstrap())

    assert caplog.records[-1].getMessage() == (
        f"Startup [{os.getpid()}]: Preparing agent sandboxes (first startup may download an image)"
    )


def test_serve_runs_until_api_stops_and_closes() -> None:
    """Serving waits for the API and then stops progression before shutting services down."""
    calls: list[str] = []

    asyncio.run(_application(calls).serve())

    assert calls.index("api.wait") < calls.index("progression.stop")
    # The sandboxes go last, after every agent process has stopped.
    assert calls[calls.index("progression.stop") + 1:] == [
        "subagents.close", "experiments.close", "api.close", "sandboxes.close",
    ]


def test_close_timeout_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shutdown timeout surfaces a bounded lifecycle failure."""
    calls: list[str] = []
    application = core.Application(
        event_bus=EventBus(),
        subagent_service=_FakeService("subagents", calls),  # type: ignore[arg-type]
        experiment_service=_FakeService("experiments", calls),  # type: ignore[arg-type]
        api_service=_FakeService("api", calls),  # type: ignore[arg-type]
        sandbox_service=_FakeService("sandboxes", calls),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(core, "_SHUTDOWN_TIMEOUT_SECONDS", 0.01)

    with pytest.raises(TimeoutError, match="Shutdown exceeded"):
        asyncio.run(application.close())
    # The sandboxes are deleted even when the services did not stop in time.
    assert calls == ["progression.stop", "sandboxes.close"]
