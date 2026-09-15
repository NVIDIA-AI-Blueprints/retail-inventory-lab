"""Tests for core application runtime helpers."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from inventory_lab_assistant import core
from inventory_lab_assistant.utilities.eventbus import AssistantEvent, EventBus


class _FakeSubagentService:
    """Fake subagent service with startup tracking."""

    service_name = "subagents"

    def __init__(self) -> None:
        self.started = False
        self.closed = False

    async def start(self) -> None:
        """Record service startup."""
        self.started = True

    async def close(self) -> None:
        """Accept application cleanup."""
        self.closed = True


class _FakeExperimentService(_FakeSubagentService):
    """Fake experiment service with startup tracking."""

    service_name = "experiments"


class _FakeAPIService(_FakeSubagentService):
    """Fake API service with startup tracking."""

    service_name = "api"


class _SubagentsStop(AssistantEvent):
    """Fake subagent service stop event."""

    topic = "subagents.stop"


class _ExperimentsStop(AssistantEvent):
    """Fake experiment service stop event."""

    topic = "experiments.stop"


class _APIStop(AssistantEvent):
    """Fake API service stop event."""

    topic = "api.stop"


class _FakeCheckpointer:
    """Fake checkpointer with shutdown tracking."""

    def __init__(self) -> None:
        self.conn = _FakeConnection()


class _FakeConnection:
    """Fake checkpointer connection with shutdown tracking."""

    def __init__(self) -> None:
        self.closed = False

    async def close(self) -> None:
        """Record connection shutdown."""
        self.closed = True


def test_application_bootstrap_constructs_runtime_without_starting_services(monkeypatch) -> None:
    """Application.bootstrap constructs runtime resources without starting services."""
    checkpointer = object()
    subagent_service = _FakeSubagentService()
    experiment_service = _FakeExperimentService()
    api_service = _FakeAPIService()
    captured: dict[str, object] = {}

    def fake_subagents_from_config(config: object, *, event_bus: EventBus) -> _FakeSubagentService:
        captured["config"] = config
        captured["event_bus"] = event_bus
        return subagent_service

    def fake_experiments_from_config(
        config: object,
        *,
        subagents: _FakeSubagentService,
        event_bus: EventBus,
    ) -> _FakeExperimentService:
        captured["experiments_config"] = config
        captured["experiments_subagents"] = subagents
        captured["experiments_event_bus"] = event_bus
        return experiment_service

    async def fake_build_checkpointer() -> object:
        return checkpointer

    def fake_api_from_config(
        config: object,
        *,
        experiments: _FakeExperimentService,
        event_bus: EventBus,
    ) -> _FakeAPIService:
        captured["api_config"] = config
        captured["api_experiments"] = experiments
        captured["api_event_bus"] = event_bus
        return api_service

    monkeypatch.setattr(core.SubagentService, "from_config", staticmethod(fake_subagents_from_config))
    monkeypatch.setattr(core.ExperimentService, "from_config", staticmethod(fake_experiments_from_config))
    monkeypatch.setattr(core.APIService, "from_config", staticmethod(fake_api_from_config))
    monkeypatch.setattr(core, "build_checkpointer", fake_build_checkpointer)

    runtime_config = core.config.get_config().model_copy(deep=True)
    runtime_config.experiments = core.config.ExperimentConfig.model_validate({
        "metric_catalog": {"metrics": [{"key": "reward", "label": "Reward", "format": "number",
                                       "direction": "maximize", "display_order": 0, "leaderboard_priority": 1}]}
    })
    monkeypatch.setattr(core.config, "get_config", lambda: runtime_config)

    application = asyncio.run(core.Application.bootstrap())

    assert application.subagent_service is subagent_service
    assert application.experiment_service is experiment_service
    assert application.api_service is api_service
    assert application.checkpointer is checkpointer
    assert captured["config"] is core.config.get_config().subagents
    assert captured["event_bus"] is application.event_bus
    assert captured["experiments_config"] is runtime_config.experiments
    assert captured["experiments_subagents"] is subagent_service
    assert captured["experiments_event_bus"] is application.event_bus
    assert captured["api_config"] is core.config.get_config().api
    assert captured["api_experiments"] is experiment_service
    assert captured["api_event_bus"] is application.event_bus
    assert subagent_service.started is False
    assert experiment_service.started is False
    assert api_service.started is False


def test_application_start_starts_subagent_service() -> None:
    """Application.start starts services in the current event loop."""
    subagent_service = _FakeSubagentService()
    experiment_service = _FakeExperimentService()
    api_service = _FakeAPIService()
    application = core.Application(
        event_bus=EventBus(),
        checkpointer=object(),  # type: ignore[arg-type]
        subagent_service=subagent_service,  # type: ignore[arg-type]
        experiment_service=experiment_service,  # type: ignore[arg-type]
        api_service=api_service,  # type: ignore[arg-type]
    )

    asyncio.run(application.start())

    assert subagent_service.started is True
    assert experiment_service.started is True
    assert api_service.started is True


def test_application_close_publishes_shutdown_event() -> None:
    """Application.close shuts down event subscribers through core.shutdown."""
    subagent_service = _FakeSubagentService()
    experiment_service = _FakeExperimentService()
    api_service = _FakeAPIService()
    checkpointer = _FakeCheckpointer()
    application = core.Application(
        event_bus=EventBus(),
        checkpointer=checkpointer,  # type: ignore[arg-type]
        subagent_service=subagent_service,  # type: ignore[arg-type]
        experiment_service=experiment_service,  # type: ignore[arg-type]
        api_service=api_service,  # type: ignore[arg-type]
    )

    async def close_subagents(event: AssistantEvent) -> None:
        await subagent_service.close()
        _SubagentsStop().publish(application.event_bus)

    async def close_experiments(event: AssistantEvent) -> None:
        await experiment_service.close()
        _ExperimentsStop().publish(application.event_bus)

    async def close_api(event: AssistantEvent) -> None:
        await api_service.close()
        _APIStop().publish(application.event_bus)

    application.event_bus.listen("core.shutdown", close_subagents)
    application.event_bus.listen("core.shutdown", close_experiments)
    application.event_bus.listen("core.shutdown", close_api)

    asyncio.run(application.close())

    assert subagent_service.closed is True
    assert experiment_service.closed is True
    assert api_service.closed is True
    assert checkpointer.conn.closed is True


def test_application_close_times_out_and_closes_checkpointer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Application shutdown cannot wait forever for missing stop events."""
    checkpointer = _FakeCheckpointer()
    application = core.Application(
        event_bus=EventBus(),
        checkpointer=checkpointer,  # type: ignore[arg-type]
        subagent_service=_FakeSubagentService(),  # type: ignore[arg-type]
        experiment_service=_FakeExperimentService(),  # type: ignore[arg-type]
        api_service=_FakeAPIService(),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(core, "_SHUTDOWN_TIMEOUT_SECONDS", 0.01)

    with pytest.raises(TimeoutError, match="Application shutdown exceeded"):
        asyncio.run(application.close())

    assert checkpointer.conn.closed is True


def test_application_exec_starts_services_builds_graph_and_runs_prompt(monkeypatch, tmp_path: Path) -> None:
    """Application.exec builds a graph for the cwd and runs one prompt."""
    checkpointer = object()
    graph = object()
    subagent_service = _FakeSubagentService()
    experiment_service = _FakeExperimentService()
    api_service = _FakeAPIService()
    captured: dict[str, object] = {}

    def fake_build_agent_graph(
        checkpointer_arg: object,
        *,
        cwd: str,
        subagent_service: object,
        experiment_service: object,
        api_config: object,
    ) -> object:
        captured["checkpointer"] = checkpointer_arg
        captured["cwd"] = cwd
        captured["subagent_service"] = subagent_service
        captured["experiment_service"] = experiment_service
        captured["api_config"] = api_config
        return graph

    async def fake_execute_prompt(graph_arg: object, prompt: str, thread_id: str | None = None) -> str:
        captured["graph"] = graph_arg
        captured["prompt"] = prompt
        captured["thread_id"] = thread_id
        return "final response"

    monkeypatch.setattr(core, "build_agent_graph", fake_build_agent_graph)
    monkeypatch.setattr(core, "execute_prompt", fake_execute_prompt)

    application = core.Application(
        event_bus=EventBus(),
        checkpointer=checkpointer,  # type: ignore[arg-type]
        subagent_service=subagent_service,  # type: ignore[arg-type]
        experiment_service=experiment_service,  # type: ignore[arg-type]
        api_service=api_service,  # type: ignore[arg-type]
    )

    response = asyncio.run(application.exec("hello", thread_id="thread-1", cwd=tmp_path))

    assert response == "final response"
    assert subagent_service.started is True
    assert experiment_service.started is True
    assert captured == {
        "checkpointer": checkpointer,
        "cwd": str(tmp_path),
        "subagent_service": subagent_service,
        "experiment_service": experiment_service,
        "api_config": core.config.get_config().api,
        "graph": graph,
        "prompt": "hello",
        "thread_id": "thread-1",
    }
