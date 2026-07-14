"""Tests for the Inventory Lab Assistant API service."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from starlette.requests import Request

from eventbus_test_utils import wait_for_callbacks
from inventory_lab_assistant.api.events import Stop
from inventory_lab_assistant.api.service import APIService
from inventory_lab_assistant.config import APIConfig
from inventory_lab_assistant.experiments.service import ExperimentService
from inventory_lab_assistant.utilities.eventbus import AssistantEvent, EventBus


class _FakeSubagentService:
    """Return no jobs for experiment activity queries."""

    def list_jobs(self, **_: object) -> list[object]:
        """Return an empty job list."""
        return []


class _TestEvent(AssistantEvent):
    """Event used to validate the API event stream."""

    topic = "core.test"


class _FakeServer:
    """Minimal Uvicorn server replacement for lifecycle tests."""

    def __init__(self, config: object) -> None:
        self.config = config
        self.started = False
        self.should_exit = False

    async def serve(self) -> None:
        """Run until the service requests shutdown."""
        self.started = True
        while not self.should_exit:
            await asyncio.sleep(0)


def test_api_stop_event_topic() -> None:
    """The typed API stop event exposes the service stop topic."""
    assert Stop.topic == "api.stop"


def _api_service(tmp_path: Path, monkeypatch) -> tuple[APIService, EventBus]:
    monkeypatch.chdir(tmp_path)
    event_bus = EventBus()
    experiments = ExperimentService.from_config(
        registry_path=tmp_path / "experiment-store",
        subagents=_FakeSubagentService(),  # type: ignore[arg-type]
        event_bus=event_bus,
    )
    experiment = experiments.create(name="Baseline", slug="baseline")
    experiments.set_results(experiment.id, total_cost=123.45, fill_rate_percentage=98.2)
    return APIService.from_config(APIConfig(), experiments=experiments, event_bus=event_bus), event_bus


def test_api_serves_dashboard_experiment_queries_and_checks(tmp_path: Path, monkeypatch) -> None:
    """The API exposes its static dashboard and canonical experiment state."""
    service, _ = _api_service(tmp_path, monkeypatch)

    with TestClient(service.app) as client:
        dashboard = client.get("/")
        dashboard_pages = [client.get(path) for path in ("/leaderboard", "/lineage", "/cost-evolution")]
        experiment_statuses = client.get("/api/experiment-statuses")
        experiments = client.get("/api/experiments")
        experiment_id = experiments.json()[0]["id"]

        assert dashboard.status_code == 200
        assert "Inventory Lab Experiments" in dashboard.text
        assert "kanban-board" in dashboard.text
        assert 'href="/cost-evolution"' in dashboard.text
        assert "@tailwindcss/browser@4" in dashboard.text
        assert "@awesome.me/webawesome@3.2.1" in dashboard.text
        assert all(page.status_code == 200 for page in dashboard_pages)
        assert all("Inventory Lab Experiments" in page.text for page in dashboard_pages)
        dashboard_script = client.get("/dashboard.js")
        assert dashboard_script.status_code == 200
        assert "/api/experiment-statuses" in dashboard_script.text
        assert 'new EventSource("/events")' in dashboard_script.text
        assert "renderLeaderboard" in dashboard_script.text
        assert "renderLineage" in dashboard_script.text
        assert "renderCostEvolution" in dashboard_script.text
        assert experiments.status_code == 200
        assert experiments.json()[0]["name"] == "Baseline"
        assert experiments.json()[0]["is_running"] is False
        assert experiments.json()[0]["total_cost"] == 123.45
        assert experiments.json()[0]["fill_rate_percentage"] == 98.2
        assert [item["status"] for item in experiment_statuses.json()] == [
            "DRAFT",
            "RESEARCH",
            "DEVELOP",
            "EVALUATE",
            "SUCCESS",
            "FAIL",
        ]
        assert experiment_statuses.json()[-1]["terminal"] is True
        assert experiment_statuses.json()[-1]["tone"] == "danger"
        assert client.get(f"/api/experiments/{experiment_id}").json()["experiment"]["id"] == experiment_id
        assert client.get("/api/experiments/missing").status_code == 404
        assert client.get("/health").json() == {"status": "healthy"}
        assert client.get("/ready").status_code == 503


def test_api_lifecycle_controls_readiness_and_server(tmp_path: Path, monkeypatch) -> None:
    """Starting and closing the service controls Uvicorn and readiness."""
    service, event_bus = _api_service(tmp_path, monkeypatch)
    monkeypatch.setattr("inventory_lab_assistant.api.service.uvicorn.Server", _FakeServer)

    async def run() -> None:
        await service.start()
        assert service._server is not None
        assert service._server.config.access_log is True
        assert service._server.config.log_config is None
        transport = httpx.ASGITransport(app=service.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/ready")
        stopped = event_bus.wait_for("api.stop")
        await service.close()

        assert response.status_code == 200
        assert response.json() == {"status": "ready"}
        assert (await stopped).topic == "api.stop"

    asyncio.run(run())


def test_api_streams_all_event_bus_events(tmp_path: Path, monkeypatch) -> None:
    """The SSE stream forwards arbitrary application events."""
    service, event_bus = _api_service(tmp_path, monkeypatch)

    async def receive() -> dict[str, str]:
        await asyncio.Future()
        return {"type": "http.disconnect"}

    async def run() -> None:
        request = Request({"type": "http", "method": "GET", "path": "/events", "headers": []}, receive)
        stream = service._event_stream(request)
        next_event = asyncio.create_task(anext(stream))
        while not service._event_queues:
            await asyncio.sleep(0)

        _TestEvent({"value": 7}).publish(event_bus)
        await wait_for_callbacks(event_bus)
        chunk = await next_event
        await stream.aclose()

        assert "event: core.test" in chunk
        assert 'data: {"topic":"core.test","payload":{"value":7}}' in chunk
        assert not service._event_queues

    asyncio.run(run())
