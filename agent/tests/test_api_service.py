"""Tests for the Inventory Lab Assistant API service."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from starlette.requests import Request

from eventbus_test_utils import wait_for_callbacks
from inventory_lab.config import load_scenario
from inventory_lab_assistant.api.events import Stop
from inventory_lab_assistant.api.service import APIService
from inventory_lab_assistant.config import APIConfig
from inventory_lab_assistant.experiments import ExperimentStatus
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
        repo_root=tmp_path,
        subagents=_FakeSubagentService(),  # type: ignore[arg-type]
        event_bus=event_bus,
    )
    experiment = experiments.create(name="Baseline", slug="baseline")
    assert experiment.plan_md_path is not None
    experiment.plan_md_path.write_text("# Approved plan\n", encoding="utf-8")
    experiments.write_run_spec(
        experiment.id,
        {
            "schema_version": 1,
            "mode": "evaluate",
            "metadata": {"experiment_id": experiment.id},
            "base_seed": 7,
            "horizon": 10,
            "scenario": {"id": "baseline"},
            "scenario_digest": load_scenario("baseline").digest,
            "policy": {"kind": "dynamic_ss_policy"},
            "runtime": {"device": "cpu", "num_envs": 1},
            "tracking": {"backends": []},
            "artifacts": {"run_output_dir": "runs/r1"},
            "evaluation_protocol": {
                "num_episodes": 1,
                "episode_seeds": [101],
                "measurement_steps": 10,
                "metrics": ["total_cost"],
            },
        },
    )
    experiments.claim_run(experiment.id, "r1")
    assert experiment.workspace_path is not None
    artifact = experiment.workspace_path / "runs" / "r1" / "results.json"
    artifact.write_text("{}\n", encoding="utf-8")
    experiments.register_run_receipt(
        experiment.id,
        "r1",
        artifact_paths=["runs/r1/results.json"],
    )
    experiments.set_status(experiment.id, ExperimentStatus.DEVELOP)
    experiments.set_status(experiment.id, ExperimentStatus.EVALUATE)
    experiments.finalize(
        experiment.id,
        status=ExperimentStatus.SUCCESS,
        report_markdown="# Baseline report",
        metrics=dict(
            mean_total_cost=123.45,
            mean_fill_rate_percentage=98.2,
            mean_service_level_percentage=97.1,
            total_cost_std=4.5,
            cvar_95_total_cost=132.0,
        ),
        claimed_run_id="r1",
    )
    return APIService.from_config(APIConfig(), experiments=experiments, event_bus=event_bus), event_bus


def test_api_serves_dashboard_experiment_queries_and_checks(tmp_path: Path, monkeypatch) -> None:
    """The API exposes its static dashboard and canonical experiment state."""
    service, _ = _api_service(tmp_path, monkeypatch)

    with TestClient(service.app) as client:
        dashboard = client.get("/")
        dashboard_pages = [
            client.get(path) for path in ("/leaderboard", "/lineage", "/metric-evolution", "/cost-evolution")
        ]
        experiment_statuses = client.get("/api/experiment-statuses")
        experiments = client.get("/api/experiments")
        experiment_id = experiments.json()[0]["id"]

        assert dashboard.status_code == 200
        assert "Inventory Lab Experiments" in dashboard.text
        assert "kanban-board" in dashboard.text
        assert 'href="/metric-evolution"' in dashboard.text
        assert "@tailwindcss/browser@4" in dashboard.text
        assert "@awesome.me/webawesome@3.2.1" in dashboard.text
        assert "cytoscape@3.34.0" in dashboard.text
        assert "cytoscape-dagre@4.0.0" in dashboard.text
        assert all(page.status_code == 200 for page in dashboard_pages)
        assert all("Inventory Lab Experiments" in page.text for page in dashboard_pages)
        assert all(page.text == dashboard.text for page in dashboard_pages)
        assert dashboard.text.index('src="/metrics.js"') < dashboard.text.index('src="/dashboard.js"')
        helpers = client.get("/metrics.js")
        assert helpers.status_code == 200
        assert "preparePlot" in helpers.text
        dashboard_script = client.get("/dashboard.js")
        assert "/api/experiment-metrics" in dashboard_script.text
        assert dashboard_script.status_code == 200
        assert "/api/experiment-statuses" in dashboard_script.text
        assert 'new EventSource("/events")' in dashboard_script.text
        assert "renderLeaderboard" in dashboard_script.text
        assert "activity-led--active" in dashboard_script.text
        assert "No active subagents" in dashboard_script.text
        assert "data-kanban-toggle" in dashboard_script.text
        assert "collapsedStatuses" in dashboard_script.text
        assert 'classList.toggle("kanban-active"' in dashboard_script.text
        assert "data-leaderboard-sort" in dashboard_script.text
        assert 'aria-label="Winner">🏆' in dashboard_script.text
        assert "renderLineage" in dashboard_script.text
        assert "window.cytoscape" in dashboard_script.text
        assert 'name: "dagre"' in dashboard_script.text
        assert 'classList.toggle("lineage-active"' in dashboard_script.text
        assert "renderMetricEvolution" in dashboard_script.text
        assert "data-metric-evolution-experiment-id" in dashboard_script.text
        assert "highlightExperiment" in dashboard_script.text
        assert "renderArtifactActions" in dashboard_script.text
        assert 'document.querySelector("#artifact-detail")' in dashboard_script.text
        assert '<wa-dialog id="artifact-detail"' in dashboard.text
        assert 'matchMedia("(prefers-color-scheme: dark)")' in dashboard.text
        assert "systemTheme.addEventListener" in dashboard_script.text
        assert "localStorage" not in dashboard.text
        assert "localStorage" not in dashboard_script.text
        assert experiments.status_code == 200
        assert experiments.json()[0]["name"] == "Baseline"
        assert experiments.json()[0]["is_running"] is False
        assert experiments.json()[0]["metrics"] == {
            "mean_total_cost": 123.45,
            "mean_fill_rate_percentage": 98.2,
            "mean_service_level_percentage": 97.1,
            "total_cost_std": 4.5,
            "cvar_95_total_cost": 132.0,
        }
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



def test_custom_metric_api_definitions_values_and_openapi(tmp_path: Path) -> None:
    from inventory_lab_assistant.experiment_metrics import MetricCatalog
    from inventory_lab_assistant.experiments import Experiment
    from inventory_lab_assistant.utilities.registry import Registry

    catalog = MetricCatalog.model_validate({"metrics": [
        {"key": "reward", "label": "Reward", "format": "number", "direction": "maximize",
         "display_order": 4, "leaderboard_priority": 1, "unit": "points", "minimum": 0},
        {"key": "latency", "label": "Latency", "format": "number", "direction": "none", "display_order": 0},
    ]})
    experiments = ExperimentService(
        registry=Registry(tmp_path / "registry", record_type=Experiment, key=lambda record: record.id),
        metric_catalog=catalog, repo_root=tmp_path, workspace_root=tmp_path / "workspace",
        subagents=_FakeSubagentService(),
    )
    created = experiments.create(name="Custom", slug="custom")
    experiments.set_status(created.id, ExperimentStatus.DEVELOP)
    experiments.set_status(created.id, ExperimentStatus.EVALUATE)
    experiments.finalize(created.id, status=ExperimentStatus.FAIL, report_markdown="report", metrics={"reward": 0})
    api = APIService.from_config(APIConfig(), experiments=experiments, event_bus=EventBus())
    with TestClient(api.app) as client:
        definitions = client.get("/api/experiment-metrics").json()
        assert [definition["key"] for definition in definitions] == ["latency", "reward"]
        assert definitions[1]["unit"] == "points"
        assert definitions[1]["minimum"] == 0
        assert definitions[0]["leaderboard_priority"] is None
        assert definitions == [
            definition.model_dump(mode="json") for definition in experiments.list_metric_definitions()
        ]
        listing = client.get("/api/experiments").json()[0]
        detail = client.get(f"/api/experiments/{created.id}").json()["experiment"]
        assert listing["metrics"] == detail["metrics"] == {"reward": 0}
        assert "kpis" not in listing and "kpis" not in detail
        schema = client.get("/openapi.json").json()
        models = schema["components"]["schemas"]
        assert "ExperimentKPIs" not in models
        assert models["Experiment"]["properties"]["metrics"]["additionalProperties"]["type"] == "number"
        definition = models["MetricDefinition"]["properties"]
        assert definition["direction"]["enum"] == ["minimize", "maximize", "none"]
        assert definition["format"]["enum"] == ["number", "percentage"]
        assert definition["unit"]["anyOf"] == [{"type": "string"}, {"type": "null"}]
        response = schema["paths"]["/api/experiment-metrics"]["get"]["responses"]["200"]
        assert response["content"]["application/json"]["schema"]["items"]["$ref"].endswith("/MetricDefinition")
