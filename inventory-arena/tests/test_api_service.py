# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Inventory Agent API service."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
import uvicorn
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.requests import Request
from starlette.responses import StreamingResponse
from starlette.routing import Mount

from eventbus_test_utils import wait_for_callbacks
from inventory_arena.config import APIConfig
from inventory_arena.services.api.service import APIService, _EmbeddedUvicornServer
from inventory_arena.services.eventbus import AssistantEvent, EventBus
from inventory_arena.services.experiments import ExperimentService
from inventory_arena.services.experiments.events import ExperimentBlocked
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import (
    EvaluationProcessBackend,
    SubagentActivity,
    SubagentActivityKind,
    SubagentJob,
    SubagentJobStatus,
    SubagentNotConnectedError,
    SubagentPermissionOption,
    SubagentService,
)
from pipeline_test_utils import FakeSubagents, build_service, reach_judge

_MCP_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
_INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}},
}


class _ApiSubagents(FakeSubagents):
    """Add the activity pages and permission choices the API reads."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.activity: dict[str, list[SubagentActivity]] = {}
        self.permission_resolution: tuple[str, str, str] | None = None

    def execution_summary(self) -> dict[str, object]:
        """Report that every agent runs on the host, as an Arena without sandboxes does."""
        return {"state": "host", "openshell_version": None, "checked_at": None, "agents": []}

    def list_job_activity(self, run_id: str, *, before: int | None = None, limit: int = 100) -> list[SubagentActivity]:
        """Return one page of captured activity for one job."""
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        self.get_job(run_id)
        items = [item for item in self.activity.get(run_id, []) if before is None or item.sequence < before]
        return items[-limit:]

    def list_pending_permissions(self, run_id: str | None = None) -> list[SubagentActivity]:
        """Return pending permission activity, optionally for one job."""
        return [
            item
            for current_run_id, items in self.activity.items() if run_id is None or current_run_id == run_id
            for item in items if item.permission_id is not None and item.tool_status == "pending"
        ]

    async def resolve_permission(self, run_id: str, permission_id: str, option_id: str) -> None:
        """Record a user permission choice."""
        self.get_job(run_id)
        self.permission_resolution = (run_id, permission_id, option_id)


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


def _api_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[APIService, EventBus]:
    """Serve one experiment that reached Judge after development and evaluation."""
    monkeypatch.chdir(tmp_path)
    event_bus = EventBus()
    subagents = _ApiSubagents(tmp_path)
    experiments = build_service(tmp_path, subagents, event_bus=event_bus)
    experiment = experiments.create(name="Baseline", slug="baseline")
    experiment.report_md_path.write_text("# Baseline report\n", encoding="utf-8")
    asyncio.run(reach_judge(experiments, subagents, experiment.id))
    developer = subagents.latest("developer")
    subagents.activity[developer.run_id] = [
        SubagentActivity(
            run_id=developer.run_id, thread_id="thread-1", sequence=1, kind=SubagentActivityKind.TOOL,
            message="Run tests", tool_call_id="tool-1", tool_status="completed",
        )
    ]
    api = APIService.from_config(
        APIConfig(), experiments=experiments, subagents=subagents, event_bus=event_bus,  # type: ignore[arg-type]
    )
    return api, event_bus


def test_api_serves_the_dashboard_and_both_mcp_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Dashboard and manager MCP are open; the judge MCP requires a run credential."""
    service, _ = _api_service(tmp_path, monkeypatch)
    mounts = {route.path for route in service.app.routes if isinstance(route, Mount)}

    with TestClient(service.app) as client:
        dashboard = client.get("/")
        pages = [client.get(path) for path in ("/leaderboard", "/lineage", "/metric-evolution")]
        script = client.get("/dashboard.js")
        manager = client.post("/mcp", headers=_MCP_HEADERS, json=_INITIALIZE)
        judge = client.post("/mcp-judge", headers=_MCP_HEADERS, json=_INITIALIZE)
        discovery = client.get("/.well-known/oauth-authorization-server")

        assert dashboard.status_code == 200 and "Arena Experiments" in dashboard.text
        assert all(page.status_code == 200 for page in pages)
        assert script.status_code == 200 and client.get("/metrics.js").status_code == 200
        # A module that the Dashboard imports and Arena does not serve stops the whole script from loading.
        modules = re.findall(r'from "\./([\w-]+\.js)"', script.text)
        assert "sandbox.js" in modules and all(client.get(f"/{name}").status_code == 200 for name in modules)
        assert 'new EventSource(appUrl("events"))' in script.text
        assert 'fetchJson("/api/' not in script.text
        assert {"/mcp", "/mcp-judge"} <= mounts
        assert manager.status_code == 200 and '"name":"Inventory Agent Tools"' in manager.text
        assert judge.status_code == 401 and "X-Arena-Token" in judge.json()["detail"]
        assert discovery.status_code == 404
        assert client.get("/health").json() == {"status": "healthy"}
        assert client.get("/ready").status_code == 503


def test_api_reports_statuses_metrics_and_experiment_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Summaries carry every record field and flag; details list every run, oldest first."""
    service, _ = _api_service(tmp_path, monkeypatch)
    subagents = service._subagents
    developer, judge = subagents.latest("developer"), subagents.latest("judge")  # type: ignore[attr-defined]

    with TestClient(service.app) as client:
        statuses = client.get("/api/experiment-statuses").json()
        metrics = client.get("/api/experiment-metrics").json()
        summary = client.get("/api/experiments").json()[0]
        detail = client.get(f"/api/experiments/{summary['id']}").json()
        job_detail = client.get(f"/api/subagent-jobs/{developer.run_id}").json()
        permission = client.post(
            f"/api/subagent-jobs/{developer.run_id}/permissions/permission-1", json={"option_id": "allow-once"},
        )
        missing = [client.get("/api/experiments/missing"), client.get("/api/subagent-jobs/missing")]

    assert [item["status"] for item in statuses] == ["DRAFT", "DEVELOP", "EVALUATE", "JUDGE", "SUCCESS", "FAIL"]
    assert statuses[3]["label"] == "Judge" and statuses[3]["terminal"] is False
    assert [item["key"] for item in metrics] == ["score"]
    assert (summary["status"], summary["metrics"], summary["current_run_id"]) == ("JUDGE", {"score": 7}, judge.run_id)
    assert {"block", "returns", "reruns", "evaluation", "messages"} <= set(summary)
    assert (summary["is_running"], summary["is_blocked"], summary["is_awaiting_approval"]) == (True, False, False)
    assert [job["subagent"] for job in detail["jobs"]] == ["developer", "evaluator", "judge"]
    assert detail["report_markdown"] == "# Baseline report"
    assert detail["messages"] == detail["experiment"]["messages"]
    assert set(job_detail) == {"job", "activity", "pending_permissions"}
    assert job_detail["activity"][0]["message"] == "Run tests"
    assert permission.json() == {"permission_id": "permission-1", "option_id": "allow-once"}
    assert subagents.permission_resolution == (developer.run_id, "permission-1", "allow-once")  # type: ignore[attr-defined]
    assert [response.status_code for response in missing] == [404, 404]


def test_api_rejects_permission_choices_for_an_evaluation_run(tmp_path: Path) -> None:
    """An evaluation has no agent to ask, so a choice for it conflicts like any unknown request."""
    registry = Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id)
    subagents = SubagentService(
        backends={"evaluator": EvaluationProcessBackend()}, registry=registry, workspace_root=tmp_path,
    )
    job = SubagentJob(subagent="evaluator", thread_id="evaluation-1", status=SubagentJobStatus.RUNNING)
    registry.save(job)
    api = APIService.from_config(APIConfig(), experiments=MagicMock(), subagents=subagents, event_bus=EventBus())

    with TestClient(api.app, raise_server_exceptions=False) as client:
        response = client.post(
            f"/api/subagent-jobs/{job.run_id}/permissions/permission-1", json={"option_id": "allow-once"},
        )

    assert response.status_code == 409
    assert "no permission request" in response.json()["detail"]


def test_api_serves_where_agents_execute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The execution route returns the summary the Dashboard reads, unchanged."""
    service, _ = _api_service(tmp_path, monkeypatch)

    with TestClient(service.app) as client:
        response = client.get("/api/subagent-execution")

    assert response.status_code == 200
    assert response.json() == {"state": "host", "openshell_version": None, "checked_at": None, "agents": []}


def test_api_moves_experiments_between_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One move route starts each column's run, replays a repeated message, and rejects invalid moves."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    url = f"/api/experiments/{experiment.id}/move"

    with TestClient(service.app) as client:
        moved = client.post(url, json={"column": "DEVELOP", "message": "Restore the costs.", "message_id": "m-1"})
        replayed = client.post(url, json={"column": "DEVELOP", "message": "Restore the costs.", "message_id": "m-1"})
        rejected = client.post(url, json={"column": "JUDGE"})
        invalid = client.post(url, json={"column": "REVIEW"})
        missing = client.post("/api/experiments/missing/move", json={"column": "DRAFT"})
        removed = [client.post(f"/api/experiments/{experiment.id}/{action}") for action in ("dispatch", "cancel")]
        paused = client.post(url, json={"column": "DRAFT"})

    assert moved.status_code == 200
    body = moved.json()
    assert (body["experiment"]["status"], body["job"]["subagent"]) == ("DEVELOP", "developer")
    assert body["experiment"]["is_running"] is True and body["experiment"]["metrics"] == {}
    assert replayed.status_code == 200 and replayed.json()["job"]["run_id"] == body["job"]["run_id"]
    assert rejected.status_code == 409 and "requires metrics" in rejected.json()["detail"]
    assert invalid.status_code == 422
    assert missing.status_code == 404
    assert all(response.status_code != 200 for response in removed)
    assert paused.status_code == 200 and paused.json()["job"] is None
    assert paused.json()["experiment"]["status"] == "DRAFT"


def test_api_reports_blocked_starts_and_unavailable_moves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run that cannot start, even for a lost connection, blocks its column; only shutdown answers 503."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    url = f"/api/experiments/{experiment.id}/move"
    subagents = service._subagents

    with TestClient(service.app) as client:
        subagents.start_errors["developer"] = ValueError("thread is busy")  # type: ignore[attr-defined]
        blocked = client.post(url, json={"column": "DEVELOP"})
        subagents.start_errors["developer"] = SubagentNotConnectedError("npm error package not found")  # type: ignore[attr-defined]
        disconnected = client.post(url, json={"column": "DEVELOP", "message": "Build it.", "message_id": "m-1"})
        del subagents.start_errors["developer"]  # type: ignore[attr-defined]
        retried = client.post(url, json={"column": "DEVELOP"})
        service._experiments.stop_progression()
        stopping = client.post(url, json={"column": "DRAFT"})

    assert blocked.status_code == 200 and blocked.json()["job"] is None
    assert blocked.json()["experiment"]["is_blocked"] is True
    assert "thread is busy" in blocked.json()["experiment"]["block"]["reason"]
    assert disconnected.status_code == 200 and disconnected.json()["job"] is None
    assert "npm error package not found" in disconnected.json()["experiment"]["block"]["reason"]
    assert retried.status_code == 200 and retried.json()["job"]["subagent"] == "developer"
    assert retried.json()["experiment"]["is_blocked"] is False
    assert stopping.status_code == 503 and "shutting down" in stopping.json()["detail"]
    assert service._experiments.get(experiment.id).status.value == "DEVELOP"


def test_api_marks_experiments_awaiting_subagent_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Experiment summaries identify live runs paused for a user permission choice."""
    service, _ = _api_service(tmp_path, monkeypatch)
    subagents = service._subagents
    judge = subagents.latest("judge")  # type: ignore[attr-defined]
    subagents.activity[judge.run_id] = [  # type: ignore[attr-defined]
        SubagentActivity(
            run_id=judge.run_id, thread_id="thread-1", sequence=1, kind=SubagentActivityKind.PERMISSION,
            message="Read the evaluation log", tool_call_id="tool-1", tool_status="pending",
            permission_id="permission-1",
            permission_options=[SubagentPermissionOption(option_id="allow-once", name="Allow once", kind="allow_once")],
        )
    ]

    with TestClient(service.app) as client:
        summary = client.get("/api/experiments").json()[0]
        activity = client.get(f"/api/experiments/{summary['id']}").json()
        job_detail = client.get(f"/api/subagent-jobs/{judge.run_id}").json()

    assert summary["is_awaiting_approval"] is True
    assert activity["experiment"]["is_awaiting_approval"] is True
    assert [item["permission_id"] for item in job_detail["pending_permissions"]] == ["permission-1"]


def test_api_pages_subagent_job_activity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Earlier activity is read in pages before a sequence."""
    service, _ = _api_service(tmp_path, monkeypatch)
    subagents = service._subagents
    job = subagents.latest("developer")  # type: ignore[attr-defined]
    subagents.activity[job.run_id] = [  # type: ignore[attr-defined]
        SubagentActivity(
            run_id=job.run_id, thread_id="thread-1", sequence=sequence, kind=SubagentActivityKind.TOOL,
            message=f"step-{sequence}",
        )
        for sequence in range(1, 6)
    ]

    with TestClient(service.app) as client:
        page = client.get(f"/api/subagent-jobs/{job.run_id}/activity", params={"before": 4, "limit": 2})
        missing = client.get("/api/subagent-jobs/missing/activity")
        invalid = client.get(f"/api/subagent-jobs/{job.run_id}/activity", params={"limit": 0})

    assert [item["message"] for item in page.json()] == ["step-2", "step-3"]
    assert (missing.status_code, invalid.status_code) == (404, 422)


def test_api_messages_persist_without_moving_and_deduplicate_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retried send retains one message and leaves the board and runs alone."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    jobs = service._subagents.list_jobs()
    arguments = {"content": "Use the smaller network in the next run.", "message_id": "user-message-1"}

    with TestClient(service.app) as client:
        first = client.post(f"/api/experiments/{experiment.id}/messages", json=arguments)
        retried = client.post(f"/api/experiments/{experiment.id}/messages", json=arguments)
        activity = client.get(f"/api/experiments/{experiment.id}").json()

    assert first.status_code == retried.status_code == 200
    assert first.json() == retried.json() and first.json()["author"] == "user"
    assert [message["id"] for message in activity["messages"]].count("user-message-1") == 1
    assert activity["experiment"]["status"] == experiment.status.value
    assert service._subagents.list_jobs() == jobs


def test_api_reads_conversation_pages_and_validates_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Clients can retrieve old text without moving or receiving unlimited history."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    url = f"/api/experiments/{experiment.id}/messages"

    with TestClient(service.app) as client:
        first = client.get(url, params={"limit": 10})
        assert first.status_code == 200
        assert len(first.json()["text"]) == 10 and first.json()["next_offset"] == 10
        assert client.get(url, params={"offset": 10, "limit": 10}).json()["offset"] == 10
        assert client.get(url, params={"offset": -1}).status_code == 422
        assert client.get(url, params={"limit": 40_001}).status_code == 422
        assert client.get("/api/experiments/missing/messages").status_code == 404


@pytest.mark.parametrize("arguments", [{"content": "   "}, {"content": ""}, {"content": "Hi", "author": "judge"}])
def test_api_rejects_empty_or_forged_conversation_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: dict[str, str],
) -> None:
    """User messages cannot impersonate an agent or introduce empty content."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]

    with TestClient(service.app) as client:
        response = client.post(f"/api/experiments/{experiment.id}/messages", json=arguments)
        missing = client.post("/api/experiments/missing/messages", json={"content": "Hello"})

    assert response.status_code in {409, 422}
    assert missing.status_code == 404
    assert service._experiments.get(experiment.id) == experiment


def test_api_deletes_only_idle_experiment_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Dashboard API keeps artifacts and refuses to delete an experiment with a live run."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]

    with TestClient(service.app) as client:
        busy = client.delete(f"/api/experiments/{experiment.id}")
        client.post(f"/api/experiments/{experiment.id}/move", json={"column": "FAIL"})
        response = client.delete(f"/api/experiments/{experiment.id}")
        remaining = client.get("/api/experiments").json()
        missing = client.delete("/api/experiments/missing")

    assert busy.status_code == 409
    assert response.json() == {"deleted": True, "experiment_id": experiment.id, "artifacts_preserved": True}
    assert remaining == []
    assert experiment.run_dir_path.exists()
    assert missing.status_code == 404


def test_api_lifecycle_controls_readiness_and_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The API is ready once it serves and experiments progress automatically."""
    service, event_bus = _api_service(tmp_path, monkeypatch)
    monkeypatch.setattr("inventory_arena.services.api.service._EmbeddedUvicornServer", _FakeServer)

    async def run() -> None:
        await service.start()
        assert service._server is not None
        assert service._server.config.log_config is None
        server_stopped = asyncio.create_task(service.wait_until_stopped())
        transport = httpx.ASGITransport(app=service.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            service._experiments.stop_progression()
            assert (await client.get("/ready")).status_code == 503
            service._experiments.start_progression()
            response = await client.get("/ready")
        stopped = event_bus.wait_for("api.stop")
        await service.close()
        await server_stopped

        assert response.status_code == 200
        assert response.json() == {"status": "ready"}
        assert (await stopped).topic == "api.stop"

    asyncio.run(run())


def test_api_translates_uvicorn_bind_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Uvicorn process exits become actionable API startup errors."""
    service, _ = _api_service(tmp_path, monkeypatch)

    async def fail_serve(self: _FakeServer) -> None:
        raise SystemExit(1)

    monkeypatch.setattr(_FakeServer, "serve", fail_serve)
    monkeypatch.setattr("inventory_arena.services.api.service._EmbeddedUvicornServer", _FakeServer)

    with pytest.raises(RuntimeError, match=r"could not bind to 127\.0\.0\.1:57341.*already be in use"):
        asyncio.run(service.start())
    assert service._started is False


def test_embedded_uvicorn_does_not_capture_process_signals(monkeypatch: pytest.MonkeyPatch) -> None:
    """The embedded server leaves Ctrl-C ownership with Inventory Agent."""

    def fail_capture_signals(self: object) -> None:
        raise AssertionError("Uvicorn signal capture must remain disabled")

    monkeypatch.setattr("uvicorn.Server.capture_signals", fail_capture_signals)
    server = _EmbeddedUvicornServer(uvicorn.Config("inventory_arena.services.api.service:APIService"))

    with server.capture_signals():
        pass


def test_api_streams_all_event_bus_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The SSE stream forwards application events, including blocks."""
    service, event_bus = _api_service(tmp_path, monkeypatch)
    events_route = next(
        route for route in service.app.routes if isinstance(route, APIRoute) and route.path == "/events"
    )
    events_response = asyncio.run(events_route.endpoint(Request({"type": "http", "method": "GET", "path": "/events"})))
    assert isinstance(events_response, StreamingResponse)
    # Prevent code-server and similar proxies from compressing and buffering SSE chunks.
    assert events_response.headers["cache-control"] == "no-cache, no-transform"

    async def receive() -> dict[str, str]:
        await asyncio.Future()
        return {"type": "http.disconnect"}

    async def run() -> None:
        request = Request({"type": "http", "method": "GET", "path": "/events", "headers": []}, receive)
        stream = service._event_stream(request)
        connected = await anext(stream)
        chunks = asyncio.create_task(anext(stream))
        while not service._event_queues:
            await asyncio.sleep(0)

        _TestEvent({"value": 7}).publish(event_bus)
        await wait_for_callbacks(event_bus)
        chunk = await chunks
        blocked = asyncio.create_task(anext(stream))
        ExperimentBlocked({"id": "experiment-1"}).publish(event_bus)
        await wait_for_callbacks(event_bus)
        blocked_chunk = await blocked
        await stream.aclose()

        assert connected == ": connected\n\n"
        assert 'data: {"topic":"core.test","payload":{"value":7}}' in chunk
        assert "event: experiments.blocked" in blocked_chunk
        assert not service._event_queues

    asyncio.run(run())


def test_packaged_research_experiment_dashboard(tmp_path: Path) -> None:
    """The example Dashboard exposes four portable reports/plans with no worker history."""
    examples = Path(__file__).resolve().parents[2] / "examples"
    registry = tmp_path / ".arena" / "experiments"
    registry.mkdir(parents=True)
    # Pin the shipped records so local Arena runs cannot enter this fixture.
    example_ids = (
        "experiment-62612b8b-d42f-4f9f-9cc5-e93b639c1b73",
        "experiment-646d4d09-732d-49aa-8770-730c9d8ff3e6",
        "experiment-841c1418-8d23-47ad-89de-0c7e51722979",
        "experiment-e5e6a0ac-84ad-4000-b2f1-230c2b71bd61",
    )
    for experiment_id in example_ids:
        record_path = registry / f"{experiment_id}.json"
        shutil.copy2(examples / ".arena" / "experiments" / record_path.name, record_path)
        record = json.loads(record_path.read_text())
        for key in ("plan_md_path", "report_md_path"):
            target = tmp_path / record[key]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(examples / record[key], target)
    subagents = _ApiSubagents(tmp_path)
    experiments = ExperimentService.from_config(
        subagents=subagents, registry_path=registry, repo_root=tmp_path,  # type: ignore[arg-type]
    )
    api = APIService(
        config=APIConfig(),
        experiments=experiments,
        subagents=subagents,  # type: ignore[arg-type]
        event_bus=EventBus(),
    )
    with TestClient(api.app) as client:
        entries = client.get("/api/experiments").json()
        assert len(entries) == 4
        assert len([entry for entry in entries if entry["parent_id"] is None]) == 1
        for entry in entries:
            body = client.get(f"/api/experiments/{entry['id']}").json()
            assert "## Abstract" in body["report_markdown"]
            assert "Objective" in body["plan_markdown"]
            assert body["jobs"] == []
