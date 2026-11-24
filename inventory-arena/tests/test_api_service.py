# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Inventory Agent API service."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import uvicorn
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.requests import Request
from starlette.responses import StreamingResponse
from starlette.routing import Mount

from evaluation_test_utils import record_evaluation
from eventbus_test_utils import wait_for_callbacks
from inventory_arena.config import APIConfig
from inventory_arena.services.api.events import Stop
from inventory_arena.services.api.service import APIService, _EmbeddedUvicornServer
from inventory_arena.services.eventbus import AssistantEvent, EventBus
from inventory_arena.services.experiments import Experiment, ExperimentBlock, ExperimentStatus, JudgeAction
from inventory_arena.services.experiments.conversation import ConversationMessage
from inventory_arena.services.experiments.events import ExperimentBlocked
from inventory_arena.services.experiments.service import ExperimentService
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import (
    JUDGE_TOKEN_HEADER,
    SteeringDelivery,
    SubagentActivity,
    SubagentActivityKind,
    SubagentJob,
    SubagentJobStatus,
    SubagentNotConnectedError,
    SubagentPermissionOption,
    SubagentServiceClosingError,
    SubagentSteeringCapability,
    SubagentSteeringError,
)
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend
from inventory_arena.services.subagents.events import JobSteering
from inventory_arena.services.subagents.models import EXPERIMENT_JOB_ROLE_METADATA_KEY

_ALIVE = {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING, SubagentJobStatus.WAITING}


class _FakeSubagentService:
    """Return persisted jobs for experiment activity queries."""

    def __init__(self) -> None:
        self.jobs: dict[str, SubagentJob] = {}
        self.activity: dict[str, list[SubagentActivity]] = {}
        self.permission_resolution: tuple[str, str, str] | None = None
        self.stopped_threads: list[tuple[str, str]] = []
        self.judge_tokens: dict[str, str] = {}
        self.steering_error: BaseException | None = None
        self.dispatch_error: BaseException | None = None
        self._evaluation_backend = EvaluationProcessBackend()
        self._evaluation_backend.set_workspace_root(Path.cwd())

    async def dispatch(
        self,
        subagent_name: str,
        prompt: str | None = None,
        *,
        messages: list[ConversationMessage] | None = None,
        experiment_id: str | None = None,
        run_dir: Path | None = None,
        src_dir: Path | None = None,
        report_path: Path | None = None,
        plan_path: Path | None = None,
        thread_id: str | None = None,
        launch_metadata: dict[str, object] | None = None,
        parent_run_id: str | None = None,
    ) -> SubagentJob:
        """Persist a dispatched job without launching any external work."""
        if self.dispatch_error is not None:
            raise self.dispatch_error
        metadata = dict(launch_metadata or {})
        if experiment_id is not None:
            metadata["experiment_id"] = experiment_id
            metadata[EXPERIMENT_JOB_ROLE_METADATA_KEY] = subagent_name
        for name, path in (
            ("run_dir", run_dir), ("src_dir", src_dir),
            ("report_path", report_path), ("plan_path", plan_path),
        ):
            if path is not None:
                metadata[name] = path.as_posix()
        task = prompt or "Experiment conversation"
        if subagent_name == "evaluator":
            if thread_id is not None:
                raise ValueError("Evaluator dispatch does not accept a thread_id.")
            assert run_dir is not None and src_dir is not None
            request = self._evaluation_backend.prepare_request(run_dir, src_dir)
            task = request.model_dump_json()
            metadata.update(
                evaluation_request_id=request.request_id,
                evaluation_log_path=request.log_path.as_posix(),
            )
        job = SubagentJob(
            subagent=subagent_name,
            prompt=task,
            messages=messages or [],
            thread_id=thread_id or f"{subagent_name}-thread",
            launch_metadata=metadata,
            parent_run_id=parent_run_id,
        )
        self.jobs[job.run_id] = job
        return job

    def list_jobs(self, **filters: object) -> list[SubagentJob]:
        """Return jobs matching launch metadata."""
        jobs = list(self.jobs.values())
        if filters.get("alive_only") is True:
            jobs = [
                job
                for job in jobs
                if job.status in {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING, SubagentJobStatus.WAITING}
            ]
        launch_metadata = filters.get("launch_metadata")
        if not isinstance(launch_metadata, dict):
            return jobs
        return [
            job
            for job in jobs
            if all(job.launch_metadata.get(key) == value for key, value in launch_metadata.items())
        ]

    def get_job(self, run_id: str) -> SubagentJob:
        """Return one persisted job."""
        return self.jobs[run_id]

    def list_job_activity(
        self, run_id: str, *, before: int | None = None, limit: int = 100,
    ) -> list[SubagentActivity]:
        """Return one page of captured activity for one job."""
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        self.get_job(run_id)
        items = [item for item in self.activity.get(run_id, []) if before is None or item.sequence < before]
        return items[-limit:]

    def list_pending_permissions(self, run_id: str | None = None) -> list[SubagentActivity]:
        """Return pending permission activity, optionally for one job."""
        run_ids = (run_id,) if run_id is not None else tuple(self.activity)
        return [
            item
            for current_run_id in run_ids
            for item in self.activity.get(current_run_id, [])
            if item.permission_id is not None and item.tool_status == "pending"
        ]

    async def resolve_permission(self, run_id: str, permission_id: str, option_id: str) -> None:
        """Record a user permission choice."""
        if run_id not in self.jobs:
            raise KeyError(run_id)
        self.permission_resolution = (run_id, permission_id, option_id)

    async def stop_thread(self, subagent_name: str, thread_id: str, *, superseded: bool = False) -> None:
        """Cancel active jobs on a linked subagent thread."""
        self.stopped_threads.append((subagent_name, thread_id))
        for job in self.jobs.values():
            if job.subagent == subagent_name and job.thread_id == thread_id and job.status in _ALIVE:
                job.status = SubagentJobStatus.CANCELLED
                job.superseded = superseded

    async def stop_run(self, run_id: str, *, superseded: bool = False) -> None:
        """Stop one run by ID, including one without a thread."""
        job = self.jobs[run_id]
        if job.status not in _ALIVE:
            return
        if job.thread_id is not None:
            await self.stop_thread(job.subagent, job.thread_id, superseded=superseded)
            return
        job.status = SubagentJobStatus.CANCELLED
        job.superseded = superseded

    def resolve_judge_token(self, token: str | None) -> str | None:
        """Resolve a fake judge credential while its run is alive."""
        run_id = self.judge_tokens.get(token or "")
        if run_id is None or self.jobs[run_id].status not in _ALIVE:
            return None
        return run_id

    def has_unowned_turn(self, subagent_name: str, thread_id: str) -> bool:
        """Report no agent-owned turns."""
        return False

    def steering_status(self, run_id: str) -> SubagentSteeringCapability:
        """Allow steering for running agent jobs, like SubagentService on a capable connection."""
        job = self.jobs[run_id]
        if job.launch_metadata.get(EXPERIMENT_JOB_ROLE_METADATA_KEY) == "evaluator":
            return SubagentSteeringCapability(supported=False, reason="The process evaluator has no ACP session.")
        if job.status not in {SubagentJobStatus.RUNNING, SubagentJobStatus.WAITING}:
            return SubagentSteeringCapability(supported=False, reason="The run is not running.")
        return SubagentSteeringCapability(supported=True, connection_generation=2)

    async def steer(self, run_id: str, *, message_id: str, content: str) -> SteeringDelivery:
        """Record one accepted delivery per message ID."""
        if self.steering_error is not None:
            raise self.steering_error
        job = self.jobs[run_id]
        existing = next((delivery for delivery in job.steering if delivery.message_id == message_id), None)
        if existing is not None:
            return existing
        if not self.steering_status(run_id).supported:
            raise SubagentSteeringError("The run is not running.")
        delivery = SteeringDelivery(message_id=message_id, content=content, outcome="injected", connection_generation=2)
        job.steering = [*job.steering, delivery]
        return delivery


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
    subagents = _FakeSubagentService()
    registry = Registry(tmp_path / "experiment-store", record_type=Experiment, key=lambda item: item.id)
    experiments = ExperimentService(
        registry=registry,
        repo_root=tmp_path,
        subagents=subagents,  # type: ignore[arg-type]
        event_bus=event_bus,
    )
    experiment = experiments.create(name="Baseline", slug="baseline")
    experiments.set_status(experiment.id, ExperimentStatus.DEVELOP)
    assert experiment.report_md_path is not None
    experiment.report_md_path.write_text("# Baseline report\n", encoding="utf-8")
    metrics = {
        "mean_total_cost": 123.45,
        "mean_fill_rate_percentage": 98.2,
        "mean_service_level_percentage": 97.1,
        "total_cost_std": 4.5,
        "cvar_95_total_cost": 132.0,
    }
    record_evaluation(experiments, registry, experiment.id, metrics, jobs=subagents.jobs)
    experiments.finalize(experiment.id, status=ExperimentStatus.SUCCESS)
    # The remaining API fixtures focus on the developer job and its activity.
    subagents.jobs.clear()
    job = SubagentJob(
        subagent="developer",
        status=SubagentJobStatus.DONE,
        prompt="Implement the baseline policy.",
        response="Created the policy and validated it.",
        launch_metadata={
            "experiment_id": experiment.id,
            EXPERIMENT_JOB_ROLE_METADATA_KEY: "developer",
        },
    )
    subagents.jobs[job.run_id] = job
    subagents.activity[job.run_id] = [
        SubagentActivity(
            run_id=job.run_id,
            thread_id="thread-1",
            sequence=1,
            kind=SubagentActivityKind.TOOL,
            message="Run tests",
            tool_call_id="tool-1",
            tool_status="completed",
        )
    ]
    return (
        APIService.from_config(
            APIConfig(),
            experiments=experiments,
            subagents=subagents,  # type: ignore[arg-type]
            event_bus=event_bus,
        ),
        event_bus,
    )


_STAGE_ROLES = {
    ExperimentStatus.DEVELOP: "developer",
    ExperimentStatus.EVALUATE: "evaluator",
    ExperimentStatus.JUDGE: "judge",
}


def _block(
    service: APIService, experiment_id: str, stage: ExperimentStatus, *, reason: str = "Retry the worker.",
) -> None:
    """Hold an experiment at a blocked stage, as automatic progression does."""
    registry = service._experiments._registry
    stored = registry.get(experiment_id)
    assert stored is not None
    stored.status = stage
    stored.block = ExperimentBlock(stage=stage, reason=reason, retry_role=_STAGE_ROLES[stage])  # type: ignore[arg-type]
    registry.save(stored)


def _add_job(
    service: APIService,
    role: str,
    status: SubagentJobStatus,
    *,
    thread_id: str | None = None,
    current: bool = False,
    experiment_id: str | None = None,
) -> SubagentJob:
    """Link one job to the fixture experiment, optionally as its current run."""
    experiment = service._experiments.list_all()[0]
    experiment_id = experiment_id or experiment.id
    job = SubagentJob(
        subagent=role,
        thread_id=thread_id or f"{role}-thread",
        status=status,
        prompt=f"{role} work.",
        launch_metadata={"experiment_id": experiment_id, EXPERIMENT_JOB_ROLE_METADATA_KEY: role},
    )
    service._subagents.jobs[job.run_id] = job  # type: ignore[attr-defined]
    if current:
        registry = service._experiments._registry
        stored = registry.get(experiment_id)
        assert stored is not None
        stored.current_run_id = job.run_id
        stored.status = {
            "developer": ExperimentStatus.DEVELOP,
            "evaluator": ExperimentStatus.EVALUATE,
            "judge": ExperimentStatus.JUDGE,
        }[role]
        registry.save(stored)
    return job


def test_api_serves_dashboard_experiment_queries_and_checks(tmp_path: Path, monkeypatch) -> None:
    """The API exposes its static dashboard and canonical experiment state."""
    service, _ = _api_service(tmp_path, monkeypatch)
    mounts = {route.path for route in service.app.routes if isinstance(route, Mount)}

    with TestClient(service.app) as client:
        dashboard = client.get("/")
        dashboard_pages = [client.get(path) for path in ("/leaderboard", "/lineage", "/metric-evolution")]
        experiment_statuses = client.get("/api/experiment-statuses")
        experiment_metrics = client.get("/api/experiment-metrics")
        experiments = client.get("/api/experiments")
        experiment_id = experiments.json()[0]["id"]
        activity = client.get(f"/api/experiments/{experiment_id}").json()
        job_id = activity["developer_jobs"][0]["run_id"]
        job_detail = client.get(f"/api/subagent-jobs/{job_id}")
        permission_resolution = client.post(
            f"/api/subagent-jobs/{job_id}/permissions/permission-1",
            json={"option_id": "allow-once"},
        )
        mcp_initialize = client.post(
            "/mcp",
            headers={
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test-client", "version": "1"},
                },
            },
        )
        judge_initialize = client.post(
            "/mcp-judge",
            headers={
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test-judge", "version": "1"},
                },
            },
        )

        assert dashboard.status_code == 200
        assert "Inventory Lab Experiments" in dashboard.text
        assert "kanban-board" in dashboard.text
        assert 'href="./metric-evolution"' in dashboard.text
        assert '<script src="./metrics.js"></script>' in dashboard.text
        assert 'src="./dashboard.js"' in dashboard.text
        assert "@tailwindcss/browser@4" in dashboard.text
        assert "@awesome.me/webawesome@3.2.1" in dashboard.text
        assert "cytoscape@3.34.0" in dashboard.text
        assert "cytoscape-dagre@4.0.0" in dashboard.text
        assert all(page.status_code == 200 for page in dashboard_pages)
        assert all("Inventory Lab Experiments" in page.text for page in dashboard_pages)
        dashboard_script = client.get("/dashboard.js")
        metrics_script = client.get("/metrics.js")
        confirmation_script = client.get("/confirmation.js")
        assert dashboard_script.status_code == 200
        assert metrics_script.status_code == 200
        assert confirmation_script.status_code == 200
        assert 'import { confirmAction } from "./confirmation.js"' in dashboard_script.text
        assert '<dialog id="action-confirmation"' in dashboard.text
        assert 'new URL(".", import.meta.url)' in dashboard_script.text
        assert 'appUrl("api/experiment-metrics")' in dashboard_script.text
        assert 'appUrl("api/experiment-statuses")' in dashboard_script.text
        assert 'new EventSource(appUrl("events"))' in dashboard_script.text
        assert 'eventSource.addEventListener("subagents.activity", showSubagentActivity)' in dashboard_script.text
        assert "Activity" in dashboard_script.text
        assert "mergeJobActivity" in dashboard_script.text
        assert "item.tool_call_id === update.tool_call_id" in dashboard_script.text
        assert 'overlay.message === "Use tool" ? base.message' in dashboard_script.text
        assert 'absolute -left-1 top-1 h-2 w-2 rounded-full bg-nvidia' in dashboard_script.text
        assert 'animate-pulse rounded-full bg-nvidia\"></span>Live' in dashboard_script.text
        assert 'running: "bg-nvidia/15 text-nvidia-dark' in dashboard_script.text
        assert 'done: TONE_CLASSES.neutral' in dashboard_script.text
        assert 'failed: TONE_CLASSES.danger' in dashboard_script.text
        assert '["FAIL", "CANCELLED", "INTERRUPTED"]' in dashboard_script.text
        assert 'status === "WAITING"' in dashboard_script.text
        assert 'connectionDot.className = "h-2 w-2 rounded-full bg-red-500"' in dashboard_script.text
        assert 'fetchJson("/api/' not in dashboard_script.text
        assert "renderLeaderboard" in dashboard_script.text
        assert "activity-led--active" in dashboard_script.text
        assert ".activity-led.activity-led--active" in dashboard.text
        assert ".activity-led.activity-led--approval" in dashboard.text
        assert "@keyframes activity-led-approval-flash" in dashboard.text
        assert "No active work" in dashboard_script.text
        assert "User approval required" in dashboard_script.text
        assert 'item.kind === "permission"' in dashboard_script.text
        assert "data-stop-experiment-id" not in dashboard_script.text
        assert "data-restart-experiment-id" not in dashboard_script.text
        assert 'from "./board.js"' in dashboard_script.text
        assert 'from "./dispatch.js"' in dashboard_script.text
        assert "async function moveExperiment" in dashboard_script.text
        assert "api/experiments/${encodeURIComponent(experimentId)}/dispatch" in dashboard_script.text
        assert "api/experiments/${encodeURIComponent(experimentId)}/${action}" in dashboard_script.text
        assert 'id="board-help"' not in dashboard.text
        assert 'id="experiment-dispatch"' in dashboard.text
        assert "data-delete-experiment-id" in dashboard_script.text
        assert "Delete experiment" in dashboard_script.text
        assert 'method: "DELETE"' in dashboard_script.text
        assert "data-kanban-toggle" in dashboard_script.text
        assert "collapsedStatuses" in dashboard_script.text
        assert 'classList.toggle("kanban-active"' in dashboard_script.text
        assert "data-leaderboard-sort" in dashboard_script.text
        assert 'aria-label="Winner">🏆' in dashboard_script.text
        assert "renderLineage" in dashboard_script.text
        assert "window.cytoscape" in dashboard_script.text
        assert job_detail.json()["activity"][0]["message"] == "Run tests"
        assert 'name: "dagre"' in dashboard_script.text
        assert 'classList.toggle("lineage-active"' in dashboard_script.text
        assert "renderMetricEvolution" in dashboard_script.text
        assert "data-metric-evolution-experiment-id" in dashboard_script.text
        assert "highlightExperiment" in dashboard_script.text
        assert "renderArtifactActions" in dashboard_script.text
        assert "data-job-run-id" in dashboard_script.text
        assert "renderConversation" in dashboard_script.text
        assert ".conversation-log {" in dashboard.text
        assert "showJobDetail" in dashboard_script.text
        assert "function scrollJobActivityToBottom()" in dashboard_script.text
        assert "content.scrollTop = content.scrollHeight" in dashboard_script.text
        assert "JSON.stringify(normalizedDetail) === JSON.stringify(previousDetail)" in dashboard_script.text
        assert "showJobDetail(state.selectedJobId, { preserveScroll: true })" in dashboard_script.text
        assert 'detailDrawer.shadowRoot?.querySelector(\'[part="body"]\')' in dashboard_script.text
        assert "JSON.stringify(activity) === JSON.stringify(previousActivity)" in dashboard_script.text
        assert "showExperimentDetail(state.selectedExperimentId, { preserveScroll: true })" in dashboard_script.text
        assert 'document.querySelector("#artifact-detail")' in dashboard_script.text
        assert '<wa-dialog id="artifact-detail"' in dashboard.text
        assert '<wa-dialog id="job-detail"' in dashboard.text
        assert "#artifact-content," in dashboard.text
        assert "#job-content { --spacing: 0.25rem; }" in dashboard.text
        assert 'matchMedia("(prefers-color-scheme: dark)")' in dashboard.text
        assert "systemTheme.addEventListener" in dashboard_script.text
        assert "localStorage" not in dashboard.text
        assert "localStorage" not in dashboard_script.text
        assert experiments.status_code == 200
        assert experiments.json()[0]["name"] == "Baseline"
        assert experiments.json()[0]["is_running"] is False
        assert experiments.json()[0]["is_judging"] is False
        assert experiments.json()[0]["is_blocked"] is False
        assert experiments.json()[0]["is_awaiting_approval"] is False
        assert experiments.json()[0]["metrics"] == {
            "mean_total_cost": 123.45,
            "mean_fill_rate_percentage": 98.2,
            "mean_service_level_percentage": 97.1,
            "total_cost_std": 4.5,
            "cvar_95_total_cost": 132.0,
        }
        assert [item["status"] for item in experiment_statuses.json()] == [
            "DRAFT",
            "DEVELOP",
            "EVALUATE",
            "JUDGE",
            "SUCCESS",
            "FAIL",
        ]
        assert experiment_statuses.json()[-1]["terminal"] is True
        assert experiment_statuses.json()[-1]["tone"] == "danger"
        assert [item["key"] for item in experiment_metrics.json()] == [
            "mean_total_cost",
            "mean_fill_rate_percentage",
            "mean_service_level_percentage",
            "total_cost_std",
            "cvar_95_total_cost",
        ]
        assert client.get(f"/api/experiments/{experiment_id}").json()["experiment"]["id"] == experiment_id
        assert job_detail.status_code == 200
        assert job_detail.json()["job"]["prompt"] == "Implement the baseline policy."
        assert job_detail.json()["job"]["response"] == "Created the policy and validated it."
        assert set(job_detail.json()) == {"job", "activity", "pending_permissions", "steering_status"}
        assert job_detail.json()["steering_status"] == {
            "supported": False, "connection_generation": None, "reason": "The run is not running.",
        }
        assert permission_resolution.json() == {
            "permission_id": "permission-1",
            "option_id": "allow-once",
        }
        assert service._subagents.permission_resolution == (job_id, "permission-1", "allow-once")
        assert "data-permission-option-id" in dashboard_script.text
        assert "/permissions/${encodeURIComponent(permissionId)}" in dashboard_script.text
        assert client.get("/api/subagent-jobs/missing").status_code == 404
        assert client.get("/api/experiments/missing").status_code == 404
        assert client.get("/health").json() == {"status": "healthy"}
        assert client.get("/ready").status_code == 503
        assert "/mcp" in mounts
        assert "/mcp-judge" in mounts
        assert mcp_initialize.status_code == 200
        assert '"name":"Inventory Agent Tools"' in mcp_initialize.text
        # The judge endpoint serves only a live judge run's credential.
        assert judge_initialize.status_code == 401
        assert JUDGE_TOKEN_HEADER in judge_initialize.json()["detail"]


def test_api_groups_evaluation_jobs_by_role_and_reports_their_activity(tmp_path: Path, monkeypatch) -> None:
    """Process evaluations expose their backend and separate API history."""
    service, _ = _api_service(tmp_path, monkeypatch)
    subagents = service._subagents
    developer_job = next(iter(subagents.jobs.values()))  # type: ignore[attr-defined]
    experiment_id = str(developer_job.launch_metadata["experiment_id"])
    evaluation_job = SubagentJob(
        subagent="evaluator",
        status=SubagentJobStatus.RUNNING,
        prompt="Evaluate the frozen policy bundle.",
        launch_metadata={
            "experiment_id": experiment_id,
            EXPERIMENT_JOB_ROLE_METADATA_KEY: "evaluator",
        },
    )
    unrelated_job = SubagentJob(
        subagent="evaluator",
        prompt="Evaluate another experiment.",
        launch_metadata={
            "experiment_id": "another-experiment",
            EXPERIMENT_JOB_ROLE_METADATA_KEY: "evaluator",
        },
    )
    subagents.jobs[evaluation_job.run_id] = evaluation_job  # type: ignore[attr-defined]
    subagents.jobs[unrelated_job.run_id] = unrelated_job  # type: ignore[attr-defined]

    with TestClient(service.app) as client:
        response = client.get(f"/api/experiments/{experiment_id}")
        job_response = client.get(f"/api/subagent-jobs/{evaluation_job.run_id}")
        summaries = client.get("/api/experiments").json()

    assert response.status_code == 200
    activity = response.json()
    assert [job["run_id"] for job in activity["developer_jobs"]] == [developer_job.run_id]
    assert [job["run_id"] for job in activity["evaluator_jobs"]] == [evaluation_job.run_id]
    assert activity["evaluator_jobs"][0]["subagent"] == "evaluator"
    assert activity["experiment"]["is_running"] is True
    assert summaries[0]["is_running"] is True
    assert job_response.status_code == 200
    assert job_response.json()["job"]["launch_metadata"][EXPERIMENT_JOB_ROLE_METADATA_KEY] == "evaluator"


def test_api_pages_subagent_job_activity(tmp_path: Path, monkeypatch) -> None:
    """Earlier activity is read in pages before a sequence."""
    service, _ = _api_service(tmp_path, monkeypatch)
    subagents = service._subagents
    job = next(iter(subagents.jobs.values()))  # type: ignore[attr-defined]
    subagents.activity[job.run_id] = [  # type: ignore[attr-defined]
        SubagentActivity(
            run_id=job.run_id,
            thread_id="thread-1",
            sequence=sequence,
            kind=SubagentActivityKind.TOOL,
            message=f"step-{sequence}",
        )
        for sequence in range(1, 6)
    ]

    with TestClient(service.app) as client:
        page = client.get(f"/api/subagent-jobs/{job.run_id}/activity", params={"before": 4, "limit": 2})
        missing = client.get("/api/subagent-jobs/missing/activity")
        invalid = client.get(f"/api/subagent-jobs/{job.run_id}/activity", params={"limit": 0})

    assert page.status_code == 200
    assert [item["message"] for item in page.json()] == ["step-2", "step-3"]
    assert missing.status_code == 404
    assert invalid.status_code == 422


def test_api_marks_experiments_awaiting_subagent_approval(tmp_path: Path, monkeypatch) -> None:
    """Experiment summaries identify jobs paused for a user permission choice."""
    service, _ = _api_service(tmp_path, monkeypatch)
    subagents = service._subagents
    job = next(iter(subagents.jobs.values()))  # type: ignore[attr-defined]
    job.status = SubagentJobStatus.RUNNING
    job.thread_id = "thread-1"
    subagents.activity[job.run_id] = [  # type: ignore[attr-defined]
        SubagentActivity(
            run_id=job.run_id,
            thread_id=job.thread_id,
            sequence=1,
            kind=SubagentActivityKind.PERMISSION,
            message="Install dependency",
            tool_call_id="tool-1",
            tool_status="pending",
            permission_id="permission-1",
            permission_options=[
                SubagentPermissionOption(option_id="allow-once", name="Allow once", kind="allow_once")
            ],
        )
    ]

    with TestClient(service.app) as client:
        experiments = client.get("/api/experiments").json()
        activity = client.get(f"/api/experiments/{job.launch_metadata['experiment_id']}").json()
        job_detail = client.get(f"/api/subagent-jobs/{job.run_id}").json()

    assert experiments[0]["is_awaiting_approval"] is True
    assert activity["experiment"]["is_awaiting_approval"] is True
    # The job detail lists unanswered requests apart from the latest activity page.
    assert [item["permission_id"] for item in job_detail["pending_permissions"]] == ["permission-1"]


@pytest.mark.parametrize("subagent", ["developer", "evaluator"])
def test_api_dispatches_workers_through_shared_experiment_operations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    subagent: str,
) -> None:
    """Dashboard dispatch uses the same durable jobs and receipts as MCP, and clears a block."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    _block(service, experiment.id, ExperimentStatus.DEVELOP)
    if subagent == "developer":
        arguments = {
            "subagent": "developer",
            "message": "Continue the approved plan.",
            "message_id": "dispatch-message-1",
            "thread_id": "developer-thread",
        }
    else:
        assert experiment.run_dir_path is not None
        bundle = service._experiments.artifact_path(experiment.run_dir_path / "policy-bundle")
        bundle.mkdir()
        (bundle / "model.bin").write_bytes(b"Frozen candidate")
        arguments = {
            "subagent": "evaluator", "message": "Evaluate the current candidate.", "message_id": "dispatch-message-1",
        }

    with TestClient(service.app) as client:
        response = client.post(f"/api/experiments/{experiment.id}/dispatch", json=arguments)
        retried = client.post(f"/api/experiments/{experiment.id}/dispatch", json=arguments)

    assert response.status_code == 200, response.text
    assert retried.status_code == 200, retried.text
    assert retried.json()["job"]["run_id"] == response.json()["job"]["run_id"]
    payload = response.json()
    assert set(payload) == {"experiment", "job", "message"}
    assert payload["job"]["subagent"] == subagent
    assert payload["job"]["launch_metadata"]["experiment_id"] == experiment.id
    assert payload["experiment"]["status"] == ("DEVELOP" if subagent == "developer" else "EVALUATE")
    assert payload["experiment"]["metrics"] == {}
    assert payload["job"]["messages"] == payload["experiment"]["messages"]
    assert payload["job"]["messages"][-1]["content"] == arguments["message"]
    assert payload["job"]["messages"][-1]["author"] == "user"
    assert "asynchronously" in payload["message"]
    assert payload["experiment"]["block"] is None
    if subagent == "developer":
        assert payload["job"]["thread_id"] == "developer-thread"
        assert payload["job"]["messages"][-1]["content"] == "Continue the approved plan."
    else:
        assert payload["experiment"]["evaluation"]["run_dir_path"] == str(experiment.run_dir_path)
        assert payload["experiment"]["evaluation"]["src_dir_path"] == str(experiment.src_dir_path)


@pytest.mark.parametrize(
    ("arguments", "expected_status"),
    [
        ({}, 422),
        ({"subagent": "success"}, 422),
        ({"subagent": "developer", "message": "Implement.", "status": "SUCCESS"}, 422),
        ({"subagent": "developer", "message": "   "}, 409),
        ({"subagent": "developer", "message": "Implement.", "inputs": {}}, 422),
        ({"subagent": "evaluator", "inputs": {"policy_bundle": "old-candidate"}}, 422),
        ({"subagent": "evaluator", "message": "   "}, 409),
        ({"subagent": "evaluator", "thread_id": "developer-thread"}, 409),
    ],
)
def test_api_dispatch_rejects_invalid_arguments_without_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arguments: dict[str, object],
    expected_status: int,
) -> None:
    """Invalid drops cannot dispatch a job, clear a block, or change experiment evidence."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    original_jobs = service._subagents.list_jobs()

    with TestClient(service.app) as client:
        response = client.post(f"/api/experiments/{experiment.id}/dispatch", json=arguments)

    assert response.status_code == expected_status
    if expected_status == 409:
        assert isinstance(response.json()["detail"], str)
        assert response.json()["detail"]
    assert service._experiments.get(experiment.id) == experiment
    assert service._subagents.list_jobs() == original_jobs


def test_api_dispatch_returns_missing_experiment_and_backend_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Service failures retain their HTTP status and original messages."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    subagents = service._subagents
    subagents.dispatch = AsyncMock(  # type: ignore[method-assign]
        side_effect=SubagentNotConnectedError("Developer backend could not initialize.")
    )

    with TestClient(service.app) as client:
        missing = client.post(
            "/api/experiments/missing/dispatch",
            json={"subagent": "developer", "message": "Implement."},
        )
        unavailable = client.post(
            f"/api/experiments/{experiment.id}/dispatch",
            json={"subagent": "developer", "message": "Implement."},
        )

    assert missing.status_code == 404
    assert "missing" in missing.json()["detail"]
    assert unavailable.status_code == 503
    assert unavailable.json()["detail"] == "Developer backend could not initialize."
    saved = service._experiments.get(experiment.id)
    assert saved.status == experiment.status
    assert saved.metrics == experiment.metrics
    assert saved.evaluation == experiment.evaluation
    assert saved.messages[-1].author == "user"
    assert saved.messages[-1].content == "Implement."


def test_api_dispatch_does_not_treat_unexpected_errors_as_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unexpected service failures retain their server-error status."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    service._subagents.dispatch = AsyncMock(  # type: ignore[method-assign]
        side_effect=KeyError("unexpected internal lookup"),
    )

    with TestClient(service.app, raise_server_exceptions=False) as client:
        response = client.post(
            f"/api/experiments/{experiment.id}/dispatch",
            json={"subagent": "developer", "message": "Implement."},
        )

    assert response.status_code == 500


def test_api_messages_persist_without_dispatch_and_deduplicate_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retried send retains one message and leaves the board and workers alone."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    jobs = service._subagents.list_jobs()
    arguments = {"content": "Use the smaller network in the next run.", "message_id": "user-message-1"}

    with TestClient(service.app) as client:
        first = client.post(f"/api/experiments/{experiment.id}/messages", json=arguments)
        retried = client.post(f"/api/experiments/{experiment.id}/messages", json=arguments)
        activity = client.get(f"/api/experiments/{experiment.id}").json()

    assert first.status_code == retried.status_code == 200
    assert first.json() == retried.json()
    assert first.json()["author"] == "user"
    assert first.json()["content"] == arguments["content"]
    assert activity["messages"] == activity["experiment"]["messages"]
    assert [message["id"] for message in activity["messages"]].count("user-message-1") == 1
    assert any(message["author"] == "developer" for message in activity["messages"])
    assert activity["experiment"]["status"] == experiment.status.value
    assert service._subagents.list_jobs() == jobs


def test_api_reads_conversation_pages_and_validates_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Clients can retrieve old text without dispatching or receiving unlimited history."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    url = f"/api/experiments/{experiment.id}/messages"

    with TestClient(service.app) as client:
        client.post(url, json={"content": "A saved user instruction."})
        first = client.get(url, params={"limit": 10})
        assert first.status_code == 200
        page = first.json()
        assert len(page["text"]) == 10
        assert page["next_offset"] == 10
        following = client.get(url, params={"offset": 10, "limit": 10}).json()
        assert following["offset"] == 10
        assert client.get(url, params={"offset": -1}).status_code == 422
        assert client.get(url, params={"limit": 40_001}).status_code == 422
        assert client.get(url, params={"limit": 0}).status_code == 422
        assert client.get("/api/experiments/missing/messages").status_code == 404


@pytest.mark.parametrize("arguments", [{"content": "   "}, {"content": ""}, {"content": "Hi", "author": "judge"}])
def test_api_rejects_empty_or_forged_conversation_messages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arguments: dict[str, str],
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


def test_api_cancels_experiment_and_active_subagents(tmp_path: Path, monkeypatch) -> None:
    """The Dashboard API stops linked work and moves an experiment to failed."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    _block(service, experiment.id, ExperimentStatus.DEVELOP)
    subagents = service._subagents
    job = SubagentJob(
        subagent="developer",
        thread_id="active-thread",
        status=SubagentJobStatus.RUNNING,
        prompt="Continue development.",
        launch_metadata={
            "experiment_id": experiment.id,
            EXPERIMENT_JOB_ROLE_METADATA_KEY: "developer",
        },
    )
    subagents.jobs[job.run_id] = job  # type: ignore[attr-defined]

    with TestClient(service.app) as client:
        response = client.post(f"/api/experiments/{experiment.id}/cancel")
        activity = client.get(f"/api/experiments/{experiment.id}").json()
        missing = client.post("/api/experiments/missing/cancel")

    assert response.status_code == 200
    assert response.json()["status"] == "FAIL"
    assert activity["experiment"]["status"] == "FAIL"
    assert activity["experiment"]["is_running"] is False
    assert job.status is SubagentJobStatus.CANCELLED
    assert subagents.stopped_threads == [("developer", "active-thread")]  # type: ignore[attr-defined]
    assert response.json()["block"] is None
    assert activity["experiment"]["is_blocked"] is False
    assert missing.status_code == 404


def test_api_returns_subagent_connection_diagnostics(tmp_path: Path, monkeypatch) -> None:
    """The HTTP API exposes backend connection failures as service-unavailable details."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    experiment.status = ExperimentStatus.DEVELOP
    service._experiments._registry.save(experiment)
    subagents = service._subagents
    job = SubagentJob(
        subagent="developer",
        thread_id="active-thread",
        status=SubagentJobStatus.RUNNING,
        prompt="Continue development.",
        launch_metadata={
            "experiment_id": experiment.id,
            EXPERIMENT_JOB_ROLE_METADATA_KEY: "developer",
        },
    )
    subagents.jobs[job.run_id] = job  # type: ignore[attr-defined]
    error = SubagentNotConnectedError(
        "ACP initialization failed for subagent developer: Connection closed\n"
        "ACP subprocess stderr:\nnpm error package not found"
    )
    subagents.stop_thread = AsyncMock(side_effect=error)  # type: ignore[method-assign]

    with TestClient(service.app, raise_server_exceptions=False) as client:
        response = client.post(f"/api/experiments/{experiment.id}/cancel")

    assert response.status_code == 503
    assert "Connection closed" in response.json()["detail"]
    assert "npm error package not found" in response.json()["detail"]


def test_api_restarts_terminal_experiment(tmp_path: Path, monkeypatch) -> None:
    """The Dashboard API resets a completed experiment to a clean draft."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    assert experiment.status is ExperimentStatus.SUCCESS
    assert experiment.metrics["mean_total_cost"] is not None

    with TestClient(service.app) as client:
        response = client.post(f"/api/experiments/{experiment.id}/restart")
        activity = client.get(f"/api/experiments/{experiment.id}").json()
        missing = client.post("/api/experiments/missing/restart")

    assert response.status_code == 200
    assert response.json()["status"] == "DRAFT"
    assert response.json()["metrics"] == {}
    assert response.json()["evaluation"] is None
    assert activity["experiment"]["status"] == "DRAFT"
    assert missing.status_code == 404


@pytest.mark.parametrize("active_status", [ExperimentStatus.DEVELOP, ExperimentStatus.EVALUATE])
def test_api_restart_stops_active_workers_and_returns_clean_draft(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    active_status: ExperimentStatus,
) -> None:
    """Dragging active work into draft stops its worker and clears current results."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    assert experiment.evaluation is not None
    assert experiment.run_dir_path is not None
    previous_receipt = service._experiments.artifact_path(
        experiment.run_dir_path / "fixture-evaluation/evaluation.json",
    )
    receipt_bytes = previous_receipt.read_bytes()
    # Seed the fixture before TestClient starts its event loop.
    experiment.status = active_status
    service._experiments._registry.save(experiment)
    role = "developer" if active_status is ExperimentStatus.DEVELOP else "evaluator"
    active_job = SubagentJob(
        subagent=role,
        thread_id=f"active-{role}",
        status=SubagentJobStatus.RUNNING,
        prompt="Existing work.",
        launch_metadata={"experiment_id": experiment.id, EXPERIMENT_JOB_ROLE_METADATA_KEY: role},
    )
    service._subagents.jobs[active_job.run_id] = active_job  # type: ignore[attr-defined]

    with TestClient(service.app) as client:
        response = client.post(f"/api/experiments/{experiment.id}/restart")
        activity = client.get(f"/api/experiments/{experiment.id}").json()

    assert response.status_code == 200
    assert response.json()["status"] == "DRAFT"
    assert response.json()["metrics"] == {}
    assert response.json()["evaluation"] is None
    assert active_job.status is SubagentJobStatus.CANCELLED
    assert activity["experiment"]["is_running"] is False
    assert previous_receipt.read_bytes() == receipt_bytes
    assert response.json()["block"] is None
    assert response.json()["generation"] == experiment.generation + 1


def test_api_deletes_experiment_record_without_artifacts(tmp_path: Path, monkeypatch) -> None:
    """The Dashboard API removes only the selected idle experiment record."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    artifact_paths = (experiment.src_dir_path, experiment.run_dir_path, experiment.report_md_path)

    with TestClient(service.app) as client:
        response = client.delete(f"/api/experiments/{experiment.id}")
        experiments = client.get("/api/experiments").json()
        missing = client.delete("/api/experiments/missing")

    assert response.status_code == 200
    assert response.json() == {
        "deleted": True,
        "experiment_id": experiment.id,
        "artifacts_preserved": True,
    }
    assert experiments == []
    assert all(path is not None and path.exists() for path in artifact_paths)
    assert missing.status_code == 404


def test_api_reports_an_experiment_block_and_retries_its_stage(tmp_path: Path, monkeypatch) -> None:
    """Summaries expose the stage block, and the retry route dispatches the stage's role once."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    _block(service, experiment.id, ExperimentStatus.DEVELOP, reason="The cluster credentials expired.")

    with TestClient(service.app) as client:
        summaries = client.get("/api/experiments").json()
        detail = client.get(f"/api/experiments/{experiment.id}").json()
        retried = client.post(f"/api/experiments/{experiment.id}/retry")
        after = client.get(f"/api/experiments/{experiment.id}").json()
        repeated = client.post(f"/api/experiments/{experiment.id}/retry")
        missing = client.post("/api/experiments/missing/retry")

    for summary in (summaries[0], detail["experiment"]):
        assert summary["is_blocked"] is True
        assert summary["status"] == "DEVELOP"
        assert set(summary["block"]) == {"stage", "reason", "retry_role", "created_at"}
        assert summary["block"]["stage"] == "DEVELOP"
        assert summary["block"]["reason"] == "The cluster credentials expired."
        assert summary["block"]["retry_role"] == "developer"
    assert "blocked_judge_items" not in detail
    assert retried.status_code == 200, retried.text
    job = retried.json()
    assert job["subagent"] == "developer"
    assert job["launch_metadata"][EXPERIMENT_JOB_ROLE_METADATA_KEY] == "developer"
    assert after["experiment"]["is_blocked"] is False
    assert after["experiment"]["block"] is None
    assert after["experiment"]["current_run_id"] == job["run_id"]
    assert repeated.status_code == 409
    assert "not blocked" in repeated.json()["detail"]
    assert missing.status_code == 404


def test_api_removed_judge_inbox_routes(tmp_path: Path, monkeypatch) -> None:
    """The judge inbox and its recovery route no longer exist."""
    service, _ = _api_service(tmp_path, monkeypatch)

    with TestClient(service.app) as client:
        response = client.post("/api/judge-inbox/event-1/resume")

    assert response.status_code in {404, 405}
    assert not [route for route in service.app.routes if "judge-inbox" in getattr(route, "path", "")]


def test_api_lifecycle_controls_readiness_and_server(tmp_path: Path, monkeypatch) -> None:
    """Starting and closing the service controls Uvicorn and readiness."""
    service, event_bus = _api_service(tmp_path, monkeypatch)
    monkeypatch.setattr("inventory_arena.services.api.service._EmbeddedUvicornServer", _FakeServer)

    async def run() -> None:
        await service.start()
        assert service._server is not None
        assert service._server.config.access_log is True
        assert service._server.config.log_config is None
        server_stopped = asyncio.create_task(service.wait_until_stopped())
        transport = httpx.ASGITransport(app=service.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Serving is not enough: completed runs must also advance their experiments.
            assert (await client.get("/ready")).status_code == 503
            service._experiments.start_progression()
            response = await client.get("/ready")
            service._experiments.stop_progression()
            assert (await client.get("/ready")).status_code == 503
        stopped = event_bus.wait_for("api.stop")
        await service.close()
        await server_stopped

        assert response.status_code == 200
        assert response.json() == {"status": "ready"}
        assert (await stopped).topic == "api.stop"

    asyncio.run(run())


def test_api_translates_uvicorn_bind_failure(tmp_path: Path, monkeypatch) -> None:
    """Uvicorn process exits become actionable API startup errors."""
    service, _ = _api_service(tmp_path, monkeypatch)

    async def fail_serve(self: _FakeServer) -> None:
        raise SystemExit(1)

    monkeypatch.setattr(_FakeServer, "serve", fail_serve)
    monkeypatch.setattr("inventory_arena.services.api.service._EmbeddedUvicornServer", _FakeServer)

    with pytest.raises(RuntimeError, match=r"could not bind to 127\.0\.0\.1:57341.*already be in use"):
        asyncio.run(service.start())
    assert service._started is False


def test_embedded_uvicorn_does_not_capture_process_signals(monkeypatch) -> None:
    """The embedded server leaves Ctrl-C ownership with Inventory Agent."""

    def fail_capture_signals(self: object) -> None:
        raise AssertionError("Uvicorn signal capture must remain disabled")

    monkeypatch.setattr("uvicorn.Server.capture_signals", fail_capture_signals)
    server = _EmbeddedUvicornServer(uvicorn.Config("inventory_arena.services.api.service:APIService"))

    with server.capture_signals():
        pass


def test_api_streams_all_event_bus_events(tmp_path: Path, monkeypatch) -> None:
    """The SSE stream forwards arbitrary application events."""
    service, event_bus = _api_service(tmp_path, monkeypatch)

    # Prevent code-server and similar proxies from compressing and buffering SSE chunks.
    events_route = next(
        route for route in service.app.routes if isinstance(route, APIRoute) and route.path == "/events"
    )
    events_response = asyncio.run(events_route.endpoint(Request({"type": "http", "method": "GET", "path": "/events"})))
    assert isinstance(events_response, StreamingResponse)
    assert events_response.headers["cache-control"] == "no-cache, no-transform"

    async def receive() -> dict[str, str]:
        await asyncio.Future()
        return {"type": "http.disconnect"}

    async def run() -> None:
        request = Request({"type": "http", "method": "GET", "path": "/events", "headers": []}, receive)
        stream = service._event_stream(request)
        connected = await anext(stream)
        next_event = asyncio.create_task(anext(stream))
        while not service._event_queues:
            await asyncio.sleep(0)

        _TestEvent({"value": 7}).publish(event_bus)
        await wait_for_callbacks(event_bus)
        chunk = await next_event
        await stream.aclose()

        assert connected == ": connected\n\n"
        assert "event: core.test" in chunk
        assert 'data: {"topic":"core.test","payload":{"value":7}}' in chunk
        assert not service._event_queues

    asyncio.run(run())


def test_packaged_research_experiment_dashboard(tmp_path: Path) -> None:
    """The example Dashboard exposes four portable reports/plans with no worker history."""
    import json
    import shutil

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
    experiments = ExperimentService.from_config(registry_path=registry, repo_root=tmp_path)
    api = APIService(
        config=APIConfig(),
        experiments=experiments,
        subagents=_FakeSubagentService(),  # type: ignore[arg-type]
        event_bus=EventBus(),
    )
    with TestClient(api.app) as client:
        assert client.get("/").status_code == 200
        response = client.get("/api/experiments")
        assert response.status_code == 200
        entries = response.json()
        assert len(entries) == 4
        assert len([entry for entry in entries if entry["parent_id"] is None]) == 1
        for entry in entries:
            detail = client.get(f"/api/experiments/{entry['id']}")
            assert detail.status_code == 200
            body = detail.json()
            assert "## Abstract" in body["report_markdown"]
            assert "Objective" in body["plan_markdown"]
            assert body["developer_jobs"] == []
            assert body["evaluator_jobs"] == []


def test_api_lists_the_judge_column_between_evaluate_and_success(tmp_path: Path, monkeypatch) -> None:
    """The Board's Judge column is a nonterminal status labeled Judge."""
    service, _ = _api_service(tmp_path, monkeypatch)

    with TestClient(service.app) as client:
        statuses = client.get("/api/experiment-statuses").json()

    assert [(item["status"], item["label"], item["terminal"]) for item in statuses] == [
        ("DRAFT", "Draft", False),
        ("DEVELOP", "Develop", False),
        ("EVALUATE", "Evaluate", False),
        ("JUDGE", "Judge", False),
        ("SUCCESS", "Success", True),
        ("FAIL", "Fail", True),
    ]


@pytest.mark.parametrize(
    ("judge_status", "current", "judging", "queued"),
    [
        (SubagentJobStatus.RUNNING, True, True, False),
        (SubagentJobStatus.WAITING, True, True, False),
        (SubagentJobStatus.PENDING, True, False, True),
        (SubagentJobStatus.DONE, True, False, False),
        (SubagentJobStatus.RUNNING, False, False, False),
        (SubagentJobStatus.PENDING, False, False, False),
    ],
)
def test_api_reports_only_a_running_current_review_as_judging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    judge_status: SubagentJobStatus,
    current: bool,
    judging: bool,
    queued: bool,
) -> None:
    """Judge runs are listed separately and never count as developer or evaluator work.

    A current review that is still pending, for example behind the concurrency
    limit, is reported as queued rather than judging.
    """
    service, _ = _api_service(tmp_path, monkeypatch)
    judge = _add_job(service, "judge", judge_status, thread_id="judge-session-1", current=current)
    experiment_id = str(judge.launch_metadata["experiment_id"])

    with TestClient(service.app) as client:
        summary = client.get("/api/experiments").json()[0]
        detail = client.get(f"/api/experiments/{experiment_id}").json()

    for record in (summary, detail["experiment"]):
        assert record["is_judging"] is judging
        assert record["is_review_queued"] is queued
        assert record["is_running"] is False
        assert record["is_blocked"] is False
        assert {
            "status", "metrics", "provisional_metrics", "block", "is_running", "is_judging", "is_review_queued",
            "is_blocked",
            "is_awaiting_approval", "current_run_id", "evaluation_send_backs", "review_send_backs",
            "judge_reruns", "judge_action",
        } <= set(record)
    assert [job["run_id"] for job in detail["judge_jobs"]] == [judge.run_id]
    assert all(job["run_id"] != judge.run_id for job in detail["developer_jobs"] + detail["evaluator_jobs"])


def test_api_reports_developer_and_evaluator_work_as_running(tmp_path: Path, monkeypatch) -> None:
    """Running work that can change the candidate or its evidence sets is_running."""
    service, _ = _api_service(tmp_path, monkeypatch)
    _add_job(service, "developer", SubagentJobStatus.PENDING, current=True)

    with TestClient(service.app) as client:
        summary = client.get("/api/experiments").json()[0]

    assert (summary["is_running"], summary["is_judging"]) == (True, False)


def test_api_steers_a_running_job_and_maps_errors(tmp_path: Path, monkeypatch) -> None:
    """Steering records the user message once, returns its delivery, and reports why a run cannot accept it."""
    service, _ = _api_service(tmp_path, monkeypatch)
    developer = _add_job(service, "developer", SubagentJobStatus.RUNNING, current=True)
    evaluator = _add_job(service, "evaluator", SubagentJobStatus.RUNNING, thread_id="evaluator-thread")
    ended = next(job for job in service._subagents.jobs.values() if job.status is SubagentJobStatus.DONE)  # type: ignore[attr-defined]
    experiment_id = str(developer.launch_metadata["experiment_id"])
    url = f"/api/subagent-jobs/{developer.run_id}/steer"
    body = {"content": "Use the smaller network.", "message_id": "steer-1"}

    with TestClient(service.app) as client:
        first = client.post(url, json=body)
        repeated = client.post(url, json=body)
        detail = client.get(f"/api/subagent-jobs/{developer.run_id}").json()
        messages = client.get(f"/api/experiments/{experiment_id}").json()["messages"]
        evaluator_response = client.post(
            f"/api/subagent-jobs/{evaluator.run_id}/steer", json={"content": "Faster.", "message_id": "steer-2"},
        )
        ended_response = client.post(
            f"/api/subagent-jobs/{ended.run_id}/steer", json={"content": "Too late.", "message_id": "steer-3"},
        )
        missing = client.post("/api/subagent-jobs/missing/steer", json={"content": "Hello.", "message_id": "steer-4"})
        blank = client.post(url, json={"content": "   ", "message_id": "steer-5"})
        incomplete = client.post(url, json={"content": "No message ID."})
        conflict = client.post(url, json={"content": "Different text.", "message_id": "steer-1"})
        service._subagents.steering_error = SubagentServiceClosingError(  # type: ignore[attr-defined]
            "Arena is shutting down; the subagent service accepts no new work."
        )
        closing = client.post(url, json={"content": "During shutdown.", "message_id": "steer-6"})

    assert first.status_code == 200, first.text
    assert repeated.json() == first.json()
    delivery = first.json()
    assert (delivery["message_id"], delivery["content"], delivery["outcome"]) == (
        "steer-1", "Use the smaller network.", "injected",
    )
    assert delivery["connection_generation"] == 2
    assert detail["job"]["steering"] == [delivery]
    assert detail["steering_status"] == {"supported": True, "connection_generation": 2, "reason": None}
    steered = [message for message in messages if message["id"] == "steer-1"]
    assert [(message["author"], message["content"], message["run_id"]) for message in steered] == [
        ("user", "Use the smaller network.", None),
    ]
    assert evaluator_response.status_code == 409
    assert "evaluator" in evaluator_response.json()["detail"]
    assert ended_response.status_code == 409
    assert not [message for message in messages if message["id"] in {"steer-2", "steer-3"}]
    assert missing.status_code == 404
    assert blank.status_code == 400
    assert incomplete.status_code == 422
    assert conflict.status_code == 409
    assert closing.status_code == 503
    assert developer.status is SubagentJobStatus.RUNNING
    assert service._experiments.get(experiment_id).current_run_id == developer.run_id


def test_api_stop_and_send_replaces_a_running_developer(tmp_path: Path, monkeypatch) -> None:
    """Stop and send supersedes the run and resumes its thread with the message, once per message ID."""
    service, _ = _api_service(tmp_path, monkeypatch)
    developer = _add_job(service, "developer", SubagentJobStatus.RUNNING, current=True)
    url = f"/api/subagent-jobs/{developer.run_id}/stop-and-send"
    body = {"content": "Stop tuning and export the bundle.", "message_id": "send-1"}

    with TestClient(service.app) as client:
        response = client.post(url, json=body)
        repeated = client.post(url, json=body)
        missing = client.post("/api/subagent-jobs/missing/stop-and-send", json=body)
        blank = client.post(url, json={"content": "  ", "message_id": "send-3"})
        evaluator = _add_job(service, "evaluator", SubagentJobStatus.RUNNING, thread_id="evaluator-thread")
        evaluator_response = client.post(
            f"/api/subagent-jobs/{evaluator.run_id}/stop-and-send", json={"content": "Stop.", "message_id": "send-2"},
        )

    assert response.status_code == 200, response.text
    assert set(response.json()) == {"job"}
    job = response.json()["job"]
    assert job["run_id"] != developer.run_id
    assert job["subagent"] == "developer"
    assert job["thread_id"] == developer.thread_id
    assert job["messages"][-1]["id"] == "send-1"
    assert job["messages"][-1]["content"] == body["content"]
    assert developer.status is SubagentJobStatus.CANCELLED
    assert developer.superseded
    assert repeated.status_code == 200
    assert repeated.json()["job"]["run_id"] == job["run_id"]
    assert evaluator_response.status_code == 409
    assert evaluator.status is SubagentJobStatus.RUNNING
    assert missing.status_code == 404
    assert blank.status_code == 400
    experiment = service._experiments.get(str(developer.launch_metadata["experiment_id"]))
    assert experiment.current_run_id == job["run_id"]
    assert [message.id for message in experiment.messages].count("send-1") == 1


def test_api_stop_and_send_rejects_a_judge_that_already_acted(tmp_path: Path, monkeypatch) -> None:
    """A review that applied its lifecycle action is not replaced."""
    service, _ = _api_service(tmp_path, monkeypatch)
    judge = _add_job(service, "judge", SubagentJobStatus.RUNNING, thread_id="judge-session-1", current=True)
    registry = service._experiments._registry
    stored = registry.get(str(judge.launch_metadata["experiment_id"]))
    assert stored is not None
    stored.judge_action = JudgeAction(run_id=judge.run_id, tool="block_experiment")
    registry.save(stored)

    with TestClient(service.app) as client:
        response = client.post(
            f"/api/subagent-jobs/{judge.run_id}/stop-and-send",
            json={"content": "Look again.", "message_id": "send-judge"},
        )

    assert response.status_code == 409
    assert "already applied block_experiment" in response.json()["detail"]
    assert judge.status is SubagentJobStatus.RUNNING


_MCP_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
_INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test-judge", "version": "1"},
    },
}


def test_api_judge_endpoint_requires_a_live_judge_credential(tmp_path: Path, monkeypatch) -> None:
    """Only a live judge run's credential reaches the judge tools; OAuth discovery answers 404."""
    service, _ = _api_service(tmp_path, monkeypatch)
    judge = _add_job(service, "judge", SubagentJobStatus.RUNNING, thread_id="judge-session-1", current=True)
    ended = _add_job(service, "judge", SubagentJobStatus.DONE, thread_id="judge-session-0")
    service._subagents.judge_tokens.update({"live": judge.run_id, "revoked": ended.run_id})  # type: ignore[attr-defined]
    discovery_paths = (
        "/.well-known/oauth-protected-resource/mcp-judge/",
        "/mcp-judge/.well-known/oauth-protected-resource",
        "/.well-known/oauth-protected-resource",
        "/.well-known/oauth-authorization-server/mcp-judge/",
        "/.well-known/openid-configuration/mcp-judge/",
        "/mcp-judge/.well-known/openid-configuration",
        "/.well-known/oauth-authorization-server",
    )

    with TestClient(service.app) as client:
        missing = client.post("/mcp-judge/", headers=_MCP_HEADERS, json=_INITIALIZE)
        invalid = client.post("/mcp-judge/", headers={**_MCP_HEADERS, JUDGE_TOKEN_HEADER: "invalid"}, json=_INITIALIZE)
        revoked = client.post("/mcp-judge/", headers={**_MCP_HEADERS, JUDGE_TOKEN_HEADER: "revoked"}, json=_INITIALIZE)
        accepted = client.post("/mcp-judge/", headers={**_MCP_HEADERS, JUDGE_TOKEN_HEADER: "live"}, json=_INITIALIZE)
        discovery = [
            client.get(path, headers={JUDGE_TOKEN_HEADER: token})
            for path in discovery_paths
            for token in ("live", "invalid")
        ]

    for rejected in (missing, invalid, revoked):
        assert rejected.status_code == 401
        assert JUDGE_TOKEN_HEADER in rejected.json()["detail"]
    assert accepted.status_code == 200, accepted.text
    assert '"name":"Inventory Agent Judge Tools"' in accepted.text
    assert [response.status_code for response in discovery] == [404] * len(discovery)
    assert all("Inventory Lab Experiments" not in response.text for response in discovery)


def test_api_streams_block_and_steering_events(tmp_path: Path, monkeypatch) -> None:
    """Experiment blocks and steering deliveries reach Dashboard subscribers."""
    service, event_bus = _api_service(tmp_path, monkeypatch)

    async def receive() -> dict[str, str]:
        await asyncio.Future()
        return {"type": "http.disconnect"}

    async def run() -> list[str]:
        request = Request({"type": "http", "method": "GET", "path": "/events", "headers": []}, receive)
        stream = service._event_stream(request)
        await anext(stream)
        first = asyncio.create_task(anext(stream))
        while not service._event_queues:
            await asyncio.sleep(0)
        ExperimentBlocked({"id": "experiment-1", "block": {"stage": "JUDGE"}}).publish(event_bus)
        JobSteering({"run_id": "run-1", "experiment_id": "experiment-1", "delivery": {"outcome": "injected"}}).publish(
            event_bus,
        )
        await wait_for_callbacks(event_bus)
        received = [await first, await anext(stream)]
        await stream.aclose()
        return received

    blocked, steering = asyncio.run(run())

    assert blocked.startswith("event: experiments.blocked\n")
    assert '"block":{"stage":"JUDGE"}' in blocked
    assert steering.startswith("event: subagents.job-steering\n")
    assert '"delivery":{"outcome":"injected"}' in steering


def test_api_conversation_includes_arena_messages(tmp_path: Path, monkeypatch) -> None:
    """Messages that Arena writes for automatic progression are part of the public conversation."""
    service, _ = _api_service(tmp_path, monkeypatch)
    registry = service._experiments._registry
    experiment = service._experiments.list_all()[0]
    stored = registry.get(experiment.id)
    assert stored is not None
    content = "Arena returned this experiment to development."
    stored.messages = [*stored.messages, ConversationMessage(author="arena", content=content)]
    registry.save(stored)

    with TestClient(service.app) as client:
        messages = client.get(f"/api/experiments/{experiment.id}").json()["messages"]

    assert (messages[-1]["author"], messages[-1]["content"]) == ("arena", content)


@pytest.mark.parametrize(
    ("error", "status_code"),
    [
        (RuntimeError("ACP session load failed: Authentication required"), 409),
        (OSError("npx: command not found"), 409),
        (SubagentNotConnectedError("The developer agent is not connected."), 503),
        (SubagentServiceClosingError("Arena is shutting down."), 503),
    ],
)
def test_api_retry_reports_a_run_that_cannot_start_as_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, status_code: int,
) -> None:
    """A retry whose run cannot start returns its reason, and the block shows a start failure."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    _block(service, experiment.id, ExperimentStatus.DEVELOP, reason="The cluster credentials expired.")
    service._subagents.dispatch_error = error  # type: ignore[attr-defined]

    with TestClient(service.app) as client:
        response = client.post(f"/api/experiments/{experiment.id}/retry")

    assert response.status_code == status_code
    assert response.headers["content-type"].startswith("application/json")
    assert str(error) in response.json()["detail"]
    block = service._experiments.get(experiment.id).block
    assert block is not None and block.retry_role == "developer"
    if isinstance(error, SubagentServiceClosingError):
        # Shutdown is not a start failure; the startup scan or a later retry continues.
        assert block.reason == "The cluster credentials expired."
    else:
        assert "The retry could not start a new developer run" in block.reason
        assert str(error) in block.reason


def test_api_retry_applies_only_to_the_block_the_caller_reviewed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An expected block created_at in the body or the query rejects a retry of a newer block."""
    service, _ = _api_service(tmp_path, monkeypatch)
    experiment = service._experiments.list_all()[0]
    _block(service, experiment.id, ExperimentStatus.DEVELOP, reason="First reason.")

    with TestClient(service.app) as client:
        reviewed = client.get(f"/api/experiments/{experiment.id}").json()["experiment"]["block"]["created_at"]
        _block(service, experiment.id, ExperimentStatus.DEVELOP, reason="Second reason.")
        current = client.get(f"/api/experiments/{experiment.id}").json()["experiment"]["block"]["created_at"]
        stale = client.post(f"/api/experiments/{experiment.id}/retry", json={"expected_block_created_at": reviewed})
        stale_query = client.post(
            f"/api/experiments/{experiment.id}/retry", params={"expected_block_created_at": reviewed},
        )
        unchanged = service._experiments.get(experiment.id).block
        retried = client.post(f"/api/experiments/{experiment.id}/retry", json={"expected_block_created_at": current})

    assert reviewed != current
    assert (stale.status_code, stale_query.status_code) == (409, 409)
    assert "changed" in stale.json()["detail"]
    assert unchanged is not None and unchanged.reason == "Second reason."
    assert retried.status_code == 200, retried.text
    assert service._experiments.get(experiment.id).block is None


def test_api_stop_and_send_reports_a_run_that_cannot_start_as_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop and send returns the start failure as JSON and blocks the stage with it."""
    service, _ = _api_service(tmp_path, monkeypatch)
    developer = _add_job(service, "developer", SubagentJobStatus.RUNNING, current=True)
    service._subagents.dispatch_error = RuntimeError("developer backend unavailable")  # type: ignore[attr-defined]

    with TestClient(service.app) as client:
        response = client.post(
            f"/api/subagent-jobs/{developer.run_id}/stop-and-send",
            json={"content": "Export now.", "message_id": "send-1"},
        )

    assert response.status_code == 409
    assert "developer backend unavailable" in response.json()["detail"]
    assert developer.superseded
    block = service._experiments.get(str(developer.launch_metadata["experiment_id"])).block
    assert block is not None
    assert (block.stage, block.retry_role) == (ExperimentStatus.DEVELOP, "developer")
    assert "developer backend unavailable" in block.reason
